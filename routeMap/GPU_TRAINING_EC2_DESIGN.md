# GPU Training EC2 Design

> Status: Proposed
> Initial design date: 2026-07-22
> Runtime: SQS + GPU ASG + TRL/PEFT LoRA worker
> Progress record: `GPU_TRAINING_EC2_DEV_DOC.md`

## 1. Purpose

Build LoRA adapters from Backend-submitted jobs on ephemeral AWS GPU workers. The system must be
idempotent, resumable, observable and safe under duplicate messages, scale-in, interruption,
callback failure and user cancellation.

This document records intended architecture. Actual work, outcomes, dates, branches and PRs belong
in `GPU_TRAINING_EC2_DEV_DOC.md`.

## 2. Goals

- Consume the existing Backend SQS message contract.
- Turn normalized Markdown/raw sources into a durable paired dataset.
- Train a compatible LoRA against an immutable base model revision.
- Evaluate and atomically publish a vLLM-loadable adapter.
- Return progress and terminal state through the Backend callback.
- Scale GPU capacity from zero without terminating active jobs.
- Recover safely from duplicate delivery and host failure.

## 3. Non-Goals

- Direct Training access to the product database.
- Full model fine-tuning for each user.
- Treating Markdown as automatically train-ready.
- Deleting paired datasets when deleting adapters.
- Multi-GPU distributed training in the 7B MVP.
- Spot-only capacity before recovery is proven.

## 4. Selected Stack

| Layer | Selection |
|---|---|
| Worker | Python container managed by systemd |
| Training | PyTorch + Transformers + TRL `SFTTrainer` |
| Adapter | PEFT |
| Quantization candidate | versioned bitsandbytes QLoRA 4-bit profile; GPU verification pending |
| Device/config | Accelerate |
| Dataset | JSONL + Hugging Face Datasets |
| Artifact | safetensors |
| Queue | SQS Standard Queue + DLQ |
| Capacity | GPU Auto Scaling Group |
| Storage | Encrypted S3 + encrypted EBS scratch |
| Status | Authenticated Backend callback |

Pin a tested compatible dependency lock and container digest. Do not use `latest`.

## 5. Input Contract

The executable T0-01 SQS contract is `contracts/t0/training-job.schema.json`. The message contains
exactly:

```json
{
  "schemaVersion": "training-job-v1",
  "jobId": "<uuid>",
  "userId": "<uuid>",
  "loraId": "<uuid>",
  "modelId": "qwen-7b",
  "datasetS3Uri": "s3://<configured-bucket>/datasets/<userId>/<datasetId>/processed.jsonl",
  "adapterOutputPrefix": "s3://<configured-bucket>/adapters/<userId>/<jobId>/",
  "trainingLogPrefix": "s3://<configured-bucket>/training-logs/<jobId>/",
  "checkpointPrefix": "s3://<configured-bucket>/checkpoints/<jobId>/",
  "sourceObjectKeys": [
    "datasets/<userId>/<datasetId>/source/<sourceId>/<filename>.md"
  ],
  "callbackPath": "/api/v1/internal/training-jobs/<jobId>/status"
}
```

Validate the raw UTF-8 envelope, exact field set, version, model allowlist and all cross-field paths
before taking ownership. The queue envelope is limited to 65,536 bytes. `sourceObjectKeys` contains
1–128 unique canonical keys, and every key uses the same `userId` and `datasetId` as
`datasetS3Uri`. All S3 URIs use the configured bucket; request data cannot choose another bucket.

These are queue transport and scope-safety limits. T0-02 freezes separate hard dataset parser
limits; T0-04 freezes lower operational record/token guardrails.

`adapterOutputPrefix` is the canonical **job parent**:

```text
s3://<bucket>/adapters/<userId>/<jobId>/
```

It is not a final Artifact URI and never names an individual file. The worker selects a validated
`artifactVersion`, publishes beneath the immutable child
`<adapterOutputPrefix>/<artifactVersion>/`, and returns that exact child identity to Backend.

## 6. Data Pipeline

Markdown is normalized source material. T0-02 freezes four Training-only schemas:

```text
contracts/t0/source-lineage.schema.json
contracts/t0/normalized-record.schema.json
contracts/t0/paired-record.schema.json
contracts/t0/dataset-manifest.schema.json
```

`raw.jsonl` contains normalized records; `processed.jsonl` contains three-message
system/user/assistant SFT pairs. Both use canonical UTF-8 JSONL: keys sorted, compact separators,
non-ASCII preserved and exactly one LF per record. Normalized records sort by `chunkId`; paired
records sort by `pairId`.

Identity and integrity rules:

- `sourceSha256` hashes exact uploaded source bytes.
- `contentSha256` hashes exact UTF-8 normalized text. Normalized `lineageSha256` hashes the
  canonical `sourceId + sourceObjectKey + sourceSha256 + chunkIndex + contentSha256` payload, and
  `chunkId` is `chunk-<lineageSha256>`.
- Pair input/target hashes cover exact UTF-8 message content. Pair `lineageSha256` hashes sorted
  `sourceIds + chunkIds`; `pairId` hashes the canonical
  `datasetId + messages + sourceIds + chunkIds` payload. `split` is excluded so moving an
  otherwise identical pair does not silently change content identity.
- File hashes and sizes cover exact JSONL bytes. `sourceLineageSha256` covers the canonical sorted
  source array plus its LF.
- The manifest pins the W0 model/tokenizer revision and exact configured-bucket dataset paths.

Fail-closed hard contract maxima are 128 sources, 100,000 records per JSONL file, 262,144 bytes per
normalized line, 524,288 bytes per paired line, 1,048,576 bytes per manifest, 131,072 UTF-8 bytes
per normalized/message text value and 64 source/chunk references per pair. Train and eval must
both be non-empty and source-disjoint. These maxima bound parser inputs; they are not measured GPU
capacity. The T0-04 profile applies lower per-job operational guardrails.

Dataset Builder:

1. Download and checksum sources.
2. Normalize Markdown and encoding.
3. Remove document/paragraph duplication and template noise.
4. Chunk by pinned tokenizer token count.
5. Retain source/chunk lineage.
6. Produce `raw.jsonl`.
7. Build neutral-input → target-style-output pairs.
8. Filter/deduplicate/validate pairs.
9. Split train/eval by source to reduce leakage.
10. Publish `processed.jsonl`, manifest and quality report.

The pair-building method requires explicit product/privacy approval. Closed-source models may be
used only in an approved offline synthesis step, never in live inference.

## 7. Training Profile

Training uses the shared frozen W0 model manifest:

```text
Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28
```

The executable profile contract is:

```text
contracts/t0/training-profile.schema.json
```

`qwen-7b-qlora-v1` freezes one immutable candidate:

- 4-bit NF4 QLoRA with double quantization and BF16 compute;
- rank 8, alpha 16, dropout 0.05 and the explicit Qwen
  `down/gate/k/o/q/up/v_proj` target-module set;
- one epoch, learning rate 0.0002, cosine schedule, `paged_adamw_8bit`, batch size 1,
  gradient accumulation 16, gradient checkpointing, warmup ratio 0.03, weight decay 0,
  max gradient norm 1 and seed 42;
- assistant-only loss, packing disabled and 2,048 maximum sequence tokens;
- non-empty train/eval splits, at most 10,000 total records and therefore at most 20,480,000
  input tokens per job.

All candidate values carry `[ASSUMPTION]` and `unverified-candidate`. They are executable
fail-closed guardrails, not measured claims about memory, throughput, elapsed time or quality.
Production enablement requires real-GPU training, PEFT reload, finite metrics, production-matching
Working vLLM load and quality evaluation. A failed gate creates a new version instead of mutating
v1.

The worker receives Working's configured maximum LoRA rank as deployment configuration and rejects
the profile when rank 8 exceeds it. The profile does not invent or freeze Working's deployment
maximum.

The exact profile identity, LoRA inputs and flattened scalar hyperparameters are recorded in the W0
artifact manifest `training` object. The model/tokenizer/chat-template identities must match the W0
model manifest. Pair-generation remains outside this profile: the schema rejects such a field until
product/privacy approval is explicit. T1-03 remains fake-only until that approval.

## 8. Worker Ownership State Machine

```mermaid
stateDiagram-v2
    [*] --> Polling
    Polling --> Validating: receive one message
    Validating --> Protected: acquire jobId ownership
    Protected --> Dataset: callback running + heartbeat
    Dataset --> Training
    Training --> Evaluating
    Evaluating --> Publishing
    Publishing --> Callback
    Callback --> DeleteMessage: terminal accepted
    DeleteMessage --> ReleaseProtection
    ReleaseProtection --> Polling

    Dataset --> RecoverableExit: cancel/error/termination
    Training --> RecoverableExit: cancel/error/termination
    Evaluating --> RecoverableExit: failure
    Publishing --> RecoverableExit: failure
    RecoverableExit --> CallbackOrRedelivery
    CallbackOrRedelivery --> ReleaseProtection
```

Public job states stay:

```text
queued
running
succeeded
failed
canceled
```

Internal stages are metrics/log fields, not new public states.

The executable T0-03 contracts are:

```text
contracts/t0/training-status-callback.schema.json
contracts/t0/training-status-ack.schema.json
contracts/t0/training-control-response.schema.json
contracts/t0/training-control.openapi.json
```

Worker callbacks permit:

```text
queued  -> running | failed | canceled
running -> running | succeeded | failed | canceled
terminal states -> no different state
```

Each callback carries a persisted UUID `callbackId` and `attemptId`. The
`Idempotency-Key` header equals `callbackId`; every retry reuses the same ID and exact body bytes.
Backend returns an `accepted` or `duplicate` acknowledgement. Reusing an ID with different bytes,
skipping `running` before success or changing a terminal outcome is a non-retryable conflict.

## 9. SQS Correctness

SQS Standard Queue is at-least-once:

- `jobId` is the idempotency key.
- Output prefixes are canonical.
- Upload into staging; write `READY` last.
- A duplicate after success verifies the manifest, replays an idempotent callback and deletes the
  message without retraining.
- The duplicate replays the exact persisted terminal callback ID/body; it does not mint a new
  terminal event.

Worker behavior:

- long poll;
- receive one message;
- extend visibility through heartbeat;
- stop committing final output if ownership/heartbeat is lost;
- delete only after artifact commit and accepted terminal callback;
- use DLQ/redrive after configured failed receives.

Jobs that may exceed SQS's maximum ownership window require checkpointed segmentation or a
different explicit orchestration decision.

## 10. ASG Protection and Scaling

Training ASG begins with:

```text
min = 0
desired = 0
max = environment configuration
```

Scale out using backlog per in-service instance, with explicit zero-instance handling and measured
instance warmup.

After a valid message is accepted:

1. Set instance scale-in protection.
2. Start visibility heartbeat.
3. Process one job.
4. Resolve callback/message.
5. Clear protection.

Scale-in protection does not cover host failure, health replacement, forced termination or Spot
interruption. Checkpoint/resume and idempotency remain mandatory.

Use an ASG lifecycle hook and SIGTERM handling to:

- stop polling;
- checkpoint safely;
- upload state/logs;
- allow message redelivery;
- complete lifecycle action.

## 11. Cancellation

The authoritative worker-readable endpoint is:

```text
GET /api/v1/internal/training-jobs/{jobId}
```

It returns `training-control-v1` with scoped job/user/LoRA IDs, a monotonic revision, current
public state and exactly one action:

```text
continue: queued/running and no cancel fields
cancel:   queued/running plus cancelReason + cancelRequestedAt
terminal: succeeded/failed/canceled plus immutable terminalEventId
```

The worker checks control during visibility/checkpoint heartbeat. A repeated revision must have
identical bytes. Revisions cannot move backward, `cancel` cannot revert to `continue`, and terminal
identity cannot change. Malformed, ambiguous or unavailable control fails closed: retry according
to the HTTP contract, retain ownership only while the SQS heartbeat remains valid, and do not
publish success without a fresh valid response.

On cancellation:

1. Stop at a safe batch boundary.
2. Publish final logs and optional checkpoint according to retention policy.
3. Callback `canceled`.
4. Delete the message only after Backend accepts the terminal state.
5. Clear scale-in protection.

A database-only cancel update without a worker check is incomplete.

## 12. Artifact Publication

The shared v1 contract source is `contracts/w0/artifact-manifest.schema.json`; its commit marker is
`contracts/w0/ready-marker.schema.json`.

Final adapter directory:

```text
adapter_config.json
adapter_model.safetensors
artifact_manifest.json
eval_metrics.json
READY
```

Export to a private temporary directory using PEFT `save_pretrained(..., safe_serialization=True)`.
Fail publication unless `adapter_config.json` and `adapter_model.safetensors` exist, reload
successfully, and match the intended base model and LoRA settings. Add `eval_metrics.json` and the
final manifest to form one complete directory; there is no independent DB path for either PEFT
file.

The final remote prefix is:

```text
s3://<bucket>/adapters/<userId>/<jobId>/<artifactVersion>/
```

Upload the payloads and final `artifact_manifest.json`, then calculate SHA-256 over the exact
manifest bytes and write the JSON `READY` marker last. That
`artifactManifestSha256` becomes the Working load/cache `artifactSha256`. The prefix is immutable
after `READY` is visible.

Only after `READY` is readable and verified may the worker send a successful callback:

```json
{
  "schemaVersion": "training-status-callback-v1",
  "callbackId": "<persisted-uuid>",
  "jobId": "<jobId>",
  "userId": "<userId>",
  "loraId": "<loraId>",
  "attemptId": "<attemptId>",
  "status": "succeeded",
  "adapterS3Uri": "s3://<bucket>/adapters/<userId>/<jobId>/<artifactVersion>/",
  "artifactVersion": "<artifactVersion>",
  "artifactSha256": "<sha256-of-exact-artifact_manifest.json-bytes>",
  "occurredAt": "<ISO-8601 timestamp>"
}
```

A duplicate delivery verifies the existing `READY`/manifest/files and replays the exact same
callback ID and body bytes. It must not mint a different version or terminal event for the same
already-committed job outcome. Backend accepts a terminal callback once, returns `duplicate` for
the exact replay and returns a non-retryable conflict for changed bytes or state.

`POST callbackPath` and the control `GET` use runtime-injected internal bearer authentication.
Tokens are never placed in SQS messages, request/response bodies, fixtures, AMIs or logs. Callback
HTTP 408, 425, 429 and 5xx responses defined by T0-03 are retried with bounded backoff; 400, 401,
403, 404 and 409 are not retried unchanged. The SQS message remains undeleted until the required
terminal callback receives a valid accepted/duplicate acknowledgement.

Manifest includes:

- job/user/lora/model IDs;
- exact base and tokenizer revisions;
- chat-template checksum;
- dataset URI/checksum;
- code commit, container digest and AMI ID;
- training profile and dependency versions;
- hyperparameters and LoRA config;
- metrics;
- file sizes/checksums;
- timestamp.

Working rejects missing, damaged or incompatible manifests.

Incomplete staging/version prefixes without a valid `READY` never become successful and are cleaned
by an explicit worker recovery/lifecycle policy. Once `READY` exists, Training never mutates or
deletes that version. Product deletion is owned by Backend's validated exact-prefix cleanup; it
never gives Training permission to delete the durable paired dataset.

## 13. Evaluation Gate

A job is not successful merely because the training loop exits.

Before `READY`:

- PEFT reload succeeds.
- Adapter files/checksums are valid.
- Eval values are finite.
- Fixed style smoke prompts return non-empty output.
- Adapter loads in a runtime matching production vLLM.
- Basic leakage/regression checks complete.

Quality thresholds evolve with product evaluation, but corrupt/incompatible artifacts never become
successful.

## 14. AWS Infrastructure

- Private subnet, no public IP, no SSH.
- SSM for operations.
- Encrypted EBS scratch/cache.
- S3 prefixes for source/dataset/adapter/log/checkpoint.
- Explicit S3 Versioning lifecycle for noncurrent adapter versions and expired delete markers,
  scoped so durable dataset retention is unaffected.
- Training SQS and DLQ.
- GPU ASG, lifecycle hook and scaling policy.
- CloudWatch logs, metrics, dashboard and alarms.

Initial capacity uses On-Demand. Spot is introduced only after interruption/resume verification.

## 15. IAM

Training role may receive narrowly scoped:

- SQS receive/delete/change-visibility/get-attributes.
- S3 read source/dataset and write dataset/adapter/log/checkpoint prefixes.
- required KMS access.
- `SetInstanceProtection` for its Training ASG.
- callback secret read.
- ECR pull, CloudWatch write and SSM.

It does not receive RDS credentials or Working ASG permissions.

## 16. AMI and Release

Packer builds a separate Training AMI containing the stable GPU host layer, Docker/NVIDIA runtime,
SSM/CloudWatch agents and systemd worker unit.

Training dependencies live in a pinned container.

Release flow:

```text
unit/contract/tiny-model tests -> image build/push -> Packer build
-> isolated SQS/S3/GPU smoke -> Terraform plan -> approval -> apply
```

Updating the Launch Template affects new workers. Do not force-terminate a protected worker to
adopt a new AMI.

## 17. Observability

Metrics:

- SQS visible/not-visible/oldest age/DLQ.
- desired/in-service/protected workers.
- startup/ready time.
- job stage duration and attempts.
- heartbeat/callback/checkpoint failures.
- GPU utilization/memory and OOM.
- loss/steps per second/NaN.
- dataset example/filter/duplicate counts.
- terminal outcome counts.

Logs include IDs, stages and errors, not raw training contents or secrets.

## 18. Verification

Required failure drills:

- duplicate message;
- process kill and instance reboot;
- visibility heartbeat failure;
- callback outage;
- partial S3 upload;
- ASG scale-in attempt;
- cancellation;
- invalid dataset/model/artifact;
- Spot interruption before enabling Spot capacity.

Required end-to-end result:

```text
Backend job -> SQS -> scale from zero -> dataset -> train -> evaluate
-> atomic artifact -> callback -> Working vLLM loads adapter
```

## 19. Delivery Milestones

| Milestone | Outcome |
|---|---|
| T0 | Freeze queue/dataset/artifact/callback/profile contracts |
| T1 | Dataset Builder and tiny fixture |
| T2 | Local worker idempotency/checkpoint/callback |
| T3 | Real Qwen 7B single-GPU train and vLLM load |
| T4 | Training AMI, SQS/ASG protection and scale-from-zero |
| T5 | Failure drills, observability and production runbook |

Milestone status and dates are recorded only in the dev doc.

## 20. Open Decisions

1. Pair-generation method and privacy approval.
2. Checkpoint retention.
3. Spot policy.

## 21. Decision Log

### 2026-07-22 — Separate Dataset Builder from Trainer

- Decision: Markdown/raw sources are transformed into a retained paired dataset before training.
- Reason: normalized documents alone do not reliably express neutral-input → user-style-output.
- Consequence: `processed.jsonl` and its manifest become durable reproducibility assets.

### 2026-07-22 — Use SQS ownership heartbeat plus ASG protection

- Decision: combine idempotency, visibility heartbeat, scale-in protection, lifecycle hooks and
  checkpointing.
- Reason: no single mechanism protects against duplicate delivery and every termination mode.
- Consequence: message deletion happens only after artifact commit and accepted terminal callback.

### 2026-07-23 — Consume the shared W0 model and adapter contracts

- Decision: train against
  `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` and publish
  adapters using the shared artifact-manifest and READY schemas under `contracts/w0/`.
- Reason: Working can safely load an artifact only when Training records the exact model,
  tokenizer, chat template, provenance, LoRA settings, files and checksums.
- Consequence: the exact Qwen revision is no longer a Training open decision. T0 still must freeze
  the queue, dataset, callback and profile contracts before it is complete.

### 2026-07-23 — Publish and callback one complete immutable adapter directory

- Decision: treat the SQS `adapterOutputPrefix` as a job parent, export PEFT config and safetensors
  together under a selected `artifactVersion`, publish `READY` last, and callback the exact final
  directory URI, version and manifest-byte SHA-256.
- Reason: JSON configuration and safetensors weights are one loadable LoRA unit; separate DB paths
  would permit mismatched versions and would duplicate information already committed by the
  manifest.
- Consequence: a successful callback cannot occur until the whole directory is verified. Backend
  stores one URI plus immutable identity, Working materializes the directory, and only Backend owns
  product-driven exact-prefix deletion. Durable datasets remain untouched.

### 2026-07-23 — Version and scope-bind the Training SQS envelope

- Decision: require `schemaVersion=training-job-v1`, cap the raw UTF-8 message at 65,536 bytes,
  allow 1–128 unique source keys and bind dataset, source, adapter, log, checkpoint and callback
  paths to the configured bucket plus the message `userId`, `jobId` and `datasetId`.
- Reason: SQS is an untrusted at-least-once transport boundary. A worker must reject unknown
  versions, oversized input and cross-job/cross-user paths before it takes ownership or starts
  expensive work.
- Consequence: Backend must emit the frozen T0-01 shape. T2 worker code can consume one executable
  schema and validator contract; dataset-content and training-capacity limits remain unresolved
  until their later T0 slices.

### 2026-07-23 — Freeze canonical dataset and lineage identities

- Decision: version source-lineage, normalized-record, paired-record and dataset-manifest schemas;
  require canonical JSONL, exact-byte/content/lineage hashes, configured-bucket paths, bounded
  parser inputs and non-empty source-disjoint train/eval splits.
- Reason: Dataset Builder and trainer retries need one reproducible identity chain that detects
  altered content, cross-source leakage and partial or mismatched publication before GPU work.
- Consequence: T1 must emit the frozen T0-02 bytes and T2 must fail closed when any cross-document
  invariant differs. The hard parser maxima are now decided; pair-generation/privacy approval and
  lower operational limits remain separate T0-04 inputs rather than T0-02 claims.

### 2026-07-23 — Freeze idempotent callbacks and authoritative cancellation

- Decision: post versioned callbacks to the queue-bound status path with a persisted callback UUID,
  matching idempotency header and exact-byte retries; acknowledge accepted/duplicate separately.
  Read authoritative control from the scoped job endpoint using monotonic
  `continue/cancel/terminal` snapshots.
- Reason: at-least-once delivery, callback outages and cancel races must not create two terminal
  outcomes, silently reverse a cancel request or allow success publication from stale state.
- Consequence: T2 must durably retain the terminal callback bytes until acknowledgement, reject
  callback/state conflicts, poll control during heartbeat and fail closed on unavailable or
  ambiguous control. The cancel query is no longer an open T0 decision; Backend implementation and
  end-to-end authentication remain unverified external integration work.

### 2026-07-23 — Freeze an immutable QLoRA v1 candidate profile

- Decision: version `qwen-7b-qlora-v1` as the only accepted T0 profile, pin every model,
  tokenizer, quantization, LoRA, optimization and evaluation input, cap each job at 10,000 records,
  2,048 tokens per sequence and 20,480,000 input tokens, and reject the profile when rank 8 exceeds
  Working's runtime-configured maximum.
- Reason: T1/T2 need deterministic inputs and bounded work before GPU execution, while current
  evidence does not justify presenting candidate values as proven capacity or quality.
- Consequence: the contract is enforceable but explicitly `[ASSUMPTION]` /
  `unverified-candidate`; T3 must pass real-GPU, PEFT reload, Working vLLM load and quality gates.
  Any change creates a new profile version. Pair generation remains absent and rejected until
  explicit product/privacy approval.
