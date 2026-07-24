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
| Quantization candidate | bitsandbytes QLoRA 4-bit |
| Device/config | Accelerate |
| Dataset | JSONL + Hugging Face Datasets |
| Artifact | safetensors |
| Queue | SQS Standard Queue + DLQ |
| Capacity | GPU Auto Scaling Group |
| Storage | Encrypted S3 + encrypted EBS scratch |
| Status | Authenticated Backend callback |

Pin a tested compatible dependency lock and container digest. Do not use `latest`.

## 5. Input Contract

The current SQS message contains:

```json
{
  "jobId": "uuid",
  "userId": "uuid",
  "loraId": "uuid",
  "modelId": "qwen-7b",
  "datasetS3Uri": "s3://.../processed.jsonl",
  "adapterOutputPrefix": "s3://.../adapters/...",
  "trainingLogPrefix": "s3://.../training-logs/...",
  "checkpointPrefix": "s3://.../checkpoints/...",
  "sourceObjectKeys": ["..."],
  "callbackPath": "/api/v1/internal/training-jobs/<jobId>/status"
}
```

Validate schema, model allowlist and all S3 prefixes before taking ownership.

`adapterOutputPrefix` is the canonical **job parent**:

```text
s3://<bucket>/adapters/<userId>/<jobId>/
```

It is not a final Artifact URI and never names an individual file. The worker selects a validated
`artifactVersion`, publishes beneath the immutable child
`<adapterOutputPrefix>/<artifactVersion>/`, and returns that exact child identity to Backend.

## 6. Data Pipeline

Markdown is normalized source material. The trainable asset is a versioned pair dataset:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "Rewrite without inventing facts."
    },
    {
      "role": "user",
      "content": "neutral input"
    },
    {
      "role": "assistant",
      "content": "target user-style output"
    }
  ],
  "pairId": "stable-id",
  "sourceId": "source-id",
  "datasetVersion": "v1"
}
```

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

Initial candidate:

```yaml
profile: qwen-7b-qlora-v1
loadIn4Bit: true
computeDtype: bfloat16
targetModules: all-linear
assistantOnlyLoss: true
```

Rank, alpha, dropout, learning rate, epochs, packing, sequence length and target modules are
experiment settings, not defaults. Record all of them in the artifact manifest.

Compare QLoRA with BF16 LoRA on target data/hardware. Ensure exported adapters load in the exact
Working vLLM version.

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

## 9. SQS Correctness

SQS Standard Queue is at-least-once:

- `jobId` is the idempotency key.
- Output prefixes are canonical.
- Upload into staging; write `READY` last.
- A duplicate after success verifies the manifest, replays an idempotent callback and deletes the
  message without retraining.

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

The worker needs a readable cancellation signal. Recommended Backend endpoint:

```text
GET /api/v1/internal/training-jobs/{jobId}
```

The worker checks cancellation during visibility/checkpoint heartbeat.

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
  "status": "succeeded",
  "adapterS3Uri": "s3://<bucket>/adapters/<userId>/<jobId>/<artifactVersion>/",
  "artifactVersion": "<artifactVersion>",
  "artifactSha256": "<sha256-of-exact-artifact_manifest.json-bytes>"
}
```

A duplicate delivery verifies the existing `READY`/manifest/files and replays the exact same
callback. It must not mint a different version for the same already-committed job outcome.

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
| T0 | Freeze queue/dataset/artifact/callback contracts |
| T1 | Dataset Builder and tiny fixture |
| T2 | Local worker idempotency/checkpoint/callback |
| T3 | Real Qwen 7B single-GPU train and vLLM load |
| T4 | Training AMI, SQS/ASG protection and scale-from-zero |
| T5 | Failure drills, observability and production runbook |

Milestone status and dates are recorded only in the dev doc.

## 20. Open Decisions

1. Pair-generation method and privacy approval.
2. QLoRA versus BF16 profile.
3. Dataset/job upper bounds.
4. Checkpoint retention.
5. Spot policy.
6. Cancel query contract.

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
  the queue, dataset and callback contracts before it is complete.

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
