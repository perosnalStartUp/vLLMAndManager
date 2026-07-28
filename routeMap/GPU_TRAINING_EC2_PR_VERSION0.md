# GPU Training EC2 Version 0 PR Roadmap

> This file is a planning document for small, reviewable pull requests.
> It does not claim that any pull request, branch, deployment or AWS resource exists.
> Actual implementation evidence remains in `GPU_TRAINING_EC2_DEV_DOC.md`.

## 1. Version 0 Boundary

This roadmap covers the first verifiable Training EC2 implementation:

- one job is owned and trained by one GPU worker at a time;
- Dataset Builder output, SQS ownership, checkpointing, cancellation and callbacks are explicit;
- one complete immutable adapter directory is published with `READY` last;
- the resulting adapter must load on the Version 0 Working vLLM runtime;
- the worker runs in a private subnet and receives addresses/configuration through environment
  variables;
- no Terraform implementation is included in this roadmap.

Infrastructure code is intentionally deferred. Training code may define the SQS, S3, callback,
network, IAM and runtime inputs it requires, but these PRs do not provision them.

## 2. Factual Starting Point

| Area | Current fact |
|---|---|
| Shared W0 model/artifact contract | Locally verified and consumed by Training |
| T0-01 SQS job contract | Locally verified; PR N/A — not created |
| T0-02 dataset/lineage contract | Locally verified; PR N/A — not created |
| T0-03 callback/cancellation contract | Locally verified; PR N/A — not created |
| T0-04 training-profile contract | Locally verified; PR N/A — not created |
| T1 Dataset Builder | Locally verified with fake-only pairing and a byte-exact tiny fixture; real pairing privacy-blocked |
| T2 Training worker | T2-01 through T2-07 locally verified through typed ports and fakes |
| T3 real Qwen 7B training/load smoke | Evaluation/Working evidence gate implemented; real runtime not run |
| T4 host/AMI/private-runtime validation | Not started |
| T5 operations | Not started |
| Actual PRs represented by this file | N/A — not created |

T0 contracts are locally verified. Pair-generation/privacy approval remains a real gate before
T1-03 leaves fake-only mode, and the frozen Training profile remains an unverified candidate until
T3 real-GPU evidence exists. A proposed PR must not pretend either approval or evidence exists.

## 3. Rules for Every Proposed PR

Every PR below must:

- stay within one reviewable concern and avoid unrelated refactors;
- add deterministic tests or fixtures for behavior changed by the PR;
- preserve immutable artifact identity and publish `READY` only after all required files;
- make duplicate delivery, retry and interruption behavior explicit;
- avoid credentials, tokens, signed URLs, private datasets and user content in Git;
- update `GPU_TRAINING_EC2_DEV_DOC.md` with factual commands and outcomes;
- update `GPU_TRAINING_EC2_DESIGN.md` only when an architecture or contract decision changes;
- report GPU/AWS checks as `not run` until they actually run.

Suggested PR IDs are planning identifiers only. They are not GitHub PR numbers or branch names.

## 4. Proposed PR Order

| Order | Suggested ID | Deliverable | Depends on | Status |
|---:|---|---|---|---|
| 1 | T0-01 | SQS job schema and prefix validation | shared W0 contract | verified locally; PR N/A — not created |
| 2 | T0-02 | Dataset, manifest and lineage schemas | T0-01 | verified locally; PR N/A — not created |
| 3 | T0-03 | Callback and cancellation contracts | T0-01 | verified locally; PR N/A — not created |
| 4 | T0-04 | Versioned training-profile contract | T0-02, T0-03 | verified locally; PR N/A — not created |
| 5 | T1-01 | Dataset Builder project scaffold | T0 complete | verified locally; PR N/A — not created |
| 6 | T1-02 | Source normalization and chunking | T1-01 | verified locally; PR N/A — not created |
| 7 | T1-03 | Pair-builder interface and approved implementation | T1-02 | fake-only boundary verified; real implementation privacy-blocked; PR N/A |
| 8 | T1-04 | Dedupe, split, quality report and tiny fixture | T1-03 | verified locally with synthetic fixture; PR N/A |
| 9 | T2-01 | SQS receive and strict job validation | T1-04 | verified locally; PR N/A |
| 10 | T2-02 | Idempotency and ownership state | T2-01 | verified locally; PR N/A |
| 11 | T2-03 | Visibility heartbeat and lease-loss handling | T2-02 | verified locally; PR N/A |
| 12 | T2-04 | Checkpoint, resume and graceful interruption | T2-03 | verified locally; PR N/A |
| 13 | T2-05 | Cancellation polling and terminal behavior | T2-04 | verified locally; PR N/A |
| 14 | T2-06 | Immutable artifact publication with `READY` last | T2-04 | verified locally; PR N/A |
| 15 | T2-07 | Callback, message deletion and duplicate replay | T2-05, T2-06 | verified locally; PR N/A |
| 16 | T3-01 | Production Training container and image smoke | T2 complete | implemented, unverified image build; PR N/A |
| 17 | T3-02 | Real Qwen 7B single-GPU LoRA run | T3-01 | N/A — not created |
| 18 | T3-03 | Evaluation gate and PEFT reload | T3-02 | implemented, unverified on real GPU; PR N/A |
| 19 | T3-04 | Working vLLM compatibility smoke | T3-03 | N/A — not created |
| 20 | T4-01 | Host supervision and worker shutdown | T3-04 | implemented, unverified on EC2; PR N/A |
| 21 | T4-02 | Reproducible Training AMI definition | T4-01 | N/A — not created |
| 22 | T4-03 | Private-EC2/SQS/S3 runtime validation | T4-02 | N/A — not created |
| 23 | T5-01 | Retry, duplicate and interruption failure drills | T4-03 | N/A — not created |
| 24 | T5-02 | Logs, metrics and alarm contract | T5-01 | N/A — not created |
| 25 | T5-03 | Version 0 operational runbook and acceptance record | T5-02 | N/A — not created |

## 5. Detailed PR Slices

### T0-01 — Freeze the SQS Job Schema

- Status: verified locally; PR N/A — not created.
- Goal: make queue input executable and reject malformed or cross-scope storage paths.
- In scope: JSON Schema, exact required fields, versioning, size limits, S3 prefix validation and
  positive/negative fixtures.
- Acceptance: deterministic validation tests pass; unknown versions and invalid prefixes fail
  before any dataset or GPU work.

### T0-02 — Freeze Dataset and Lineage Schemas

- Status: verified locally; PR N/A — not created.
- Goal: define raw, normalized, paired, split and manifest identities without storing private
  content in Git.
- In scope: dataset manifest, source lineage, checksums, record limits, split metadata and
  redacted deterministic fixtures.
- Acceptance: the fixture is reproducible; content and lineage hashes change predictably; invalid
  or oversized datasets fail closed.
- Evidence: four versioned schemas, a byte-reproducible redacted bundle, three negative fixtures,
  a standard-library cross-document validator and T0 contract tests under `contracts/t0/`.

### T0-03 — Freeze Callback and Cancellation Contracts

- Status: verified locally; PR N/A — not created.
- Goal: define status transitions, callback idempotency and the authoritative cancel-read path.
- In scope: callback schema, success/failure payloads, cancel query, retry semantics and contract
  tests.
- Acceptance: successful output returns `adapterS3Uri + artifactVersion + artifactSha256`;
  duplicate callbacks are safe; ambiguous cancellation is rejected.
- Evidence: versioned callback/ack/control schemas, an OpenAPI document, byte-reproducible
  positive/negative fixtures and standard-library state/idempotency validation under
  `contracts/t0/`.

### T0-04 — Freeze the Training-Profile Contract

- Status: verified locally; PR N/A — not created.
- Goal: version the approved model, tokenizer, LoRA and optimization inputs.
- In scope: pinned model revision, profile schema, default limits, validation and compatibility
  metadata.
- Acceptance: mutable or unsupported inputs fail validation; the pair-generation/privacy method
  is included only after explicit approval.
- Evidence: immutable `qwen-7b-qlora-v1` schema, byte-reproducible profile/artifact projection,
  explicit negative mutation vectors, Working maximum-rank compatibility validation and
  standard-library contract tests under `contracts/t0/`. Candidate capacity values are marked
  `[ASSUMPTION]`; pair generation is absent and rejected.

### T1-01 — Scaffold the Dataset Builder

- Status: verified locally; PR N/A — not created.
- Goal: create the smallest tested package boundary for deterministic dataset preparation.
- In scope: package layout, dependency locks, typed configuration, CLI entrypoint, test harness
  and local filesystem adapters.
- Acceptance: lint, type and unit checks run from a clean checkout; no live AWS dependency is
  required.
- Evidence: the standard-library `gpu_training/dataset_builder/` runtime, exact development locks,
  typed non-overlapping local roots, storage-neutral ports, root-confined create-only filesystem
  adapters, deterministic preflight CLI, installable wheel and 27 unit tests.

### T1-02 — Implement Source Normalization and Chunking

- Status: verified locally; PR N/A — not created.
- Goal: transform supported source documents into deterministic normalized chunks.
- In scope: supported input types, normalization, stable IDs, size limits, rejection reporting and
  chunk provenance.
- Acceptance: repeated runs produce identical outputs; malformed/oversized inputs are reported
  without partial publication.
- Evidence: canonical `.md` identity checks, exact-byte source hashing, explicit UTF-8 Markdown
  normalization, a frozen-identity tokenizer boundary/offset adapter, T0-compatible content and
  lineage hashes, stable content-free rejections and all-or-nothing canonical `raw.jsonl`
  rendering are covered by 62 Dataset Builder tests. The actual pinned Qwen tokenizer asset was
  not loaded; tokenizer integration remains unverified and tests do not treat character counts as
  Qwen token counts.

### T1-03 — Implement the Pair-Builder Boundary

- Status: fake-only boundary verified locally; real method blocked on product/privacy approval; PR
  N/A — not created.
- Goal: generate training pairs through an explicit interface whose privacy behavior is approved.
- In scope: interface, deterministic fake, approved provider/local implementation, retry and
  redaction boundaries.
- Acceptance: no private text reaches an unapproved service; deterministic fixture tests pass;
  provider output is validated before use.

### T1-04 — Add Dedupe, Split and Quality Reporting

- Status: verified locally with a synthetic-only fixture; PR N/A — not created.
- Goal: publish one reproducible tiny dataset fixture suitable for worker tests.
- In scope: deduplication, train/eval split, quality counters, manifest checksums and atomic local
  publication.
- Acceptance: leakage between train/eval is tested; empty or low-quality output fails explicitly;
  the tiny fixture rebuilds byte-for-byte.

### T2-01 — Receive and Validate One SQS Job

- Status: verified locally through typed queue fakes; AWS SQS not run; PR N/A — not created.
- Goal: receive one message and stop before expensive work unless all T0 contracts pass.
- In scope: long polling, strict parsing, supported-version checks, structured rejection and local
  queue fakes.
- Acceptance: malformed messages never start dataset/GPU work and remain diagnosable.

### T2-02 — Add Idempotency and Ownership State

- Status: verified locally with an optimistic in-memory store; durable AWS state not run; PR N/A —
  not created.
- Goal: ensure duplicate delivery cannot create conflicting training ownership or artifacts.
- In scope: job identity, local/durable state boundary, completed-output detection and ownership
  transitions.
- Acceptance: duplicate messages either resume the same job or return the existing immutable
  result; they never start two local trainers.

### T2-03 — Add Visibility Heartbeat and Lease-Loss Handling

- Status: verified locally with deterministic clock/queue failures; AWS SQS not run; PR N/A — not
  created.
- Goal: maintain SQS ownership during long work and stop safely when ownership cannot be renewed.
- In scope: heartbeat schedule, bounded retries, lease-loss state, metrics and deterministic clock
  tests.
- Acceptance: visibility is renewed before expiry; repeated renewal failure prevents success
  publication and callback.

### T2-04 — Add Checkpoint, Resume and Graceful Interruption

- Status: verified locally with immutable fake object storage; AWS S3/host signals not run; PR N/A
  — not created.
- Goal: make interruption recoverable without misreporting success.
- In scope: checkpoint identity, resume validation, SIGTERM handling, partial-work cleanup and
  incompatible-checkpoint rejection.
- Acceptance: a killed local job resumes from a valid checkpoint; corrupt or wrong-profile
  checkpoints fail closed.

### T2-05 — Implement Cancellation

- Status: verified locally at pre-train, in-train and pre-READY safe points; Backend HTTP not run;
  PR N/A — not created.
- Goal: stop queued or running work according to the frozen cancel contract.
- In scope: polling cadence, pre-train and in-train checks, terminal callback and checkpoint/output
  cleanup policy.
- Acceptance: cancellation never publishes `READY`; repeated cancel reads and callbacks are
  idempotent.

### T2-06 — Publish One Immutable Adapter Directory

- Status: verified locally against W0 with synthetic safetensors; real PEFT output/S3 not run; PR
  N/A — not created.
- Goal: export and publish a complete PEFT artifact compatible with the shared W0 contract.
- In scope: safe serialization, metrics, exact-byte manifest hashing, staged upload and `READY`
  last.
- Acceptance: incomplete directories are never ready; duplicate publication is checksum-safe;
  unexpected files or pickle-based weights are rejected.

### T2-07 — Order Callback and Message Deletion Safely

- Status: verified locally including callback/delete crash points and exact replay; Backend/SQS not
  run; PR N/A — not created.
- Goal: make artifact, callback and SQS acknowledgement ordering safe under retry.
- In scope: successful/failed/cancelled callback retries, deletion gate, replay and crash-point
  tests.
- Acceptance: a message is not deleted before its required terminal callback succeeds; replay
  returns the same immutable artifact identity.

### T3-01 — Package the Training Runtime

- Status: implemented, unverified — production AWS composition and container entrypoint exist;
  Docker/ECR/AWS GPU execution has not run.
- Goal: create a reproducible production container that starts the real AWS/GPU worker.
- In scope: pinned dependencies, non-root entrypoint, IMDSv2 identity, boto3 composition,
  Docker health, actual image build and isolated AWS `run --once` smoke.
- Acceptance: the image builds, starts on the target GPU, becomes healthy and completes one
  production-composition long poll; an empty queue does not claim a completed training job.

### T3-02 — Run Real Qwen 7B LoRA Training

- Status: N/A — not created.
- Goal: complete one pinned single-GPU training run on the approved target.
- In scope: GPU identity, driver/CUDA inputs, training profile, checkpoint evidence, memory/time
  metrics and immutable output.
- Acceptance: the run completes without OOM, the exact environment is recorded and the output
  passes the shared artifact validator.

### T3-03 — Enforce the Evaluation Gate

- Status: implemented, unverified — real saved-PEFT evaluator is composed in the production
  worker; no target-GPU evaluation has run.
- Goal: prevent publication of adapters that do not meet approved quality/safety criteria.
- In scope: deterministic evaluation inputs, PEFT reload, threshold configuration, metrics and
  failure callback.
- Acceptance: evaluation runs from the saved adapter, thresholds are set before the result is
  viewed and failed artifacts never receive `READY`.

### T3-04 — Verify Working vLLM Compatibility

- Status: N/A — not created.
- Goal: prove that the Training output is loadable by the pinned Version 0 Working runtime.
- In scope: cross-service artifact handoff, Manager load/chat/unload smoke and checksum identity
  checks.
- Acceptance: Working loads the exact published directory; response uses the requested adapter;
  incompatibility fails explicitly without base-model fallback.

### T4-01 — Add Host Process Supervision

- Status: implemented, unverified — systemd unit, runtime preflight, digest-only image input,
  health marker and SIGTERM chaining are present; EC2 reboot/shutdown has not been tested.
- Goal: run one Training worker predictably on an EC2 host.
- In scope: systemd or equivalent unit, startup validation, shutdown/checkpoint timing, restart
  policy, logs and disk ownership.
- Acceptance: reboot and SIGTERM behavior are tested; shutdown respects the ownership and
  checkpoint contracts.

### T4-02 — Define the Reproducible Training AMI

- Status: N/A — not created.
- Goal: bake the verified Training runtime into a versioned AMI definition.
- In scope: pinned base AMI, NVIDIA/container runtime, worker image, service unit, Packer validation
  and smoke procedure.
- Acceptance: Packer validation passes; any real AMI ID/build result is recorded only after it
  exists; otherwise AWS build remains `not run`.

### T4-03 — Validate Private Runtime Inputs

- Status: N/A — not created.
- Goal: verify the worker against deployment-supplied SQS, S3, callback, region and private-network
  configuration.
- In scope: environment preflight, least-privilege behavior tests, endpoint connectivity, callback
  authentication and storage-prefix enforcement.
- Out of scope: Terraform, ASG creation, queue creation, IAM creation and DNS provisioning.
- Acceptance: no AWS address is hard-coded; missing permissions fail clearly; secrets are not
  logged or baked into the AMI.

### T5-01 — Run Failure and Duplicate-Delivery Drills

- Status: N/A — not created.
- Goal: exercise the failure paths that can corrupt ownership or publication.
- In scope: duplicate messages, worker crash, visibility failure, cancellation race, S3 failure,
  callback failure and interrupted upload.
- Acceptance: no drill creates two ready artifacts for one immutable output identity; all terminal
  states remain replay-safe.

### T5-02 — Add Operational Signals

- Status: N/A — not created.
- Goal: expose enough structured evidence to operate and diagnose Version 0.
- In scope: job-state logs, durations, heartbeat/callback counters, GPU/disk metrics, error classes
  and alarm input definitions.
- Acceptance: logs contain correlation IDs but no dataset content or secrets; failure drills
  produce the expected signals.

### T5-03 — Publish the Version 0 Runbook and Acceptance Record

- Status: N/A — not created.
- Goal: provide factual startup, shutdown, retry, cancellation, recovery and artifact-verification
  procedures.
- In scope: operator commands, expected signals, rollback boundary, known limits and links to
  retained test evidence.
- Acceptance: another developer can reproduce the documented smoke; all unresolved limits are
  explicit; no Terraform or AWS resource is claimed unless actually verified.

## 6. External Dependencies

These dependencies are required for end-to-end verification but are not Training EC2 PRs in this
repository:

- Backend publishes schema-valid jobs and supplies the callback/cancel endpoints;
- an approved pair-generation/privacy decision exists before T1-03 leaves fake-only mode;
- Version 0 Working runtime is available for T3-04 compatibility testing;
- deployment supplies private connectivity, SQS/S3 addresses, credentials through instance
  identity and runtime environment values.

Their actual repository, PR and verification status must remain `N/A — not created` until that work
is performed.

## 7. Version 0 Completion Gate

Version 0 is complete only when:

1. T0-01 through T5-03 are merged or explicitly waived with a recorded reason.
2. Queue, dataset, callback, cancellation and Training-profile contracts are executable and
   verified.
3. Duplicate delivery, interruption, checkpoint, callback and `READY`-last behavior pass.
4. One real pinned Qwen 7B LoRA training run succeeds on the target GPU.
5. The produced immutable adapter directory loads through the Version 0 Working runtime.
6. Private-runtime preflight, failure drills and operational signals pass.
7. `GPU_TRAINING_EC2_DEV_DOC.md` contains the real commits, PRs, environments and test evidence.
