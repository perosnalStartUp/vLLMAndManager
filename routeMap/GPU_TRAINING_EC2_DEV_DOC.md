# GPU Training EC2 Development Record

> This is a factual, append-oriented development record.
> Intended architecture belongs in `GPU_TRAINING_EC2_DESIGN.md`.

## Current Snapshot

| Field | Value |
|---|---|
| Last updated | 2026-07-23T22:12:36-04:00 |
| Phase | T0 — design and development controls |
| Status | T0-01 through T0-04 contracts locally verified; T0 complete locally |
| Branch | `T0_dev` |
| Current/base commit | `ba07cb2` |
| Resulting commit | `uncommitted` |
| PR | N/A — no Git remote/PR detected |
| Last verified environment | local contract workspace; Python 3.13.7; Ruff 0.15.18, Mypy 2.1.0 and standard-library validators |
| Last verified outcome | Four T0 validators, 65 combined tests, Ruff, strict Mypy and W0 validator/8 regressions pass |
| AWS resources changed | none |
| Current blocker | none for local T0; pair-generation/privacy approval gates T1-03 and real-GPU profile evidence remains T3 work |
| Next concrete step | implement T1-01 Dataset Builder scaffold |

## Milestones

| ID | Milestone | Status | Started | Verified/Deployed | Evidence |
|---|---|---|---|---|---|
| T0 | Freeze queue/dataset/artifact/callback/profile contracts | verified | 2026-07-22 | 2026-07-23 | shared W0 plus all four T0 contract slices, 65 tests and static gates pass locally |
| T1 | Dataset Builder and tiny fixture | not started | — | — | — |
| T2 | Local worker idempotency/checkpoint/callback | not started | — | — | — |
| T3 | Real Qwen 7B train and vLLM load smoke | not started | — | — | — |
| T4 | Training AMI, SQS/ASG and scale-from-zero | not started | — | — | — |
| T5 | Failure drills, observability and runbook | not started | — | — | — |

## Verified Environments

| Environment | Model/AMI/Image | Date | Result |
|---|---|---|---|
| Documentation workspace | N/A | 2026-07-22 | Design/control files prepared; no runtime verification |
| Local contract workspace | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` | 2026-07-23 | Shared model/artifact validator and 8 contract/negative tests passed |
| Local T0 contract workspace (`appDev`) | Python 3.11.14; synthetic queue fixtures | 2026-07-23 | T0-01 Ruff/strict-mypy/validator gates and 15 contract tests passed; W0 8-test regression passed |
| Local T0 contract workspace | Python 3.13.7; Ruff 0.15.18; Mypy 2.1.0; synthetic redacted dataset fixtures | 2026-07-23 | T0-01/T0-02 validators, Ruff, strict Mypy and 28 combined contract tests passed; W0 validator/8-test regression passed |
| Local T0 contract workspace | Python 3.13.7; Ruff 0.15.18; Mypy 2.1.0; synthetic callback/control fixtures | 2026-07-23 | T0-01/T0-02/T0-03 validators, Ruff, strict Mypy and 47 combined contract tests passed; W0 validator/8-test regression passed |
| Local T0 contract workspace | Python 3.13.7; `appDev` Python 3.11.14 with Ruff 0.15.18/Mypy 2.1.0; synthetic profile fixtures | 2026-07-23 | T0-01 through T0-04 validators, 65 combined tests, Ruff/strict-Mypy and W0 validator/8-test regression passed |

## Development Log

### 2026-07-22T23:11:07-04:00 — Establish Training EC2 design and Codex controls

- Scope: Training design, limits, restrictions, common skill and development-record structure.
- Branch: `gpu_ec2_restricts`.
- Base commit: `4c2c91a`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Defined Dataset Builder → TRL/PEFT trainer separation.
  - Defined SQS visibility heartbeat, idempotency, checkpoint and callback behavior.
  - Defined ASG scale-in protection, lifecycle hook, AMI and Terraform boundaries.
  - Added mandatory Codex development-document update workflow.
  - Created this Training-specific progress record.
- Observable effect:
  - Future Codex implementation tasks have explicit Training restrictions and a required factual
    log.
  - No training worker, dataset, adapter, AMI or AWS resource exists yet.
- Verification:
  - `conda run -n appDev python .../quick_validate.py
    ai_moving/ai/gpu-ec2-development` → `Skill is valid!`.
  - `git diff --check` → passed with no output.
  - File inventory confirmed all 10 staged control/design/dev-document files exist.
  - GPU/AWS tests: not run; implementation has not started.
- Files/artifacts:
  - `ai/BASE_SETTINGS.md`
  - `ai/LIMITS.md`
  - `ai/gpu-ec2-development/`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - Pair construction and privacy approval are unresolved.
  - Exact Qwen revision and training profile are unresolved.
  - Worker-visible cancel API is not implemented.
  - The files are staged for movement and are not yet installed in the target GPU repository.
- Next step: freeze schemas and implement Dataset Builder against a tiny deterministic fixture.

### 2026-07-23T18:28:55-04:00 — Adopt the verified shared W0 model and artifact contracts

- Scope: shared model identity and Training-to-Working adapter publication contract; no Training
  worker behavior changed.
- Branch: `W0_dev`.
- Base commit: `b069611`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Pinned the shared model/tokenizer revision and chat-template checksum.
  - Added the adapter manifest and READY commit-marker schemas consumed by Training publishing and
    Working loading.
  - Required READY to hash the exact manifest bytes and be written last.
  - Added shared synthetic fixtures, validator and negative compatibility/checksum tests.
- Observable effect:
  - Exact Qwen revision is no longer a Training open decision.
  - Future Training artifacts have a concrete schema that Working can reject deterministically.
  - No Dataset Builder, trainer, SQS worker, adapter, AMI or AWS resource exists yet.
- Verification:
  - `python3 routeMap/contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `python3 -m unittest discover -s routeMap/contracts/w0/tests -v` → 8 tests passed.
  - `git diff --check` → passed with no output.
  - Added-line credential/private-key pattern scan → no matches.
  - Training/GPU/AWS tests: not run; no Training runtime was implemented.
- Files/artifacts:
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/contracts/w0/`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - T0 is still in progress because queue, dataset and callback contracts are not frozen.
  - Pair generation/privacy approval and the worker-visible cancel contract remain unresolved.
  - Fixtures are synthetic and do not represent a trained or deployable adapter.
- Next step: freeze the remaining T0 contracts and build the deterministic Dataset Builder fixture.

### 2026-07-23T20:10:56-04:00 — Freeze the directory publication and callback identity decision

- Scope: shared Artifact storage/callback contract and Training design/dev record; no Training
  worker exists or was implemented.
- Branch: `W1_dev`.
- Base commit: `bb5827f`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Defined the queue's `adapterOutputPrefix` as the job parent and the successful
    `adapterS3Uri` as its immutable `<artifactVersion>/` child.
  - Required safe PEFT directory export containing config and safetensors, with metrics, manifest
    and `READY` published together.
  - Required successful callbacks to return
    `adapterS3Uri + artifactVersion + artifactSha256`, where the hash covers the exact manifest
    bytes.
  - Assigned product deletion to Backend's validated retryable exact-prefix cleanup and retained
    the rule that paired datasets are never adapter cleanup targets.
- Observable effect:
  - Trainer implementation now has an unambiguous publish/duplicate/callback target without
    separate JSON and safetensors DB paths.
  - This is a design/contract change only; no dataset, adapter, SQS message, EC2, AMI or AWS object
    was created.
- Verification:
  - `python3 -B routeMap/contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s
    routeMap/contracts/w0/tests -v` → 8 tests passed.
  - Training runtime/GPU/AWS tests: not run because the worker is not implemented.
- Files/artifacts:
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - T0 still needs the complete queue, dataset, cancel-read and callback schemas; only the
    successful Artifact identity is frozen here.
  - No real PEFT `save_pretrained`, S3 publication, duplicate replay, callback, or vLLM load has
    been demonstrated.
- Next step: turn the remaining T0 queue/dataset/callback fields into executable schemas, then
  implement the deterministic Dataset Builder fixture.

### 2026-07-23T20:46:12-04:00 — Add the factual Version 0 Training PR roadmap

- Scope: Training EC2 Version 0 development planning only; no runtime or architecture changed.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created.
- AWS environment: none.
- Work completed:
  - Added one `routeMap` document that splits T0-T5 into 25 small proposed PRs.
  - Kept the incomplete T0 contract decisions visible as blockers rather than treating them as
    implemented.
  - Deferred Terraform implementation while preserving the runtime's private-network, SQS, S3,
    callback, IAM and environment-input requirements.
  - Kept Backend and Working integration work as external dependencies where ownership is outside
    the Training EC2 implementation.
- Observable effect:
  - Training development now has an ordered, reviewable path from contract freeze through real GPU
    training, Working compatibility and operational evidence.
  - No worker code, dataset, artifact, container, AMI, AWS resource or runtime configuration
    changed.
- Verification:
  - Markdown structure and proposed-PR status checks: passed.
  - `git diff --check`: passed.
  - Runtime, GPU, AWS and Backend/Working integration tests: not run because this change is
    planning only.
- Files/artifacts:
  - `routeMap/GPU_TRAINING_EC2_PR_VERSION0.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - No proposed PR, branch, Training worker, AMI or deployment exists yet.
  - Pair-generation privacy, dataset limits and cancel-read contracts must be resolved in T0.
- Next step: create T0-01 and freeze the executable SQS job contract with positive and negative
  fixtures.

### 2026-07-23T21:06:32-04:00 — Relocate shared W0 contracts out of routeMap

- Scope: shared repository layout and Training's W0 contract-source references; no Training
  runtime behavior or contract shape changed.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created.
- AWS environment: none.
- Work completed:
  - Moved the executable shared W0 package from `routeMap/contracts/w0/` to root-level
    `contracts/w0/`.
  - Updated shared base settings and GPU restrictions to use the root contract package.
  - Kept `gpu_training/` reserved for future T1-T3 runtime code and kept `routeMap/` limited to
    designs, development records and proposed-PR roadmaps.
  - Moved the verified Working W1 service into its existing `gpu_working/` code boundary so both
    GPU planes now have explicit repository ownership.
- Observable effect:
  - Future Training code consumes schemas from `contracts/w0/` rather than a documentation
    directory.
  - No schema bytes, queue/callback contract, dataset, adapter, AWS object or runtime behavior
    changed.
- Verification:
  - `python3 -B contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/w0/tests -v` →
    8 tests passed.
  - W0 JSON syntax validation with `jq empty` → passed.
  - The relocated W1 consumer passed Ruff, strict mypy and all 41 tests.
  - GPU/AWS integration: not run because this is a repository-layout change.
- Files/artifacts:
  - `contracts/w0/`
  - `gpu_working/adapter_manager/`
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - `gpu_training/` still has no runtime implementation; T0 remains incomplete.
  - The move is uncommitted and no Git index, PR or AWS resource was changed.
- Next step: create T0-01 and freeze the executable SQS job contract with positive and negative
  fixtures.

### 2026-07-23T21:18:20-04:00 — Freeze and locally verify the T0-01 SQS job contract

- Scope: Training-only T0-01 queue envelope, contract controls, design and development record;
  shared W0 artifact bytes and Working runtime behavior are unchanged.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created.
- AWS environment: none.
- Work completed:
  - Added the root `contracts/t0/` package with a JSON Schema, synthetic positive/negative
    fixtures, a standard-library validator and deterministic contract tests.
  - Required `schemaVersion=training-job-v1`, the exact queue field set and frozen W0
    `modelId=qwen-7b`.
  - Capped the raw UTF-8 envelope at 65,536 bytes and `sourceObjectKeys` at 1–128 unique entries.
  - Bound dataset, source, adapter, log, checkpoint and callback paths to the configured bucket and
    the message `userId`, `jobId` and `datasetId`.
  - Updated Training design, base settings, restrictions and the Version 0 PR roadmap with the
    executable T0-01 boundary.
- Observable effect:
  - Backend producers and the future T2 worker have one fail-closed queue contract that rejects
    unknown versions, oversized messages and cross-scope paths before dataset/GPU work.
  - No Backend code, Training worker, dataset, SQS message, container, GPU, AMI or AWS resource was
    created or changed.
- Verification:
  - `conda run -n appDev ruff format --check contracts/t0` → 2 Python files formatted.
  - `conda run -n appDev ruff check --no-cache contracts/t0` → passed.
  - `conda run -n appDev mypy --strict contracts/t0/validate_contracts.py` → no issues in 1 source
    file.
  - `python3 -B contracts/t0/validate_contracts.py` →
    `T0-01 training job contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/t0/tests -v` →
    15 tests passed.
  - `python3 -B contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/w0/tests -v` →
    8 tests passed.
  - JSON syntax validation with `jq empty` over `contracts/**/*.json` → passed.
  - `git diff --check` → passed.
  - Focused access-key, private-key, Hugging Face token and Slack token scan → no matches.
  - Backend, SQS, AWS and GPU integration: not run; T0-01 is a local executable contract and no
    Training worker exists.
- Files/artifacts:
  - `contracts/t0/`
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_PR_VERSION0.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - Cross-field and raw-byte checks are enforced by the standard-library validator in addition to
    structural JSON Schema checks; future T2 parsing must reuse or faithfully port both layers.
  - Backend compatibility is not yet exercised and Backend must add the required `schemaVersion`.
  - Dataset/lineage, callback/cancel and training-profile contracts remain T0-02 through T0-04.
- Next step: implement T0-02 dataset, manifest and lineage schemas with deterministic redacted
  fixtures.

### 2026-07-23T21:39:27-04:00 — Freeze and locally verify the T0-02 dataset and lineage contracts

- Scope: Training-only T0-02 dataset identities, parser limits, lineage checks, deterministic
  fixtures, design and development records; T1 runtime code and shared W0 contract bytes are
  unchanged.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created; no Git remote detected.
- AWS environment: none.
- Work completed:
  - Added versioned source-lineage, normalized-record, paired-record and dataset-manifest JSON
    Schemas under `contracts/t0/`.
  - Defined canonical UTF-8 JSONL, exact content/file/lineage identity rules, W0 model/tokenizer
    binding and configured-bucket dataset paths.
  - Froze fail-closed maxima for source count, record count, line/manifest bytes, text bytes and
    per-pair lineage references.
  - Required non-empty source-disjoint train/eval splits and cross-checked every pair reference
    against normalized chunks and manifest sources.
  - Added a byte-reproducible redacted two-source bundle plus negative fixtures for split leakage,
    file-hash mismatch and normalized-content tampering.
  - Updated shared base settings, Training restrictions, Training design and the Version 0 PR
    roadmap with the executable T0-02 boundary.
- Observable effect:
  - T1 Dataset Builder output and future T2 worker input now have one fail-closed identity chain
    from source bytes through normalized chunks, paired examples and exact dataset files.
  - Hard parser maxima are frozen, but they are not GPU-capacity or production-sizing evidence.
  - No private/production dataset, Dataset Builder, Training worker, SQS message, adapter,
    container, GPU, AMI or AWS resource was created or changed. T1 remains not started.
- Verification:
  - `/tmp/t0-static-tools/bin/ruff format --check contracts/t0` → 4 Python files already
    formatted.
  - `/tmp/t0-static-tools/bin/ruff check contracts/t0` → passed.
  - `PYTHONPATH=/tmp/t0-static-tools python3 -m mypy --strict
    contracts/t0/validate_contracts.py contracts/t0/validate_dataset_contracts.py` → no issues in
    2 source files.
  - `python3 -B contracts/t0/validate_contracts.py` →
    `T0-01 training job contract validation passed`.
  - `python3 -B contracts/t0/validate_dataset_contracts.py` →
    `T0-02 dataset and lineage contract validation passed`.
  - `python3 -B -m unittest discover -s contracts/t0/tests -v` → 28 combined T0 tests passed.
  - `python3 -B contracts/w0/validate_contracts.py` → `W0 contract validation passed`.
  - `python3 -B -m unittest discover -s contracts/w0/tests -v` → 8 regression tests passed.
  - JSON syntax validation with `jq` over `contracts/**/*.json` → passed.
  - `git diff --check` → passed.
  - Focused access-key, private-key, Hugging Face token and Slack token scan → no matches.
  - Backend, SQS, AWS and GPU integration: not run; T0-02 is a local contract slice and no
    Training runtime exists.
- Files/artifacts:
  - `contracts/t0/README.md`
  - `contracts/t0/source-lineage.schema.json`
  - `contracts/t0/normalized-record.schema.json`
  - `contracts/t0/paired-record.schema.json`
  - `contracts/t0/dataset-manifest.schema.json`
  - `contracts/t0/validate_dataset_contracts.py`
  - `contracts/t0/tests/test_dataset_contracts.py`
  - `contracts/t0/examples/dataset/`
  - `contracts/t0/examples/invalid/dataset/`
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_PR_VERSION0.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - JSON Schema supplies the structural layer; exact bytes, derived hashes, sorting, path scope and
    cross-document relationships require the standard-library validator too. T1/T2 must reuse or
    faithfully port both layers.
  - The redacted fixture proves reproducibility and rejection behavior only; it is not a
    trainable-quality or private dataset.
  - Pair-generation/privacy approval, callback/cancel-read contracts and the versioned operational
    training profile remain T0-03/T0-04 work.
- Next step: implement T0-03 callback, status-transition and authoritative cancellation contracts
  with deterministic positive/negative fixtures.

### 2026-07-23T21:57:51-04:00 — Freeze and locally verify the T0-03 callback and cancellation contracts

- Scope: Training-only T0-03 callback, acknowledgement, state-transition, retry and authoritative
  control-read contracts; Backend endpoint code, T1 runtime code and shared W0 bytes are unchanged.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created; no Git remote detected.
- AWS environment: none.
- Work completed:
  - Added versioned callback, acknowledgement and authoritative control-response JSON Schemas plus
    one OpenAPI 3.1 document under `contracts/t0/`.
  - Froze `POST callbackPath`, runtime bearer authentication, the matching `Idempotency-Key` header
    and `accepted`/`duplicate` acknowledgement semantics.
  - Required every retry to reuse the persisted callback ID and exact request bytes; rejected
    callback-ID byte conflicts, success before running and any changed terminal state.
  - Bound successful callbacks to the configured bucket, callback job/user identities and exact W0
    `artifactVersion + artifact_manifest.json` SHA-256 identity.
  - Froze `GET /api/v1/internal/training-jobs/<jobId>` as the authoritative
    `continue/cancel/terminal` control read with monotonic revisions, non-reversible cancellation
    and immutable terminal events.
  - Defined retryable/non-retryable HTTP status classes and the rule that ambiguous/unavailable
    control fails closed before success publication.
  - Added nine byte-reproducible positive fixtures, five negative fixtures, a standard-library
    validator and 19 callback/control contract tests.
  - Updated shared base settings, Training restrictions, Training design and the Version 0 PR
    roadmap with the executable T0-03 boundary.
- Observable effect:
  - Backend and the future T2 worker now have one explicit replay-safe contract for progress,
    terminal callbacks, acknowledgement and cancellation races.
  - A duplicate terminal callback can only replay the same persisted event; a cancel observation
    cannot silently revert and stale/ambiguous control cannot authorize success.
  - No Backend endpoint, Dataset Builder, Training worker, private data, callback token, SQS
    message, adapter, container, GPU, AMI or AWS resource was created or changed. T1 remains not
    started.
- Verification:
  - `/tmp/t0-static-tools/bin/ruff format --check contracts/t0` → 6 Python files already
    formatted.
  - `/tmp/t0-static-tools/bin/ruff check contracts/t0` → passed.
  - `PYTHONPATH=/tmp/t0-static-tools python3 -m mypy --strict
    contracts/t0/validate_contracts.py contracts/t0/validate_dataset_contracts.py
    contracts/t0/validate_callback_contracts.py` → no issues in 3 source files.
  - `python3 -B contracts/t0/validate_contracts.py` →
    `T0-01 training job contract validation passed`.
  - `python3 -B contracts/t0/validate_dataset_contracts.py` →
    `T0-02 dataset and lineage contract validation passed`.
  - `python3 -B contracts/t0/validate_callback_contracts.py` →
    `T0-03 callback and cancellation contract validation passed`.
  - `python3 -B -m unittest discover -s contracts/t0/tests -v` → 47 combined T0 tests passed.
  - `python3 -B contracts/w0/validate_contracts.py` → `W0 contract validation passed`.
  - `python3 -B -m unittest discover -s contracts/w0/tests -v` → 8 regression tests passed.
  - JSON syntax validation with `jq` over `contracts/**/*.json` → passed.
  - `git diff --check` → passed.
  - Focused access-key, private-key, Hugging Face token and Slack token scan → no matches.
  - Backend HTTP, authentication, SQS, AWS and GPU integration: not run; T0-03 is a local
    executable contract and no Training runtime exists.
- Files/artifacts:
  - `contracts/t0/README.md`
  - `contracts/t0/training-status-callback.schema.json`
  - `contracts/t0/training-status-ack.schema.json`
  - `contracts/t0/training-control-response.schema.json`
  - `contracts/t0/training-control.openapi.json`
  - `contracts/t0/validate_callback_contracts.py`
  - `contracts/t0/tests/test_callback_contracts.py`
  - `contracts/t0/examples/callback/`
  - `contracts/t0/examples/control/`
  - `contracts/t0/examples/invalid/callback/`
  - `contracts/t0/examples/invalid/control/`
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_PR_VERSION0.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - The validator models Backend state and idempotency in memory for contract verification; T2 must
    implement durable callback bytes, job state and control revision handling.
  - No live Backend endpoint, bearer-secret injection, HTTP retry, callback outage or cancel race
    has been integration-tested.
  - Pair-generation/privacy approval and the versioned T0-04 operational training profile remain
    unresolved.
- Next step: implement T0-04 with a pinned versioned profile, explicit dataset/token/job limits and
  only an explicitly approved pair-generation/privacy method.

### 2026-07-23T22:12:36-04:00 — Freeze and locally verify the T0-04 Training profile contract

- Scope: versioned Training inputs, operational workload guardrails and W0/Working compatibility;
  no Dataset Builder, worker, GPU or AWS runtime behavior changed.
- Branch: `T0_dev`.
- Base/current commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Added the closed `training-profile-v1` schema and immutable `qwen-7b-qlora-v1` fixture.
  - Pinned the shared W0 model/tokenizer revision and chat-template hash plus explicit NF4 QLoRA,
    rank/alpha/dropout, Qwen target modules, optimizer and evaluation inputs.
  - Froze candidate operational guardrails at 2,048 sequence tokens, 10,000 combined records and
    20,480,000 input tokens per job.
  - Required rank 8 to fit the deployment-supplied Working maximum rather than inventing a Working
    global limit.
  - Marked every candidate profile value `[ASSUMPTION]` / `unverified-candidate` and required
    real-GPU training, PEFT reload, Working vLLM load and quality gates before production use.
  - Kept pair generation outside the profile and added a deterministic negative mutation vector
    proving that an unapproved method is rejected.
  - Added a deterministic projection for the W0 artifact manifest `training` object, a
    standard-library validator and 18 focused tests.
  - Updated the Training contract README, design decision log and Version 0 PR roadmap.
- Observable effect:
  - T1/T2 now have one fail-closed, immutable Training input identity and bounded candidate
    workload. Mutable revisions, changed hyperparameters, BF16 input, non-finite JSON, duplicate
    keys, unknown pair-generation fields and rank incompatibility are rejected.
  - T0 is locally complete. No claim is made that the maximum-sized candidate job fits a target
    GPU or meets memory, elapsed-time, throughput or quality targets.
  - No private data, Dataset Builder, Training worker, adapter, container, GPU, AMI, SQS message or
    AWS resource was created or changed. T1 remains not started.
- Verification:
  - `conda run -n appDev ruff format --check ...` → all 8 T0 Python files formatted.
  - `conda run -n appDev ruff check ...` → passed.
  - `conda run -n appDev mypy --strict` over all four T0 validators → no issues.
  - `python3 -B contracts/t0/validate_contracts.py` →
    `T0-01 training job contract validation passed`.
  - `python3 -B contracts/t0/validate_dataset_contracts.py` →
    `T0-02 dataset and lineage contract validation passed`.
  - `python3 -B contracts/t0/validate_callback_contracts.py` →
    `T0-03 callback and cancellation contract validation passed`.
  - `python3 -B contracts/t0/validate_profile_contracts.py` →
    `T0-04 training-profile contract validation passed`.
  - `python3 -B -m unittest discover -s contracts/t0/tests -v` → 65 combined T0 tests passed.
  - `python3 -B contracts/w0/validate_contracts.py` → `W0 contract validation passed`.
  - `python3 -B -m unittest discover -s contracts/w0/tests -v` → 8 regression tests passed.
  - JSON syntax validation over the T0-04 schema and fixtures → passed.
  - `git diff --check` → passed.
  - Backend HTTP, authentication, SQS, AWS and GPU integration: not run; T0-04 is a local
    executable contract and no Training runtime exists.
- Files/artifacts:
  - `contracts/t0/README.md`
  - `contracts/t0/training-profile.schema.json`
  - `contracts/t0/validate_profile_contracts.py`
  - `contracts/t0/tests/test_profile_contracts.py`
  - `contracts/t0/examples/profile/`
  - `contracts/t0/examples/invalid/profile/`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_PR_VERSION0.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - Candidate limits and training settings are not GPU-tested production-capacity claims; T3 must
    supply real Qwen 7B, PEFT reload, Working vLLM load and quality evidence.
  - Pair-generation/privacy approval is absent; T1-03 must remain fake-only.
  - No live dependency lock, training container, Backend endpoint, SQS/S3 flow or callback path has
    been integration-tested.
- Next step: implement T1-01 Dataset Builder scaffolding while retaining the T1-03 privacy gate.

## Failures and Corrections

No runtime failures recorded yet.

### 2026-07-23T21:18:20-04:00 — Correct T0-01 formatting and type narrowing during the first gate

- Failure:
  - The first Ruff format check reported one file requiring formatting.
  - The first strict-mypy run then reported three standard-library JSON/`Any` narrowing errors.
- Correction:
  - Applied Ruff formatting and added explicit typed casts/boolean narrowing without changing
    contract behavior.
- Evidence:
  - The repeated complete T0-01 gate passed Ruff formatting/checks, strict mypy, the validator and
    all 15 tests.

### 2026-07-23T21:39:27-04:00 — Correct T0-02 type narrowing and restore the static-tool gate

- Failure:
  - The first strict-Mypy pass found four `Any` truthiness narrowing issues in the dataset
    validator.
  - After later test edits, Ruff reported one test file requiring formatting.
  - The final default shell did not expose Ruff or Mypy on `PATH`.
- Correction:
  - Added explicit boolean/type narrowing without changing contract behavior and applied the
    locked Ruff formatter.
  - Installed the repository-locked Ruff 0.15.18 and Mypy 2.1.0 into
    `/tmp/t0-static-tools`; no repository or system Python dependency was changed.
- Evidence:
  - The repeated complete gate passed Ruff formatting/checks, strict Mypy, both T0 validators, all
    28 combined T0 tests and the W0 validator/8-test regression.

### 2026-07-23T21:57:51-04:00 — Correct T0-03 formatting and READY dependency assumptions

- Failure:
  - The first Ruff format check reported the two new T0-03 Python files requiring formatting.
  - A later full regression incorrectly required the W0 READY marker to contain
    `jobId/userId/loraId`, fields owned by the referenced artifact manifest rather than the READY
    schema.
- Correction:
  - Applied the locked Ruff formatter.
  - Removed the invented READY identity fields and retained the actual W0 checks:
    READY schema/version/manifest filename/artifact version/hash plus SHA-256 of the exact artifact
    manifest bytes; job/user/LoRA identities remain validated from that manifest.
- Evidence:
  - The repeated complete gate passed Ruff, strict Mypy, all three T0 validators, 47 combined T0
    tests and the W0 validator/8-test regression.

### 2026-07-23T22:12:36-04:00 — Correct T0-04 formatter invocation

- Failure:
  - The default shell did not expose Ruff or Mypy on `PATH`.
  - The first full static gate through the existing `appDev` tool environment reported the new
    profile validator required formatting.
  - The final document whitespace scan found three pre-existing Markdown line-end spaces in the
    Training design header.
- Correction:
  - Used the verified `appDev` Ruff 0.15.18/Mypy 2.1.0 environment and applied Ruff formatting to
    the validator without changing contract behavior.
  - Removed the three header line-end spaces without changing design content.
- Evidence:
  - The repeated gate passed Ruff format/check, strict Mypy, all four T0 validators, 65 combined
    T0 tests, the W0 validator/8-test regression and the final JSON/secret/whitespace checks.

When correcting an earlier entry, append:

```markdown
### <timestamp> — Correction to <entry timestamp/title>

- Incorrect statement:
- Correct statement:
- Reason/evidence:
```

## Entry Template

```markdown
### <ISO-8601 timestamp> — <short factual title>

- Scope:
- Branch:
- Base commit:
- Resulting commit:
- PR:
- AWS environment:
- Work completed:
- Observable effect:
- Verification:
- Files/artifacts:
- Known limitations:
- Next step:
```
