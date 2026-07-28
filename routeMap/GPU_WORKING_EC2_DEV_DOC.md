# GPU Working EC2 Development Record

> This is a factual, append-oriented development record.
> Intended architecture belongs in `GPU_WORKING_EC2_DESIGN.md`.

## Current Snapshot

| Field | Value |
|---|---|
| Last updated | 2026-07-27T20:17:41-04:00 |
| Phase | W2 — target-GPU preparation |
| Status | W1 local implementation plus development telemetry verified; real GPU/AWS smoke remains unverified |
| Branch | `main` |
| Current/base commit | `a3156a4` |
| Resulting commit | `uncommitted` |
| PR | N/A — no Git remote/PR detected |
| Last verified environment | local macOS arm64 `appDev`; Python 3.11.14; CPU filesystem plus in-process S3/vLLM/GPU/event fakes |
| Last verified outcome | Adapter Manager Ruff/strict-Mypy and all 45 tests pass, including loaded-LoRA, GPU-memory, token-rate and privacy/failure-isolation coverage |
| AWS resources changed | none |
| Current blocker | MacBook Air M3 has no NVIDIA GPU; physical `nvidia-smi`, real vLLM usage chunks and capacity require target AWS GPU verification |
| Next concrete step | verify the telemetry and pinned adapter path on the separately arranged AWS GPU environment before accepting W2 |

## Milestones

| ID | Milestone | Status | Started | Verified/Deployed | Evidence |
|---|---|---|---|---|---|
| W0 | Freeze model/artifact/Backend contracts | verified | 2026-07-22 | 2026-07-23 | schemas, OpenAPI, fixtures, validator and 8 contract/negative tests pass |
| W1 | Adapter Manager local implementation | verified | 2026-07-23 | 2026-07-23 | Ruff/mypy pass; 41 local tests and 8 W0 regression tests pass; real GPU/AWS intentionally deferred |
| W2 | vLLM + real test LoRA GPU smoke | not started | — | — | — |
| W3 | Version 0 Working AMI, one private EC2 and private DNS | not started | — | — | — |
| W4 | Multi-user isolation and capacity benchmark | not started | — | — | — |
| W5 | Version 1 atomic adapter contract, ALB/ASG deployment and runbook | not started | — | — | — |

## Verified Environments

| Environment | Model/AMI/Image | Date | Result |
|---|---|---|---|
| Documentation workspace | N/A | 2026-07-22 | Design/control files prepared; no runtime verification |
| Documentation workspace | N/A | 2026-07-23 | Test V1 no-ALB design consistency check passed |
| Documentation workspace | N/A | 2026-07-23 | Version 0/1 terminology, network and runtime configuration contract checked |
| Local contract workspace | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` | 2026-07-23 | W0 validator and 8 contract/negative tests passed; no GPU/AWS runtime tested |
| Local Adapter Manager (`appDev`) | Python 3.11.14; CPU fakes | 2026-07-23 | Ruff and strict mypy passed; 18 unit/contract/local integration tests passed; no real vLLM/GPU/AWS |
| Local Adapter Manager (`appDev`) | Python 3.11.14; CPU fakes | 2026-07-23 | W1-E complete: Ruff and strict mypy passed; 41 unit/contract/local integration tests plus 8 W0 regressions passed; no real vLLM/GPU/AWS |
| Local Working observability (`appDev`) | Python 3.11.14; fake one-GPU memory snapshot and vLLM usage chunks | 2026-07-27 | Ruff and strict Mypy passed over 19 source files; 45 tests passed; physical NVIDIA/vLLM/AWS behavior not run |

## Development Log

### 2026-07-22T23:11:07-04:00 — Establish Working EC2 design and Codex controls

- Scope: Working design, limits, restrictions, common skill and development-record structure.
- Branch: `gpu_ec2_restricts`.
- Base commit: `4c2c91a`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Defined vLLM + Adapter Manager + S3 cache architecture.
  - Defined private ALB/ASG/IAM/AMI/Terraform boundaries.
  - Added mandatory Codex development-document update workflow.
  - Created this Working-specific progress record.
- Observable effect:
  - Future Codex implementation tasks have explicit Working restrictions and a required factual
    log.
  - No GPU service, AMI, AWS resource or user-facing behavior exists yet.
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
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - Exact base model revision, maximum LoRA rank and performance targets remain unresolved.
  - The files are staged for movement and are not yet installed in the target GPU repository.
- Next step: freeze the base-model and artifact manifests, then scaffold Adapter Manager tests.

### 2026-07-23T17:38:49-04:00 — Select single-node no-ALB topology for Working Test V1

- Scope: Working design and Working development record only; Training behavior is unaffected.
- Branch: `base_settings`.
- Base commit: `318bd1e`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Replaced the initial Test V1 ALB/ASG topology with exactly one private Terraform-managed EC2.
  - Added a Route 53 private DNS boundary so Backend does not depend on a raw private IP.
  - Restricted the existing `load_lora_adapter` then `chat/completions` correctness contract to
    this one-node version.
  - Defined the atomic per-request `ensureLoaded()` contract as a gate before any later ALB, ASG or
    second Working instance.
  - Documented the minimal Backend configuration, timeout, error-handling and contract-test impact.
- Observable effect:
  - The intended first AWS deployment has no Working ALB, Target Group, Launch Template or ASG.
  - No Backend code, GPU runtime, AMI or AWS resource changed.
- Verification:
  - `git diff --no-index --check` against both prior documents produced no whitespace errors.
  - Documentation consistency review covers topology, request contract, release, failure behavior,
    verification milestones and decision log.
  - GPU/AWS tests: not run; this is a design-only change.
- Files/artifacts:
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - Test V1 has planned downtime and no horizontal failover.
  - A restart between the two Backend calls produces an explicit request failure.
  - Exact model revision, private DNS name and transport-encryption policy remain unresolved.
- Next step: freeze the unresolved inputs, scaffold Adapter Manager contract tests, then deploy one
  private GPU instance through Terraform.

### 2026-07-23T18:00:48-04:00 — Standardize Version 0/1 and runtime environment contract

- Scope: Working design, Working defaults/restrictions and Working development record; Training
  behavior is unaffected.
- Branch: `base_settings`.
- Base commit: `2d1dfab`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Renamed the current single-instance topology to Version 0 and the first production ALB/ASG
    topology to Version 1.
  - Required Backend and Working to use private subnets in the same VPC for Version 0.
  - Kept ALB, Target Group and Working ASG disabled in Version 0 and gated them on the Version 1
    atomic adapter-loading contract.
  - Added stable environment-variable names for the Backend Working URL, S3 locations, local vLLM
    URL and runtime-secret identifiers.
  - Deferred the concrete deployment and configuration-injection mechanism.
- Observable effect:
  - Implementers now have one Version 0 network boundary and one Version 1 scale-up boundary.
  - Environment-specific addresses are runtime values rather than source/image constants.
  - No Backend code, GPU runtime, AMI, Terraform configuration or AWS resource changed.
- Verification:
  - `git diff --check` → passed with no output.
  - `rg -n 'Test V1' ai/BASE_SETTINGS.md ai/gpu-ec2-development/references/RESTRICTS.md routeMap/GPU_WORKING_EC2_DESIGN.md` → no matches.
  - `rg -n 'VLLM_(BASE_URL|API_KEY_SECRET_ID|INTERNAL_BASE_URL)|ADAPTER_S3_(BUCKET|PREFIX)|MODEL_MANIFEST_S3_URI|WORKING_API_KEY_SECRET_ID' routeMap/GPU_WORKING_EC2_DESIGN.md` → all declared Backend/Working configuration names found.
  - `rg -n '(AKIA|ASIA)[A-Z0-9]{16}|BEGIN .*PRIVATE KEY|aws_secret_access_key' ai/BASE_SETTINGS.md ai/gpu-ec2-development/references/RESTRICTS.md routeMap/GPU_WORKING_EC2_DESIGN.md` → no matches.
  - GPU/AWS tests: not run; this is a design-only change.
- Files/artifacts:
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - Exact model revision, private DNS name and Version 0 TLS policy remain unresolved.
  - The deployment/configuration injection mechanism is intentionally deferred.
  - Version 0 has planned downtime and no horizontal failover.
- Next step: freeze the remaining Version 0 inputs and scaffold Adapter Manager contract tests.

### 2026-07-23T18:28:55-04:00 — Freeze and verify W0 contracts

- Scope: Working W0 plus the shared model and adapter artifact contract consumed by Training.
- Branch: `W0_dev`.
- Base commit: `b069611`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Pinned model and tokenizer to
    `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28`.
  - Defined the chat-template hash canonicalization and fixed SHA-256.
  - Added JSON schemas for the model manifest, adapter manifest and JSON READY commit marker.
  - Added a Version 0 OpenAPI contract for load, unload, chat, health, metrics and stable errors.
  - Bound runtime LoRA names to `loraId` plus the manifest-hash prefix.
  - Added synthetic fixtures, a standard-library validator and negative contract tests.
  - Made the transport scheme deployment-configurable: private HTTP is development-only with no
    reusable bearer secret; real data requires HTTPS or another reviewed encrypted path.
- Observable effect:
  - W1 has executable contract inputs rather than prose-only assumptions.
  - Training and Working now share one immutable model and adapter-publication identity.
  - No Backend code, Adapter Manager runtime, model weights, AMI or AWS resource changed.
- Verification:
  - Official Hugging Face model API returned
    `sha=a09a35458c702b33eeacc393d103063234e8bc28`.
  - `jq -j '.chat_template' <pinned tokenizer_config.json> | shasum -a 256` →
    `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`.
  - `python3 routeMap/contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `python3 -m unittest discover -s routeMap/contracts/w0/tests -v` → 8 tests passed.
  - `python3 -m compileall -q routeMap/contracts/w0` → passed.
  - `find routeMap/contracts/w0 -name '*.json' -type f -print0 | xargs -0 -n1 jq empty` →
    passed.
  - `git diff --check` → passed with no output.
  - Added-line credential/private-key pattern scan → no matches.
  - GPU/AWS/Backend integration tests: not run; this milestone freezes local contracts and this
    overlay contains no runtime or Backend implementation.
- Files/artifacts:
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/contracts/w0/`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - Contract fixtures are synthetic and are not deployable artifacts.
  - Compatibility with the actual Backend implementation is not yet exercised in this overlay.
  - Maximum LoRA rank, context/output bounds and performance settings remain benchmark decisions.
  - Private DNS, certificate delivery and deployment configuration injection remain W3 decisions.
- Next step: scaffold W1 Adapter Manager parsing, prefix validation, manifest verification and
  explicit no-fallback error behavior against these contracts.

### 2026-07-23T19:13:50-04:00 — Implement and locally verify W1-A through W1-D

- Scope: Working Adapter Manager local runtime only; the frozen shared W0 schemas and Training
  runtime behavior are unchanged.
- Branch: `W1_dev`.
- Base commit: `bb5827f`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Added a pinned Python Adapter Manager package isolated under
    `services/working/adapter_manager/`.
  - Added fail-closed runtime configuration with explicit S3, cache, rank, size, concurrency,
    timeout, transport and secret-identifier inputs.
  - Implemented frozen W0 request models, stable error mapping, model/artifact/READY JSON Schema
    validation and exact model/tokenizer/chat-template compatibility checks.
  - Implemented canonical S3-prefix enforcement, bounded streaming downloads, file size/SHA-256
    verification, adapter-config consistency checks and structural safetensors validation.
  - Implemented staging cleanup, fsync and atomic cache publication, corrupt-cache rebuild,
    process-local single-flight loads, full-hash collision detection, in-flight leases, safe
    unload and LRU eviction protection.
  - Implemented private vLLM load/unload/model-list integration, non-streaming and streaming chat
    proxying, explicit restart/no-fallback behavior, readiness, bearer/no-secret auth modes,
    bounded admission and Prometheus text metrics.
- Observable effect:
  - A local Adapter Manager application factory now exposes the six W0 routes and can complete
    load/chat/unload flows against deterministic S3/vLLM fakes.
  - No container image, model weight, AMI, Terraform, Backend code or AWS resource was created or
    changed.
- Verification:
  - `conda run -n appDev ruff format services/working/adapter_manager` → 22 files unchanged.
  - `conda run -n appDev ruff check services/working/adapter_manager` → passed.
  - `PYTHONPATH=services/working/adapter_manager/src conda run -n appDev mypy --config-file
    services/working/adapter_manager/pyproject.toml services/working/adapter_manager/src` →
    strict mypy passed for 17 source files.
  - `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/working/adapter_manager/src conda run -n
    appDev pytest -q services/working/adapter_manager/tests` → 18 tests passed; one Starlette
    TestClient/httpx deprecation warning.
  - GPU/AWS/Backend integration: not run; W1-E local boundary testing is still in progress and
    W2 owns the real target-GPU smoke.
- Files/artifacts:
  - `services/working/adapter_manager/`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - S3 and vLLM evidence currently uses in-process fakes; no real AWS credentials, user data or
    model artifacts were used.
  - No application container was built and no dependency/image digest exists.
  - The FastAPI TestClient path emits one upstream deprecation warning; runtime HTTPX usage is not
    affected by that test-only warning.
  - Production rank, byte, concurrency, timeout and cache values remain explicit deployment inputs
    pending GPU/AWS measurement.
- Next step: complete W1-E route-set, saturation, two-adapter isolation, source-boundary and
  eviction tests; rerun W0 regressions; then update the Working design and final W1 status with
  actual evidence.

### 2026-07-23T19:27:50-04:00 — Complete W1-E boundaries and local verification

- Scope: Working Adapter Manager, Working design and Working development record; frozen W0
  contracts and Training behavior are unchanged.
- Branch: `W1_dev`.
- Base commit: `bb5827f`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Added negative and concurrency coverage for strict route exposure, configuration fail-closed
    behavior, authentication modes, request saturation, source byte limits and streaming reads.
  - Added coverage for publication failures, corrupt-cache rebuild, staging cleanup, full-hash
    collisions, concurrent single-flight loads, safe unload, stream-held references, LRU
    protection, two-adapter isolation and explicit base-model-fallback rejection.
  - Made the W0 contract root an explicit runtime input so the packaged service does not depend on
    a repository-relative path.
  - Made Manager initialization clear dynamic adapters left by a surviving vLLM process before
    readiness; the fresh process never inherits adapter state that is absent from its registry.
  - Prevented conflicting publication descriptors with the same LoRA/hash identity from sharing a
    single-flight success, required cache capacity for one payload plus both control files and made
    model-manifest publication recover from a stale crash-temporary file.
  - Updated the Working design with the complete W1 runtime-variable set, mandatory explicit
    safety limits, one-process correctness boundary and restart cleanup behavior.
- Observable effect:
  - W1 now has a locally verified package and explicit failure behavior for the Version 0
    load/chat/unload lifecycle.
  - No container image, model weight, AMI, Terraform, Backend code or AWS resource was created,
    deployed or changed.
- Verification:
  - `conda run -n appDev ruff format --check services/working/adapter_manager` → 25 files already
    formatted.
  - `conda run -n appDev ruff check services/working/adapter_manager` → passed.
  - `PYTHONPATH=services/working/adapter_manager/src conda run -n appDev mypy --config-file
    services/working/adapter_manager/pyproject.toml services/working/adapter_manager/src` →
    strict mypy passed for 17 source files.
  - `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/working/adapter_manager/src conda run -n
    appDev pytest -q services/working/adapter_manager/tests` → 41 tests passed; one Starlette
    TestClient/httpx deprecation warning.
  - `conda run -n appDev python -m pip wheel --no-deps --no-build-isolation ...` → the
    `personal_lora_adapter_manager-0.1.0-py3-none-any.whl` package built successfully; the
    archive integrity check reported no errors; the verification artifact and generated metadata
    were then removed.
  - `python3 -B routeMap/contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s
    routeMap/contracts/w0/tests -v` → 8 tests passed.
  - W0 JSON syntax validation with `jq empty` → passed.
  - `git diff --check` → passed with no output.
  - Focused access-key, private-key, Hugging Face token and Slack token pattern scan over the W1
    service and updated design → no matches.
  - GPU/AWS/Backend integration: not run; W2 owns the real target-GPU smoke and W3 owns AWS
    deployment.
- Files/artifacts:
  - `services/working/adapter_manager/`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - S3 and vLLM verification uses in-process fakes; W1 does not establish real GPU compatibility,
    latency, memory capacity, IAM, network or Backend interoperability.
  - No application container was built and no dependency/image digest exists.
  - The FastAPI TestClient path emits one upstream deprecation warning; runtime HTTPX usage is not
    affected by that test-only warning.
  - Production rank, byte, concurrency, timeout and cache values remain mandatory deployment
    inputs pending W2/W4 measurement.
- Next step: begin W2 with the pinned base model, a real test LoRA and the approved target GPU;
  record measured compatibility, memory and request-isolation evidence before selecting deployment
  values.

### 2026-07-23T20:10:56-04:00 — Synchronize the complete-directory Artifact and deletion boundary

- Scope: shared Backend/Training/Working Artifact identity, Working design and development record;
  no Adapter Manager runtime code changed.
- Branch: `W1_dev`.
- Base commit: `bb5827f`.
- Resulting commit: `uncommitted`.
- PR: N/A — no Git remote/PR detected.
- AWS environment: none.
- Work completed:
  - Clarified that `lora_path` from Backend names one immutable S3 version directory, never a JSON
    or safetensors file.
  - Required Adapter Manager to materialize the complete manifest-allowlisted directory and pass
    its local absolute directory to vLLM.
  - Recorded the division of responsibility: Backend soft-delete plus exact-prefix cleanup,
    Working read-only S3 IAM, and non-authoritative local cache eviction.
  - Synchronized the shared base settings and GPU development restrictions with the successful
    callback identity `adapterS3Uri + artifactVersion + artifactSha256`.
- Observable effect:
  - The existing Adapter Manager implementation already follows directory download/atomic
    publication and needs no code change for this decision.
  - A deleted artifact cannot be authorized by Backend; a later cold load fails explicitly after
    remote cleanup and never falls back to the base model.
  - No AWS object, cache entry, container, AMI or infrastructure resource was changed.
- Verification:
  - `python3 -B routeMap/contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s
    routeMap/contracts/w0/tests -v` → 8 tests passed.
  - `conda run -n appDev ruff check --no-cache services/working/adapter_manager` → passed.
  - Strict mypy over 17 Adapter Manager source files → passed.
  - Adapter Manager test suite → 41 passed with one upstream TestClient deprecation warning.
  - GPU/AWS/Backend live integration: not run.
- Files/artifacts:
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
  - `routeMap/GPU_TRAINING_EC2_DESIGN.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - Real S3 deletion/cache interaction and a real vLLM load of a Training-produced Artifact remain
    unverified.
  - Version 0 still depends on one Working node for its two-request load-then-chat correctness.
- Next step: complete W2 with one real published directory Artifact and verify Backend →
  Adapter Manager → vLLM on the approved target GPU.

### 2026-07-23T20:46:12-04:00 — Add the factual Version 0 Working PR roadmap

- Scope: Working EC2 Version 0 development planning only; no runtime or architecture changed.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created.
- AWS environment: none.
- Work completed:
  - Added one `routeMap` document that splits the remaining W2-W4 work into 12 small proposed PRs.
  - Kept W0 and W1 as verified local baselines and explicitly did not recreate them as fictional
    pull requests.
  - Excluded Version 1 ALB/ASG work and deferred Terraform implementation.
  - Recorded Backend work as an external dependency rather than a Working EC2 PR.
- Observable effect:
  - Development can proceed in dependency order with one reviewable concern per proposed PR.
  - No code, test behavior, container, AMI, AWS resource or runtime configuration changed.
- Verification:
  - Markdown structure and proposed-PR status checks: passed.
  - `git diff --check`: passed.
  - Runtime, GPU, AWS and Backend integration tests: not run because this change is planning only.
- Files/artifacts:
  - `routeMap/GPU_WORKING_EC2_PR_VERSION0.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - No proposed PR, branch, AMI or deployment exists yet.
  - PR scope may be refined by measured GPU constraints, but status and evidence must remain
    factual.
- Next step: create W2-01 and package the verified W1 Adapter Manager into a reproducible image.

### 2026-07-23T21:06:32-04:00 — Relocate W0 and W1 into repository ownership boundaries

- Scope: Working W0/W1 repository layout and active path references; no API, artifact schema or
  runtime behavior changed.
- Branch: `T0_dev`.
- Base commit: `ba07cb2`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created.
- AWS environment: none.
- Work completed:
  - Moved the shared executable W0 package from `routeMap/contracts/w0/` to `contracts/w0/`.
  - Moved the W1 Adapter Manager from the newly introduced
    `services/working/adapter_manager/` hierarchy to the pre-existing
    `gpu_working/adapter_manager/` code boundary.
  - Removed the resulting empty legacy `routeMap/contracts/` and `services/` directories.
  - Updated active shared settings, restrictions, READMEs, repository-contract discovery and test
    fixture discovery. Historical development entries retain their original paths as factual
    history.
- Observable effect:
  - `routeMap/` now contains planning/development documentation, shared executable contracts live
    at repository root, and Working runtime code lives under `gpu_working/`.
  - Adapter Manager packaging, imports, frozen contract content and runtime behavior are
    unchanged.
- Verification:
  - `python3 -B contracts/w0/validate_contracts.py` →
    `W0 contract validation passed`.
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/w0/tests -v` →
    8 tests passed.
  - `conda run -n appDev ruff format gpu_working/adapter_manager` → 25 files unchanged.
  - `conda run -n appDev ruff check gpu_working/adapter_manager` → passed.
  - Strict mypy over 17 relocated source files → passed.
  - Adapter Manager test suite at `gpu_working/adapter_manager/tests` → 41 passed with one
    upstream TestClient deprecation warning.
  - The relocated Adapter Manager wheel built successfully and its archive integrity check
    reported no errors; the temporary wheel is not a release artifact.
  - `git diff --check` → passed.
  - GPU/AWS/Backend integration: not run because this is a repository-layout change.
- Files/artifacts:
  - `contracts/w0/`
  - `gpu_working/adapter_manager/`
  - `ai/BASE_SETTINGS.md`
  - `ai/gpu-ec2-development/references/RESTRICTS.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
  - `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`
- Known limitations:
  - W2 real vLLM/GPU/AWS evidence remains unchanged and not started.
  - The move is uncommitted and no Git index, PR or AWS resource was changed.
- Next step: create W2-01 and package `gpu_working/adapter_manager/` into a reproducible image.

### 2026-07-27T20:17:41-04:00 — Add Working GPU, LoRA-residency and output-rate telemetry

- Scope: Working Adapter Manager observability and Working design/development records; no
  Terraform, Packer, AMI, AWS role or deployment change.
- Branch: `main`.
- Base commit: `a3156a4`.
- Resulting commit: `uncommitted`.
- PR: N/A — not created.
- AWS environment: none.
- Work completed:
  - Added allowlisted `working-event-v1` JSON stdout events after runtime initialization, adapter
    load/unload and non-streaming/streaming inference completion.
  - Added registry-derived loaded-LoRA count to events and the Prometheus
    `adapter_manager_loaded_loras` gauge.
  - Added a bounded, fixed-path, no-shell `nvidia-smi` sampler for aggregate physical GPU
    used/total bytes and an explicit unavailable state.
  - Added vLLM `usage.completion_tokens`, monotonic duration, TTFT and output-tokens/second
    observation; streaming asks vLLM for its final usage chunk and omits rate when usage is absent.
  - Added fixed-schema Prometheus completion-token, duration, last-output-rate and GPU gauges.
  - Kept prompts, responses, raw files and secrets outside logs/labels, made observability failure
    non-authoritative and retained Working's read-only adapter-S3 boundary.
- Observable effect:
  - An AWS GPU smoke can monitor physical memory pressure, mounted adapter count and measured
    generation rate through stdout and `/metrics`.
  - No AWS log bucket write was added for Working; CloudWatch Agent/Prometheus collection remains
    the deployment path.
- Verification:
  - `conda run -n appDev ruff format --check gpu_working/adapter_manager` → 28 files already
    formatted.
  - `conda run -n appDev ruff check gpu_working/adapter_manager` → passed.
  - Strict Mypy over 19 Adapter Manager source files → passed.
  - Adapter Manager pytest suite → 45 passed with one upstream TestClient deprecation warning.
  - Tests cover multi-GPU CSV aggregation, LoRA gauge transitions, non-streaming and streaming
    completion-token rates, physical-memory metric projection, prompt exclusion and logger failure
    isolation.
- Files/artifacts:
  - `gpu_working/adapter_manager/src/adapter_manager/events.py`
  - `gpu_working/adapter_manager/src/adapter_manager/telemetry.py`
  - `gpu_working/adapter_manager/src/adapter_manager/metrics.py`
  - `gpu_working/adapter_manager/src/adapter_manager/service.py`
  - `gpu_working/adapter_manager/src/adapter_manager/app.py`
  - `gpu_working/adapter_manager/tests/`
  - `gpu_working/adapter_manager/README.md`
  - `routeMap/GPU_WORKING_EC2_DESIGN.md`
  - `routeMap/GPU_WORKING_EC2_DEV_DOC.md`
- Known limitations:
  - MacBook Air M3 has no NVIDIA GPU, so the real executable path, device visibility, memory
    accounting and sampling overhead are unverified.
  - W2 must verify that the selected vLLM build accepts `stream_options.include_usage` and emits
    the final usage chunk.
  - Output tokens/second is an end-to-end completion rate, not raw decode throughput, and the
    current gauge keeps only the most recent observed rate.
- Next step: run W2 on the separately arranged target AWS GPU and record physical memory before/
  after LoRA loads, multiple-adapter residency, usage chunks, TTFT and steady-state tokens/second.

## Failures and Corrections

No runtime failures recorded. The following local verification correction occurred.

### 2026-07-23T19:26:46-04:00 — Correct the eviction-test limits after tightening cache capacity

- Failure:
  - The first test run after requiring cache capacity for one payload plus `READY` and
    `artifact_manifest.json` reported 1 failure and 40 passes.
  - The eviction test's synthetic `9,000`-byte cache was smaller than its declared worst-case
    single-entry bound, so `Settings` correctly rejected the fixture before the test exercised
    eviction.
- Correction:
  - Changed only the synthetic test limits to a `1,700`-byte control-file limit, `5,300`-byte
    payload limit and `8,700`-byte cache limit. That admits either fixture entry but not both, so
    the intended in-flight eviction boundary remains exercised.
- Evidence:
  - The repeated full Adapter Manager gate passed Ruff, strict mypy and all 41 tests.

### 2026-07-23T18:00:48-04:00 — Correct the Version 0 design record label and commit state

- Incorrect statement:
  - The earlier entry called the single-node topology “Test V1.”
  - The earlier snapshot recorded base commit `318bd1e` and resulting commit `uncommitted`.
- Correct statement:
  - The single-node topology is Version 0; the production ALB/ASG topology is Version 1.
  - Commit `2d1dfab` contains the earlier design baseline; the current documentation update is
    `uncommitted`.
- Reason/evidence:
  - User-selected version naming.
  - `git rev-parse --short HEAD` → `2d1dfab`.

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
