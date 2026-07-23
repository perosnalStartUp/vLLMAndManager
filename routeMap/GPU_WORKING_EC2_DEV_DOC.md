# GPU Working EC2 Development Record

> This is a factual, append-oriented development record.
> Intended architecture belongs in `GPU_WORKING_EC2_DESIGN.md`.

## Current Snapshot

| Field | Value |
|---|---|
| Last updated | 2026-07-23T18:00:48-04:00 |
| Phase | W0 — design and development controls |
| Status | Version 0/1 boundaries and runtime environment contract documented; implementation not started |
| Branch | `base_settings` |
| Current/base commit | `2d1dfab` |
| Resulting commit | `uncommitted` |
| PR | N/A — no Git remote/PR detected |
| Last verified environment | documentation/static validation only |
| Last verified outcome | Version 0 same-VPC private design and Version 1 ALB gate are consistent |
| AWS resources changed | none |
| Current blocker | exact Qwen revision, private DNS name and Version 0 TLS policy are not frozen |
| Next concrete step | freeze those inputs and scaffold the single-node Adapter Manager contract |

## Milestones

| ID | Milestone | Status | Started | Verified/Deployed | Evidence |
|---|---|---|---|---|---|
| W0 | Freeze model/artifact/Backend contracts | in progress | 2026-07-22 | — | design baseline exists; model SHA unresolved |
| W1 | Adapter Manager local implementation | not started | — | — | — |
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

## Failures and Corrections

No runtime failures recorded yet.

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
