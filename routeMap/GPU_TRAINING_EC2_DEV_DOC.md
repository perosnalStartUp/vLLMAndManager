# GPU Training EC2 Development Record

> This is a factual, append-oriented development record.
> Intended architecture belongs in `GPU_TRAINING_EC2_DESIGN.md`.

## Current Snapshot

| Field | Value |
|---|---|
| Last updated | 2026-07-22T23:11:07-04:00 |
| Phase | T0 — design and development controls |
| Status | design documented; implementation not started |
| Branch | `gpu_ec2_restricts` |
| Current/base commit | `4c2c91a` |
| Resulting commit | `uncommitted` |
| PR | N/A — no Git remote/PR detected |
| Last verified environment | documentation/static validation only |
| Last verified outcome | shared skill is valid and repository diff has no whitespace errors |
| AWS resources changed | none |
| Current blocker | pair-generation method, exact model revision and cancel-read contract unresolved |
| Next concrete step | freeze queue/dataset/artifact contracts and build a tiny deterministic fixture |

## Milestones

| ID | Milestone | Status | Started | Verified/Deployed | Evidence |
|---|---|---|---|---|---|
| T0 | Freeze queue/dataset/artifact/callback contracts | in progress | 2026-07-22 | — | design baseline exists; open decisions remain |
| T1 | Dataset Builder and tiny fixture | not started | — | — | — |
| T2 | Local worker idempotency/checkpoint/callback | not started | — | — | — |
| T3 | Real Qwen 7B train and vLLM load smoke | not started | — | — | — |
| T4 | Training AMI, SQS/ASG and scale-from-zero | not started | — | — | — |
| T5 | Failure drills, observability and runbook | not started | — | — | — |

## Verified Environments

| Environment | Model/AMI/Image | Date | Result |
|---|---|---|---|
| Documentation workspace | N/A | 2026-07-22 | Design/control files prepared; no runtime verification |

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

## Failures and Corrections

No runtime failures recorded yet.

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
