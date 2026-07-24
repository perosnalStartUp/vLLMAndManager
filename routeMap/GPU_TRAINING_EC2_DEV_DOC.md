# GPU Training EC2 Development Record

> This is a factual, append-oriented development record.
> Intended architecture belongs in `GPU_TRAINING_EC2_DESIGN.md`.

## Current Snapshot

| Field | Value |
|---|---|
| Last updated | 2026-07-23T20:13:30-04:00 |
| Phase | T0 — design and development controls |
| Status | shared model and adapter contracts frozen; queue, dataset and callback contracts remain in progress |
| Branch | `W1_dev` |
| Current/base commit | `bb5827f` |
| Resulting commit | `uncommitted` |
| PR | N/A — no Git remote/PR detected |
| Last verified environment | local contract workspace; Python 3 standard library |
| Last verified outcome | complete-directory publication and Backend callback identity synchronized; W0 validator and all 8 contract/negative tests passed |
| AWS resources changed | none |
| Current blocker | pair-generation method, dataset limits and cancel-read contract unresolved |
| Next concrete step | freeze the remaining queue/dataset/callback contracts and build a tiny deterministic fixture |

## Milestones

| ID | Milestone | Status | Started | Verified/Deployed | Evidence |
|---|---|---|---|---|---|
| T0 | Freeze queue/dataset/artifact/callback contracts | in progress | 2026-07-22 | — | shared model/artifact schemas verified; queue/dataset/callback decisions remain |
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
