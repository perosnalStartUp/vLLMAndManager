# AGENTS.md — GPU EC2 Repository

## Placement

This directory is a movable repository overlay.

When it is transferred to the GPU repository:

1. Copy this file to the target repository root as `AGENTS.md`.
2. Copy `ai_moving/ai/` to the target repository as `ai/`.
3. Copy `ai_moving/routeMap/` to the target repository as `routeMap/`.

Keeping this file only under `ai/` is not sufficient for automatic repository-level instruction
discovery. The target repository must have a root `AGENTS.md`.

## Required Reading

Before modifying GPU inference, GPU training, AWS infrastructure, AMIs, containers, workflows,
tests, or related documentation, read these files in full:

1. `ai/BASE_SETTINGS.md`
2. `ai/LIMITS.md`
3. `ai/gpu-ec2-development/SKILL.md`
4. `ai/gpu-ec2-development/references/RESTRICTS.md`

Then read the documents for the task scope:

### Working / inference scope

1. `routeMap/GPU_WORKING_EC2_DESIGN.md`
2. `routeMap/GPU_WORKING_EC2_DEV_DOC.md`

### Training scope

1. `routeMap/GPU_TRAINING_EC2_DESIGN.md`
2. `routeMap/GPU_TRAINING_EC2_DEV_DOC.md`

For work affecting both services, read both sets.

## Mandatory Development Record

Any task that materially changes code, configuration, Terraform, Packer, container images,
workflows, tests, runtime behavior, security boundaries, or architecture must create or update the
corresponding `*_DEV_DOC.md` before the task is reported complete.

- Working-only changes update `GPU_WORKING_EC2_DEV_DOC.md`.
- Training-only changes update `GPU_TRAINING_EC2_DEV_DOC.md`.
- Shared changes update both.
- Architecture decisions also update the corresponding `*_DESIGN.md`.
- Read-only investigation does not update a dev doc unless it discovers a factual status change or
  the user explicitly requests a record.

Never invent a branch, commit, PR, deployment, test result, performance number, or AWS resource.
Use `N/A`, `not created`, `not run`, or `[ASSUMPTION]` when that is the truth.

## Scope

This file is an index. The hard limits live in `ai/LIMITS.md`; operating restrictions live in
`ai/gpu-ec2-development/references/RESTRICTS.md`. Do not duplicate those rules here.
