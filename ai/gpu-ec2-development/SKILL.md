---
name: gpu-ec2-development
description: Develop, review, test, package, or deploy the AWS GPU Working EC2 and GPU Training EC2 systems, including vLLM multi-LoRA inference, adapter caching, TRL/PEFT training workers, SQS/ASG reliability, Packer AMIs, containers, Terraform, GitHub Actions, observability, and related design work. Use this skill for any material GPU EC2 code, infrastructure, configuration, workflow, security, benchmark, or documentation change; it enforces the project limits and requires creating or updating the correct development record.
---

# GPU EC2 Development

## Load Context

Read these files completely before acting:

1. `../BASE_SETTINGS.md`
2. `../LIMITS.md`
3. `references/RESTRICTS.md`

Classify the task:

- Working/inference: read `../../routeMap/GPU_WORKING_EC2_DESIGN.md` and
  `../../routeMap/GPU_WORKING_EC2_DEV_DOC.md`.
- Training: read `../../routeMap/GPU_TRAINING_EC2_DESIGN.md` and
  `../../routeMap/GPU_TRAINING_EC2_DEV_DOC.md`.
- Shared infrastructure or contract work: read all four documents.

If any required document is missing, create it before implementing code using the schemas in this
skill. Do not silently proceed without a development record.

## Start a Task

1. Inspect `git status`, current branch and current commit.
2. Identify the exact service scope: Working, Training or shared.
3. Identify the current milestone and last verified result in the applicable dev doc.
4. Compare the requested change with the design and hard limits.
5. Flag unresolved model versions, AWS environment, destructive targets, security changes or
   unverified capacity assumptions before they cause implementation divergence.
6. Preserve unrelated user changes in a dirty worktree.

Do not create a branch, commit, push, PR, AMI, AWS deployment or Terraform apply unless the user
request authorizes that action.

## Implement

- Keep Working and Training runtime code isolated even when they share utilities.
- Keep AMI host setup separate from application dependency images.
- Pin model revisions, dependency locks, container digests and GitHub Action SHAs.
- Keep Terraform as the sole owner of Terraform-managed AWS resources.
- Add tests at the boundary being changed.
- Capture exact verification evidence as work proceeds.
- Update design documents only when architecture or contracts change.

## Maintain the Development Record

Treat each `*_DEV_DOC.md` as an append-oriented factual log, not a future design.

Update the applicable dev doc after every material milestone and again before the final response.
For a shared change, update both dev docs.

### Update Current Snapshot

Maintain:

- `Last updated`.
- Current phase/status.
- Current branch.
- Current commit or `uncommitted`.
- Current PR or `N/A — not created`.
- Last verified environment.
- Last verified outcome.
- Current blocker.
- Next concrete step.

### Append a Development Entry

Use this shape:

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

Rules:

- Use exact commands and concise outcomes under `Verification`.
- Write `not run` with the reason when verification was not possible.
- Use `uncommitted` if no resulting commit exists.
- Use `N/A — not created` when no PR exists.
- Record real AMI IDs, image digests and deployment IDs only after they exist.
- Do not log secrets, raw user documents, prompts or response contents.
- Do not rewrite old entries except to correct factual mistakes; append a dated correction.

### Update Milestones

Move a milestone to `completed` only when its acceptance evidence exists. Use:

```text
not started
in progress
blocked
implemented, unverified
verified
deployed
```

Do not interpret “code written” as “verified” or “deployed.”

## Design Change Rule

Update the relevant `*_DESIGN.md` when a task changes:

- component boundaries;
- API or SQS/callback contracts;
- model compatibility;
- artifact or dataset schemas;
- IAM/network/security boundaries;
- scaling or lifecycle behavior;
- AMI/Terraform ownership;
- availability or failure-recovery strategy.

Add a decision-log entry with date, decision, reason and consequences. Then record that design
change in the dev doc.

## Verification Gate

Before declaring completion:

1. Run formatting/static checks relevant to changed files.
2. Run unit/contract/integration tests proportional to risk.
3. For Terraform, run formatting and validation; run plan only against an explicitly selected
   environment.
4. For Packer, validate the template; do not call validation an AMI build.
5. For containers, record the built digest only after an actual push/build produces it.
6. For GPU behavior, distinguish CPU mocks, temporary GPU smoke tests, benchmarks and production
   verification.
7. Run a secret scan or inspect the diff for secrets.
8. Update the applicable dev doc with actual results.

If a required check cannot run, state the limitation in both the dev doc and final response.

## Final Response Gate

Do not report a material GPU task complete until:

- applicable limits were respected;
- relevant tests were run or explicitly marked not run;
- design docs reflect architecture changes;
- the correct dev doc or both dev docs were updated;
- branch/commit/PR facts are accurate;
- remaining risks and the next concrete step are stated.

Read-only explanation and review tasks do not require a dev-doc mutation unless the user asks for
one or the review establishes a new factual project status.
