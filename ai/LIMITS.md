# GPU EC2 Hard Limits

These limits cannot be bypassed for convenience, prototypes, tests or temporary deployments.
If a task requires violating one, stop and ask the user.

## 1. Live Inference

- The live request path is Backend → self-hosted GPU Working service → response.
- Never call a closed-source model API in the live inference path, including fallback and testing
  paths.
- Never add a second style-rewriter model after the LoRA output.
- Never silently serve the base model when a requested LoRA fails to load.

## 2. Data and Artifact Safety

- Per-user paired datasets are durable assets.
- LoRA adapters are regenerable artifacts, not the source of truth.
- Never delete or overwrite a durable paired dataset during adapter cleanup, retraining or
  base-model migration.
- Temporary uploaded source objects may be deleted only according to the Backend terminal-job
  lifecycle.
- Never mark an adapter ready until all files and checksums are committed.
- Never use pickle-based model artifacts when `safetensors` is available.

## 3. Model Compatibility

- Never load a LoRA whose base model repo/revision does not exactly match the Working deployment.
- Never use floating model, tokenizer, container, action or dependency versions in production.
- Never invent LoRA compatibility across base-model upgrades.
- Never allow a training rank above the maximum rank accepted by the Working runtime.

## 4. Multi-Tenant Isolation

- Never expose vLLM runtime LoRA administration directly to the public internet.
- Never accept arbitrary local paths, buckets, prefixes or URLs as LoRA locations.
- Never rely on a user-visible LoRA name as an authorization identifier.
- GPU services do not decide user ownership; only the Backend authorizes business access.
- A GPU instance role receives only the permissions required for its own service.

## 5. AWS and Secrets

- Never put AWS keys, callback tokens, Hugging Face tokens or API secrets in AMIs, images,
  Terraform state, source control, cloud-init logs or application logs.
- Never give Training instances direct RDS credentials.
- Never open SSH or assign a public IP by default.
- Never disable EBS/S3 encryption or IMDSv2 for convenience.
- Never give wildcard AWS permissions when resource-scoped permissions are possible.
- Never let both Terraform and a workflow directly own the same Launch Template or ASG.

## 6. Queue and Job Correctness

- Treat SQS Standard Queue delivery as at-least-once.
- Never use message delivery count as proof that a job is unique.
- Never delete a training message before artifact commit and accepted terminal callback.
- Never process more than one training job concurrently on a single-GPU MVP worker.
- Never rely on a fixed visibility timeout without a heartbeat.
- Never report a failed job without a durable failure reason.
- Do not introduce a new public training state without explicit contract approval.

## 7. Capacity and Performance Claims

- Never invent VRAM capacity, KV-cache budget, requests per second, concurrent users, training
  duration or cost.
- Mark unverified values `[ASSUMPTION]`.
- Production values must come from reproducible tests on the selected AMI, instance type, model
  revision, LoRA profile and request distribution.
- Do not scale only on GPU utilization.

## 8. Deployment Safety

- Never terminate an active Training instance merely to roll out a new AMI.
- Never enable Spot as the only Training capacity before checkpoint/resume and interruption
  handling are proven.
- Never treat a Packer build as deployable until GPU/runtime smoke tests pass.
- Never perform a production Terraform apply without reviewing the plan and the target
  environment.
- Never use destructive Git, S3, AMI or Terraform operations on an unresolved target.

## 9. Documentation Integrity

- Never claim a test, deployment, benchmark, branch, commit or PR that does not exist.
- Never record planned work as completed.
- Never erase an earlier dev-log entry to hide a failure; append a correction.
- Never finish a material implementation task without updating the corresponding dev doc.
