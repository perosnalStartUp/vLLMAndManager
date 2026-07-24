# GPU EC2 Base Settings

> Shared defaults for GPU Working EC2 and GPU Training EC2 development.
> Values marked `[DECISION REQUIRED]` must be resolved before production deployment.

## 1. System Boundary

The product has three execution planes:

| Plane | Responsibility |
|---|---|
| Backend | User authorization, LoRA ownership, job orchestration, SQS submission, callback state |
| GPU Working EC2 | Online generation with one pinned base model and per-request LoRA |
| GPU Training EC2 | Offline dataset building, LoRA training, evaluation and artifact publishing |

The GPU repository must not become a second business database or authorization authority.

## 2. Shared Technology Defaults

| Area | Default |
|---|---|
| Cloud | AWS |
| Infrastructure | One Terraform root module and one state, split across logical `.tf` files |
| AMI build | Packer `amazon-ebs` |
| CI/CD identity | GitHub Actions OIDC to AWS |
| Host base | AWS Base GPU Deep Learning AMI |
| Container registry | Amazon ECR |
| Host process control | systemd |
| Operations access | AWS Systems Manager Session Manager; no SSH |
| Logs and metrics | CloudWatch |
| Artifact storage | Encrypted S3 |
| Host/cache storage | Encrypted EBS |
| Runtime secrets | AWS Secrets Manager or SSM SecureString |
| Model artifacts | `safetensors` plus immutable manifests and checksums |

## 3. Model Settings

The W0 model contract is frozen in `contracts/w0/model-manifest.schema.json` and its
checked example manifest:

```yaml
modelId: qwen-7b
modelRepo: Qwen/Qwen2.5-7B-Instruct
modelRevision: a09a35458c702b33eeacc393d103063234e8bc28
tokenizerRepo: Qwen/Qwen2.5-7B-Instruct
tokenizerRevision: a09a35458c702b33eeacc393d103063234e8bc28
chatTemplateCanonicalization: utf8-json-decoded-string
chatTemplateSha256: cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f
```

Rules:

- Never deploy a floating model revision such as `main`.
- Training and inference must consume the same model manifest.
- The chat-template hash is calculated over the UTF-8 bytes of the JSON-decoded `chat_template`
  string in `tokenizer_config.json`; whitespace and line endings are significant.
- One vLLM engine serves one exact base model revision.
- A LoRA is valid only for the base model revision recorded in its artifact manifest.
- Base-model upgrades produce new adapters from retained paired datasets; they do not use
  compatibility shims.

## 4. Working Runtime Defaults

```yaml
runtime: vLLM
apiMode: OpenAI-compatible
runtimeLoraLoading: enabled-behind-adapter-manager
baseModelPerEngine: 1
adapterSourceOfTruth: S3
adapterLocalStorage: disposable-encrypted-EBS-cache
networkExposure:
  version0: private-single-instance-private-dns
  version1: private-internal-ALB
```

The service boundary is an Adapter Manager in front of vLLM. It materializes allowed S3 artifacts
to local paths, validates them, coordinates concurrent loads and proxies generation requests.

Version 0 runs exactly one Working instance in a private subnet in the same VPC as Backend. Backend
calls the Adapter Manager through a private DNS name; no Working ALB or ASG is enabled. Version 1
adds an internal ALB and ASG only after the multi-instance adapter-loading contract is verified.

Candidate instance families:

- G5 for the initial functional/cost benchmark.
- G6e for additional memory/performance comparison.

No instance size, concurrency, context length or vLLM memory setting is a production default until
measured.

## 5. Training Runtime Defaults

```yaml
framework:
  - PyTorch
  - Transformers
  - TRL
  - PEFT
  - Accelerate
  - bitsandbytes
queue: SQS Standard Queue
scaling: GPU Auto Scaling Group
jobsPerSingleGpuWorker: 1
initialCapacity:
  min: 0
  desired: 0
initialPurchaseModel: On-Demand
```

QLoRA 4-bit SFT is the first candidate, not a guaranteed final choice. Compare it with BF16 LoRA
on real data and target hardware.

## 6. Shared AWS Resource Naming

Use environment-qualified names:

```text
<project>-<environment>-gpu-working-*
<project>-<environment>-gpu-training-*
```

Required environments:

```text
dev
staging
prod
```

Never infer the active environment from a default. Require it as an explicit Terraform/workflow
input.

## 7. S3 Layout

```text
datasets/<userId>/<datasetId>/raw.jsonl
datasets/<userId>/<datasetId>/processed.jsonl
datasets/<userId>/<datasetId>/dataset_manifest.json

adapters/<userId>/<jobId>/<artifactVersion>/
  adapter_config.json
  adapter_model.safetensors
  artifact_manifest.json
  eval_metrics.json
  READY

training-logs/<jobId>/
checkpoints/<jobId>/
```

Temporary uploaded source objects and durable paired datasets are different assets.

The frozen T0-02 dataset boundary is the four-schema package under `contracts/t0/`:
`source-lineage.schema.json`, `normalized-record.schema.json`, `paired-record.schema.json` and
`dataset-manifest.schema.json`. JSONL uses canonical UTF-8 bytes with sorted keys, compact
separators and one trailing LF per record. A dataset is accepted only when exact-byte checksums,
lineage identities, configured-bucket paths and non-empty source-disjoint train/eval splits agree
across `raw.jsonl`, `processed.jsonl` and `dataset_manifest.json`.

`adapterOutputPrefix` in the training message is the job parent ending at `<jobId>/`. Training
chooses `<artifactVersion>`, publishes the complete immutable child directory, and returns that
exact directory plus the exact-manifest-byte SHA-256 to Backend. One URI identifies the directory;
JSON and safetensors do not receive separate database paths.

## 8. Backend Integration Contract

Current training queue fields:

```text
schemaVersion
jobId
userId
loraId
modelId
datasetS3Uri
adapterOutputPrefix
trainingLogPrefix
checkpointPrefix
sourceObjectKeys
callbackPath
```

The frozen T0-01 queue envelope is `contracts/t0/training-job.schema.json`. It requires
`schemaVersion=training-job-v1`, is limited to 65,536 UTF-8 bytes and binds all S3 paths, source
keys and the callback path to the configured bucket and message identities. These transport limits
do not resolve the separate dataset-content and training-capacity limits. T0-02 now supplies
fail-closed dataset contract maxima; T0-04 must still freeze the lower operational/training profile
limits selected from real workload and GPU evidence.

Current terminal states:

```text
succeeded
failed
canceled
```

A successful Training callback carries:

```text
adapterS3Uri
artifactVersion
artifactSha256
```

`adapterS3Uri` must equal
`s3://<configured-bucket>/adapters/<userId>/<jobId>/<artifactVersion>/`.
`artifactSha256` is the lowercase SHA-256 of the exact final `artifact_manifest.json` bytes.

The frozen T0-03 control surface is `contracts/t0/training-control.openapi.json` with its three
referenced JSON Schemas. Training posts status to the T0-01 `callbackPath` with an
`Idempotency-Key` equal to the persisted `callbackId`; retries reuse the same ID and exact body
bytes. Backend acknowledges `accepted` or `duplicate`. The authoritative cancel read is
`GET /api/v1/internal/training-jobs/<jobId>` and returns an unambiguous
`continue`, `cancel` or `terminal` action with a monotonic revision. Cancellation cannot revert to
continue, and a terminal event cannot change. Authentication is runtime-injected bearer material,
never queue/body/fixture data.

If the shared bucket uses S3 Versioning, request-time Backend prefix deletion creates delete
markers. Terraform must define explicit reviewed retention/expiration for noncurrent adapter
versions and expired delete markers; it must not apply adapter cleanup policy to durable datasets.

The Working service must support the current Backend sequence:

```text
POST /v1/load_lora_adapter
POST /v1/chat/completions
```

The frozen Version 0 request, response and error shapes are in
`contracts/w0/working-api.openapi.json`.

The vLLM-compatible transport uses vLLM field names where compatibility requires them. New
product-owned APIs and callbacks use camelCase.

## 9. Terraform Layout

Use one root module and one state:

```text
infra/<environment>/
  terraform.tf
  providers.tf
  variables.tf
  network.tf
  storage_queue.tf
  iam.tf
  gpu_working.tf
  gpu_training.tf
  monitoring.tf
  outputs.tf
```

All `.tf` files in the directory are one Terraform configuration. Do not collapse them into one
large file unless explicitly required.

Terraform is the only owner of:

- Launch Templates.
- Auto Scaling Groups.
- ALB/Target Groups.
- SQS/DLQ.
- IAM roles and policies.
- lifecycle hooks and scaling policies.
- CloudWatch alarms created for this system.

Packer produces AMI IDs. GitHub Actions passes approved AMI IDs into Terraform; it does not mutate
Terraform-managed Launch Templates directly.

## 10. Development Record Settings

Development timestamps use ISO 8601 with timezone.

Every material entry records:

- What changed.
- Observable effect.
- Verification commands and outcomes.
- Branch.
- Commit SHA, or `uncommitted`.
- PR number/link, or `N/A — not created`.
- AWS environment/resources affected, or `none`.
- Known limitations and next step.

Do not mix planned work into “Completed Work.” Plans belong in milestone/next-step sections.
