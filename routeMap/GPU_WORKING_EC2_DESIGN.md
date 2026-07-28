# GPU Working EC2 Design

> Status: W0 contracts frozen — Version 0 topology selected
> Initial design date: 2026-07-22
> Runtime: vLLM + pinned Qwen 7B + per-request LoRA
> Progress record: `GPU_WORKING_EC2_DEV_DOC.md`

## 1. Purpose

Provide private AWS-hosted online inference for multiple users. Every request uses one fixed base
model deployment and may select a different user-owned LoRA without starting one model process per
user.

Version 0 deliberately uses one private Working EC2 without an ALB or ASG. It validates the runtime,
LoRA loading contract and AWS integration before adding horizontal scaling.

Version 1 is the first production topology. It keeps Working private and adds an internal ALB and
ASG after the multi-instance adapter-loading contract is implemented and verified.

This document records intended architecture. Completed work, test outcomes, dates, branches and PRs
belong in `GPU_WORKING_EC2_DEV_DOC.md`.

## 2. Goals

- Serve one immutable Qwen 7B base model revision with vLLM.
- Load and select multiple compatible LoRA adapters per request.
- Preserve the current Backend vLLM-compatible call sequence.
- Materialize S3 adapter artifacts safely to local vLLM paths.
- Isolate users through Backend authorization and GPU-side artifact validation.
- Prove the end-to-end path on one private EC2 before adding a load balancer or horizontal scaling.
- Produce traceable metrics without logging user prompts or responses.

## 3. Non-Goals

- Full fine-tuning.
- One EC2/model process per user.
- Mixing multiple base model revisions in one vLLM engine.
- Public access to vLLM administration.
- Closed-source inference fallback.
- Treating local EC2 storage as the adapter source of truth.

## 4. Selected Architecture

```mermaid
flowchart LR
    Client["Client"] --> Backend["Backend in private VPC network"]
    Backend --> DNS["Route 53 private DNS"]
    DNS --> Manager["Adapter Manager on one private EC2"]
    Manager -->|"GetObject"| S3["S3 adapter artifacts"]
    Manager --> Cache["Encrypted EBS cache"]
    Manager -->|"validated local path"| VLLM["vLLM + pinned base model"]
    Manager --> Metrics["CloudWatch"]
    VLLM --> Metrics
```

The single Version 0 Working instance runs:

1. Adapter Manager container.
2. vLLM container.
3. CloudWatch Agent.
4. SSM Agent.

Backend reaches only Adapter Manager through a stable Route 53 private DNS name. vLLM listens on a
local/container-private port and is never addressed directly by Backend.

### 4.1 Version 0 Deployment Boundary

Version 0 has these explicit constraints:

- Backend and Working are in private subnets in the same VPC;
- exactly one Working EC2 instance;
- no ALB, Target Group, Launch Template or Working ASG;
- no public IP and no SSH;
- a Route 53 private hosted-zone record, for example `gpu-working.dev.internal`, pointing to the
  instance private IP;
- the private hosted zone is associated with the shared VPC and resolvable by Backend;
- Security Group ingress to Adapter Manager only from the Backend Security Group;
- SSM for operational access;
- planned downtime during instance or AMI replacement is acceptable.

The private DNS record prevents Backend configuration from depending on a raw private IP.
The deployment process updates the record and runs a post-deployment smoke test after instance
replacement. The provisioning and configuration-injection mechanism is deferred; Version 0 defines
the required runtime contract, not a Terraform implementation. This is not a high-availability
topology.

The `VLLM_BASE_URL` scheme selects HTTP or HTTPS at deployment time; the scheme is not hard-coded
in application source, images or AMIs. Plain HTTP is permitted only for an explicitly approved,
non-sensitive Version 0 development deployment with direct same-VPC routing, Security Group
ingress from Backend only and no reusable bearer secret. Real user data uses HTTPS or another
reviewed end-to-end encrypted transport. The final certificate mechanism is a W3 deployment
decision and does not block W0 contract development.

### 4.2 Version 1 Production Boundary

Version 1 keeps Backend, the internal ALB and all Working instances on private VPC paths. The
internal ALB targets Adapter Manager only; vLLM remains local/container-private. Version 1 adds a
Launch Template, Working ASG, Target Group and internal ALB, and it requires the atomic
per-request adapter contract in Section 6.1 before more than one target is enabled.

## 5. Base Model

The W0 model contract is frozen in `contracts/w0/model-manifest.schema.json`:

```yaml
modelId: qwen-7b
modelRepo: Qwen/Qwen2.5-7B-Instruct
modelRevision: a09a35458c702b33eeacc393d103063234e8bc28
tokenizerRepo: Qwen/Qwen2.5-7B-Instruct
tokenizerRevision: a09a35458c702b33eeacc393d103063234e8bc28
chatTemplateCanonicalization: utf8-json-decoded-string
chatTemplateSha256: cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f
```

The chat-template hash covers the UTF-8 bytes of the JSON-decoded `chat_template` string in the
pinned `tokenizer_config.json`. Whitespace and line endings are significant.

The same manifest is consumed by Training.

If another base model is added later, create a separate deployment/ASG/Target Group and route by
`modelId`.

## 6. Adapter Manager Responsibilities

### 6.1 Compatible Interfaces

The executable W0 API contract is `contracts/w0/working-api.openapi.json`; model, artifact and READY
schemas and synthetic examples live beside it.

Required Backend-compatible routes:

```text
POST /v1/load_lora_adapter
POST /v1/unload_lora_adapter
POST /v1/chat/completions
GET  /health/live
GET  /health/ready
GET  /metrics
```

The vLLM compatibility routes may use native vLLM request fields such as `lora_name` and
`lora_path`. New product-owned response fields use camelCase.

The Version 0 load request retains those fields and adds exact identity:

| Field | Contract |
|---|---|
| `lora_name` | `lora-<loraId>-<first 12 characters of artifactSha256>` |
| `lora_path` | canonical immutable S3 **directory prefix** under the configured bucket/prefix; never an individual JSON or safetensors object |
| `loraId` | Backend-authorized UUID |
| `artifactVersion` | immutable prefix version |
| `artifactSha256` | SHA-256 of the exact published `artifact_manifest.json` bytes |
| `modelId` | `qwen-7b` |

The `READY` JSON marker is written last, carries `artifactSha256` as
`artifactManifestSha256`, and makes the prefix immutable. Backend uses the same machine
`lora_name` as the chat-completion `model`. Adapter Manager still validates the manifest and
derives the expected name independently.

For Version 0 the current Backend sequence remains supported:

```text
POST /v1/load_lora_adapter
POST /v1/chat/completions
```

`load_lora_adapter` is a required correctness step in Version 0, not merely pre-warming. Backend must
call it immediately before each generation and send both calls to the same private DNS base URL.
Because that name resolves to exactly one instance, the two requests reach the same Adapter
Manager. If the instance or vLLM restarts between the calls, `chat/completions` must return an
explicit adapter-not-loaded/load failure and must never fall back to the base model.

This two-request guarantee is valid only while the service has exactly one instance. Before
enabling Version 1, an ALB, an ASG or any second Working target, `chat/completions` must carry a
stable adapter descriptor and execute an idempotent local `ensureLoaded()` before invoking vLLM.
At that point `load_lora_adapter` becomes optional pre-warming only.

### 6.2 Load Sequence

1. Authenticate the Backend request.
2. Validate configured bucket and key prefix.
3. Resolve `(loraId, artifactVersion, artifactSha256)`.
4. Acquire a per-artifact single-flight lock.
5. Reuse a complete local cache entry if its checksum is valid.
6. Otherwise download into a random staging directory.
7. Require `adapter_config.json`, `adapter_model.safetensors`, `eval_metrics.json`,
   `artifact_manifest.json`, and `READY`; download only manifest-allowlisted files.
8. Validate file allowlist, sizes, per-file SHA-256, the exact manifest-byte SHA-256, and the
   `READY` commit marker.
9. Validate base model/tokenizer/chat-template compatibility and LoRA rank.
10. Atomically rename the complete staging directory into the final cache path.
11. Call vLLM runtime load with that local absolute **directory** path.
12. Return success only after vLLM accepts the adapter.

Recommended machine name:

```text
lora-<loraUuid>-<artifactSha256Prefix>
```

### 6.3 Local Layout

```text
/var/lib/personal-lora/
  model/model-manifest.json
  adapters/<loraId>/<artifactSha256>/
    adapter_config.json
    adapter_model.safetensors
    eval_metrics.json
    artifact_manifest.json
    READY
  staging/<randomId>/
```

Adapter eviction uses LRU plus in-flight reference counts. Never unload or delete an adapter used by
an active request.

### 6.4 Durable Artifact Deletion Boundary

Working never deletes S3 artifacts and its IAM role has no adapter-delete permission. When Backend
soft-deletes a style/version, Backend removes only the exact validated immutable version prefix
through its retryable cleanup outbox.

An adapter already loaded or cached locally may physically remain until unload/eviction or instance
replacement, but it cannot be selected because Backend remains authoritative for ownership and
deleted status. A future cold load after S3 cleanup fails explicitly; it must never fall back to the
base model. Dataset prefixes are not adapter cleanup targets.

If S3 Versioning is enabled, Backend request-time deletion removes the current namespace through
delete markers; reviewed Terraform lifecycle rules own noncurrent adapter-version and expired
delete-marker retention. Working remains read-only and does not participate.

## 7. Request Path and Multi-Tenancy

Backend remains authoritative for:

- current user identity;
- LoRA ownership;
- LoRA status;
- active style version;
- chat/base model compatibility;
- per-user quota.

Adapter Manager independently validates artifact allowlists and compatibility. It does not expose
an endpoint that accepts an arbitrary local path or arbitrary URL.

### 7.1 Session and Backend Contract

Working is stateless with respect to product sessions:

- Backend remains the source of truth for messages and summaries.
- Each generation request contains the existing bounded context: system prompt, stored summary,
  recent message window and current user message.
- Working does not store conversation history or require a session cookie.
- Local vLLM KV cache and adapter cache are performance optimizations only.

No Backend schema or public API change is required for Version 0. Backend integration work is limited
to:

1. set `VLLM_BASE_URL` to the Adapter Manager private DNS name, never to native vLLM;
2. configure the internal API credential through the approved runtime-secret mechanism only on an
   encrypted transport; approved private-HTTP development deployments send no reusable bearer
   secret;
3. keep the existing load-then-chat sequence and never silently retry with the base model;
4. allow a separate/longer cold-adapter-load timeout if measured S3 materialization exceeds the
   current generation timeout;
5. add a contract test for load success, load failure, restart-between-calls and chat failure.

ALB cookies or session stickiness are neither required nor used in Version 0.

### 7.2 Runtime Configuration Contract

Addresses, AWS resource names and allowed prefixes are runtime configuration. They are not embedded
in source code, container images or AMIs. Environment-variable names remain stable while their
values vary by environment and version.

Backend runtime configuration:

```text
VLLM_BASE_URL
VLLM_API_KEY_SECRET_ID
```

- In Version 0, `VLLM_BASE_URL` is the Adapter Manager private DNS URL.
- In Version 1, the same variable points to the internal ALB URL.
- `VLLM_API_KEY_SECRET_ID` identifies the approved Secrets Manager or SSM SecureString entry. It is
  not the secret value. It is required when bearer authentication is enabled and must be unset for
  the approved `private-http-no-secret` development mode.

Working runtime configuration:

```text
AWS_REGION
ADAPTER_S3_BUCKET
ADAPTER_S3_PREFIX
MODEL_MANIFEST_S3_URI
VLLM_INTERNAL_BASE_URL
WORKING_AUTH_MODE
WORKING_API_KEY_SECRET_ID
WORKING_W0_CONTRACT_ROOT
WORKING_CACHE_ROOT
WORKING_MAX_LORA_RANK
WORKING_MAX_MANIFEST_BYTES
WORKING_MAX_ARTIFACT_BYTES
WORKING_MAX_CACHE_BYTES
WORKING_MAX_OUTPUT_TOKENS
WORKING_REQUEST_CONCURRENCY
WORKING_REQUEST_QUEUE_LIMIT
WORKING_LOAD_CONCURRENCY
WORKING_DOWNLOAD_TIMEOUT_SECONDS
WORKING_VLLM_TIMEOUT_SECONDS
WORKING_DISK_FATAL_FREE_BYTES
```

- S3 bucket, prefix and manifest values come only from trusted environment configuration. A request
  cannot override them with an arbitrary bucket, prefix or URL.
- `VLLM_INTERNAL_BASE_URL` points to the local/container-private vLLM endpoint.
- `WORKING_AUTH_MODE` is explicitly `private-http-no-secret` or `https-bearer`. The former rejects
  any reusable credential; the latter requires HTTPS and a runtime-resolved credential.
- `WORKING_API_KEY_SECRET_ID` identifies the runtime secret; the instance role reads the value at
  boot or startup. It is required when bearer authentication is enabled and must be unset for the
  approved `private-http-no-secret` development mode.
- `WORKING_W0_CONTRACT_ROOT` points to the immutable W0 contract package copied into the
  application runtime. `WORKING_CACHE_ROOT` points to the disposable encrypted-EBS cache.
- Rank, byte, cache, output, concurrency, queue, timeout and disk-threshold variables are mandatory
  safety inputs. Source code supplies no production values; deployment must set them explicitly,
  and measured W2/W4 evidence is required before promoting production values.
- Secret values must not be placed in source, AMIs, container images, ordinary environment files,
  deployment logs or Terraform state.

The deployment layer is responsible for making these values available to the Backend and Working
processes. The exact injection mechanism is intentionally deferred. A later Terraform design may
publish or connect these values, but Version 0 implementation must depend only on the stable
environment-variable contract above.

Backpressure includes:

- global in-flight limit;
- adapter-load concurrency limit;
- bounded waiting queue;
- download/load/first-token/total timeouts;
- explicit `429`/`503` on saturation;
- cancellation after client disconnect where supported.

No capacity value is final until benchmarked.

The W1 Version 0 implementation runs exactly one Adapter Manager process (`workers=1`) on the
single Working instance. Its adapter registry, single-flight coordination and in-flight references
are process-local. Async request concurrency remains configurable and bounded. Starting multiple
Adapter Manager processes against one vLLM runtime is unsupported because it would split the
correctness state.

## 8. vLLM Configuration

Required capabilities:

```text
--enable-lora
--max-loras <benchmarked>
--max-cpu-loras <not less than max-loras>
--max-lora-rank <shared training limit>
--gpu-memory-utilization <benchmarked>
--served-model-name <pinned deployment name>
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
```

Also:

- bind runtime LoRA administration only to the local/container-private network reached by Adapter
  Manager;
- resolve internal API credentials from the configured runtime-secret identifiers at boot;
- bound context and output tokens;
- disable full request content logging;
- pin the container digest;
- mount model weights read-only.

`max-loras` is the maximum number of LoRAs in one batch, not a claim about total users.

## 9. AWS Infrastructure

### 9.1 Network

- Backend and Working run in private subnets in the same VPC for Version 0.
- One private subnet is selected explicitly for the Version 0 Working instance.
- One private Route 53 DNS record pointing to the Working instance private IP.
- No ALB, Target Group or Working ASG.
- Instance ingress to Adapter Manager allowed only from the Backend Security Group.
- vLLM is reachable only from the local host/container network.
- No public IP and no SSH.
- SSM for operations.
- VPC endpoints for S3/ECR/CloudWatch/SSM/Secrets where justified.

### 9.2 Compute

Initial candidates:

- G5 single-GPU shapes.
- G6e single-GPU shapes.

Version 0 provisions exactly one selected shape. Instance replacement may cause planned downtime;
automatic scale-out and failover are intentionally deferred to Version 1.

Run the same benchmark matrix before choosing production capacity.

### 9.3 Storage

- Encrypted EBS.
- S3 as adapter source of truth.
- Disk high-watermark alert and deterministic cache eviction.
- Optional encrypted base-model EBS snapshot to reduce scale-out latency.

## 10. IAM

Working role may receive:

- read-only S3 access to exact model/adapter prefixes;
- required KMS decrypt;
- ECR pull;
- one internal secret read;
- CloudWatch write;
- SSM managed-instance permissions.

It does not receive Training queue access, RDS access or adapter write/delete permissions.

## 11. AMI and Release

Packer builds a Working AMI from an AWS Base GPU DLAMI. The host layer contains:

- GPU driver/CUDA host runtime.
- Docker and NVIDIA Container Toolkit.
- SSM/CloudWatch agents.
- systemd units and bootstrap logic.

Application code and dependencies live in immutable ECR images.

Release flow:

```text
tests -> image build/push -> Packer build -> temporary GPU smoke
-> approval -> deploy or replace the single Working EC2
-> update private DNS/runtime configuration -> post-deploy smoke
```

The Version 0 provisioning and configuration-injection implementation is deferred. Its deployment
must still preserve the private-subnet, Security Group, IAM and private-DNS boundaries in this
document. Version 1 introduces Launch Template, ASG, Target Group and internal ALB resources only
after the atomic per-request adapter contract in Section 6.1 is implemented and verified.

## 12. Health and Failure Behavior

`/health/live` verifies Manager process health.

`/health/ready` verifies:

- Manager initialization.
- vLLM process reachable.
- correct base model manifest loaded.
- local cache writable and below fatal disk threshold.

On CUDA OOM or unrecoverable runtime failure, readiness fails before systemd restarts the service.

| Failure | Required behavior |
|---|---|
| S3 transient failure | explicit retryable error; no vLLM load |
| Checksum failure | remove staging, reject artifact, alert |
| Base revision mismatch | permanent compatibility error |
| Concurrent same adapter load | one download/load; waiters share result |
| Corrupt cache | remove only corrupt artifact and rebuild |
| Manager restart while vLLM survives | unload dynamic adapters not represented by the new empty registry before becoming ready |
| Restart between load and chat | explicit failure; never generate with the base model |
| Instance replacement | planned Version 0 downtime, DNS update, then cache repopulation |

## 13. Observability

Metrics:

- service readiness and systemd/container restart count;
- request/in-flight/rejection rate;
- TTFT and total latency;
- input/output token counts;
- adapter cache hit rate;
- adapter download/load latency and failures;
- GPU/CPU/RAM/disk;
- container restart and CUDA OOM.

Logs include IDs, artifact version, timings and status, but never full prompts, responses, secrets or
raw user files.

Adapter Manager emits one-line `working-event-v1` JSON to stdout after initialization, LoRA
load/unload and inference completion. Its fixed allowlist includes the current loaded-LoRA count,
artifact identity, cache result, completion-token count, monotonic duration, TTFT and output
tokens/second. Token rate is emitted only when vLLM supplies `usage.completion_tokens`; response
bytes or text length are never used as a token estimate. Streaming requests set
`stream_options.include_usage=true`, but absence of the final usage chunk is represented by
omitting token/rate fields.

On the one-GPU candidate host, Adapter Manager samples aggregate physical used/total GPU memory
through a fixed-path, no-shell `nvidia-smi` invocation with a bounded timeout. Probe absence or
failure produces `gpuAvailable=false` and never fails a load or generation. The same loaded-LoRA,
generation and GPU values are exposed as fixed-schema Prometheus metrics. CloudWatch Agent may
collect stdout and `/metrics`; the Working role remains read-only for adapter S3 and does not
receive an S3 log-write permission.

## 14. Verification

### 14.1 Version 0 Acceptance

- W0 model, artifact, READY and OpenAPI contracts pass the local contract validator and negative
  tests;
- two users concurrently use distinct LoRAs without cross-use;
- unauthorized bucket/prefix is rejected;
- wrong base revision/rank is rejected;
- same adapter concurrent load is single-flight;
- cache eviction respects in-flight references;
- instance restart recovers automatically;
- deployment contains exactly one private Working EC2 and no enabled ALB/ASG resources;
- Backend and Working use private subnets in the same VPC;
- Backend resolves the private DNS name and reaches Adapter Manager but cannot reach native vLLM;
- required S3 and service addresses are supplied through the runtime environment contract;
- configured bucket/prefix validation rejects request-supplied alternatives;
- a restart between load and chat returns an explicit failure without base-model fallback;
- a real target GPU loads the pinned base model and a compatible adapter and completes one request.

### 14.2 Version 1 Production Gate

Before enabling Version 1 or more than one Working instance, additionally verify:

- `chat/completions` performs local idempotent `ensureLoaded()` from a stable adapter descriptor;
- two requests in one conversation may hit different instances without changing correctness;
- concurrent cold loads are single-flight on each instance;
- ALB health checks and ASG rolling updates keep capacity healthy.
- the target GPU benchmark establishes production capacity and cost.

## 15. Delivery Milestones

| Milestone | Outcome |
|---|---|
| W0 | Freeze model/artifact/Backend contracts |
| W1 | Adapter Manager local implementation |
| W2 | vLLM + real test LoRA single-GPU smoke |
| W3 | Working AMI, one private EC2 and private DNS Version 0 deployment |
| W4 | Multi-user isolation and benchmark |
| W5 | Version 1 atomic adapter contract, internal ALB/ASG deployment and runbook |

Milestone status and dates are recorded only in the dev doc.

## 16. Open Decisions

1. Maximum supported LoRA rank.
2. Context/output limits.
3. Initial production SLO and quotas.
4. Base model cache strategy.
5. Streaming response requirements beyond the frozen W0 pass-through field.
6. Final private DNS name and TLS certificate mechanism for environments carrying real data.
7. Version 0 deployment/configuration injection mechanism — deferred from the current scope.

## 17. Decision Log

### 2026-07-22 — Add an Adapter Manager in front of vLLM

- Decision: do not expose native dynamic LoRA administration directly.
- Reason: current Backend stores S3 URIs while vLLM loads local paths; validation, authorization,
  caching and concurrency control require a trusted boundary.
- Consequence: Backend can keep its current request sequence while GPU nodes safely materialize
  adapters.

### 2026-07-23 — Use one private Working EC2 without ALB for Version 0

- Decision: deploy exactly one Working EC2 in a private subnet behind Route 53 private DNS; do not
  enable a Working ALB or ASG in Version 0.
- Reason: the first version is an integration test for vLLM, LoRA materialization, AMI delivery and
  Backend connectivity. High availability and horizontal scaling would add routing behavior before
  the core path is verified.
- Consequence: the current two-request Backend sequence is valid because both requests reach the
  same node. Deployment and instance failure cause downtime. Backend only needs private-DNS/API-key
  configuration, appropriate load timeout handling and explicit error handling; no schema or
  public API change is required.
- Scale-up gate: before enabling Version 1, an ALB, an ASG or a second instance, make generation
  atomically call local `ensureLoaded()` using an exact adapter identity. ALB stickiness may improve
  cache hits but must never provide correctness.

### 2026-07-23 — Keep runtime addresses behind stable environment names

- Decision: keep the Backend Working URL, S3 bucket/prefix, model manifest URI and runtime-secret
  identifiers behind stable environment-variable names.
- Reason: dev, staging and prod use different AWS resource values, and neither application code nor
  immutable images should contain environment-specific addresses.
- Consequence: Version 0 and Version 1 keep the same configuration names while deployment supplies
  different values. The concrete injection mechanism, including any later Terraform integration,
  is deferred and must not put secret values in state, AMIs, images, source or logs.

### 2026-07-22 — Keep one base model per engine

- Decision: route future base models to separate deployments.
- Reason: LoRA compatibility is tied to an exact base revision.
- Consequence: model selection becomes a deployment-routing concern, not a dynamic adapter trick.

### 2026-07-23 — Freeze the W0 model and adapter publication contracts

- Decision: pin model and tokenizer to
  `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28`; identify an
  adapter with the SHA-256 of its exact manifest bytes and publish a JSON `READY` marker last.
- Reason: Training and Working need one immutable compatibility identity, and a commit marker must
  prove that all referenced files and checksums were committed before load.
- Consequence: a base-model, tokenizer or chat-template change requires a new reviewed model
  manifest and retrained adapters. Published adapter prefixes cannot be overwritten.

### 2026-07-23 — Freeze the Version 0 Backend interface

- Decision: retain the load-then-chat route sequence, add exact adapter identity to the load
  request and use the derived machine LoRA name as the chat `model`.
- Reason: Version 0 must remain Backend-compatible while preventing display-name authorization,
  stale artifact reuse and base-model fallback.
- Consequence: the OpenAPI contract and examples under `contracts/w0/` are the implementation
  source of truth for W1.

### 2026-07-23 — Keep transport scheme configurable

- Decision: permit explicitly approved private HTTP for non-sensitive Version 0 development with
  no reusable bearer secret; require HTTPS or another reviewed encrypted transport for real user
  data.
- Reason: private subnet and Security Group boundaries make HTTP useful for early integration, but
  the application must not assume every future network path supplies equivalent encryption and
  peer authentication.
- Consequence: W0 is not blocked on certificate delivery. W3 must verify the selected transport,
  authentication and certificate mechanism before real data is used.

### 2026-07-23 — Make W1 safety limits explicit and keep one Manager process

- Decision: require explicit W1 runtime inputs for authentication mode, frozen-contract location,
  cache location, LoRA rank, artifact/cache bytes, output bound, concurrency, queue depth, timeouts
  and fatal disk space; run one async Adapter Manager process per Working instance.
- Reason: unmeasured capacity values cannot become production defaults, and the Version 0 registry,
  single-flight locks and in-flight leases must share one correctness state.
- Consequence: deployment must provide every safety value and configure `workers=1`. W2/W4
  measurements may change values without changing names. A future multi-process implementation
  would require an explicit shared coordination design; adding more Working instances still
  requires the Version 1 atomic per-request adapter contract. On Manager startup, dynamic adapters
  left in a surviving vLLM process are unloaded before readiness because the new process has no
  trusted registry entry or in-flight reference state for them.

### 2026-07-23 — Treat one immutable directory as the adapter artifact

- Decision: Backend supplies one canonical version-directory URI plus `artifactVersion` and the
  exact-manifest-byte `artifactSha256`; Adapter Manager reconstructs that whole directory locally
  and gives vLLM only the local directory path.
- Reason: PEFT/vLLM adapters require coordinated config and weight files, while a single DB URI
  remains sufficient when it identifies their immutable directory and verified manifest.
- Consequence: Working requires config, safetensors, metrics, manifest and `READY`; it does not
  accept a file URI or delete S3. Backend deletion removes the exact remote version prefix, while
  local cache lifetime remains a non-authoritative performance concern.

### 2026-07-27 — Observe physical GPU memory, mounted LoRAs and measured output rate

- Decision: add privacy-bounded stdout events and Prometheus gauges/counters around initialization,
  load/unload and inference, with a best-effort fixed-path `nvidia-smi` sampler.
- Reason: the target-GPU development smoke needs visible memory pressure, adapter residency and
  generation throughput without logging prompts or responses or expanding Working S3 authority.
- Consequence: completion-token rate is reported only from vLLM usage, GPU sampling failure is
  explicit and non-authoritative, and W2 must verify the actual `nvidia-smi` mount plus vLLM
  streaming usage behavior on AWS.
