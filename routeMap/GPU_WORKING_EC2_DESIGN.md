# GPU Working EC2 Design

> Status: Proposed — Test V1 topology selected
> Initial design date: 2026-07-22  
> Runtime: vLLM + pinned Qwen 7B + per-request LoRA  
> Progress record: `GPU_WORKING_EC2_DEV_DOC.md`

## 1. Purpose

Provide private AWS-hosted online inference for multiple users. Every request uses one fixed base
model deployment and may select a different user-owned LoRA without starting one model process per
user.

Test V1 deliberately uses one private Working EC2 without an ALB or ASG. It validates the runtime,
LoRA loading contract and AWS integration before adding horizontal scaling.

This document records intended architecture. Completed work, test outcomes, dates, branches and PRs
belong in `GPU_WORKING_EC2_DEV_DOC.md`.

## 2. Goals

- Serve one immutable Qwen 7B base model revision with vLLM.
- Load and select multiple compatible LoRA adapters per request.
- Preserve the current Backend vLLM-compatible call sequence.
- Materialize S3 adapter artifacts safely to local vLLM paths.
- Isolate users through Backend authorization and GPU-side artifact validation.
- Prove the end-to-end path on one Terraform-managed private EC2 before adding a load balancer or
  horizontal scaling.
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
    Client["Client"] --> Backend["Backend"]
    Backend --> DNS["Route 53 private DNS"]
    DNS --> Manager["LoRA Adapter Manager on one private EC2"]
    Manager -->|"GetObject"| S3["S3 adapter artifacts"]
    Manager --> Cache["Encrypted EBS cache"]
    Manager -->|"validated local path"| VLLM["vLLM + pinned base model"]
    Manager --> Metrics["CloudWatch"]
    VLLM --> Metrics
```

The single Test V1 Working instance runs:

1. Adapter Manager container.
2. vLLM container.
3. CloudWatch Agent.
4. SSM Agent.

Backend reaches only Adapter Manager through a stable Route 53 private DNS name. vLLM listens on a
local/container-private port and is never addressed directly by Backend.

### 4.1 Test V1 Deployment Boundary

Test V1 has these explicit constraints:

- exactly one Terraform-managed `aws_instance` in a private subnet;
- no ALB, Target Group, Launch Template or Working ASG;
- no public IP and no SSH;
- a Route 53 private hosted-zone record, for example `gpu-working.dev.internal`, pointing to the
  instance private IP;
- Security Group ingress to Adapter Manager only from the Backend Security Group;
- SSM for operational access;
- planned downtime during AMI replacement is acceptable for this test version.

The private DNS record prevents Backend configuration from depending on a raw private IP.
Terraform replaces the instance, updates the record and then runs a smoke test. This is not a
high-availability topology.

If Test V1 uses plain HTTP inside the VPC, it must use only approved non-sensitive test data.
Direct TLS on Adapter Manager, or an internal TLS-terminating load balancer, is required before
sending real user prompts unless the security review explicitly approves another encrypted path.

## 5. Base Model

[ASSUMPTION] Initial candidate:

```text
Qwen/Qwen2.5-7B-Instruct
```

Before implementation, freeze:

```yaml
modelRepo: <repo>
modelRevision: <immutable SHA>
tokenizerRevision: <immutable SHA>
chatTemplateSha256: <checksum>
```

The same manifest is consumed by Training.

If another base model is added later, create a separate deployment/ASG/Target Group and route by
`modelId`.

## 6. Adapter Manager Responsibilities

### 6.1 Compatible Interfaces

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

For Test V1 the current Backend sequence remains supported:

```text
POST /v1/load_lora_adapter
POST /v1/chat/completions
```

`load_lora_adapter` is a required correctness step in Test V1, not merely pre-warming. Backend must
call it immediately before each generation and send both calls to the same private DNS base URL.
Because that name resolves to exactly one instance, the two requests reach the same Adapter
Manager. If the instance or vLLM restarts between the calls, `chat/completions` must return an
explicit adapter-not-loaded/load failure and must never fall back to the base model.

This two-request guarantee is valid only while the service has exactly one instance. Before
introducing an ALB, ASG or any second Working target, `chat/completions` must carry a stable adapter
descriptor and execute an idempotent local `ensureLoaded()` before invoking vLLM. At that point
`load_lora_adapter` becomes optional pre-warming only.

### 6.2 Load Sequence

1. Authenticate the Backend request.
2. Validate configured bucket and key prefix.
3. Resolve `(loraId, artifactVersion, artifactSha256)`.
4. Acquire a per-artifact single-flight lock.
5. Reuse a complete local cache entry if its checksum is valid.
6. Otherwise download into a random staging directory.
7. Validate file allowlist, sizes, manifest and SHA-256.
8. Validate base model/tokenizer/chat-template compatibility and LoRA rank.
9. Atomically rename staging into the final cache path.
10. Call vLLM runtime load with the local absolute path.
11. Return success only after vLLM accepts the adapter.

Recommended machine name:

```text
lora-<loraUuid>-<artifactSha256Prefix>
```

### 6.3 Local Layout

```text
/var/lib/personal-lora/
  model/model-manifest.json
  adapters/<loraId>/<artifactSha256>/
  staging/<randomId>/
```

Adapter eviction uses LRU plus in-flight reference counts. Never unload or delete an adapter used by
an active request.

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

No Backend schema or public API change is required for Test V1. Backend integration work is limited
to:

1. set `VLLM_BASE_URL` to the Adapter Manager private DNS name, never to native vLLM;
2. configure the internal API key;
3. keep the existing load-then-chat sequence and never silently retry with the base model;
4. allow a separate/longer cold-adapter-load timeout if measured S3 materialization exceeds the
   current generation timeout;
5. add a contract test for load success, load failure, restart-between-calls and chat failure.

ALB cookies or session stickiness are neither required nor used in Test V1.

Backpressure includes:

- global in-flight limit;
- adapter-load concurrency limit;
- bounded waiting queue;
- download/load/first-token/total timeouts;
- explicit `429`/`503` on saturation;
- cancellation after client disconnect where supported.

No capacity value is final until benchmarked.

## 8. vLLM Configuration

Required capabilities:

```text
--enable-lora
--max-loras <benchmarked>
--max-cpu-loras <not less than max-loras>
--max-lora-rank <shared training limit>
--gpu-memory-utilization <benchmarked>
--served-model-name <pinned deployment name>
```

Also:

- use an internal API key read at boot;
- bound context and output tokens;
- disable full request content logging;
- pin the container digest;
- mount model weights read-only.

`max-loras` is the maximum number of LoRAs in one batch, not a claim about total users.

## 9. AWS Infrastructure

### 9.1 Network

- One private subnet selected explicitly for Test V1.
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

Test V1 provisions exactly one selected shape. Terraform replacement may cause planned downtime;
automatic scale-out and failover are intentionally deferred.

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
tests -> image build/push -> Packer build -> temporary GPU smoke -> Terraform plan
-> approval -> replace the single Working EC2 -> update private DNS -> post-deploy smoke
```

Terraform owns the Test V1 instance, Security Group, IAM profile and private DNS record. A later
multi-instance release will introduce Launch Template, ASG, Target Group and ALB resources only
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
| Restart between load and chat | explicit failure; never generate with the base model |
| Instance replacement | planned Test V1 downtime, DNS update, then cache repopulation |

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

## 14. Verification

Required before production:

- two users concurrently use distinct LoRAs without cross-use;
- unauthorized bucket/prefix is rejected;
- wrong base revision/rank is rejected;
- same adapter concurrent load is single-flight;
- cache eviction respects in-flight references;
- instance restart recovers automatically;
- Terraform plan contains exactly one private Working EC2 and no ALB/ASG resources;
- Backend resolves the private DNS name and reaches Adapter Manager but cannot reach native vLLM;
- a restart between load and chat returns an explicit failure without base-model fallback;
- target GPU benchmark establishes capacity and cost.

Before enabling more than one Working instance, additionally verify:

- `chat/completions` performs local idempotent `ensureLoaded()` from a stable adapter descriptor;
- two requests in one conversation may hit different instances without changing correctness;
- concurrent cold loads are single-flight on each instance;
- ALB health checks and ASG rolling updates keep capacity healthy.

## 15. Delivery Milestones

| Milestone | Outcome |
|---|---|
| W0 | Freeze model/artifact/Backend contracts |
| W1 | Adapter Manager local implementation |
| W2 | vLLM + real test LoRA single-GPU smoke |
| W3 | Working AMI, one private EC2 and private DNS Test V1 deployment |
| W4 | Multi-user isolation and benchmark |
| W5 | Atomic adapter contract, ALB/ASG production deployment and runbook |

Milestone status and dates are recorded only in the dev doc.

## 16. Open Decisions

1. Exact Qwen repo and immutable revision.
2. Maximum supported LoRA rank.
3. Context/output limits.
4. Initial production SLO and quotas.
5. Base model cache strategy.
6. Streaming response requirements.
7. Final private DNS name and Test V1 transport-encryption policy.

## 17. Decision Log

### 2026-07-22 — Add an Adapter Manager in front of vLLM

- Decision: do not expose native dynamic LoRA administration directly.
- Reason: current Backend stores S3 URIs while vLLM loads local paths; validation, authorization,
  caching and concurrency control require a trusted boundary.
- Consequence: Backend can keep its current request sequence while GPU nodes safely materialize
  adapters.

### 2026-07-23 — Use one private Working EC2 without ALB for Test V1

- Decision: deploy exactly one private Terraform-managed Working EC2 behind Route 53 private DNS;
  do not create a Working ALB or ASG in Test V1.
- Reason: the first version is an integration test for vLLM, LoRA materialization, AMI delivery and
  Backend connectivity. High availability and horizontal scaling would add routing behavior before
  the core path is verified.
- Consequence: the current two-request Backend sequence is valid because both requests reach the
  same node. Deployment and instance failure cause downtime. Backend only needs private-DNS/API-key
  configuration, appropriate load timeout handling and explicit error handling; no schema or
  public API change is required.
- Scale-up gate: before adding an ALB, ASG or second instance, make generation atomically call
  local `ensureLoaded()` using an exact adapter identity. ALB stickiness may improve cache hits but
  must never provide correctness.

### 2026-07-22 — Keep one base model per engine

- Decision: route future base models to separate deployments.
- Reason: LoRA compatibility is tied to an exact base revision.
- Consequence: model selection becomes a deployment-routing concern, not a dynamic adapter trick.
