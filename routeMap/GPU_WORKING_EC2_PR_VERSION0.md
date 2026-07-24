# GPU Working EC2 Version 0 PR Roadmap

> This file is a planning document for small, reviewable pull requests.
> It does not claim that any pull request, branch, deployment or AWS resource exists.
> Actual implementation evidence remains in `GPU_WORKING_EC2_DEV_DOC.md`.

## 1. Version 0 Boundary

This roadmap covers only the Version 0 Working deployment:

- one GPU Working EC2 instance in a private subnet;
- Backend-to-Working communication through the private HTTP API;
- one Adapter Manager process and one vLLM engine on the same host;
- one stable private service address supplied through environment variables;
- no ALB, ASG, cross-node adapter routing or Terraform implementation;
- no Version 1 production work.

Terraform is intentionally deferred. Runtime code may define required environment-variable,
network, IAM and service-discovery inputs, but these PRs do not provision them.

## 2. Factual Starting Point

| Area | Current fact |
|---|---|
| W0 contracts | Locally verified in commit `bb5827f`; no PR was created |
| W1 Adapter Manager | Locally verified in commit `ba07cb2`; no PR was created |
| W2 real vLLM/GPU smoke | Not started |
| W3 Version 0 host/AMI/private-EC2 validation | Not started |
| W4 isolation/capacity verification | Not started |
| Actual PRs represented by this file | N/A — not created |

W0 and W1 are historical implementation baselines, not proposed PRs. They must not be recreated
only to make the history look like a PR workflow.

## 3. Rules for Every Proposed PR

Every PR below must:

- stay within one reviewable concern and avoid unrelated refactors;
- add or update automated tests for behavior changed by the PR;
- pin external model, image and dependency inputs used by verification;
- avoid credentials, signed URLs, tokens and environment-specific secrets in Git;
- update `GPU_WORKING_EC2_DEV_DOC.md` with factual commands and outcomes;
- update `GPU_WORKING_EC2_DESIGN.md` only when an architecture or contract decision changes;
- report GPU/AWS checks as `not run` until they actually run;
- preserve the W0 contract tests and the existing W1 local test suite.

Suggested PR IDs are planning identifiers only. They are not GitHub PR numbers or branch names.

## 4. Proposed PR Order

| Order | Suggested ID | Deliverable | Depends on | Status |
|---:|---|---|---|---|
| 1 | W2-01 | Adapter Manager container packaging | verified W1 baseline | N/A — not created |
| 2 | W2-02 | Pinned vLLM runtime and local composition | W2-01 | N/A — not created |
| 3 | W2-03 | Real LoRA fixture and repeatable GPU smoke harness | W2-02 | N/A — not created |
| 4 | W2-04 | Target-GPU load/chat/unload evidence | W2-03 | N/A — not created |
| 5 | W3-01 | Host process supervision and startup ordering | W2-04 | N/A — not created |
| 6 | W3-02 | Reproducible Working AMI definition | W3-01 | N/A — not created |
| 7 | W3-03 | Private-subnet runtime configuration validation | W3-02 | N/A — not created |
| 8 | W3-04 | Backend-to-Working API integration harness | W3-03 | N/A — not created |
| 9 | W4-01 | Two-user/two-adapter isolation verification | W3-04 | N/A — not created |
| 10 | W4-02 | Cache, restart and dependency-failure drills | W4-01 | N/A — not created |
| 11 | W4-03 | Capacity benchmark tooling | W4-02 | N/A — not created |
| 12 | W4-04 | Version 0 benchmark execution and acceptance record | W4-03 | N/A — not created |

## 5. Detailed PR Slices

### W2-01 — Package the Adapter Manager Container

- Status: N/A — not created.
- Goal: turn the verified W1 Python service into a reproducible runtime image.
- In scope:
  - production container entrypoint and non-root runtime user;
  - pinned Python dependency installation;
  - health endpoint wiring and graceful shutdown;
  - image-level unit and contract test execution.
- Out of scope: vLLM, GPU execution, AMI creation and AWS deployment.
- Acceptance:
  - the image builds from a clean checkout;
  - W0 and W1 tests pass inside the image;
  - the service starts with fake S3/vLLM dependencies and shuts down cleanly.

### W2-02 — Pin vLLM Runtime and Local Composition

- Status: N/A — not created.
- Goal: define the exact vLLM image, model revision and Manager-to-vLLM connection used by
  Version 0.
- In scope:
  - pinned CUDA/vLLM image or package inputs;
  - vLLM startup arguments for the frozen Qwen base model;
  - local two-service composition and readiness ordering;
  - environment validation for internal URLs, ports and timeouts.
- Out of scope: target-GPU success claims and AWS deployment.
- Acceptance:
  - configuration fails fast when required values are missing;
  - local composition and static configuration checks are repeatable;
  - no mutable `latest` image or unpinned model revision is used.

### W2-03 — Add a Real LoRA Fixture and GPU Smoke Harness

- Status: N/A — not created.
- Goal: provide a deterministic command that exercises the real Manager/vLLM adapter lifecycle.
- In scope:
  - one manifest-valid, versioned LoRA test artifact;
  - fixture provenance and checksum verification;
  - smoke steps for load, chat, repeated load and unload;
  - explicit assertions that errors never fall back to the base model.
- Out of scope: claiming the harness passed on a GPU.
- Acceptance:
  - corrupt and incomplete artifacts fail before vLLM registration;
  - the harness emits machine-readable pass/fail evidence;
  - fixture license and source are recorded.

### W2-04 — Verify the Target-GPU Runtime

- Status: N/A — not created.
- Goal: run the W2 harness on the approved GPU instance and record reproducible evidence.
- In scope:
  - GPU/driver/CUDA/vLLM/model identity capture;
  - real load, chat, duplicate-load and unload execution;
  - restart and cold-cache rerun;
  - observed latency and GPU-memory measurements without setting a capacity target.
- Out of scope: production scaling and ALB behavior.
- Acceptance:
  - the pinned base model starts on the target GPU;
  - a real adapter produces a successful adapter-scoped response;
  - missing or invalid adapter requests fail explicitly;
  - exact commands and results are appended to the Working development record.

### W3-01 — Add Host Process Supervision

- Status: N/A — not created.
- Goal: make one EC2 host start, stop and recover the Manager and vLLM services predictably.
- In scope:
  - systemd units or an equivalent approved host supervisor;
  - vLLM-before-Manager readiness ordering;
  - bounded restart policy, log routing and shutdown behavior;
  - disk/cache directory ownership and startup validation.
- Out of scope: Packer, Terraform, ALB and ASG.
- Acceptance:
  - reboot recovery and deliberate process termination are tested;
  - the Manager does not report ready while vLLM is unavailable;
  - service configuration contains no secret material.

### W3-02 — Define the Reproducible Working AMI

- Status: N/A — not created.
- Goal: bake the verified host runtime into a versioned Working AMI definition.
- In scope:
  - pinned base AMI and package inputs;
  - NVIDIA/container runtime, service units and application images;
  - Packer validation plus an AMI smoke procedure;
  - release metadata needed to identify the build inputs.
- Out of scope: Terraform deployment or an unverified claim that an AMI was built.
- Acceptance:
  - Packer validation passes;
  - if an AMI build runs, its real ID, region and smoke result are recorded;
  - if no build runs, the development record says `not run`.

### W3-03 — Validate Private-Subnet Runtime Inputs

- Status: N/A — not created.
- Goal: prove the Version 0 process works with the addresses and permissions supplied by the
  deployment environment.
- In scope:
  - validation of private DNS/URL, S3 bucket/prefix, region and runtime limits from environment;
  - S3 read-only permission and exact-prefix behavior checks;
  - connectivity checks for Backend, S3 and required AWS endpoints;
  - rejection of public or malformed service configuration where the design requires private use.
- Out of scope: creating VPCs, subnets, security groups, DNS records or IAM resources.
- Acceptance:
  - a documented preflight reports each missing dependency clearly;
  - the EC2 runtime needs no hard-coded AWS address;
  - secrets are neither logged nor stored in the AMI.

### W3-04 — Add Backend-to-Working Integration Verification

- Status: N/A — not created.
- Goal: verify the two-request Version 0 contract through the private Working API.
- In scope:
  - Backend-compatible load and chat request fixtures;
  - request authentication and correlation-ID assertions;
  - streaming, timeout and error-mapping coverage;
  - same-node load-then-chat verification against the single service address.
- Out of scope: implementing the Backend repository or adding an ALB.
- Acceptance:
  - load success is required before chat is sent;
  - unknown, loading and failed adapters remain distinguishable;
  - connection loss and vLLM failure do not silently select the base model.

### W4-01 — Verify Multi-User Adapter Isolation

- Status: N/A — not created.
- Goal: demonstrate that concurrent users cannot cross-select adapters.
- In scope:
  - two-user/two-adapter concurrency scenarios;
  - adapter identity checks at authorization, Manager and vLLM boundaries;
  - repeated and interleaved streaming requests;
  - negative cases for unauthorized adapter IDs.
- Out of scope: multi-node routing or Version 1 atomic routing.
- Acceptance:
  - each response is attributable to the requested authorized adapter;
  - unauthorized and mismatched requests fail closed;
  - tests capture enough evidence to diagnose identity leakage.

### W4-02 — Exercise Cache, Restart and Dependency Failures

- Status: N/A — not created.
- Goal: verify predictable behavior under the main single-node failure modes.
- In scope:
  - cache hit, eviction, disk-pressure and corrupt-download cases;
  - Manager/vLLM restart and S3 unavailability;
  - deleted remote artifact behavior after local-cache eviction;
  - cleanup of partial downloads and stale local state.
- Out of scope: node replacement by ASG.
- Acceptance:
  - failures are explicit and bounded;
  - incomplete artifacts never become loadable;
  - restart does not invent adapter readiness.

### W4-03 — Add Capacity Benchmark Tooling

- Status: N/A — not created.
- Goal: create a repeatable benchmark without embedding a desired result.
- In scope:
  - configurable concurrency, prompt size, output size and adapter cardinality;
  - latency, throughput, error, GPU-memory and adapter-load measurements;
  - warm-cache and cold-cache scenarios;
  - machine-readable raw results plus a human summary.
- Out of scope: declaring Version 0 capacity before measurements exist.
- Acceptance:
  - the harness records exact model/image/GPU/config identities;
  - results distinguish load latency from chat latency;
  - failed requests are included rather than discarded.

### W4-04 — Run the Version 0 Acceptance Benchmark

- Status: N/A — not created.
- Goal: execute W4-03 on the approved target and make a factual Version 0 go/no-go decision.
- In scope:
  - execution of the agreed workload matrix;
  - comparison against explicitly approved acceptance thresholds;
  - bottleneck and operational-limit documentation;
  - final Version 0 runbook links and development-record evidence.
- Out of scope: Version 1 remediation, ALB or ASG implementation.
- Acceptance:
  - raw results and command inputs are retained;
  - pass/fail is based on approved thresholds, not hindsight;
  - unresolved limits are recorded as blockers rather than hidden.

## 6. External Backend Dependencies

These are required for end-to-end Version 0 verification but are not Working EC2 PRs in this
repository:

- Backend receives the private Working base URL through its environment;
- Backend sends load before chat and uses the same Version 0 service address;
- Backend authenticates internal requests and does not expose the Working API publicly;
- Backend maps Manager errors and streaming termination without falling back to the base model;
- Backend owns product authorization and durable adapter deletion.

Their actual repository, PR and verification status must remain `N/A — not created` until that work
is performed.

## 7. Version 0 Completion Gate

Version 0 is complete only when:

1. W2-01 through W4-04 are merged or explicitly waived with a recorded reason.
2. The real target-GPU load/chat path has passed.
3. The single private EC2 survives the documented reboot and dependency-failure drills.
4. Backend-to-Working load-then-chat behavior has passed through the private API.
5. Two-user/two-adapter isolation has passed.
6. Capacity results and operational limits are recorded.
7. `GPU_WORKING_EC2_DEV_DOC.md` contains the real commits, PRs, environments and test evidence.

