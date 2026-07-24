# GPU EC2 Development Restrictions

Read `../../LIMITS.md` first. That file defines hard boundaries; this file defines the required
implementation behavior.

## 1. Scope Routing

| Changed area | Required design/dev documents |
|---|---|
| vLLM, Adapter Manager, inference ASG/ALB, Working AMI | Working |
| Dataset Builder, trainer, SQS worker, Training ASG, Training AMI | Training |
| Model manifest, artifact schema, shared IAM/network/Terraform/workflow | Both |

When a file is shared but only one runtime behavior changes, update the affected service dev doc
and explain why the other is unaffected.

## 2. Working EC2 Restrictions

- Put an Adapter Manager between Backend and vLLM. In Version 1, the internal ALB targets only the
  Adapter Manager.
- Bind vLLM administration to a private local/container network.
- Accept only configured S3 bucket/prefix combinations.
- Download to staging, validate manifest and checksums, then atomically publish to local cache.
- Validate `modelId`, model repo/revision, tokenizer revision, artifact version and LoRA rank before
  load.
- Coalesce concurrent loads for the same `(loraId, artifactSha256)`.
- Use a stable machine identifier such as `lora-<uuid>-<artifactHashPrefix>`, not a display name.
- Prevent eviction/unload while an adapter has in-flight requests.
- Return an explicit failure if a requested adapter cannot load; do not silently remove the LoRA.
- Keep prompts/responses out of ordinary logs.
- Benchmark before selecting vLLM memory utilization, `max-loras`, context length or concurrency.
- Treat local EBS as disposable cache; S3 is the artifact source of truth.
- In Version 0, use readiness for deployment verification and to stop Backend from sending new
  requests to an unready single node. In Version 1, use the same readiness signal to remove
  unhealthy/OOM targets from the internal ALB before they accept new requests.

## 3. Training EC2 Restrictions

- Validate the raw SQS envelope against `contracts/t0/training-job.schema.json`, including its byte
  limit, exact fields, version, configured bucket and cross-field paths, before taking job
  ownership or starting dataset/GPU work.
- Treat Markdown as source material, not automatically as a final SFT dataset.
- Freeze and retain `processed.jsonl` plus a dataset manifest before training.
- Validate `raw.jsonl`, `processed.jsonl` and `dataset_manifest.json` against the T0-02 contracts
  under `contracts/t0/`, including exact-byte hashes, lineage identities, bounded records/lines and
  non-empty source-disjoint train/eval splits, before training.
- Use assistant/completion-only loss for neutral-input → target-style-output pairs when supported.
- Validate dataset lineage, deduplication, token lengths and train/eval separation.
- Receive at most one job per single-GPU MVP worker.
- Acquire idempotency by `jobId` and canonical output prefix.
- Enable ASG scale-in protection immediately after accepting a valid job.
- Start and maintain SQS visibility heartbeat while the job is owned.
- Write checkpoints periodically and on termination/cancellation when safe.
- Publish artifacts through staging and write `READY` last.
- Treat `adapterOutputPrefix` as a job parent. Publish only beneath its selected immutable
  `artifactVersion` child and callback the exact child URI, version and manifest-byte SHA-256.
- Export with PEFT safe serialization and fail unless both `adapter_config.json` and
  `adapter_model.safetensors` are present and covered by the manifest.
- Validate T0-03 callback/control bodies and cross-field state rules before sending or acting.
  Persist `callbackId` plus exact body bytes, reuse both on retry and reject callback-ID reuse with
  different bytes or a conflicting terminal transition.
- Treat the Backend control response as authoritative and fail closed on missing, malformed,
  backward, ambiguous or cancel-reversing revisions. Never publish success after a valid cancel
  action.
- Send the terminal Backend callback before deleting the SQS message.
- Clear scale-in protection only after the message is resolved safely.
- Poll the frozen worker-visible control endpoint during visibility/checkpoint heartbeat; a
  database-only cancel flag is insufficient.
- Start with On-Demand. Add Spot only after interruption/resume tests pass.
- Do not connect a Training worker directly to RDS.

## 4. Shared Artifact Restrictions

The frozen W0 v1 contract sources are:

- `contracts/w0/model-manifest.schema.json`;
- `contracts/w0/artifact-manifest.schema.json`;
- `contracts/w0/ready-marker.schema.json`.

Each adapter manifest includes:

- `jobId`, `userId`, `loraId`, `modelId`.
- Base model repo/revision.
- Tokenizer revision and chat-template checksum.
- Dataset URI and checksum.
- Training code commit and container digest.
- AMI ID.
- Dependency versions and training profile.
- LoRA rank/alpha/dropout/target modules.
- File sizes and SHA-256 checksums.
- Evaluation summary and creation timestamp.

`READY` is a JSON commit marker written last. Its `artifactManifestSha256` is calculated over the
exact published `artifact_manifest.json` bytes and becomes the load/cache `artifactSha256`.
Published prefixes are immutable after `READY` is visible.

Working must reject an artifact with missing or incompatible required fields.

One canonical URI names the complete adapter directory. Working downloads the manifest-allowlisted
directory and gives vLLM a local directory path; neither GPU service invents separate database
paths for JSON and safetensors. Working has no S3 delete permission. Backend adapter cleanup may
delete only the validated exact version prefix and must never delete a durable dataset prefix.

## 5. Terraform Restrictions

- Keep Working and Training resources in one root module/state unless the user changes this
  architecture explicitly.
- Split logical resources into readable `.tf` files.
- Require explicit environment inputs.
- Use remote encrypted state and locking in deployed environments.
- Do not put secret values in variables/state.
- Use least-privilege IAM with resource/prefix conditions.
- Model Training scale-from-zero and division-by-zero behavior explicitly.
- Protect active training nodes from normal scale-in.
- Do not force-refresh protected Training nodes during an AMI rollout.
- Use instance refresh and health gates for Working rollouts.
- Inspect a plan before apply; never infer permission to apply from a request to review or write
  Terraform.

## 6. Packer and Workflow Restrictions

- Build separate Working and Training AMIs.
- Use GitHub OIDC and separate build/deploy roles.
- Keep application dependencies in pinned containers where possible.
- Keep secrets and user data out of AMIs.
- Record source AMI, Packer template commit, application image digest and output AMI ID.
- Validate on pull requests; build/release through explicit release/manual policy.
- Use a temporary, isolated AWS environment for GPU smoke tests.
- Terraform deploys an approved AMI ID; Packer does not edit ASGs.

## 7. Test Classification

Label evidence accurately:

| Label | Meaning |
|---|---|
| Static | format, lint, type, policy or schema checks |
| Unit | isolated code behavior |
| Contract | Backend/GPU payload and error compatibility |
| Local integration | containers/fakes without real AWS GPU |
| AWS integration | real SQS/S3/ASG/IAM behavior |
| GPU smoke | real target GPU loads model/adapter and completes a small request/job |
| Benchmark | controlled repeatable performance run |
| Production verification | checks against the deployed production environment |

One level does not imply another.

## 8. Development Documentation Restrictions

- Update dev docs in the same change as implementation.
- Record actual timestamps with timezone.
- Record branch and commit from Git; do not copy stale values.
- Discover PR details through an available GitHub source; otherwise record `N/A`.
- Link or name changed files and generated artifacts.
- Record failures and negative results because they affect the next task.
- Keep user data and secrets out of documentation.
- Use design docs for intended architecture and dev docs for observed history.
