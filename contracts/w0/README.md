# W0 Frozen Contracts

This root-level directory is the executable shared contract package created for Working milestone
W0. It freezes the model identity, adapter publication format and
Backend-to-Adapter-Manager interface for both Working and Training consumers. It does not contain an
Adapter Manager runtime, create an AMI or change AWS resources.

## Frozen Model

| Field | Value |
|---|---|
| `modelId` | `qwen-7b` |
| Model/tokenizer repository | `Qwen/Qwen2.5-7B-Instruct` |
| Model/tokenizer revision | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Chat-template SHA-256 | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |

The revision was read from the official Hugging Face model API on 2026-07-23. The chat-template
hash is SHA-256 over the UTF-8 bytes of the JSON-decoded `chat_template` string in
`tokenizer_config.json` at that revision. Whitespace and line endings inside the decoded string are
significant.

Training and Working must consume the same `model-manifest.json`. A different model or tokenizer
revision requires a new reviewed manifest and newly trained adapters.

## Adapter Publication

Training publishes an adapter into an immutable prefix:

```text
adapters/<userId>/<jobId>/<artifactVersion>/
  adapter_config.json
  adapter_model.safetensors
  artifact_manifest.json
  eval_metrics.json
  READY
```

Publication rules:

1. Upload the three files referenced by `artifact_manifest.json`.
2. Upload the final `artifact_manifest.json` bytes.
3. Calculate SHA-256 over those exact manifest bytes.
4. Write the `READY` JSON document last with that manifest hash.
5. Never mutate a prefix after `READY` is visible.

The READY manifest hash is the `artifactSha256` used by the load contract and cache identity.
Working rejects missing, malformed, incompatible or checksum-mismatched artifacts.

## Version 0 Backend Contract

The exact interface is in `working-api.openapi.json`.

- Backend keeps the two-request sequence: load, then chat.
- `lora_path` is an S3 prefix, never an arbitrary local path or HTTP URL.
- Adapter Manager accepts the URI only when its bucket and prefix match trusted runtime
  configuration.
- `lora_name` is the machine identifier
  `lora-<loraId>-<first-12-characters-of-artifactSha256>`.
- Chat uses that machine identifier as `model`.
- Missing or failed adapter state returns an explicit error; base-model fallback is forbidden.

Stable error mapping:

| Error code | HTTP status | Retryable |
|---|---:|---|
| `AUTHENTICATION_REQUIRED` | 401 | no |
| `INVALID_REQUEST` | 400 | no |
| `ADAPTER_SOURCE_FORBIDDEN` | 403 | no |
| `ADAPTER_NOT_READY` | 409 | yes |
| `ADAPTER_NOT_LOADED` | 409 | yes after an explicit load |
| `ADAPTER_IN_USE` | 409 | yes after in-flight requests drain |
| `ARTIFACT_INCOMPATIBLE` | 422 | no |
| `ARTIFACT_CORRUPT` | 422 | no |
| `ADAPTER_LOAD_FAILED` | 503 | yes only when the cause is transient |
| `SATURATED` | 429 | yes |
| `VLLM_UNAVAILABLE` | 503 | yes |
| `INTERNAL_ERROR` | 500 | no unless the response explicitly says otherwise |

## HTTP and TLS

`VLLM_BASE_URL` owns the scheme; source code, images and AMIs do not hard-code HTTP or HTTPS.

- Private HTTP is permitted only for an explicitly approved, non-sensitive Version 0 development
  deployment. It must use direct same-VPC routing, Security Group ingress from Backend only and no
  reusable bearer secret.
- Real user data uses HTTPS or another reviewed end-to-end encrypted transport.
- When bearer authentication is enabled, HTTPS is required.
- The final private DNS name and certificate/injection mechanism are W3 deployment decisions, not
  W0 contract blockers.

## Fixtures

Files under `examples/` contain synthetic UUIDs, zero-like AWS identifiers, digests and checksums.
They are contract fixtures only. They do not identify a real commit, image, AMI, dataset or
adapter, and they must never be deployed.

## Validation

Run:

```text
python3 contracts/w0/validate_contracts.py
python3 -m unittest discover -s contracts/w0/tests -v
```

The validator uses only the Python standard library. It checks the JSON schemas and OpenAPI
document are parseable, validates cross-document model and artifact invariants, verifies the READY
hash and enforces the configured S3 prefix and runtime LoRA name.
