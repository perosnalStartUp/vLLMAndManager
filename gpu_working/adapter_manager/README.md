# Working Adapter Manager

This directory contains the W1 local implementation of the private service between Backend and
vLLM. It consumes the shared frozen W0 contracts under `contracts/w0/`; it does not redefine those
contracts.

## W1 stages

| Stage | Scope |
|---|---|
| W1-A | Package, runtime configuration, W0 API models and stable errors |
| W1-B | S3 artifact validation, safetensors checks and atomic cache publication |
| W1-C | Single-flight loading, full-hash registry, in-flight leases, unload and LRU protection |
| W1-D | vLLM load/chat/stream proxy, auth, health, admission control and metrics |
| W1-E | Local contract/failure verification and development-record closure |

Real target-GPU loading is W2. AMIs, AWS networking and the one-node deployment are W3.

## Security invariants

- Backend addresses Adapter Manager, never native vLLM.
- Request-provided S3 locations must exactly match the configured bucket and canonical prefix.
- `READY`, the exact manifest bytes, file sizes and SHA-256 checksums are validated before load.
- Base model, tokenizer, chat-template identity and LoRA rank must match the Working deployment.
- Only the three frozen artifact payload filenames are downloaded.
- Downloads enter a random staging directory and become cache-visible through one atomic rename.
- Adapter names bind `loraId` to the full artifact hash; a twelve-character name collision is
  rejected using the stored full hash.
- Unload and eviction are blocked while generation holds an in-flight lease.
- Chat rejects absent or restarted adapter state and never substitutes the base model.
- Prompts, responses, secret values and raw files are not added to ordinary logs or metric labels.

## Development telemetry

Adapter Manager emits allowlisted one-line JSON events to stdout after initialization, adapter
load/unload and inference completion. Each event includes the current loaded-LoRA count. When the
fixed-path `nvidia-smi` probe is available, it also includes aggregate physical GPU used/total
bytes; otherwise `gpuAvailable=false` is explicit and request correctness is unchanged.

Non-streaming output rate uses vLLM's `usage.completion_tokens` and monotonic duration. Streaming
requests ask vLLM to include its final usage chunk and report tokens/s only when that usage is
actually returned; response text length is never treated as a token count. `/metrics` exposes the
same fixed-schema LoRA, generation and GPU values for CloudWatch/Prometheus collection. Working
does not gain S3 write permission for logs.

## Required runtime configuration

All size, capacity and timeout values are required deployment inputs. This package intentionally
does not claim production defaults before W2/W4 measurement.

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

`WORKING_AUTH_MODE` is either:

- `private-http-no-secret`, where `WORKING_API_KEY_SECRET_ID` must be unset; or
- `https-bearer`, where the secret identifier must be a Secrets Manager or SSM parameter ARN and
  the ASGI request scheme must be HTTPS.

Secret values are resolved at runtime and are never accepted as environment configuration.

## Local verification

The repository's `appDev` environment currently contains the pinned development dependencies.

```text
conda run -n appDev ruff format --check gpu_working/adapter_manager
conda run -n appDev ruff check gpu_working/adapter_manager
PYTHONPATH=gpu_working/adapter_manager/src \
  conda run -n appDev mypy \
  --config-file gpu_working/adapter_manager/pyproject.toml \
  gpu_working/adapter_manager/src
PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=gpu_working/adapter_manager/src \
  conda run -n appDev pytest -q gpu_working/adapter_manager/tests
```

The tests are unit, contract and local integration evidence using filesystem and in-process
S3/vLLM fakes. They are not AWS integration, GPU smoke, benchmark or production verification.
