# Candidate Training Container

This directory is the T3-01 candidate runtime package. It is intentionally Linux amd64 and pins
the base-image platform digest plus every Python distribution hash. The image contains no AWS
credential, callback token, private data, model weights or deployment address.

Build from the repository root with an explicit source commit:

```text
docker build \
  --platform linux/amd64 \
  --build-arg TRAINING_CODE_COMMIT=<40-lowercase-hex-commit> \
  --file gpu_training/runtime/container/Dockerfile \
  --tag personal-lora-training-worker:candidate \
  .
```

The default command performs a package/platform check without requiring a GPU. Deployment
preflight is stricter:

```text
docker run --rm --gpus '"device=0"' \
  --env-file /run/personal-lora-training/runtime.env \
  --volume /var/lib/personal-lora-training/workspace:/var/lib/personal-lora-training/workspace \
  --volume /var/lib/personal-lora-training/model-cache:/var/lib/personal-lora-training/model-cache \
  <immutable-image-reference> runtime-preflight
```

`runtime-preflight` requires Linux amd64, the exact dependency set, exactly one CUDA GPU with BF16
support, existing non-symlink workspace/cache directories, explicit AWS/backend addresses and
real immutable provenance values. Passing package preflight is not a CUDA, Qwen, PEFT, vLLM, image
build, AMI or AWS-integration result.

The current Apple Silicon development machine has neither Docker/Podman nor an NVIDIA GPU, so an
actual image build and both preflight commands remain target-environment checks.
