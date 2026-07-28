#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  verify.sh build <image-tag> <40-character-source-commit>
  verify.sh gpu <image-reference@sha256:digest> <runtime-env-file> <workspace-dir> <model-cache-dir>

The build gate creates a real linux/amd64 image and starts it for package preflight.
The GPU gate pulls an immutable ECR image and starts it on one NVIDIA GPU for runtime preflight.
EOF
}

require_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "docker is required" >&2
    exit 127
  fi
}

repository_root() {
  cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd
}

build_and_smoke() {
  local image_tag="$1"
  local source_commit="$2"
  local root

  if [[ ! "${source_commit}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "source commit must be exactly 40 lowercase hexadecimal characters" >&2
    exit 2
  fi

  root="$(repository_root)"
  docker buildx build \
    --platform linux/amd64 \
    --build-arg "TRAINING_CODE_COMMIT=${source_commit}" \
    --file "${root}/gpu_training/runtime/container/Dockerfile" \
    --tag "${image_tag}" \
    --load \
    "${root}"

  docker run --rm \
    --platform linux/amd64 \
    "${image_tag}" \
    package-preflight --require-linux-amd64
}

gpu_runtime_smoke() {
  local image_reference="$1"
  local runtime_env_file="$2"
  local workspace_dir="$3"
  local model_cache_dir="$4"

  if [[ "${image_reference}" != *@sha256:* ]]; then
    echo "GPU smoke requires an immutable image reference containing @sha256:" >&2
    exit 2
  fi
  if [[ ! -f "${runtime_env_file}" ]]; then
    echo "runtime environment file does not exist" >&2
    exit 2
  fi
  if [[ ! -d "${workspace_dir}" || ! -d "${model_cache_dir}" ]]; then
    echo "workspace and model-cache directories must already exist" >&2
    exit 2
  fi

  docker pull "${image_reference}"

  docker run --rm \
    --platform linux/amd64 \
    "${image_reference}" \
    package-preflight --require-linux-amd64

  docker run --rm \
    --platform linux/amd64 \
    --gpus device=0 \
    --env-file "${runtime_env_file}" \
    --volume "${workspace_dir}:${workspace_dir}" \
    --volume "${model_cache_dir}:${model_cache_dir}" \
    "${image_reference}" \
    runtime-preflight

  docker run --rm \
    --init \
    --platform linux/amd64 \
    --gpus device=0 \
    --env-file "${runtime_env_file}" \
    --volume "${workspace_dir}:${workspace_dir}" \
    --volume "${model_cache_dir}:${model_cache_dir}" \
    "${image_reference}" \
    run --once
}

main() {
  require_docker
  case "${1:-}" in
    build)
      if [[ "$#" -ne 3 ]]; then
        usage >&2
        exit 2
      fi
      build_and_smoke "$2" "$3"
      ;;
    gpu)
      if [[ "$#" -ne 5 ]]; then
        usage >&2
        exit 2
      fi
      gpu_runtime_smoke "$2" "$3" "$4" "$5"
      ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
