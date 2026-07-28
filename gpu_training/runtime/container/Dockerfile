FROM --platform=linux/amd64 python:3.13.7-slim@sha256:2be5d3cb08aa616c6e38d922bd7072975166b2de772004f79ee1bae59fe983dc

ARG TRAINING_CODE_COMMIT
RUN python -c 'import os, re; assert re.fullmatch(r"[0-9a-f]{40}", os.environ["TRAINING_CODE_COMMIT"])'

LABEL org.opencontainers.image.title="personal-lora-training-worker" \
      org.opencontainers.image.revision="${TRAINING_CODE_COMMIT}" \
      org.opencontainers.image.source="personal-lora/gpu-ec2"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/personal-lora-training/app:/opt/personal-lora-training/contracts/t0 \
    IMAGE_TRAINING_CODE_COMMIT=${TRAINING_CODE_COMMIT} \
    HF_HOME=/var/lib/personal-lora-training/model-cache/huggingface \
    TRANSFORMERS_CACHE=/var/lib/personal-lora-training/model-cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

COPY gpu_training/runtime/container/requirements-gpu.lock /tmp/requirements-gpu.lock
RUN python -m pip install \
      --disable-pip-version-check \
      --no-cache-dir \
      --only-binary=:all: \
      --require-hashes \
      --requirement /tmp/requirements-gpu.lock

RUN groupadd --gid 10001 training-worker \
    && useradd \
      --uid 10001 \
      --gid 10001 \
      --home-dir /var/lib/personal-lora-training \
      --no-create-home \
      --shell /usr/sbin/nologin \
      training-worker \
    && mkdir -p \
      /opt/personal-lora-training/app/training_worker \
      /opt/personal-lora-training/contracts/t0 \
      /opt/personal-lora-training/contracts/w0 \
      /var/lib/personal-lora-training/model-cache \
      /var/lib/personal-lora-training/workspace \
    && chown -R 10001:10001 /var/lib/personal-lora-training

COPY --chown=10001:10001 gpu_training/worker/src/training_worker/ \
    /opt/personal-lora-training/app/training_worker/
COPY --chown=10001:10001 contracts/t0/ /opt/personal-lora-training/contracts/t0/
COPY --chown=10001:10001 contracts/w0/ /opt/personal-lora-training/contracts/w0/

WORKDIR /var/lib/personal-lora-training
USER 10001:10001
STOPSIGNAL SIGTERM

ENTRYPOINT ["python", "-m", "training_worker"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-m", "training_worker", "health"]
CMD ["run"]
