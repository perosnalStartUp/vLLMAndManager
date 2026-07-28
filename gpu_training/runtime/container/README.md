# Production Training Container

This directory is the T3-01/T4-01 runtime package. It is intentionally Linux amd64 and pins
the base-image platform digest plus every Python distribution hash. The image contains no AWS
credential, callback token, private data, model weights or deployment address.

The package gate is an actual image build followed by an actual container start. It replaces unit
tests that merely searched the Dockerfile and dependency files for expected text:

```text
gpu_training/runtime/container/verify.sh build \
  personal-lora-training-worker:candidate \
  <40-lowercase-hex-source-commit>
```

The build fails if the pinned base image cannot be resolved, a hash-locked dependency cannot be
installed, the image cannot start, the package cannot import or the installed versions/platform
differ. Push that exact image to ECR, resolve the returned digest and use only the
`repository@sha256:...` reference below.

After pushing the candidate to ECR, resolve its actual digest and run the GPU gate on an isolated
target EC2 instance through SSM:

```text
gpu_training/runtime/container/verify.sh gpu \
  <account>.dkr.ecr.<region>.amazonaws.com/<repository>@sha256:<digest> \
  /run/personal-lora-training/runtime.env \
  /var/lib/personal-lora-training/workspace \
  /var/lib/personal-lora-training/model-cache
```

The GPU gate pulls the immutable digest, starts it for package preflight, starts it with only GPU
device 0 for runtime preflight, and then starts the production AWS composition for one real SQS
long poll. The configured queue must therefore be an isolated deployment-smoke queue. If it
contains a controlled job, that job is processed through the real S3/ASG/Backend/GPU path.

The environment file must be created outside the repository, readable only by the service
account, and contain the `TRAINING_*` values documented in the worker README. Do not place AWS
keys or the callback bearer token in it; the container uses the EC2 instance role and retrieves
the callback token from Secrets Manager at runtime.

The Training container obtains its instance ID and AMI ID through IMDSv2. A containerized EC2
launch template must therefore require IMDSv2 and set the metadata response hop limit to 2. The
AMI must also configure the ECR credential helper for the instance role before systemd starts.

The default command is the long-running production worker:

```text
python -m training_worker run
```

Docker `HEALTHCHECK` calls `training-worker health`; it becomes ready only after CUDA preflight,
IMDSv2 identity and production composition succeed. It does not add an HTTP endpoint.

Host supervision is defined in
`gpu_training/runtime/systemd/personal-lora-training-worker.service`. The host image-reference
file contains exactly:

```text
TRAINING_IMAGE_REFERENCE=<account>.dkr.ecr.<region>.amazonaws.com/<repository>@sha256:<digest>
```

The unit pulls that digest, runs GPU/runtime preflight, then starts the worker with one exposed GPU
and the workspace/model-cache mounts. Deployments must not restart this unit merely to roll out an
image while its instance is protected for an active job.

An empty-queue `run --once` proves image/GPU/IMDS/SQS startup only. A complete AWS acceptance run
still requires a controlled valid message and evidence for dataset reads, ASG protection,
visibility renewal, Qwen training, PEFT reload, immutable S3 publication, callback acceptance and
SQS deletion. Working-vLLM load is a separate release gate using that controlled published
artifact.

The current Apple Silicon development machine has neither Docker/Podman nor an NVIDIA GPU, so the
real build and AWS/GPU starts remain target-environment checks.
