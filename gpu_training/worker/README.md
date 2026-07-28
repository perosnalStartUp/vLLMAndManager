# Training Worker

This package contains both the replay-safe T2 core and its production AWS composition root. The
default container command uses only the real AWS/GPU implementations: boto3 SQS/S3/Auto Scaling/
Secrets Manager clients, S3 conditional job state, IMDSv2 EC2 identity, the pinned QLoRA trainer,
saved-PEFT reload evaluation and HTTPS Backend control/callbacks. In-memory stores and fakes are
not reachable from the production entrypoint.

Implemented behavior:

- bounded one-message receive and strict `training-job-v1` validation before ownership;
- optimistic job ownership, immutable identity checks and duplicate replay;
- visibility heartbeat with permanent lease loss after bounded failures;
- exact checkpoint payload/manifest commit order and checksum-checked resume;
- authoritative control polling at trainer safe points, persisted revision bytes across redelivery,
  cancel handling and stale-message resolution when Backend is already terminal;
- bounded dataset reads through the exact frozen T0-02 validator, with synthetic fixtures disabled
  by default;
- allowlisted safetensors-only artifact publication, exact W0 manifest hashing and `READY` last;
- exact callback bytes and IDs across retries, exponential bounded backoff, acknowledgement
  validation and queue deletion only after terminal acknowledgement state is persisted;
- allowlisted one-line JSON stage/progress events to stdout, plus best-effort immutable JSONL
  segments under the job's exact `trainingLogPrefix`.

Training events may contain IDs, hashes, counts, finite loss/rate values, checkpoint steps and
PyTorch CUDA allocated/reserved bytes. Prompt, completion, source, dataset-record, callback-body,
credential and exception text fields are not accepted. S3 logging is non-authoritative:
publication, callback and queue state never depend on a log write, and each event ID can be used to
deduplicate an ambiguous archive retry.

The production commands are:

```text
python -m training_worker runtime-preflight
python -m training_worker run
python -m training_worker run --once
python -m training_worker health
```

`run` performs Linux/amd64/CUDA/dependency preflight, validates every runtime input, obtains the
instance and AMI identities from IMDSv2, composes the AWS worker and then long-polls one SQS message
at a time. `run --once` uses the same production composition but returns after one long poll; use
it only with an isolated deployment-smoke queue. SIGTERM stops future polling and is chained into
the trainer so an active job reaches its checkpoint interruption path before container shutdown.

`health` checks the readiness marker written only after preflight, IMDS identity and production
composition succeed. The marker is tied to the live worker PID and configured image digest. It
does not open an HTTP service.

The container environment must supply:

```text
TRAINING_AWS_REGION
TRAINING_BUCKET
TRAINING_QUEUE_URL
TRAINING_BACKEND_BASE_URL
TRAINING_CALLBACK_SECRET_ARN
TRAINING_CALLBACK_SECRET_JSON_FIELD
TRAINING_ASG_NAME
TRAINING_KMS_KEY_ARN
TRAINING_WORKING_MAX_LORA_RANK
TRAINING_EVALUATION_MAX_LOSS
TRAINING_ARTIFACT_VERSION
TRAINING_CODE_COMMIT
TRAINING_CONTAINER_IMAGE_DIGEST
TRAINING_AMI_ID
TRAINING_WORKSPACE_ROOT
TRAINING_MODEL_CACHE_ROOT
TRAINING_VISIBILITY_TIMEOUT_SECONDS
TRAINING_VISIBILITY_RENEW_INTERVAL_SECONDS
TRAINING_VISIBILITY_RETRY_INTERVAL_SECONDS
TRAINING_VISIBILITY_MAX_FAILURES
TRAINING_MAX_RAW_DATASET_BYTES
TRAINING_MAX_PROCESSED_DATASET_BYTES
TRAINING_MAX_CHECKPOINT_BYTES
TRAINING_CALLBACK_MAX_ATTEMPTS
```

`IMAGE_TRAINING_CODE_COMMIT` is baked into the image and must match
`TRAINING_CODE_COMMIT`. `TRAINING_AMI_ID` must match IMDSv2. The image digest is supplied by the
release/deployment process because an image cannot contain its own final ECR digest.

The EC2 instance role supplies AWS credentials. The environment contains only the callback secret
ARN and JSON field name; the bearer value is fetched from Secrets Manager in memory.

## Preflight

```text
PYTHONPATH=gpu_training/worker/src \
  python3 -m training_worker preflight \
  --bucket <configured-bucket> \
  --working-max-lora-rank 8
```

This validates deployment-supplied bucket syntax and the cross-service Working maximum rank. It
does not connect to AWS.

Per-job success requires finite trainer metrics and a real saved-PEFT reload/evaluation on the
Training GPU before `READY`. Working-vLLM compatibility is a release gate for the pinned training
profile/image and is run on a controlled published artifact; it is not repeated for every customer
job because the Working API intentionally accepts only committed `READY` artifacts.

## Verification

```text
ruff format --check gpu_training/worker
ruff check gpu_training/worker
PYTHONPATH=gpu_training/worker/src \
  mypy --strict gpu_training/worker/src gpu_training/worker/tests
PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=gpu_training/worker/src \
  pytest -q gpu_training/worker/tests
```

The suite invokes the frozen T0 dataset/callback validators and the W0 artifact/READY validator.
Passing it is local contract and state-machine evidence only; it is not AWS, GPU, real-Qwen,
performance, evaluation-quality or Working-vLLM compatibility evidence.

The production implementation is present, but its first ECR image, AMI, SQS/S3/ASG execution and
real Qwen GPU result remain unverified until the AWS deployment gate is run.
