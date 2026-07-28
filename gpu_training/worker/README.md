# Training Worker Core

This package implements the local T2 worker core against the frozen T0 and W0 contracts. Runtime
integrations remain behind typed ports so the correctness rules can be tested without AWS, a GPU,
credentials or private data.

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

`InMemoryJobStateStore` and the test fakes are local evidence, not a durable production store.
Candidate AWS adapters, TRL/PEFT runtime code and container inputs exist locally, but no image,
AMI, AWS resource or real GPU execution has been verified.

## Preflight

```text
PYTHONPATH=gpu_training/worker/src \
  python3 -m training_worker preflight \
  --bucket <configured-bucket> \
  --working-max-lora-rank 8
```

This validates deployment-supplied bucket syntax and the cross-service Working maximum rank. It
does not connect to AWS.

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
