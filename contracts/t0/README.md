# T0 Training Contracts

This directory contains the executable contracts for Training milestone T0.

T0-01 freezes the Backend-to-Training SQS job envelope. T0-02 freezes normalized and paired
dataset records, source lineage, split metadata and the dataset manifest. T0-03 freezes callbacks,
acknowledgements and authoritative cancellation reads. T0-04 freezes the versioned Training
profile and its Working compatibility boundary.

## T0-01 SQS Job Contract

The contract source is `training-job.schema.json`. A message:

- uses `schemaVersion=training-job-v1`;
- identifies the frozen W0 model as `qwen-7b`;
- uses canonical lowercase UUIDs for `jobId`, `userId` and `loraId`;
- is no larger than 65,536 UTF-8 bytes;
- contains between 1 and 128 unique source object keys;
- binds every S3 URI and source key to one configured bucket and the message identities;
- names the durable `processed.jsonl` input, not a raw upload;
- treats `adapterOutputPrefix` as the immutable job parent;
- uses the exact Backend callback path for the same `jobId`.

The byte and source-key limits bound the queue envelope. T0-02 freezes separate fail-closed dataset
parser limits below; T0-04 freezes the lower operational record/token guardrails.

## Canonical Storage Paths

```text
s3://<configured-bucket>/datasets/<userId>/<datasetId>/processed.jsonl
s3://<configured-bucket>/adapters/<userId>/<jobId>/
s3://<configured-bucket>/training-logs/<jobId>/
s3://<configured-bucket>/checkpoints/<jobId>/

datasets/<userId>/<datasetId>/source/<sourceId>/<filename>.md
```

The callback path is:

```text
/api/v1/internal/training-jobs/<jobId>/status
```

## Fixtures

`examples/training-job.json` is synthetic and contains no real user, job, dataset, AWS resource or
callback credential. Files under `examples/invalid/` each violate one frozen invariant and must be
rejected.

## Validation

Run:

```text
python3 -B contracts/t0/validate_contracts.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/t0/tests -v
```

The validator uses only the Python standard library. Runtime code added in T2 must enforce the
same raw-envelope byte limit before accepting ownership of an SQS job.

## T0-02 Dataset and Lineage Contracts

Contract sources:

- `source-lineage.schema.json`;
- `normalized-record.schema.json` for each `raw.jsonl` line;
- `paired-record.schema.json` for each `processed.jsonl` line;
- `dataset-manifest.schema.json`.

Dataset JSONL is canonical UTF-8: keys sorted, compact separators, non-ASCII preserved and exactly
one LF after every record. Records are sorted by their stable ID. Hashes use the exact canonical
bytes described in the schemas and validator.

T0-02 safety limits:

- at most 128 source lineage entries;
- at most 100,000 normalized or paired records;
- at most 262,144 UTF-8 bytes per normalized JSONL line;
- at most 524,288 UTF-8 bytes per paired JSONL line;
- at most 1,048,576 UTF-8 bytes for `dataset_manifest.json`;
- at most 64 source/chunk lineage references per pair.

Both `train` and `eval` must be non-empty and source-disjoint. These are fail-closed contract
limits, not measured GPU capacity or a production sizing claim.

The redacted deterministic bundle under `examples/dataset/` contains no private source content.
Its exact bytes are reproduced in memory by the validator before its hashes and cross-document
invariants are checked.

Run:

```text
python3 -B contracts/t0/validate_dataset_contracts.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/t0/tests -v
```

## T0-03 Callback and Cancellation Contracts

Contract sources:

- `training-status-callback.schema.json`;
- `training-status-ack.schema.json`;
- `training-control-response.schema.json`;
- `training-control.openapi.json`.

The worker sends `POST /api/v1/internal/training-jobs/<jobId>/status`. The required
`Idempotency-Key` header equals `callbackId`; retries reuse that ID and the exact request bytes.
Backend returns an `accepted` or `duplicate` acknowledgement. Reusing a callback ID with different
bytes, changing a committed terminal state or sending success before `running` is a non-retryable
conflict.

Worker callback states are `running`, `succeeded`, `failed` and `canceled`; `queued` remains
Backend-owned. Success includes the exact immutable W0
`adapterS3Uri + artifactVersion + artifactSha256` identity. Failure uses a bounded stable error
code/message and retryable flag. Cancellation uses a bounded reason code, never user content.
Callback bodies are limited to 65,536 UTF-8 bytes; acknowledgements and control responses are
limited to 16,384 bytes.

The authoritative cancellation read is
`GET /api/v1/internal/training-jobs/<jobId>`. Its action is exactly one of:

- `continue` for a queued/running job;
- `cancel` with reason and request timestamp;
- `terminal` with an immutable terminal event ID.

Control revisions never move backward or change bytes in place. Once `cancel` is observed it
cannot revert to `continue`; a terminal control result cannot change. Ambiguous or unavailable
control fails closed and must prevent success publication until a fresh valid response is
available.

Callback HTTP 408, 425, 429, 500, 502, 503 and 504 responses are retryable with bounded backoff.
HTTP 400, 401, 403, 404 and 409 are not retried unchanged. The worker deletes the SQS message only
after Backend acknowledges the required terminal callback. Authentication is injected at runtime;
tokens never appear in queue messages, bodies, fixtures or logs.

Run:

```text
python3 -B contracts/t0/validate_callback_contracts.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/t0/tests -v
```

## T0-04 Versioned Training Profile

`training-profile.schema.json` freezes one immutable candidate:
`qwen-7b-qlora-v1`. It pins the shared W0 model/tokenizer revisions and chat-template hash,
4-bit NF4 QLoRA settings, explicit Qwen projection modules, LoRA rank/alpha/dropout, optimizer
inputs and evaluation gates. A changed value requires a new profile version; mutable revisions,
unsupported BF16 input and unknown fields fail closed.

The initial operational guardrails are:

- at most 10,000 combined train/eval records, with both splits non-empty;
- at most 2,048 tokens per sequence;
- at most 20,480,000 input tokens per job;
- LoRA rank 8, accepted only when it does not exceed the runtime-configured Working maximum.

These values are `[ASSUMPTION]` and `unverified-candidate`: they are enforceable T0 inputs, not
claims about measured GPU memory, elapsed time, throughput or model quality. The profile requires
real-GPU training, PEFT reload, production-matching Working vLLM load and quality evaluation before
production use. A failed gate creates a new profile version instead of changing v1.

Pair-generation/privacy has not been approved, so no pair-generation method exists in the profile;
the closed schema and explicit negative vector reject one. T1-03 cannot leave fake-only mode until
that separate approval exists.

`examples/profile/artifact-training.json` is the exact projection that a successful worker records
under the W0 artifact manifest's `training` field. It includes every frozen optimization and data
input as scalar hyperparameters.

Run:

```text
python3 -B contracts/t0/validate_profile_contracts.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s contracts/t0/tests -v
```
