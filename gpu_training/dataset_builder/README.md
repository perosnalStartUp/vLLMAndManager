# Training Dataset Builder

This directory contains the T1 Dataset Builder package. T1-01 establishes the tested package
boundary:

- a standard-library runtime with exact development-tool locks;
- typed configuration for separate source, scratch workspace, durable output and T0 contract
  roots;
- filesystem-independent source/output protocols;
- root-confined local filesystem adapters;
- a deterministic local `preflight` CLI;
- Ruff, strict Mypy and pytest configuration.

T1-02 adds deterministic Markdown normalization and tokenizer-aware chunking without adding a
model/provider call or runtime dependency:

- only canonical
  `datasets/<userId>/<datasetId>/source/<sourceId>/<filename>.md` objects are accepted;
- exact source bytes are hashed before UTF-8 decode;
- one leading UTF-8 BOM is removed, CRLF/CR becomes LF, text becomes Unicode NFC, forbidden Unicode
  category-Cc characters are rejected, trailing spaces/tabs are removed and blank runs collapse to
  one line;
- chunks follow contiguous offsets from the frozen
  `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` tokenizer identity;
- `contentSha256`, canonical `lineageSha256` and `chunk-<lineageSha256>` follow the T0-02 formulas;
- raw records sort by `chunkId` and render as canonical UTF-8 JSONL only when every source succeeds.

The source byte limit and chunk-token limit are required configuration. Chunk tokens cannot exceed
the frozen 2,048-token Training-profile limit. T0 maxima also cap each normalized text value at
131,072 UTF-8 bytes, each source at 100,000 chunks, a raw dataset at 128 unique same-scope sources
and 100,000 records, and each canonical raw line at 262,144 bytes. These are rejection limits, not
claims about GPU capacity or dataset quality.

`OffsetMappingTokenizer` adapts an injected fast-tokenizer encoder; tests use a deterministic
character-boundary fake. The actual pinned Qwen tokenizer asset has not been loaded in this local
workspace, so real tokenizer output remains an integration check. No character count is presented
as a Qwen token count.

T1-03 adds an explicit pair-builder privacy boundary. The only enabled implementation is
`DeterministicFakePairBuilder`; it derives synthetic fixture text from hashes and never receives
source text. Local-model and external-provider modes fail before source content can cross the
boundary. No external model/provider call is made because product/privacy approval has not been
recorded.

T1-04 adds deterministic pair validation, deduplication, source-disjoint train/eval assignment,
frozen-profile limits, a quality report and all-or-nothing publication of:

- `raw.jsonl`;
- `processed.jsonl`;
- `dataset_manifest.json`;
- `quality_report.json`.

The publisher uses private staging files, filesystem synchronization and one immutable directory
rename. Synthetic publication additionally requires explicit opt-in and a `fixture-*`
`datasetVersion`. The checked-in `fixtures/tiny` bundle rebuilds byte-for-byte and passes the
frozen T0-02 validator. It is test data only and is rejected by the worker unless its local fixture
opt-in is enabled.

T1 does **not** call AWS, use a GPU, contact a model/provider or claim production pair quality.
Real pair generation remains blocked on product/privacy approval; the actual pinned Qwen tokenizer
remains an integration check.

## Root safety

All four configured roots must be absolute and non-overlapping. The source and T0 contract roots
must already exist. Object names accepted by the local adapters are canonical POSIX-relative names:
absolute paths, backslashes, empty segments, `.`/`..` segments and symlink escapes are rejected.

The local source adapter reads at most the caller-supplied positive byte limit. The local output
adapter writes mode `0600` temporary bytes in the destination filesystem and atomically creates a
new hard link. It refuses to replace an existing output.

## Local preflight

```text
PYTHONPATH=gpu_training/dataset_builder/src \
  python3 -m dataset_builder preflight \
  --source-root /absolute/source \
  --workspace-root /absolute/workspace \
  --output-root /absolute/output \
  --contract-root /absolute/repository/contracts/t0
```

The command validates configuration and prints one compact JSON status line. It does not create
the workspace/output roots or read source contents.

## Verification

The repository `appDev` environment contains the exact locked development tools:

```text
conda run -n appDev ruff format --check gpu_training/dataset_builder
conda run -n appDev ruff check gpu_training/dataset_builder
PYTHONPATH=gpu_training/dataset_builder/src \
  conda run -n appDev mypy --strict \
  gpu_training/dataset_builder/src gpu_training/dataset_builder/tests
PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=gpu_training/dataset_builder/src \
  conda run -n appDev pytest -q gpu_training/dataset_builder/tests
PYTHONPATH=gpu_training/dataset_builder/src \
  python3 gpu_training/dataset_builder/scripts/build_tiny_fixture.py --check
```

These checks are static, unit, package-build and local-contract evidence only. They are not
real-Qwen-tokenizer, approved real-pair generation, AWS, GPU, quality or production verification.
