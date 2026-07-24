from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


CONTRACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONTRACT_ROOT))

from validate_contracts import ContractError  # noqa: E402
from validate_dataset_contracts import (  # noqa: E402
    MAX_MANIFEST_BYTES,
    MAX_NORMALIZED_LINE_BYTES,
    MAX_RECORDS,
    build_fixture_bundle,
    canonical_json_line,
    make_normalized_record,
    make_paired_record,
    make_source_lineage,
    sha256_bytes,
    validate_all,
    validate_dataset_bundle,
)


class T0DatasetContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = build_fixture_bundle()

    def validate_bundle(
        self,
        *,
        raw_bytes: bytes | None = None,
        processed_bytes: bytes | None = None,
        manifest_bytes: bytes | None = None,
    ) -> None:
        validate_dataset_bundle(
            raw_bytes=(self.bundle["raw.jsonl"] if raw_bytes is None else raw_bytes),
            processed_bytes=(
                self.bundle["processed.jsonl"]
                if processed_bytes is None
                else processed_bytes
            ),
            manifest_bytes=(
                self.bundle["dataset_manifest.json"]
                if manifest_bytes is None
                else manifest_bytes
            ),
            configured_bucket="contract-fixture",
        )

    def test_frozen_t0_02_contract_package(self) -> None:
        validate_all()

    def test_fixture_generation_is_byte_reproducible(self) -> None:
        self.assertEqual(build_fixture_bundle(), build_fixture_bundle())

    def test_normalized_content_change_updates_content_lineage_and_chunk_hashes(
        self,
    ) -> None:
        source_input = {
            "sourceId": "00000000-0000-4000-8000-000000000005",
            "filename": "train.md",
            "sourceBytes": b"[REDACTED_SOURCE_TRAIN]\n",
        }
        source = make_source_lineage(source_input)
        before = make_normalized_record(source, "[REDACTED_NORMALIZED_TRAIN]")
        after = make_normalized_record(source, "[REDACTED_NORMALIZED_TRAIN_CHANGED]")
        self.assertEqual(before["sourceSha256"], after["sourceSha256"])
        self.assertNotEqual(before["contentSha256"], after["contentSha256"])
        self.assertNotEqual(before["lineageSha256"], after["lineageSha256"])
        self.assertNotEqual(before["chunkId"], after["chunkId"])

    def test_pair_target_change_updates_target_and_pair_but_not_lineage_hash(
        self,
    ) -> None:
        source_input = {
            "sourceId": "00000000-0000-4000-8000-000000000005",
            "filename": "train.md",
            "sourceBytes": b"[REDACTED_SOURCE_TRAIN]\n",
        }
        source = make_source_lineage(source_input)
        normalized = make_normalized_record(source, "[REDACTED_NORMALIZED_TRAIN]")
        before = make_paired_record(
            normalized,
            split="train",
            user_text="[REDACTED_INPUT_TRAIN]",
            assistant_text="[REDACTED_TARGET_TRAIN]",
        )
        after = make_paired_record(
            normalized,
            split="train",
            user_text="[REDACTED_INPUT_TRAIN]",
            assistant_text="[REDACTED_TARGET_TRAIN_CHANGED]",
        )
        self.assertEqual(before["lineageSha256"], after["lineageSha256"])
        self.assertEqual(before["inputSha256"], after["inputSha256"])
        self.assertNotEqual(before["targetSha256"], after["targetSha256"])
        self.assertNotEqual(before["pairId"], after["pairId"])

    def test_noncanonical_jsonl_is_rejected(self) -> None:
        first_record = json.loads(self.bundle["raw.jsonl"].splitlines()[0])
        noncanonical = (json.dumps(first_record, sort_keys=True) + "\n").encode("utf-8")
        with self.assertRaisesRegex(ContractError, "not canonical JSONL"):
            self.validate_bundle(raw_bytes=noncanonical)

    def test_normalized_line_size_is_bounded(self) -> None:
        oversized_record = {
            "padding": "x" * MAX_NORMALIZED_LINE_BYTES,
        }
        with self.assertRaisesRegex(ContractError, "exceeds 262144"):
            self.validate_bundle(raw_bytes=canonical_json_line(oversized_record))

    def test_record_count_is_bounded_before_record_validation(self) -> None:
        oversized_record_set = b"{}\n" * (MAX_RECORDS + 1)
        with self.assertRaisesRegex(ContractError, "record count exceeds 100000"):
            self.validate_bundle(raw_bytes=oversized_record_set)

    def test_manifest_size_is_bounded(self) -> None:
        oversized_manifest = json.dumps({"padding": "x" * MAX_MANIFEST_BYTES}).encode(
            "utf-8"
        )
        with self.assertRaisesRegex(ContractError, "exceeds 1048576"):
            self.validate_bundle(manifest_bytes=oversized_manifest)

    def test_raw_file_checksum_is_exact_bytes(self) -> None:
        tampered_raw = self.bundle["raw.jsonl"] + b"\n"
        with self.assertRaisesRegex(ContractError, "blank lines"):
            self.validate_bundle(raw_bytes=tampered_raw)

    def test_processed_file_hash_mismatch_is_rejected(self) -> None:
        manifest = json.loads(self.bundle["dataset_manifest.json"])
        manifest["files"]["processed.jsonl"]["sha256"] = "f" * 64
        manifest_bytes = (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        with self.assertRaisesRegex(
            ContractError, "processed.jsonl descriptor.sha256 mismatch"
        ):
            self.validate_bundle(manifest_bytes=manifest_bytes)

    def test_split_sources_must_be_disjoint(self) -> None:
        manifest = json.loads(self.bundle["dataset_manifest.json"])
        eval_source = manifest["splits"]["eval"]["sourceIds"][0]
        manifest["splits"]["train"]["sourceIds"].append(eval_source)
        manifest["splits"]["train"]["sourceIds"].sort()
        manifest_bytes = (
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        with self.assertRaisesRegex(
            ContractError, "train and eval source sets overlap"
        ):
            self.validate_bundle(manifest_bytes=manifest_bytes)

    def test_pair_source_ids_must_match_chunk_lineage(self) -> None:
        records = [
            json.loads(line)
            for line in self.bundle["processed.jsonl"].decode("utf-8").splitlines()
        ]
        records[0] = copy.deepcopy(records[0])
        records[0]["sourceIds"] = ["00000000-0000-4000-8000-000000000099"]
        processed_bytes = b"".join(canonical_json_line(record) for record in records)
        with self.assertRaisesRegex(ContractError, "unknown sourceId"):
            self.validate_bundle(processed_bytes=processed_bytes)

    def test_lineage_digest_uses_exact_canonical_source_array(self) -> None:
        manifest = json.loads(self.bundle["dataset_manifest.json"])
        source_bytes = canonical_json_line(manifest["sources"])
        self.assertEqual(
            manifest["sourceLineageSha256"],
            sha256_bytes(source_bytes),
        )


if __name__ == "__main__":
    unittest.main()
