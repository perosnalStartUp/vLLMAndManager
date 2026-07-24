from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


CONTRACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONTRACT_ROOT))

from validate_contracts import (  # noqa: E402
    ContractError,
    EXAMPLES,
    MAX_MESSAGE_BYTES,
    MAX_SOURCE_OBJECT_KEYS,
    MODEL_ID,
    SCHEMA_VERSION,
    load_json,
    validate_all,
    validate_job_message,
    validate_message_bytes,
)


class T0TrainingJobContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.message = load_json(EXAMPLES / "training-job.json")

    def test_frozen_t0_01_contract_package(self) -> None:
        validate_all()

    def test_version_and_model_are_frozen(self) -> None:
        self.assertEqual(self.message["schemaVersion"], SCHEMA_VERSION)
        self.assertEqual(self.message["modelId"], MODEL_ID)

    def test_unknown_version_is_rejected(self) -> None:
        message = copy.deepcopy(self.message)
        message["schemaVersion"] = "training-job-v2"
        with self.assertRaisesRegex(ContractError, "schemaVersion"):
            validate_job_message(message, "contract-fixture")

    def test_unknown_field_is_rejected(self) -> None:
        message = copy.deepcopy(self.message)
        message["credential"] = "must-not-be-accepted"
        with self.assertRaisesRegex(ContractError, "fields differ"):
            validate_job_message(message, "contract-fixture")

    def test_missing_field_is_rejected(self) -> None:
        message = copy.deepcopy(self.message)
        del message["callbackPath"]
        with self.assertRaisesRegex(ContractError, "fields differ"):
            validate_job_message(message, "contract-fixture")

    def test_unconfigured_bucket_is_rejected(self) -> None:
        with self.assertRaisesRegex(ContractError, "bucket is not configured"):
            validate_job_message(self.message, "another-fixture")

    def test_cross_job_adapter_prefix_is_rejected(self) -> None:
        message = copy.deepcopy(self.message)
        message["adapterOutputPrefix"] = message["adapterOutputPrefix"].replace(
            message["jobId"],
            "00000000-0000-4000-8000-000000000099",
        )
        with self.assertRaisesRegex(ContractError, "canonical job prefix"):
            validate_job_message(message, "contract-fixture")

    def test_dataset_must_be_processed_jsonl_for_the_same_user(self) -> None:
        message = copy.deepcopy(self.message)
        message["datasetS3Uri"] = message["datasetS3Uri"].replace(
            message["userId"],
            "00000000-0000-4000-8000-000000000099",
        )
        with self.assertRaisesRegex(ContractError, "userId does not match"):
            validate_job_message(message, "contract-fixture")

    def test_source_keys_must_match_the_dataset(self) -> None:
        message = copy.deepcopy(self.message)
        message["sourceObjectKeys"][0] = message["sourceObjectKeys"][0].replace(
            "00000000-0000-4000-8000-000000000004",
            "00000000-0000-4000-8000-000000000099",
        )
        with self.assertRaisesRegex(ContractError, "datasetId does not match"):
            validate_job_message(message, "contract-fixture")

    def test_duplicate_source_keys_are_rejected(self) -> None:
        message = copy.deepcopy(self.message)
        message["sourceObjectKeys"] *= 2
        with self.assertRaisesRegex(ContractError, "must be unique"):
            validate_job_message(message, "contract-fixture")

    def test_non_string_source_key_is_rejected_cleanly(self) -> None:
        message = copy.deepcopy(self.message)
        message["sourceObjectKeys"] = [{"key": "not-a-string"}]
        with self.assertRaisesRegex(ContractError, "entries must be strings"):
            validate_job_message(message, "contract-fixture")

    def test_source_key_count_is_bounded(self) -> None:
        message = copy.deepcopy(self.message)
        source = message["sourceObjectKeys"][0]
        message["sourceObjectKeys"] = [
            source.replace("example.md", f"example-{index}.md")
            for index in range(MAX_SOURCE_OBJECT_KEYS + 1)
        ]
        with self.assertRaisesRegex(ContractError, "count must be between"):
            validate_job_message(message, "contract-fixture")

    def test_callback_path_is_bound_to_job(self) -> None:
        message = copy.deepcopy(self.message)
        message["callbackPath"] = message["callbackPath"].replace(
            message["jobId"],
            "00000000-0000-4000-8000-000000000099",
        )
        with self.assertRaisesRegex(ContractError, "callbackPath does not match jobId"):
            validate_job_message(message, "contract-fixture")

    def test_message_byte_size_is_bounded_before_validation(self) -> None:
        oversized = {
            "padding": "x" * MAX_MESSAGE_BYTES,
        }
        payload = json.dumps(oversized).encode("utf-8")
        with self.assertRaisesRegex(ContractError, "exceeds 65536"):
            validate_message_bytes(payload, "contract-fixture")

    def test_path_traversal_is_rejected(self) -> None:
        message = copy.deepcopy(self.message)
        message["sourceObjectKeys"][0] = message["sourceObjectKeys"][0].replace(
            "/source/",
            "/../source/",
        )
        with self.assertRaisesRegex(ContractError, "path traversal"):
            validate_job_message(message, "contract-fixture")


if __name__ == "__main__":
    unittest.main()
