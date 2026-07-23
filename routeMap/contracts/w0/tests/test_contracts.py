from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


CONTRACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONTRACT_ROOT))

from validate_contracts import (  # noqa: E402
    CHAT_TEMPLATE_SHA256,
    ContractError,
    EXAMPLES,
    MODEL_REVISION,
    load_json,
    runtime_lora_name,
    validate_all,
    validate_artifact_manifest,
    validate_load_request,
    validate_ready_marker,
)


class W0ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_json(EXAMPLES / "model-manifest.json")
        cls.artifact_path = EXAMPLES / "artifact-manifest.json"
        cls.artifact_bytes = cls.artifact_path.read_bytes()
        cls.artifact = json.loads(cls.artifact_bytes)
        cls.ready = load_json(EXAMPLES / "READY")
        cls.load_request = load_json(EXAMPLES / "load-lora-request.json")

    def test_frozen_contract_package(self) -> None:
        validate_all()

    def test_model_revision_and_template_are_immutable_values(self) -> None:
        self.assertEqual(self.model["modelRevision"], MODEL_REVISION)
        self.assertEqual(self.model["tokenizerRevision"], MODEL_REVISION)
        self.assertEqual(self.model["chatTemplate"]["sha256"], CHAT_TEMPLATE_SHA256)

    def test_runtime_name_binds_lora_and_artifact(self) -> None:
        expected = runtime_lora_name(
            self.artifact["loraId"],
            self.ready["artifactManifestSha256"],
        )
        self.assertEqual(self.load_request["lora_name"], expected)

    def test_wrong_model_revision_is_rejected(self) -> None:
        artifact = copy.deepcopy(self.artifact)
        artifact["baseModel"]["revision"] = "f" * 40
        with self.assertRaisesRegex(ContractError, "base model"):
            validate_artifact_manifest(artifact, self.model)

    def test_wrong_tokenizer_template_is_rejected(self) -> None:
        artifact = copy.deepcopy(self.artifact)
        artifact["tokenizer"]["chatTemplateSha256"] = "f" * 64
        with self.assertRaisesRegex(ContractError, "tokenizer"):
            validate_artifact_manifest(artifact, self.model)

    def test_ready_marker_must_hash_exact_manifest_bytes(self) -> None:
        ready = copy.deepcopy(self.ready)
        ready["artifactManifestSha256"] = "f" * 64
        with self.assertRaisesRegex(ContractError, "exact artifact manifest bytes"):
            validate_ready_marker(ready, self.artifact, self.artifact_bytes)

    def test_unconfigured_s3_prefix_is_rejected(self) -> None:
        request = copy.deepcopy(self.load_request)
        request["lora_path"] = request["lora_path"].replace(
            "s3://contract-fixture/",
            "s3://untrusted-fixture/",
        )
        with self.assertRaisesRegex(ContractError, "configured prefix"):
            validate_load_request(
                request,
                self.artifact,
                self.ready,
                "s3://contract-fixture/adapters/",
            )

    def test_display_name_cannot_replace_machine_name(self) -> None:
        request = copy.deepcopy(self.load_request)
        request["lora_name"] = "my-friendly-style"
        with self.assertRaisesRegex(ContractError, "machine identifier"):
            validate_load_request(
                request,
                self.artifact,
                self.ready,
                "s3://contract-fixture/adapters/",
            )


if __name__ == "__main__":
    unittest.main()
