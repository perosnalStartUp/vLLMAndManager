from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path


CONTRACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONTRACT_ROOT))

from validate_contracts import ContractError  # noqa: E402
from validate_dataset_contracts import MAX_RECORDS  # noqa: E402
from validate_profile_contracts import (  # noqa: E402
    CHAT_TEMPLATE_SHA256,
    LORA_RANK,
    MAX_PROFILE_BYTES,
    MAX_SEQUENCE_TOKENS,
    MAX_TOKENS_PER_JOB,
    MAX_TOTAL_RECORDS,
    MODEL_REVISION,
    PROFILE_ID,
    build_artifact_training,
    build_fixture_documents,
    build_profile,
    render_json_document,
    validate_all,
    validate_artifact_training,
    validate_profile,
    validate_profile_bytes,
)


class T0TrainingProfileContractTests(unittest.TestCase):
    def test_frozen_t0_04_contract_package(self) -> None:
        validate_all()

    def test_fixture_generation_is_byte_reproducible(self) -> None:
        self.assertEqual(build_fixture_documents(), build_fixture_documents())

    def test_profile_pins_shared_model_tokenizer_and_chat_template(self) -> None:
        profile = build_profile()
        self.assertEqual(profile["profileId"], PROFILE_ID)
        self.assertEqual(profile["model"]["revision"], MODEL_REVISION)
        self.assertEqual(profile["tokenizer"]["revision"], MODEL_REVISION)
        self.assertEqual(
            profile["tokenizer"]["chatTemplateSha256"],
            CHAT_TEMPLATE_SHA256,
        )

    def test_profile_is_explicitly_an_unverified_assumption(self) -> None:
        profile = build_profile()
        self.assertEqual(profile["verification"]["status"], "unverified-candidate")
        self.assertEqual(profile["verification"]["assumptionLabel"], "[ASSUMPTION]")
        self.assertEqual(
            profile["verification"]["requiredGates"],
            [
                "real-gpu-training-smoke",
                "peft-reload",
                "working-vllm-load",
                "quality-evaluation",
            ],
        )

    def test_floating_model_revision_is_rejected(self) -> None:
        profile = build_profile()
        profile["model"]["revision"] = "main"
        with self.assertRaisesRegex(
            ContractError,
            "model.revision changed from frozen profile",
        ):
            validate_profile(profile, working_max_lora_rank=LORA_RANK)

    def test_unsupported_bf16_method_is_rejected(self) -> None:
        profile = build_profile()
        profile["method"] = "bf16-lora"
        with self.assertRaisesRegex(
            ContractError,
            "method changed from frozen profile",
        ):
            validate_profile(profile, working_max_lora_rank=LORA_RANK)

    def test_unapproved_pair_generation_method_is_rejected(self) -> None:
        profile = build_profile()
        profile["pairGeneration"] = {"method": "closed-source-synthesis"}
        with self.assertRaisesRegex(ContractError, "profile fields differ"):
            validate_profile(profile, working_max_lora_rank=LORA_RANK)

    def test_mutable_hyperparameter_is_rejected(self) -> None:
        profile = build_profile()
        profile["optimization"]["learningRate"] = 0.0003
        with self.assertRaisesRegex(
            ContractError,
            "optimization.learningRate changed from frozen profile",
        ):
            validate_profile(profile, working_max_lora_rank=LORA_RANK)

    def test_profile_rank_must_fit_the_configured_working_maximum(self) -> None:
        with self.assertRaisesRegex(
            ContractError,
            "profile LoRA rank exceeds configured Working maximum",
        ):
            validate_profile(build_profile(), working_max_lora_rank=LORA_RANK - 1)
        validate_profile(build_profile(), working_max_lora_rank=LORA_RANK)

    def test_working_maximum_rank_must_be_a_positive_integer(self) -> None:
        for invalid_maximum in (0, -1, True):
            with self.subTest(invalid_maximum=invalid_maximum):
                with self.assertRaisesRegex(
                    ContractError,
                    "working_max_lora_rank must be a positive integer",
                ):
                    validate_profile(
                        build_profile(),
                        working_max_lora_rank=invalid_maximum,
                    )

    def test_operational_limits_are_below_parser_limits_and_cross_checked(
        self,
    ) -> None:
        profile = build_profile()
        limits = profile["dataLimits"]
        self.assertLessEqual(limits["maxTotalRecords"], MAX_RECORDS)
        self.assertEqual(limits["maxTotalRecords"], MAX_TOTAL_RECORDS)
        self.assertEqual(limits["maxSequenceTokens"], MAX_SEQUENCE_TOKENS)
        self.assertEqual(limits["maxTokensPerJob"], MAX_TOKENS_PER_JOB)
        self.assertEqual(
            limits["maxTokensPerJob"],
            limits["maxTotalRecords"] * limits["maxSequenceTokens"],
        )

    def test_profile_size_is_bounded_before_json_parsing(self) -> None:
        with self.assertRaisesRegex(ContractError, "exceeds 65536"):
            validate_profile_bytes(
                b"x" * (MAX_PROFILE_BYTES + 1),
                working_max_lora_rank=LORA_RANK,
            )

    def test_duplicate_json_keys_are_rejected(self) -> None:
        with self.assertRaisesRegex(ContractError, "duplicate key profileId"):
            validate_profile_bytes(
                b'{"profileId":"a","profileId":"b"}',
                working_max_lora_rank=LORA_RANK,
            )

    def test_non_finite_json_numbers_are_rejected(self) -> None:
        with self.assertRaisesRegex(ContractError, "non-finite JSON number NaN"):
            validate_profile_bytes(
                b'{"value":NaN}',
                working_max_lora_rank=LORA_RANK,
            )

    def test_artifact_training_projection_records_every_frozen_input(self) -> None:
        profile = build_profile()
        artifact_training = build_artifact_training(profile)
        validate_artifact_training(profile, artifact_training)
        self.assertEqual(artifact_training["profile"], PROFILE_ID)
        self.assertEqual(artifact_training["lora"], profile["lora"])
        self.assertEqual(
            artifact_training["hyperparameters"]["maxTokensPerJob"],
            MAX_TOKENS_PER_JOB,
        )

    def test_artifact_training_profile_mismatch_is_rejected(self) -> None:
        profile = build_profile()
        artifact_training = build_artifact_training(profile)
        artifact_training["profile"] = "mutable-profile"
        with self.assertRaisesRegex(
            ContractError,
            "artifact training.profile does not match frozen profile",
        ):
            validate_artifact_training(profile, artifact_training)

    def test_artifact_training_lora_mismatch_is_rejected(self) -> None:
        profile = build_profile()
        artifact_training = build_artifact_training(profile)
        artifact_training["lora"] = copy.deepcopy(artifact_training["lora"])
        artifact_training["lora"]["rank"] = LORA_RANK * 2
        with self.assertRaisesRegex(
            ContractError,
            "artifact training.lora does not match frozen profile",
        ):
            validate_artifact_training(profile, artifact_training)

    def test_rendered_profile_round_trips_to_the_exact_frozen_value(self) -> None:
        payload = render_json_document(build_profile())
        parsed = validate_profile_bytes(
            payload,
            working_max_lora_rank=LORA_RANK,
        )
        self.assertEqual(json.loads(payload), parsed)


if __name__ == "__main__":
    unittest.main()
