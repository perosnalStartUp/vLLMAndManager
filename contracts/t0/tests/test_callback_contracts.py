from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


CONTRACT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONTRACT_ROOT))

from validate_callback_contracts import (  # noqa: E402
    CANCELED_CALLBACK_ID,
    FIXTURE_JOB_ID,
    FIXTURE_LORA_ID,
    FIXTURE_USER_ID,
    MAX_CALLBACK_BYTES,
    RUNNING_CALLBACK_ID,
    SUCCEEDED_CALLBACK_ID,
    CallbackLedger,
    ControlSnapshotLedger,
    build_fixture_documents,
    render_json_document,
    validate_ack,
    validate_all,
    validate_callback_request,
    validate_control_response,
)
from validate_contracts import ContractError  # noqa: E402


class T0CallbackContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.documents = build_fixture_documents()
        cls.callback_path = f"/api/v1/internal/training-jobs/{FIXTURE_JOB_ID}/status"

    def accept_callback(
        self,
        ledger: CallbackLedger,
        filename: str,
        callback_id: str,
    ) -> tuple[dict[str, object], str]:
        return ledger.accept(
            self.documents[f"callback/{filename}"],
            callback_path=self.callback_path,
            idempotency_key=callback_id,
            configured_bucket="contract-fixture",
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        )

    def observe_control(
        self,
        ledger: ControlSnapshotLedger,
        filename: str,
    ) -> tuple[dict[str, object], str]:
        return ledger.observe(
            self.documents[f"control/{filename}"],
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        )

    def test_frozen_t0_03_contract_package(self) -> None:
        validate_all()

    def test_fixture_generation_is_byte_reproducible(self) -> None:
        self.assertEqual(build_fixture_documents(), build_fixture_documents())

    def test_success_requires_a_running_transition(self) -> None:
        ledger = CallbackLedger()
        with self.assertRaisesRegex(
            ContractError,
            "invalid callback transition queued->succeeded",
        ):
            self.accept_callback(ledger, "succeeded.json", SUCCEEDED_CALLBACK_ID)

    def test_exact_callback_retry_is_a_duplicate(self) -> None:
        ledger = CallbackLedger()
        _, first = self.accept_callback(ledger, "running.json", RUNNING_CALLBACK_ID)
        _, second = self.accept_callback(ledger, "running.json", RUNNING_CALLBACK_ID)
        self.assertEqual(first, "accepted")
        self.assertEqual(second, "duplicate")

    def test_callback_id_cannot_be_reused_with_different_bytes(self) -> None:
        ledger = CallbackLedger()
        self.accept_callback(ledger, "running.json", RUNNING_CALLBACK_ID)
        self.accept_callback(ledger, "succeeded.json", SUCCEEDED_CALLBACK_ID)
        changed = json.loads(self.documents["callback/succeeded.json"])
        changed["artifactSha256"] = "f" * 64
        with self.assertRaisesRegex(
            ContractError,
            "callbackId reused with different payload bytes",
        ):
            ledger.accept(
                render_json_document(changed),
                callback_path=self.callback_path,
                idempotency_key=SUCCEEDED_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_semantically_equal_retry_must_keep_exact_bytes(self) -> None:
        ledger = CallbackLedger()
        self.accept_callback(ledger, "running.json", RUNNING_CALLBACK_ID)
        running = json.loads(self.documents["callback/running.json"])
        minified = json.dumps(
            running,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        with self.assertRaisesRegex(
            ContractError,
            "callbackId reused with different payload bytes",
        ):
            ledger.accept(
                minified,
                callback_path=self.callback_path,
                idempotency_key=RUNNING_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_conflicting_terminal_callback_is_rejected(self) -> None:
        ledger = CallbackLedger()
        self.accept_callback(ledger, "running.json", RUNNING_CALLBACK_ID)
        self.accept_callback(ledger, "succeeded.json", SUCCEEDED_CALLBACK_ID)
        with self.assertRaisesRegex(
            ContractError,
            "invalid callback transition succeeded->failed",
        ):
            self.accept_callback(
                ledger,
                "failed.json",
                "00000000-0000-4000-8000-00000000000a",
            )

    def test_idempotency_header_must_equal_callback_id(self) -> None:
        with self.assertRaisesRegex(
            ContractError,
            "Idempotency-Key does not match callbackId",
        ):
            validate_callback_request(
                self.documents["callback/running.json"],
                callback_path=self.callback_path,
                idempotency_key=SUCCEEDED_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_callback_path_must_equal_the_job_path(self) -> None:
        with self.assertRaisesRegex(
            ContractError,
            "callback path does not match jobId",
        ):
            validate_callback_request(
                self.documents["callback/running.json"],
                callback_path=self.callback_path.replace(
                    FIXTURE_JOB_ID,
                    "00000000-0000-4000-8000-000000000099",
                ),
                idempotency_key=RUNNING_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_success_artifact_prefix_is_scope_bound(self) -> None:
        callback = json.loads(self.documents["callback/succeeded.json"])
        callback["adapterS3Uri"] = callback["adapterS3Uri"].replace(
            FIXTURE_JOB_ID,
            "00000000-0000-4000-8000-000000000099",
        )
        with self.assertRaisesRegex(
            ContractError,
            "adapterS3Uri is outside the callback job prefix",
        ):
            validate_callback_request(
                render_json_document(callback),
                callback_path=self.callback_path,
                idempotency_key=SUCCEEDED_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_status_specific_fields_are_exact(self) -> None:
        callback = json.loads(self.documents["callback/succeeded.json"])
        callback["errorCode"] = "INTERNAL_ERROR"
        with self.assertRaisesRegex(ContractError, "succeeded callback fields differ"):
            validate_callback_request(
                render_json_document(callback),
                callback_path=self.callback_path,
                idempotency_key=SUCCEEDED_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_callback_size_is_bounded_before_json_parsing(self) -> None:
        with self.assertRaisesRegex(ContractError, "exceeds 65536"):
            validate_callback_request(
                b"x" * (MAX_CALLBACK_BYTES + 1),
                callback_path=self.callback_path,
                idempotency_key=RUNNING_CALLBACK_ID,
                configured_bucket="contract-fixture",
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_ack_must_match_the_callback(self) -> None:
        callback = json.loads(self.documents["callback/succeeded.json"])
        ack = json.loads(self.documents["callback/accepted-ack.json"])
        ack["jobId"] = "00000000-0000-4000-8000-000000000099"
        with self.assertRaisesRegex(ContractError, "ack jobId mismatch"):
            validate_ack(
                render_json_document(ack),
                callback=callback,
                expected_disposition="accepted",
            )

    def test_cancel_timestamp_cannot_follow_updated_at(self) -> None:
        control = json.loads(self.documents["control/cancel.json"])
        control["cancelRequestedAt"] = "2026-07-23T21:45:31-04:00"
        with self.assertRaisesRegex(
            ContractError,
            "cancelRequestedAt cannot be after updatedAt",
        ):
            validate_control_response(
                render_json_document(control),
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_cancel_action_cannot_revert_to_continue(self) -> None:
        ledger = ControlSnapshotLedger()
        self.observe_control(ledger, "continue.json")
        self.observe_control(ledger, "cancel.json")
        reversal = json.loads(self.documents["control/continue.json"])
        reversal["revision"] = 3
        reversal["updatedAt"] = "2026-07-23T21:46:00-04:00"
        with self.assertRaisesRegex(
            ContractError,
            "cancel action cannot revert to continue",
        ):
            ledger.observe(
                render_json_document(reversal),
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_control_revision_cannot_change_payload(self) -> None:
        ledger = ControlSnapshotLedger()
        self.observe_control(ledger, "continue.json")
        changed = json.loads(self.documents["control/continue.json"])
        changed["updatedAt"] = "2026-07-23T21:45:01-04:00"
        with self.assertRaisesRegex(
            ContractError,
            "control revision reused with different payload bytes",
        ):
            ledger.observe(
                render_json_document(changed),
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_control_revision_cannot_move_backward(self) -> None:
        ledger = ControlSnapshotLedger()
        self.observe_control(ledger, "cancel.json")
        with self.assertRaisesRegex(ContractError, "control revision moved backward"):
            self.observe_control(ledger, "continue.json")

    def test_terminal_control_event_is_immutable(self) -> None:
        ledger = ControlSnapshotLedger()
        self.observe_control(ledger, "terminal.json")
        changed = json.loads(self.documents["control/terminal.json"])
        changed["revision"] = 4
        changed["terminalEventId"] = RUNNING_CALLBACK_ID
        with self.assertRaisesRegex(ContractError, "terminal control event changed"):
            ledger.observe(
                render_json_document(changed),
                expected_job_id=FIXTURE_JOB_ID,
                expected_user_id=FIXTURE_USER_ID,
                expected_lora_id=FIXTURE_LORA_ID,
            )

    def test_cancel_terminal_event_can_match_the_canceled_callback(self) -> None:
        terminal = json.loads(self.documents["control/terminal.json"])
        self.assertEqual(terminal["terminalEventId"], CANCELED_CALLBACK_ID)


if __name__ == "__main__":
    unittest.main()
