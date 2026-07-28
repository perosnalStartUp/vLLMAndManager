"""Local, package and deployment preflight commands."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

from training_worker.aws_adapters import AwsAdapterError
from training_worker.contracts import validate_bucket_name
from training_worker.preflight import PreflightError, run_preflight
from training_worker.qlora import QloraRuntimeConfig
from training_worker.runtime import RuntimeHealth, RuntimeStartupError, run_runtime
from training_worker.runtime_config import (
    RuntimeConfig,
    RuntimeConfigurationError,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="training-worker")
    subcommands = result.add_subparsers(dest="command", required=True)
    preflight = subcommands.add_parser("preflight")
    preflight.add_argument("--bucket", required=True)
    preflight.add_argument("--working-max-lora-rank", required=True, type=int)
    package = subcommands.add_parser("package-preflight")
    package.add_argument("--require-linux-amd64", action="store_true")
    package.add_argument("--require-cuda", action="store_true")
    subcommands.add_parser("runtime-preflight")
    run = subcommands.add_parser("run")
    run.add_argument("--once", action="store_true")
    subcommands.add_parser("health")
    return result


def _error(message: str) -> int:
    print(
        json.dumps(
            {"errorCode": "INVALID_CONFIGURATION", "message": message},
            separators=(",", ":"),
            sort_keys=True,
        ),
    )
    return 2


def _runtime_error(message: str = "Training worker runtime failed.") -> int:
    print(
        json.dumps(
            {
                "errorCode": "RUNTIME_FAILED",
                "message": message,
            },
            separators=(",", ":"),
            sort_keys=True,
        ),
    )
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "package-preflight":
        try:
            report = run_preflight(
                require_linux_amd64=args.require_linux_amd64,
                require_cuda=args.require_cuda,
            )
        except (PreflightError, RuntimeError) as error:
            return _error(str(error))
        print(
            json.dumps(
                {"status": "ready", **report.as_dict()},
                separators=(",", ":"),
                sort_keys=True,
            ),
        )
        return 0
    if args.command == "runtime-preflight":
        try:
            config = RuntimeConfig.from_environment(os.environ)
            QloraRuntimeConfig(
                workspace_root=config.workspace_root,
                model_cache_root=config.model_cache_root,
            )
            report = run_preflight(
                require_linux_amd64=True,
                require_cuda=True,
            )
        except (
            PreflightError,
            RuntimeConfigurationError,
            RuntimeError,
            ValueError,
        ) as error:
            return _error(str(error))
        print(
            json.dumps(
                {
                    "status": "ready",
                    "configuration": config.redacted_summary(),
                    "runtime": report.as_dict(),
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        return 0
    if args.command == "health":
        try:
            config = RuntimeConfig.from_environment(os.environ)
            ready = RuntimeHealth(config).is_ready()
        except (RuntimeConfigurationError, RuntimeError, ValueError):
            ready = False
        print(
            json.dumps(
                {"status": "ready" if ready else "unhealthy"},
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        return 0 if ready else 1
    if args.command == "run":
        try:
            config = RuntimeConfig.from_environment(os.environ)
            result = run_runtime(config, once=args.once)
        except RuntimeConfigurationError as error:
            return _error(str(error))
        except (AwsAdapterError, PreflightError, RuntimeStartupError, ValueError) as error:
            return _runtime_error(str(error))
        except Exception:
            return _runtime_error()
        if args.once:
            assert result is not None
            print(
                json.dumps(
                    {
                        "jobId": result.job_id,
                        "outcome": result.outcome.value,
                        "status": "completed",
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        return 0
    if args.command == "preflight":
        try:
            bucket = validate_bucket_name(args.bucket)
            rank = args.working_max_lora_rank
            if isinstance(rank, bool) or rank < 8:
                raise ValueError("working-max-lora-rank must be at least the frozen rank 8")
        except ValueError as error:
            return _error(str(error))
        print(
            json.dumps(
                {
                    "bucket": bucket,
                    "jobsPerWorker": 1,
                    "profile": "qwen-7b-qlora-v1",
                    "status": "ready",
                    "workingMaxLoraRank": rank,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        return 0
    raise AssertionError("argparse accepted an unknown command")


def entrypoint() -> None:
    raise SystemExit(main())
