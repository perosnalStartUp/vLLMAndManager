"""Command-line entrypoint for Dataset Builder local preflight."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import NoReturn

from dataset_builder import __version__
from dataset_builder.config import ConfigurationError, DatasetBuilderSettings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dataset-builder")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser(
        "preflight",
        help="validate local roots and required T0 dataset contracts",
    )
    preflight.add_argument("--source-root", required=True)
    preflight.add_argument("--workspace-root", required=True)
    preflight.add_argument("--output-root", required=True)
    preflight.add_argument("--contract-root", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    if args.command != "preflight":
        raise AssertionError("argparse accepted an unsupported command")
    try:
        settings = DatasetBuilderSettings.from_paths(
            source_root=args.source_root,
            workspace_root=args.workspace_root,
            output_root=args.output_root,
            contract_root=args.contract_root,
        )
    except ConfigurationError as error:
        print(
            json.dumps(
                {
                    "errorCode": "INVALID_CONFIGURATION",
                    "message": str(error),
                },
                separators=(",", ":"),
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            settings.public_summary(),
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    return 0


def entrypoint() -> NoReturn:
    raise SystemExit(main())
