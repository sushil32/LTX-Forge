from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .pipeline import CompressionPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ltx-forge", description="LTX-Forge model compression toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_parser = subparsers.add_parser("plan", help="Print the execution plan for a config")
    plan_parser.add_argument("--config", required=True, help="Path to a JSON config file")

    compress_parser = subparsers.add_parser("compress", help="Run the compression pipeline")
    compress_parser.add_argument("--config", required=True, help="Path to a JSON config file")
    compress_parser.add_argument("--dry-run", action="store_true", help="Return the plan without loading model files")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = CompressionPipeline.from_json_file(Path(args.config))

    if args.command == "plan":
        print(json.dumps(pipeline.plan(), indent=2, sort_keys=True))
        return 0

    if args.command == "compress":
        print(json.dumps(pipeline.run(dry_run=args.dry_run), indent=2, sort_keys=True))
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2
