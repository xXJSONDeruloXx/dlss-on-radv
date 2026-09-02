#!/usr/bin/env python3
"""Inspect a user-supplied NVIDIA NGX DLL without emitting PTX by default."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dlss_fatbin import FatbinError, inspect_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan a PE/DLL for CUDA fatbins and analyze embedded PTX metadata."
    )
    parser.add_argument("input", type=Path, help="DLL or host binary to inspect")
    parser.add_argument(
        "--extract-dir",
        type=Path,
        help="explicitly write decoded PTX files to this local directory",
    )
    parser.add_argument("--expect-fatbins", type=int)
    parser.add_argument("--expect-ptx", type=int)
    parser.add_argument("--expect-entries", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = inspect_path(args.input, extract_dir=args.extract_dir)
        expectations = {
            "fatbins_found": args.expect_fatbins,
            "ptx_modules": args.expect_ptx,
            "ptx_entry_points": args.expect_entries,
        }
        mismatches = [
            f"{key}: expected {expected}, got {manifest[key]}"
            for key, expected in expectations.items()
            if expected is not None and manifest[key] != expected
        ]
        if mismatches:
            raise FatbinError("; ".join(mismatches))
    except FatbinError as exc:
        print(f"dlss_inspect: error: {exc}", file=sys.stderr)
        return 2

    json.dump(manifest, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
