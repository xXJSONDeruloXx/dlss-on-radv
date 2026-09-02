#!/usr/bin/env python3
"""Parse every recovered PTX module and report normalized-IR coverage."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from dlss_fatbin import FatbinError, FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
from ptx_ir import PtxParseError, parse_ptx


def check_path(path: Path) -> dict:
    data = path.read_bytes()
    records, warnings = scan_fatbins(data)
    modules = 0
    kernels = 0
    instructions = 0
    targets: Counter[str] = Counter()
    opcodes: Counter[str] = Counter()
    parse_errors: list[str] = []
    for record in records:
        for entry in record.entries:
            if entry.kind != FATBIN_KIND_PTX:
                continue
            modules += 1
            try:
                module = parse_ptx(decompress_ptx_entry(entry))
            except (FatbinError, PtxParseError) as exc:
                parse_errors.append(f"0x{record.header.offset:x}: {exc}")
                continue
            kernels += len(module.kernels)
            instructions += module.instruction_count
            targets[module.target] += 1
            opcodes.update(module.opcode_counts)
    return {
        "schema": 1,
        "file": path.name,
        "fatbins": len(records),
        "ptx_modules": modules,
        "kernels": kernels,
        "instructions": instructions,
        "targets": dict(sorted(targets.items())),
        "unique_opcodes": len(opcodes),
        "opcode_counts": dict(sorted(opcodes.items())),
        "scan_warnings": warnings,
        "parse_errors": parse_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse the recovered DLSS PTX corpus")
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        report = check_path(args.input)
    except (OSError, FatbinError, PtxParseError) as exc:
        print(f"ptx_check: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if report["parse_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
