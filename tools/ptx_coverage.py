#!/usr/bin/env python3
"""Report how much of the supplied PTX corpus the checked backend accepts.

This is a capability report only.  It parses and translates in memory and does
not write recovered NVIDIA PTX unless a caller separately opts into extraction
with the inspection tool.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

try:
    from .dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
    from .ptx_glsl import PtxTranslationError, translate_module
    from .ptx_ir import PtxParseError, parse_ptx
except ImportError:
    from dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
    from ptx_glsl import PtxTranslationError, translate_module
    from ptx_ir import PtxParseError, parse_ptx


def coverage(path: Path) -> dict:
    records, scan_warnings = scan_fatbins(path.read_bytes())
    parse_errors = 0
    translated = 0
    rejected = 0
    modules = 0
    kernels = 0
    rejection_reasons: collections.Counter[str] = collections.Counter()

    for record in records:
        for entry in record.entries:
            if entry.kind != FATBIN_KIND_PTX:
                continue
            modules += 1
            try:
                module = parse_ptx(decompress_ptx_entry(entry))
            except (PtxParseError, ValueError) as exc:
                parse_errors += 1
                rejection_reasons["parse: " + str(exc)] += 1
                continue
            for kernel in module.kernels:
                kernels += 1
                try:
                    translate_module(module, kernel.name)
                except PtxTranslationError as exc:
                    rejected += 1
                    rejection_reasons[str(exc)] += 1
                else:
                    translated += 1

    return {
        "input": str(path),
        "fatbins": len(records),
        "scan_warnings": scan_warnings,
        "ptx_modules": modules,
        "kernels": kernels,
        "translated_kernels": translated,
        "rejected_kernels": rejected,
        "parse_errors": parse_errors,
        "rejection_reasons": dict(rejection_reasons.most_common()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(coverage(args.input), indent=2, sort_keys=True))
    except (OSError, ValueError) as exc:
        print(f"ptx_coverage: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
