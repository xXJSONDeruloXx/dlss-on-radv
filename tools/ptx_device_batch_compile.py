#!/usr/bin/env python3
"""Compile every kernel accepted by the prototype from an in-place DLL.

This is a device-local capability report.  It never writes decoded PTX or
generated GLSL; each generated SPIR-V module is temporary and removed after
validation.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

try:
    from .dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
    from .ptx_glsl import PtxTranslationError, compile_glsl, translate_module
    from .ptx_ir import PtxParseError, parse_ptx
except ImportError:
    from dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
    from ptx_glsl import PtxTranslationError, compile_glsl, translate_module
    from ptx_ir import PtxParseError, parse_ptx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--max-kernels", type=int, default=0)
    args = parser.parse_args(argv)
    validator = shutil.which("spirv-val")
    compiled = rejected = failed = 0
    try:
        records, warnings = scan_fatbins(args.input.read_bytes())
        if warnings:
            raise ValueError("fatbin scan warnings: " + "; ".join(warnings))
        for record in records:
            for entry in record.entries:
                if entry.kind != FATBIN_KIND_PTX:
                    continue
                module = parse_ptx(decompress_ptx_entry(entry))
                for kernel in module.kernels:
                    if args.max_kernels and compiled + rejected + failed >= args.max_kernels:
                        break
                    try:
                        glsl = translate_module(module, kernel.name)
                    except PtxTranslationError as exc:
                        rejected += 1
                        print(f"reject entry={kernel.name} reason={exc}")
                        continue
                    try:
                        with tempfile.TemporaryDirectory(prefix="amdlss-device-batch-") as directory:
                            spv_path = Path(directory) / "kernel.spv"
                            compile_glsl(glsl, spv_path)
                            if validator:
                                subprocess.run([validator, str(spv_path)], check=True)
                    except (OSError, subprocess.CalledProcessError, PtxTranslationError) as exc:
                        failed += 1
                        print(f"fail entry={kernel.name} reason={exc}")
                    else:
                        compiled += 1
                        print(f"pass entry={kernel.name} instructions={len(kernel.instructions)}")
                if args.max_kernels and compiled + rejected + failed >= args.max_kernels:
                    break
            if args.max_kernels and compiled + rejected + failed >= args.max_kernels:
                break
    except (OSError, ValueError, PtxParseError) as exc:
        print(f"ptx_device_batch_compile: error: {exc}")
        return 2
    print(f"summary compiled={compiled} rejected={rejected} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
