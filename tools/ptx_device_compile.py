#!/usr/bin/env python3
"""Compile one selected PTX kernel from a DLL in place without extracting PTX.

The input DLL stays on the SteamOS device.  Decoded PTX and generated GLSL are
held in memory or short-lived temporary files only; the command reports the
translation/validation result and does not materialize a proprietary corpus.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from .dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
    from .ptx_glsl import PtxTranslationError, compile_glsl, translate_module
    from .ptx_ir import PtxParseError, parse_ptx
except ImportError:  # Direct execution from the tools directory.
    from dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins
    from ptx_glsl import PtxTranslationError, compile_glsl, translate_module
    from ptx_ir import PtxParseError, parse_ptx


def _find_kernel(path: Path, entry_name: str):
    records, warnings = scan_fatbins(path.read_bytes())
    if warnings:
        raise ValueError("fatbin scan warnings: " + "; ".join(warnings))
    matches = []
    for record in records:
        for entry in record.entries:
            if entry.kind != FATBIN_KIND_PTX:
                continue
            module = parse_ptx(decompress_ptx_entry(entry))
            for kernel in module.kernels:
                if kernel.name == entry_name:
                    matches.append((module, kernel))
    if len(matches) != 1:
        raise ValueError(f"expected one PTX kernel named {entry_name!r}, found {len(matches)}")
    return matches[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--debug-glsl", type=Path, help="explicitly write generated GLSL for local debugging")
    args = parser.parse_args(argv)
    try:
        module, kernel = _find_kernel(args.input, args.entry)
        glsl = translate_module(module, kernel.name)
        if args.debug_glsl:
            args.debug_glsl.write_text(glsl, encoding="ascii")
        with tempfile.TemporaryDirectory(prefix="amdlss-device-compile-") as directory:
            spv_path = Path(directory) / "kernel.spv"
            compile_glsl(glsl, spv_path)
            validator = shutil.which("spirv-val")
            if validator:
                subprocess.run([validator, str(spv_path)], check=True)
            print(
                f"status=pass entry={kernel.name} instructions={len(kernel.instructions)} "
                f"glsl_bytes={len(glsl.encode('ascii'))} spv_bytes={spv_path.stat().st_size}"
            )
    except (OSError, ValueError, PtxParseError, PtxTranslationError, subprocess.CalledProcessError) as exc:
        print(f"ptx_device_compile: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
