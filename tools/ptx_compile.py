#!/usr/bin/env python3
"""Compile one explicitly selected PTX kernel through the prototype GLSL path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from .ptx_glsl import PtxTranslationError, compile_glsl, translate_module
    from .ptx_ir import PtxParseError, parse_ptx
except ImportError:  # Direct execution from the tools directory.
    from ptx_glsl import PtxTranslationError, compile_glsl, translate_module
    from ptx_ir import PtxParseError, parse_ptx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checked PTX-to-GLSL/SPIR-V compiler")
    parser.add_argument("input", type=Path, help="decoded PTX source")
    parser.add_argument("--entry", required=True)
    parser.add_argument("--glsl", type=Path, help="write generated GLSL")
    parser.add_argument("--spv", type=Path, help="compile generated GLSL to SPIR-V with glslc")
    args = parser.parse_args(argv)
    try:
        source = args.input.read_bytes()
        glsl = translate_module(parse_ptx(source), args.entry)
        if args.glsl:
            args.glsl.parent.mkdir(parents=True, exist_ok=True)
            args.glsl.write_text(glsl, encoding="ascii")
        if args.spv:
            args.spv.parent.mkdir(parents=True, exist_ok=True)
            compile_glsl(glsl, args.spv)
        if not args.glsl and not args.spv:
            sys.stdout.write(glsl)
    except (OSError, PtxParseError, PtxTranslationError) as exc:
        print(f"ptx_compile: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
