#!/usr/bin/env python3
"""Compile one NVX module payload to SPIR-V for the opt-in layer runtime.

The payload is read from stdin and the validated SPIR-V is written to stdout.
The helper accepts either raw ASCII PTX or a CUDA fatbin containing PTX. It
does not write the input payload or generated GLSL to a persistent path; the
GLSL compiler's temporary directory is removed before returning.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from .dlss_fatbin import FATBIN_KIND_PTX, FATBIN_MAGIC_BYTES, decompress_ptx_entry, scan_fatbins
    from .ptx_glsl import (
        PtxTranslationError,
        compile_glsl,
        register_storage_word_count,
        shared_storage_word_count,
        translate_kernel,
        translate_wmma_dispatch_kernel,
        wmma_instance_count,
    )
    from .ptx_ir import PtxParseError, parse_ptx
except ImportError:  # Direct execution from the tools directory.
    from dlss_fatbin import FATBIN_KIND_PTX, FATBIN_MAGIC_BYTES, decompress_ptx_entry, scan_fatbins
    from ptx_glsl import (
        PtxTranslationError,
        compile_glsl,
        register_storage_word_count,
        shared_storage_word_count,
        translate_kernel,
        translate_wmma_dispatch_kernel,
        wmma_instance_count,
    )
    from ptx_ir import PtxParseError, parse_ptx


def _find_kernel(payload: bytes, entry_name: str):
    if payload.startswith(FATBIN_MAGIC_BYTES) or FATBIN_MAGIC_BYTES in payload[:4096]:
        records, warnings = scan_fatbins(payload)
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

    try:
        module = parse_ptx(payload)
    except (PtxParseError, UnicodeError) as exc:
        raise ValueError("NVX module payload is neither raw PTX nor a supported fatbin") from exc
    matches = [kernel for kernel in module.kernels if kernel.name == entry_name]
    if len(matches) != 1:
        raise ValueError(f"expected one PTX kernel named {entry_name!r}, found {len(matches)}")
    return module, matches[0]


def _mark_wmma_bridge_dont_inline(code: bytes) -> bytes:
    """Set DontInline on the generated native WMMA bridge functions.

    glslc emits the bridge as a normal SPIR-V function.  Keeping that function
    call boundary is important for large PWIN kernels: the same bridge is
    called hundreds of times, and allowing a consumer to inline every call
    can multiply the driver compiler's intermediate representation.  Both the
    operation-indexed wrapper and its cooperative-matrix body are marked so
    the generic PTX control-flow interpreter does not re-expand either one at
    every WMMA program-counter case.  This pass changes only the SPIR-V
    function-control hint and leaves the shader operations and interface
    untouched.
    """
    if len(code) < 20 or len(code) % 4:
        return code
    words = list(struct.unpack(f"<{len(code) // 4}I", code))
    function_ids: set[int] = set()
    cursor = 5
    while cursor < len(words):
        instruction = words[cursor]
        word_count = instruction >> 16
        opcode = instruction & 0xFFFF
        if word_count == 0 or cursor + word_count > len(words):
            return code
        if opcode == 5 and word_count >= 3:  # OpName
            name_bytes = struct.pack(
                f"<{word_count - 2}I", *words[cursor + 2:cursor + word_count]
            ).split(b"\0", 1)[0]
            if name_bytes.startswith((
                b"ptx_wmma_dynamic(",
                b"ptx_wmma_m16n16k16_f16(",
                b"ptx_mma_m16n8k16_f16(",
            )) or name_bytes.startswith((
                b"ptx_exec_page_",
                b"ptx_replay_page_",
                b"ptx_replay_capture(",
                b"ptx_replay_wmma(",
            )):
                function_ids.add(words[cursor + 1])
        cursor += word_count
    if not function_ids:
        return code
    cursor = 5
    changed = False
    while cursor < len(words):
        instruction = words[cursor]
        word_count = instruction >> 16
        opcode = instruction & 0xFFFF
        if opcode == 54 and word_count >= 4 and words[cursor + 2] in function_ids:
            words[cursor + 3] |= 0x2  # FunctionControl DontInline
            changed = True
        cursor += word_count
    if not changed:
        return code
    return struct.pack(f"<{len(words)}I", *words)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--block-x", type=int)
    parser.add_argument("--block-y", type=int)
    parser.add_argument("--block-z", type=int)
    parser.add_argument("--surface-format", choices=("uint", "float"), default="uint")
    parser.add_argument("--glslc", default="glslc")
    args = parser.parse_args(argv)
    try:
        payload = sys.stdin.buffer.read()
        if not payload:
            raise ValueError("empty NVX module payload")
        module, kernel = _find_kernel(payload, args.entry)
        phase = os.environ.get("DLSSAMD_RUNTIME_PHASE")
        effective_kernel = kernel
        metadata_path = os.environ.get("DLSSAMD_RUNTIME_METADATA_PATH")
        if metadata_path:
            register_text = "\n".join(effective_kernel.directives)
            register_match = re.search(r"^\.reg\s+\.b32\s+%r<(\d+)>$", register_text, re.MULTILINE)
            segmented_replay = os.environ.get("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY") not in {
                None, "", "0"
            } or os.environ.get("DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY") not in {
                None, "", "0"
            }
            metadata = {
                "entry": effective_kernel.name,
                "instruction_count": len(effective_kernel.instructions),
                "r_count": int(register_match.group(1)) if register_match else 0,
                "wmma_count": wmma_instance_count(effective_kernel),
                "storage_words": register_storage_word_count(
                    effective_kernel, all_registers=segmented_replay
                ),
                "shared_words": shared_storage_word_count(effective_kernel),
            }
            with open(metadata_path, "w", encoding="ascii") as metadata_file:
                json.dump(metadata, metadata_file, sort_keys=True)
                metadata_file.write("\n")
        workgroup_size = None
        if all(value is not None for value in (args.block_x, args.block_y, args.block_z)):
            workgroup_size = (args.block_x, args.block_y, args.block_z)
            if any(value <= 0 for value in workgroup_size):
                raise ValueError(f"launch block must be positive, got {workgroup_size}")
            if workgroup_size[0] * workgroup_size[1] * workgroup_size[2] > 1024:
                raise ValueError(f"launch block exceeds the Vulkan workgroup limit: {workgroup_size}")
        if phase == "wmma_dispatch":
            glsl = translate_wmma_dispatch_kernel(
                effective_kernel,
                workgroup_size=workgroup_size,
            )
        else:
            glsl = translate_kernel(
                effective_kernel,
                workgroup_size=workgroup_size,
                surface_format=args.surface_format,
            )
        with tempfile.TemporaryDirectory(prefix="amdlss-runtime-compile-") as directory:
            spv_path = Path(directory) / "kernel.spv"
            compile_glsl(glsl, spv_path, glslc=args.glslc)
            validator = shutil.which("spirv-val")
            if validator:
                subprocess.run([validator, str(spv_path)], check=True)
            shader_code = spv_path.read_bytes()
            if os.environ.get("DLSSAMD_SPIRV_DONT_INLINE_WMMA") not in {None, "", "0"}:
                shader_code = _mark_wmma_bridge_dont_inline(shader_code)
            sys.stdout.buffer.write(shader_code)
            sys.stdout.buffer.flush()
    except (OSError, ValueError, PtxParseError, PtxTranslationError, subprocess.CalledProcessError) as exc:
        print(f"ptx_runtime_compile: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
