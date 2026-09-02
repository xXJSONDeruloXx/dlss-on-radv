from __future__ import annotations

import struct
import unittest
import os
from pathlib import Path

from tools.dlss_fatbin import (
    FATBIN_KIND_PTX,
    FATBIN_MAGIC,
    FatbinError,
    analyze_ptx,
    decompress_ptx_entry,
    inspect_bytes,
    inspect_path,
    lz4_decompress_block,
    parse_fatbin_at,
)
from tools.ptx_ir import parse_ptx
from tools.ptx_glsl import (
    PtxTranslationError,
    expand_fixed_wmma_loops,
    register_storage_word_count,
    translate_kernel,
    translate_module,
    wmma_instance_count,
)
from tools.ptx_runtime_compile import _find_kernel, _mark_wmma_bridge_dont_inline


def _lz4_literal(value: bytes) -> bytes:
    length = len(value)
    token = min(length, 15) << 4
    encoded = bytearray([token])
    if length >= 15:
        remaining = length - 15
        while remaining >= 255:
            encoded.append(255)
            remaining -= 255
        encoded.append(remaining)
    encoded.extend(value)
    return bytes(encoded)


def _synthetic_fatbin(ptx: bytes) -> bytes:
    compressed = _lz4_literal(ptx)
    padded_size = (len(compressed) + 7) & ~7
    entry = bytearray(0x48)
    struct.pack_into("<HHIQQ", entry, 0, FATBIN_KIND_PTX, 0x0101, 0x48, padded_size, len(compressed))
    struct.pack_into("<II", entry, 0x14, 0x40, 7 << 16 | 8)
    struct.pack_into("<I", entry, 0x1C, 89)
    struct.pack_into("<Q", entry, 0x28, 0x2041)
    struct.pack_into("<Q", entry, 0x38, len(ptx))
    body = bytes(entry) + compressed + bytes(padded_size - len(compressed))
    return struct.pack("<IHHQ", FATBIN_MAGIC, 1, 16, len(body)) + body


class FatbinTests(unittest.TestCase):
    def test_lz4_overlap_copy(self) -> None:
        compressed = bytes.fromhex("2a 0d 0a 02 00")
        self.assertEqual(lz4_decompress_block(compressed, 16), b"\r\n" * 8)

    def test_lz4_rejects_bad_offset(self) -> None:
        with self.assertRaises(FatbinError):
            lz4_decompress_block(bytes.fromhex("00 01 00"), 4)

    def test_synthetic_fatbin(self) -> None:
        ptx = b".version 8.7\n.target sm_89\n.address_size 64\n.entry test_kernel() { ret; }\n"
        data = _synthetic_fatbin(ptx)
        record = parse_fatbin_at(data, 0)
        self.assertEqual(len(record.entries), 1)
        source = decompress_ptx_entry(record.entries[0])
        self.assertEqual(analyze_ptx(source).entry_names, ("test_kernel",))

        manifest = inspect_bytes(data, file_name="synthetic.fatbin")
        self.assertEqual(manifest["fatbins_found"], 1)
        self.assertEqual(manifest["ptx_modules"], 1)
        self.assertEqual(manifest["ptx_entry_points"], 1)

    def test_runtime_compiler_accepts_raw_ptx_and_fatbin(self) -> None:
        ptx = b".version 8.7\n.target sm_89\n.address_size 64\n.entry test_kernel() { ret; }\n"
        raw_module, raw_kernel = _find_kernel(ptx, "test_kernel")
        self.assertEqual(raw_module.kernels[0].name, "test_kernel")
        self.assertEqual(raw_kernel.name, "test_kernel")
        fatbin_module, fatbin_kernel = _find_kernel(_synthetic_fatbin(ptx), "test_kernel")
        self.assertEqual(fatbin_module.kernels[0].name, "test_kernel")
        self.assertEqual(fatbin_kernel.name, "test_kernel")

    def test_supplied_dll_matches_report(self) -> None:
        dll = Path(__file__).parents[1] / "nvngx_dlss.dll"
        if not dll.is_file():
            self.skipTest("user-supplied nvngx_dlss.dll is not present")
        manifest = inspect_path(dll)
        self.assertEqual(manifest["fatbins_found"], 169)
        self.assertEqual(manifest["fatbins_with_ptx"], 169)
        self.assertEqual(manifest["ptx_modules"], 169)
        self.assertEqual(manifest["ptx_entry_points"], 182)
        self.assertEqual(manifest["unique_ptx_entry_points"], 182)
        self.assertEqual(manifest["ptx_versions"], {"7.8": 6, "8.7": 163})
        self.assertEqual(manifest["ptx_targets"], {"sm_80": 6, "sm_89": 163})
        self.assertEqual(manifest["compression_modes"], {"lz4": 169})
        self.assertEqual(manifest["fatbin_entry_counts"], {"elf": 670, "ptx": 169})

    def test_supplied_dll_parses_to_ir(self) -> None:
        dll = Path(__file__).parents[1] / "nvngx_dlss.dll"
        if not dll.is_file():
            self.skipTest("user-supplied nvngx_dlss.dll is not present")
        data = dll.read_bytes()
        from tools.dlss_fatbin import FATBIN_KIND_PTX, decompress_ptx_entry, scan_fatbins

        records, warnings = scan_fatbins(data)
        self.assertEqual(warnings, [])
        module_count = 0
        kernel_count = 0
        instruction_count = 0
        for record in records:
            for entry in record.entries:
                if entry.kind != FATBIN_KIND_PTX:
                    continue
                module = parse_ptx(decompress_ptx_entry(entry))
                module_count += 1
                kernel_count += len(module.kernels)
                instruction_count += module.instruction_count
        self.assertEqual(module_count, 169)
        self.assertEqual(kernel_count, 182)
        self.assertGreater(instruction_count, 450_000)

    def test_checked_glsl_backend_and_explicit_fragment_gate(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "simple_scalar.ptx"
        glsl = translate_module(parse_ptx(fixture.read_bytes()), "add_store_kernel")
        self.assertIn("ptx_load_u32(0u)", glsl)
        self.assertIn("ptx_output.data[gl_GlobalInvocationID.x]", glsl)
        self.assertIn("r[3] = r[1] + r[2];", glsl)

        matrix_fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry matrix_kernel()
{
.reg .b32 %r<2>;
mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r0, %r1}, {%r0, %r0, %r0, %r0}, {%r0, %r0}, {%r0, %r0};
ret;
}
"""
        matrix_glsl = translate_module(parse_ptx(matrix_fixture), "matrix_kernel")
        self.assertIn("ptx_mma_m16n8k16_f16", matrix_glsl)

        wmma_fixture = matrix_fixture.replace(
            b"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
            b"wmma.mma.sync.aligned.row.col.m16n16k16.f16.f16",
        ).replace(
            b"{%r0, %r1}, {%r0, %r0, %r0, %r0}, {%r0, %r0}, {%r0, %r0}",
            b"{%r0, %r1}, {%r0, %r0, %r0, %r0, %r0, %r0, %r0, %r0}, {%r0, %r0, %r0, %r0, %r0, %r0, %r0, %r0, %r0}, {%r0, %r0, %r0, %r0}",
        )
        wmma_fixture = wmma_fixture.replace(b"{%r0, %r1},", b"{%r0, %r1, %r0, %r1},", 1)
        wmma_fixture = wmma_fixture.replace(
            b"{" + b", ".join([b"%r0"] * 9) + b"}",
            b"{" + b", ".join([b"%r0"] * 8) + b"}",
            1,
        )
        wmma_glsl = translate_module(
            parse_ptx(wmma_fixture), "matrix_kernel", workgroup_size=(32, 1, 1)
        )
        self.assertIn("ptx_wmma_a_", wmma_glsl)
        self.assertIn("ptx_wmma_m16n16k16_f16", wmma_glsl)

        tid_fixture = Path(__file__).parent / "fixtures" / "simple_tid.ptx"
        tid_glsl = translate_module(parse_ptx(tid_fixture.read_bytes()), "tid_store_kernel")
        self.assertIn("gl_LocalInvocationID.x", tid_glsl)
        self.assertIn("r[1] = r[1] + 1u;", tid_glsl)
        launch_sized_glsl = translate_module(
            parse_ptx(tid_fixture.read_bytes()),
            "tid_store_kernel",
            workgroup_size=(8, 2, 1),
        )
        self.assertIn("layout(local_size_x = 8, local_size_y = 2, local_size_z = 1) in;", launch_sized_glsl)

        image_fixture = b""".version 8.7
.target sm_89
.address_size 64
.visible .entry image_kernel(.param .b8 p[16])
.maxntid 8, 8, 1
{
.reg .b64 %rd<2>;
.reg .b32 %r<3>;
.reg .f32 %f<5>;
ld.param.u64 %rd1, [p+0];
tex.base.2d.v4.f32.s32 {%f0,%f1,%f2,%f3}, [%rd1, {%r0,%r1}];
sust.p.2d.v4.b32.zero [%rd1, {%r0,%r1}], {%f0,%f1,%f2,%f3};
ret;
}
"""
        image_glsl = translate_module(parse_ptx(image_fixture), "image_kernel")
        self.assertIn("ptx_texture_sample", image_glsl)
        self.assertIn("ptx_surface_store", image_glsl)
        self.assertIn("binding = 131", image_glsl)

        branch_fixture = Path(__file__).parent / "fixtures" / "branch_scalar.ptx"
        branch_glsl = translate_module(parse_ptx(branch_fixture.read_bytes()), "branch_scalar_kernel")
        self.assertIn("if (!(p[1]))", branch_glsl)
        self.assertNotIn("ptx_pc", branch_glsl)

        math_fixture = Path(__file__).parent / "fixtures" / "math_scalar.ptx"
        math_glsl = translate_module(parse_ptx(math_fixture.read_bytes()), "math_scalar_kernel")
        self.assertIn("packHalf2x16", math_glsl)
        self.assertIn("fma(f[1], f[2], f[3])", math_glsl)
        self.assertIn("ptx_named_low", math_glsl)

        memory_fixture = Path(__file__).parent / "fixtures" / "memory_scalar.ptx"
        memory_glsl = translate_module(parse_ptx(memory_fixture.read_bytes()), "memory_scalar_kernel")
        self.assertIn("PtxGlobalMemory", memory_glsl)
        self.assertIn("ptx_global_load_u32", memory_glsl)
        self.assertNotIn("PtxAddressMap", memory_glsl)
        self.assertIn("ptx_resolve_global_address", memory_glsl)
        previous_address_map = os.environ.get("DLSSAMD_TRANSLATED_ADDRESS_MAP")
        os.environ["DLSSAMD_TRANSLATED_ADDRESS_MAP"] = "1"
        try:
            mapped_memory_glsl = translate_module(
                parse_ptx(memory_fixture.read_bytes()), "memory_scalar_kernel"
            )
        finally:
            if previous_address_map is None:
                os.environ.pop("DLSSAMD_TRANSLATED_ADDRESS_MAP", None)
            else:
                os.environ["DLSSAMD_TRANSLATED_ADDRESS_MAP"] = previous_address_map
        self.assertIn("PtxAddressMap", mapped_memory_glsl)

        shared_fixture = Path(__file__).parent / "fixtures" / "shared_scalar.ptx"
        shared_glsl = translate_module(parse_ptx(shared_fixture.read_bytes()), "shared_scalar_kernel")
        self.assertIn("shared uint ptx_shared_data[64]", shared_glsl)
        self.assertIn("barrier(); memoryBarrierShared();", shared_glsl)

        subgroup_fixture = Path(__file__).parent / "fixtures" / "subgroup_scalar.ptx"
        subgroup_glsl = translate_module(parse_ptx(subgroup_fixture.read_bytes()), "subgroup_scalar_kernel")
        self.assertIn("subgroupShuffleXor", subgroup_glsl)

        mma_fixture = Path(__file__).parent / "fixtures" / "mma_scalar.ptx"
        mma_glsl = translate_module(parse_ptx(mma_fixture.read_bytes()), "mma_scalar_kernel")
        self.assertIn("ptx_mma_m16n8k8_f16", mma_glsl)
        self.assertIn("ptx_mma_m16n8k16_f16", mma_glsl)
        self.assertIn("ptx_mma_m16n8k32_e4m3", mma_glsl)

        movmatrix_fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry movmatrix_kernel()
{
.reg .b32 %r<2>;
movmatrix.sync.aligned.m8n8.trans.b16 %r1, %r0;
ret;
}
"""
        movmatrix_glsl = translate_module(parse_ptx(movmatrix_fixture), "movmatrix_kernel")
        self.assertIn("subgroupShuffle", movmatrix_glsl)

        double_fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry double_literal_kernel()
{
.reg .f64 %fd<1>;
mov.f64 %fd0, 0d3E45798EE2308C3A;
ret;
}
"""
        double_glsl = translate_module(parse_ptx(double_fixture), "double_literal_kernel")
        self.assertIn("uint64BitsToDouble", double_glsl)

        atomic_fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry atomic_kernel()
{
.reg .f32 %f<2>;
.reg .b64 %rd<1>;
atom.global.add.f32 %f1, [%rd0], %f0;
ret;
}
"""
        atomic_glsl = translate_module(parse_ptx(atomic_fixture), "atomic_kernel")
        self.assertIn("PtxGlobalFloatMemory", atomic_glsl)
        self.assertIn("PtxGlobalFloatMemory(ptx_resolve_global_address", atomic_glsl)

        activemask_fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry activemask_kernel()
{
.reg .b32 %r<1>;
activemask.b32 %r0;
ret;
}
"""
        activemask_glsl = translate_module(parse_ptx(activemask_fixture), "activemask_kernel")
        self.assertIn("subgroupBallot(true)", activemask_glsl)

    def test_runtime_spirv_wmma_bridge_is_marked_dont_inline(self) -> None:
        names = [b"ptx_wmma_dynamic(\0", b"ptx_wmma_m16n16k16_f16(\0"]
        words = [0x07230203, 0x00010000, 0, 20, 0]
        function_positions = []
        for index, name in enumerate(names, start=7):
            name += b"\0" * ((4 - len(name) % 4) % 4)
            name_words = list(struct.unpack(f"<{len(name) // 4}I", name))
            words.extend([((2 + len(name_words)) << 16) | 5, index, *name_words])
            function_positions.append(len(words))
            words.extend([(5 << 16) | 54, 1, index, 0, 2])
        source = struct.pack(f"<{len(words)}I", *words)
        patched = _mark_wmma_bridge_dont_inline(source)
        self.assertNotEqual(source, patched)
        for function_position in function_positions:
            self.assertEqual(struct.unpack_from("<I", patched, (function_position + 3) * 4)[0], 2)

    def test_segmented_replay_expands_fixed_wmma_loop(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "loop_replay.ptx"
        kernel = parse_ptx(fixture.read_bytes()).kernels[0]
        self.assertEqual(wmma_instance_count(kernel), 2)
        expanded = expand_fixed_wmma_loops(kernel)
        self.assertEqual(wmma_instance_count(expanded), 2)
        self.assertEqual(
            sum(instruction.opcode.startswith("wmma.") for instruction in expanded.instructions),
            2,
        )
        previous_limit = os.environ.get("DLSSAMD_TRANSLATOR_SEGMENT_WMMA_LIMIT")
        previous_segmented = os.environ.get("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY")
        previous_index = os.environ.get("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX")
        previous_mode = os.environ.get("DLSSAMD_TRANSLATOR_WMMA_MODE")
        try:
            os.environ["DLSSAMD_TRANSLATOR_SEGMENT_WMMA_LIMIT"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SEGMENTED_REPLAY"] = "1"
            os.environ["DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX"] = "0"
            os.environ["DLSSAMD_TRANSLATOR_WMMA_MODE"] = "replay"
            self.assertGreater(register_storage_word_count(kernel, all_registers=True), 0)
            glsl = translate_kernel(
                kernel,
                workgroup_size=(32, 1, 1),
                surface_format="uint",
            )
        finally:
            if previous_limit is None:
                os.environ.pop("DLSSAMD_TRANSLATOR_SEGMENT_WMMA_LIMIT", None)
            else:
                os.environ["DLSSAMD_TRANSLATOR_SEGMENT_WMMA_LIMIT"] = previous_limit
            if previous_segmented is None:
                os.environ.pop("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY", None)
            else:
                os.environ["DLSSAMD_TRANSLATED_SEGMENTED_REPLAY"] = previous_segmented
            if previous_index is None:
                os.environ.pop("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX", None)
            else:
                os.environ["DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX"] = previous_index
            if previous_mode is None:
                os.environ.pop("DLSSAMD_TRANSLATOR_WMMA_MODE", None)
            else:
                os.environ["DLSSAMD_TRANSLATOR_WMMA_MODE"] = previous_mode
        self.assertIn("ptx_replay_capture", glsl)
        self.assertNotIn("while (true)", glsl)

    def test_wmma_replay_preserves_all_packed_ab_registers(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "wmma_native_probe.ptx"
        previous_mode = os.environ.get("DLSSAMD_TRANSLATOR_WMMA_MODE")
        try:
            os.environ["DLSSAMD_TRANSLATOR_WMMA_MODE"] = "replay"
            glsl = translate_module(
                parse_ptx(fixture.read_bytes()),
                "wmma_native_probe",
                workgroup_size=(32, 1, 1),
            )
        finally:
            if previous_mode is None:
                os.environ.pop("DLSSAMD_TRANSLATOR_WMMA_MODE", None)
            else:
                os.environ["DLSSAMD_TRANSLATOR_WMMA_MODE"] = previous_mode

        capture = next(
            line for line in glsl.splitlines()
            if "ptx_replay_capture(0u," in line
        )
        for index in range(16):
            self.assertIn(f"r_{index}", capture)
        self.assertIn("ptx_wmma_state_base + 7u] = a4", glsl)
        self.assertIn("ptx_wmma_state_base + 18u] = b7", glsl)
        self.assertIn("ptx_wmma_state_base + 23u +", glsl)

    def test_scalar_tiled_dispatch_uses_global_launch_builtins(self) -> None:
        fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry tiled_kernel()
{
.reg .b32 %r<2>;
mov.u32 %r1, %ctaid.x;
st.global.u32 [%r0], %r1;
ret;
}
"""
        names = (
            "DLSSAMD_TRANSLATED_SPLIT_SCALAR",
            "DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY",
            "DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH",
            "DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX",
        )
        previous = {name: os.environ.get(name) for name in names}
        try:
            os.environ["DLSSAMD_TRANSLATED_SPLIT_SCALAR"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH"] = "1"
            os.environ["DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX"] = "0"
            glsl = translate_module(
                parse_ptx(fixture),
                "tiled_kernel",
                workgroup_size=(16, 16, 1),
            )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.assertIn("layout(push_constant) uniform PtxDispatchInfo", glsl)
        self.assertIn("ptx_global_invocation_id", glsl)
        self.assertIn("ptx_dispatch_info.workgroup_base.x + gl_WorkGroupID.x", glsl)

    def test_scalar_shader_reset_reinitializes_replay_state_per_tile(self) -> None:
        fixture = b""".version 8.7
.target sm_89
.address_size 64
.entry reset_shared_kernel()
{
.shared .align 4 .b8 scratch[256];
.reg .b32 %r<4>;
mov.u32 %r1, %tid.x;
mov.u32 %r2, %r1;
mov.u32 %r3, %r2;
st.shared.u32 [scratch], %r3;
ld.shared.u32 %r0, [scratch];
ret;
}
"""
        names = (
            "DLSSAMD_TRANSLATED_SPLIT_SCALAR",
            "DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY",
            "DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH",
            "DLSSAMD_TRANSLATED_SCALAR_SHADER_RESET",
            "DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX",
            "DLSSAMD_TRANSLATOR_SEGMENT_INSTRUCTION_LIMIT",
        )
        previous = {name: os.environ.get(name) for name in names}
        try:
            os.environ["DLSSAMD_TRANSLATED_SPLIT_SCALAR"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_SHADER_RESET"] = "1"
            os.environ["DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX"] = "0"
            os.environ["DLSSAMD_TRANSLATOR_SEGMENT_INSTRUCTION_LIMIT"] = "2"
            glsl = translate_module(
                parse_ptx(fixture),
                "reset_shared_kernel",
                workgroup_size=(16, 16, 1),
            )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.assertIn("ptx_replay_new_tile", glsl)
        self.assertIn("ptx_dispatch_info.workgroup_base.w", glsl)
        self.assertIn("ptx_wmma_state.data[ptx_wmma_state_base + 2u]", glsl)
        self.assertIn("gl_LocalInvocationIndex", glsl)
        self.assertIn("memoryBarrierBuffer();", glsl)
        self.assertIn("barrier();", glsl)
        self.assertIn(") * 3u;", glsl)

    def test_scalar_segment_reduces_large_private_register_declarations(self) -> None:
        fixture = b""".version 8.7
.target sm_89
.address_size 64
.visible .entry sparse_kernel()
{
.reg .b32 %r<4096>;
.reg .f32 %f<4096>;
mov.u32 %r1, %ctaid.x;
st.global.u32 [%r0], %r1;
ret;
}
"""
        names = (
            "DLSSAMD_TRANSLATED_SPLIT_SCALAR",
            "DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY",
            "DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH",
            "DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX",
            "DLSSAMD_TRANSLATOR_SEGMENT_INSTRUCTION_LIMIT",
        )
        previous = {name: os.environ.get(name) for name in names}
        try:
            os.environ["DLSSAMD_TRANSLATED_SPLIT_SCALAR"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY"] = "1"
            os.environ["DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH"] = "1"
            os.environ["DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX"] = "0"
            os.environ["DLSSAMD_TRANSLATOR_SEGMENT_INSTRUCTION_LIMIT"] = "32"
            glsl = translate_module(
                parse_ptx(fixture),
                "sparse_kernel",
                workgroup_size=(16, 16, 1),
            )
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.assertNotIn("uint r[4096]", glsl)
        self.assertNotIn("float f[4096]", glsl)
        self.assertIn("uint r_0;", glsl)
        self.assertIn("uint r_1;", glsl)

    def test_image_helpers_use_bounded_observed_slot_count(self) -> None:
        fixture = b""".version 8.7
.target sm_89
.address_size 64
.visible .entry image_kernel(.param .b8 p[16])
{
.reg .b64 %rd<2>;
.reg .b32 %r<3>;
.reg .f32 %f<5>;
ld.param.u64 %rd1, [p+0];
tex.base.2d.v4.f32.s32 {%f0,%f1,%f2,%f3}, [%rd1, {%r0,%r1}];
sust.p.2d.v4.b32.zero [%rd1, {%r0,%r1}], {%f0,%f1,%f2,%f3};
ret;
}
"""
        previous = os.environ.get("DLSSAMD_TRANSLATED_IMAGE_SLOTS")
        try:
            os.environ["DLSSAMD_TRANSLATED_IMAGE_SLOTS"] = "2"
            glsl = translate_module(parse_ptx(fixture), "image_kernel")
        finally:
            if previous is None:
                os.environ.pop("DLSSAMD_TRANSLATED_IMAGE_SLOTS", None)
            else:
                os.environ["DLSSAMD_TRANSLATED_IMAGE_SLOTS"] = previous
        self.assertIn("i < 2u", glsl)
        self.assertIn("ptx_texture_1", glsl)
        self.assertIn("ptx_surface_1", glsl)
        self.assertNotIn("ptx_texture_2", glsl)
        self.assertNotIn("ptx_surface_2", glsl)

    def test_parameter_offsets_honor_explicit_alignment(self) -> None:
        fixture = b""".version 8.7
.target sm_89
.address_size 64
.visible .entry mixed_parameter_kernel(
    .param .u32 flags,
    .param .align 16 .u64 data_ptr,
    .param .f16 scale,
    .param .align 8 .b64 image_handle
)
{
.reg .b64 %rd<3>;
.reg .b32 %r<2>;
.reg .f32 %f<2>;
ld.param.u32 %r1, [flags];
ld.param.u64 %rd1, [data_ptr];
ld.param.f16 %f1, [scale];
ld.param.b64 %rd2, [image_handle];
ret;
}
"""
        module = parse_ptx(fixture)
        parameters = module.kernels[0].parameters
        self.assertEqual([parameter.alignment for parameter in parameters], [None, 16, None, 8])
        glsl = translate_module(module, "mixed_parameter_kernel")
        self.assertIn("ptx_load_u32(0u)", glsl)
        self.assertIn("ptx_load_u64(16u)", glsl)
        self.assertIn("ptx_load_u16(24u)", glsl)
        self.assertIn("ptx_load_u64(32u)", glsl)

    def test_surface_declarations_follow_per_slot_runtime_formats(self) -> None:
        fixture = b""".version 8.7
.target sm_89
.address_size 64
.visible .entry image_kernel(.param .b8 p[16])
{
.reg .b64 %rd<2>;
.reg .b32 %r<3>;
.reg .f32 %f<5>;
ld.param.u64 %rd1, [p+0];
sust.p.2d.v4.b32.zero [%rd1, {%r0,%r1}], {%f0,%f1,%f2,%f3};
sust.b.2d.b32.zero [%rd1, {%r0,%r1}], %r2;
ret;
}
"""
        previous_slots = os.environ.get("DLSSAMD_TRANSLATED_IMAGE_SLOTS")
        previous_formats = os.environ.get("DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS")
        try:
            os.environ["DLSSAMD_TRANSLATED_IMAGE_SLOTS"] = "3"
            os.environ["DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS"] = (
                "r16f,rgba16f,rg32f"
            )
            glsl = translate_module(
                parse_ptx(fixture),
                "image_kernel",
                surface_format="float",
            )
        finally:
            if previous_slots is None:
                os.environ.pop("DLSSAMD_TRANSLATED_IMAGE_SLOTS", None)
            else:
                os.environ["DLSSAMD_TRANSLATED_IMAGE_SLOTS"] = previous_slots
            if previous_formats is None:
                os.environ.pop("DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS", None)
            else:
                os.environ["DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS"] = previous_formats
        self.assertIn("binding = 67, r16f", glsl)
        self.assertIn("binding = 68, rgba16f", glsl)
        self.assertIn("binding = 69, rg32f", glsl)
        self.assertIn("ptx_surface_store_b32", glsl)
        self.assertIn("uint pixel = uint(byte_coordinates.x) >> 1u", glsl)


if __name__ == "__main__":
    unittest.main()
