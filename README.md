# DLSS on RADV

Research tooling for translating CUDA/PTX workloads into Vulkan compute on
AMD RADV hardware.

The current translator and fixtures target this tested DLSS feature binary:

```text
SHA-256: d202b024cf5a809d4f6cb57b698ca61cdf7e7f664915a3794942042066d7cf72
```

Kernel coverage, parameter layouts, and resource assumptions are revision-
specific; a different feature binary may not work.

## Build

```sh
make -C layer
```

## Test

```sh
python3 -m unittest discover -s tests -v
python3 -m py_compile tools/*.py
```

The Vulkan clients require Vulkan headers and a Vulkan loader. The PTX tools
accept a user-provided feature binary or the synthetic fixtures under
`tests/fixtures/`.

## Layout

- `tools/`: fatbin/PTX inspection, IR, translation, and Vulkan diagnostics
- `layer/`: experimental NVX capture and translated-dispatch layer
- `tests/`: synthetic PTX/GLSL fixtures and regression tests
- `patches/`: VKD3D-Proton interoperability experiments
