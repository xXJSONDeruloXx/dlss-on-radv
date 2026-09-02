#!/usr/bin/env python3
"""Turn the stock ``vulkaninfo`` diagnostic into a compact capability report.

This is a bootstrap probe for machines such as SteamOS where a compiler and
Vulkan headers may not be installed. The production probe should eventually
query Vulkan structs directly; this tool keeps the current environment gate
usable with the runtime already present on the test device.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


_KEY_VALUE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_GPU_RE = re.compile(r"^GPU(\d+):\s*$")
_EXTENSION_RE = re.compile(
    r"^\s*(VK_[A-Za-z0-9_]+)\s+: extension revision\s+(\d+)\s*$"
)
_BOOL_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(true|false)\s*$")


class VulkanProbeError(RuntimeError):
    pass


def parse_vulkaninfo(output: str) -> dict:
    """Parse the stable key/value portions of vulkaninfo output."""

    devices: list[dict] = []
    current: dict | None = None
    all_key_values: dict[str, str] = {}
    extensions: dict[str, int] = {}
    boolean_features: dict[str, bool] = {}

    for line in output.splitlines():
        gpu_match = _GPU_RE.match(line.strip())
        if gpu_match:
            current = {"index": int(gpu_match.group(1))}
            devices.append(current)
            continue

        extension_match = _EXTENSION_RE.match(line)
        if extension_match:
            extensions[extension_match.group(1)] = int(extension_match.group(2))
            continue

        bool_match = _BOOL_RE.match(line)
        if bool_match:
            boolean_features[bool_match.group(1)] = bool_match.group(2) == "true"

        key_value_match = _KEY_VALUE_RE.match(line)
        if not key_value_match:
            continue
        key, value = key_value_match.groups()
        all_key_values[key] = value
        if current is not None and key in {
            "apiVersion",
            "driverVersion",
            "vendorID",
            "deviceID",
            "deviceType",
            "deviceName",
            "driverID",
            "driverName",
            "driverInfo",
            "deviceUUID",
            "driverUUID",
        }:
            current[key] = value

    # Some vulkaninfo versions omit the GPU marker in summary-like output.
    if not devices and "deviceName" in all_key_values:
        devices.append({"index": 0, **{key: all_key_values[key] for key in all_key_values if key in {
            "apiVersion",
            "driverVersion",
            "vendorID",
            "deviceID",
            "deviceType",
            "deviceName",
            "driverID",
            "driverName",
            "driverInfo",
            "deviceUUID",
            "driverUUID",
        }}})

    min_subgroup = all_key_values.get("minSubgroupSize")
    max_subgroup = all_key_values.get("maxSubgroupSize")
    subgroup_size = all_key_values.get("subgroupSize")
    try:
        min_subgroup_int = int(min_subgroup) if min_subgroup is not None else None
    except ValueError:
        min_subgroup_int = None
    try:
        max_subgroup_int = int(max_subgroup) if max_subgroup is not None else None
    except ValueError:
        max_subgroup_int = None
    try:
        subgroup_size_int = int(subgroup_size) if subgroup_size is not None else None
    except ValueError:
        subgroup_size_int = None

    has_subgroup_size_control = "VK_EXT_subgroup_size_control" in extensions or boolean_features.get(
        "subgroupSizeControl", False
    )
    has_bda_extension = any(
        name in extensions
        for name in ("VK_KHR_buffer_device_address", "VK_EXT_buffer_device_address")
    )
    has_cooperative_matrix = "VK_KHR_cooperative_matrix" in extensions
    has_float8_extension = "VK_EXT_shader_float8" in extensions

    return {
        "schema": 1,
        "devices": devices,
        "device_extensions": dict(sorted(extensions.items())),
        "feature_flags": dict(sorted(boolean_features.items())),
        "capabilities": {
            "required_subgroup_size_control": has_subgroup_size_control,
            "wave32_available": bool(
                min_subgroup_int is not None and min_subgroup_int <= 32
            ),
            "buffer_device_address": bool(
                has_bda_extension or boolean_features.get("bufferDeviceAddress", False)
            ),
            "cooperative_matrix": has_cooperative_matrix
            or boolean_features.get("cooperativeMatrix", False),
            "shader_float8": has_float8_extension
            and boolean_features.get("shaderFloat8", True),
            "shader_float8_cooperative_matrix": has_float8_extension
            and boolean_features.get("shaderFloat8CooperativeMatrix", True),
            "default_subgroup_size": subgroup_size_int,
            "min_subgroup_size": min_subgroup_int,
            "max_subgroup_size": max_subgroup_int,
        },
    }


def run_vulkaninfo(executable: str = "vulkaninfo", timeout: float = 30.0) -> tuple[str, str]:
    resolved = shutil.which(executable) or executable
    try:
        completed = subprocess.run(
            [resolved],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VulkanProbeError(f"could not run {executable}: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise VulkanProbeError(
            f"{executable} exited with {completed.returncode}: {detail[:400]}"
        )
    return completed.stdout, resolved


def probe(executable: str = "vulkaninfo", timeout: float = 30.0) -> dict:
    output, resolved = run_vulkaninfo(executable, timeout)
    report = parse_vulkaninfo(output)
    report["vulkaninfo"] = {
        "executable": resolved,
        "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
        "output_bytes": len(output.encode()),
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe the active Vulkan device for DLSS-RADV prerequisites.")
    parser.add_argument("--vulkaninfo", default="vulkaninfo", help="vulkaninfo executable")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--require-extension", action="append", default=[])
    parser.add_argument("--output", type=Path, help="also write the JSON report to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = probe(args.vulkaninfo, args.timeout)
        missing = [
            extension
            for extension in args.require_extension
            if extension not in report["device_extensions"]
        ]
        if missing:
            raise VulkanProbeError(
                "required Vulkan extensions are missing: " + ", ".join(missing)
            )
    except VulkanProbeError as exc:
        print(f"vulkan_probe: error: {exc}", file=sys.stderr)
        return 2

    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    sys.stdout.write(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
