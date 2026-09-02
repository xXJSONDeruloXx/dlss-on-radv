from __future__ import annotations

import unittest

from tools.vulkan_probe import parse_vulkaninfo


FIXTURE = """
GPU0:
\tapiVersion         = 1.4.330
\tdeviceName         = AMD Radeon RX 9060 XT (RADV GFX1200)
\tdriverName         = radv
\tdriverInfo         = Mesa test
\tsubgroupSize       = 64
\tminSubgroupSize    = 32
\tmaxSubgroupSize    = 64
\tVK_EXT_shader_float8                          : extension revision 1
\tVK_EXT_subgroup_size_control                  : extension revision 2
\tVK_KHR_buffer_device_address                 : extension revision 1
\tVK_KHR_cooperative_matrix                    : extension revision 2
\tshaderFloat8                  = true
\tshaderFloat8CooperativeMatrix = true
\tbufferDeviceAddress            = true
\tcooperativeMatrix             = true
\tsubgroupSizeControl           = true
"""


class VulkanProbeTests(unittest.TestCase):
    def test_parses_required_capabilities(self) -> None:
        report = parse_vulkaninfo(FIXTURE)
        self.assertEqual(report["devices"][0]["deviceName"], "AMD Radeon RX 9060 XT (RADV GFX1200)")
        self.assertTrue(report["capabilities"]["required_subgroup_size_control"])
        self.assertTrue(report["capabilities"]["wave32_available"])
        self.assertTrue(report["capabilities"]["buffer_device_address"])
        self.assertTrue(report["capabilities"]["cooperative_matrix"])
        self.assertTrue(report["capabilities"]["shader_float8"])
        self.assertTrue(report["capabilities"]["shader_float8_cooperative_matrix"])
        self.assertEqual(report["capabilities"]["default_subgroup_size"], 64)


if __name__ == "__main__":
    unittest.main()
