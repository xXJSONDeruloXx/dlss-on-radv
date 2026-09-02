#!/usr/bin/env python3
"""Run one tiny Vulkan compute dispatch without requiring a C compiler.

This verifies the basic stock-RADV execution path needed by a future PTX to
SPIR-V backend. It intentionally uses only core Vulkan 1.0 objects and a
storage buffer; DLSS-specific extensions are probed separately.
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


VkResult = ctypes.c_int32
VkDeviceSize = ctypes.c_uint64
VkHandle = ctypes.c_void_p

VK_SUCCESS = 0
VK_QUEUE_COMPUTE_BIT = 0x00000002
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020
VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x00020000
VK_SHARING_MODE_EXCLUSIVE = 0
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020
VK_PIPELINE_BIND_POINT_COMPUTE = 1
VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT = 0x00000001
VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000
VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001


def _version(major: int, minor: int, patch: int = 0) -> int:
    return (major << 22) | (minor << 12) | patch


class VkApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("pApplicationName", ctypes.c_char_p),
        ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p),
        ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]


class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.POINTER(VkApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
    ]


class VkQueueFamilyProperties(ctypes.Structure):
    _fields_ = [
        ("queueFlags", ctypes.c_uint32),
        ("queueCount", ctypes.c_uint32),
        ("timestampValidBits", ctypes.c_uint32),
        ("minImageTransferGranularity", ctypes.c_uint32 * 3),
    ]


class VkDeviceQueueCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("queueFamilyIndex", ctypes.c_uint32),
        ("queueCount", ctypes.c_uint32),
        ("pQueuePriorities", ctypes.POINTER(ctypes.c_float)),
    ]


class VkDeviceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("queueCreateInfoCount", ctypes.c_uint32),
        ("pQueueCreateInfos", ctypes.POINTER(VkDeviceQueueCreateInfo)),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
        ("pEnabledFeatures", VkHandle),
    ]


class VkPhysicalDeviceBufferDeviceAddressFeatures(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("bufferDeviceAddress", ctypes.c_uint32),
        ("bufferDeviceAddressCaptureReplay", ctypes.c_uint32),
        ("bufferDeviceAddressMultiDevice", ctypes.c_uint32),
    ]


class VkBufferDeviceAddressInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("buffer", VkHandle),
    ]


class VkShaderModuleCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("codeSize", ctypes.c_size_t),
        ("pCode", ctypes.POINTER(ctypes.c_uint32)),
    ]


class VkBufferCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("size", VkDeviceSize),
        ("usage", ctypes.c_uint32),
        ("sharingMode", ctypes.c_int32),
        ("queueFamilyIndexCount", ctypes.c_uint32),
        ("pQueueFamilyIndices", ctypes.POINTER(ctypes.c_uint32)),
    ]


class VkMemoryRequirements(ctypes.Structure):
    _fields_ = [
        ("size", VkDeviceSize),
        ("alignment", VkDeviceSize),
        ("memoryTypeBits", ctypes.c_uint32),
    ]


class VkMemoryType(ctypes.Structure):
    _fields_ = [("propertyFlags", ctypes.c_uint32), ("heapIndex", ctypes.c_uint32)]


class VkMemoryHeap(ctypes.Structure):
    _fields_ = [("size", VkDeviceSize), ("flags", ctypes.c_uint32)]


class VkPhysicalDeviceMemoryProperties(ctypes.Structure):
    _fields_ = [
        ("memoryTypeCount", ctypes.c_uint32),
        ("memoryTypes", VkMemoryType * 32),
        ("memoryHeapCount", ctypes.c_uint32),
        ("memoryHeaps", VkMemoryHeap * 16),
    ]


class VkCommandPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("queueFamilyIndex", ctypes.c_uint32),
    ]


class VkCommandBufferAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("commandPool", VkHandle),
        ("level", ctypes.c_int32),
        ("commandBufferCount", ctypes.c_uint32),
    ]


class VkCommandBufferBeginInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("pInheritanceInfo", VkHandle),
    ]


class VkDescriptorSetLayoutBinding(ctypes.Structure):
    _fields_ = [
        ("binding", ctypes.c_uint32),
        ("descriptorType", ctypes.c_int32),
        ("descriptorCount", ctypes.c_uint32),
        ("stageFlags", ctypes.c_uint32),
        ("pImmutableSamplers", ctypes.POINTER(VkHandle)),
    ]


class VkDescriptorSetLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("bindingCount", ctypes.c_uint32),
        ("pBindings", ctypes.POINTER(VkDescriptorSetLayoutBinding)),
    ]


class VkPipelineLayoutCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("setLayoutCount", ctypes.c_uint32),
        ("pSetLayouts", ctypes.POINTER(VkHandle)),
        ("pushConstantRangeCount", ctypes.c_uint32),
        ("pPushConstantRanges", VkHandle),
    ]


class VkPipelineShaderStageCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("stage", ctypes.c_uint32),
        ("module", VkHandle),
        ("pName", ctypes.c_char_p),
        ("pSpecializationInfo", VkHandle),
    ]


class VkComputePipelineCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("stage", VkPipelineShaderStageCreateInfo),
        ("layout", VkHandle),
        ("basePipelineHandle", VkHandle),
        ("basePipelineIndex", ctypes.c_int32),
    ]


class VkDescriptorPoolSize(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int32), ("descriptorCount", ctypes.c_uint32)]


class VkDescriptorPoolCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("flags", ctypes.c_uint32),
        ("maxSets", ctypes.c_uint32),
        ("poolSizeCount", ctypes.c_uint32),
        ("pPoolSizes", ctypes.POINTER(VkDescriptorPoolSize)),
    ]


class VkDescriptorSetAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("descriptorPool", VkHandle),
        ("descriptorSetCount", ctypes.c_uint32),
        ("pSetLayouts", ctypes.POINTER(VkHandle)),
    ]


class VkDescriptorBufferInfo(ctypes.Structure):
    _fields_ = [("buffer", VkHandle), ("offset", VkDeviceSize), ("range", VkDeviceSize)]


class VkWriteDescriptorSet(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("dstSet", VkHandle),
        ("dstBinding", ctypes.c_uint32),
        ("dstArrayElement", ctypes.c_uint32),
        ("descriptorCount", ctypes.c_uint32),
        ("descriptorType", ctypes.c_int32),
        ("pImageInfo", VkHandle),
        ("pBufferInfo", ctypes.POINTER(VkDescriptorBufferInfo)),
        ("pTexelBufferView", ctypes.POINTER(VkHandle)),
    ]


class VkSubmitInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("waitSemaphoreCount", ctypes.c_uint32),
        ("pWaitSemaphores", ctypes.POINTER(VkHandle)),
        ("pWaitDstStageMask", ctypes.POINTER(ctypes.c_uint32)),
        ("commandBufferCount", ctypes.c_uint32),
        ("pCommandBuffers", ctypes.POINTER(VkHandle)),
        ("signalSemaphoreCount", ctypes.c_uint32),
        ("pSignalSemaphores", ctypes.POINTER(VkHandle)),
    ]


class VkMemoryAllocateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_int32),
        ("pNext", VkHandle),
        ("allocationSize", VkDeviceSize),
        ("memoryTypeIndex", ctypes.c_uint32),
    ]


class VulkanSmokeError(RuntimeError):
    pass


def _check(result: int, operation: str) -> None:
    if result != VK_SUCCESS:
        raise VulkanSmokeError(f"{operation} failed with VkResult {result}")


def _load_vulkan() -> ctypes.CDLL:
    candidates = ["libvulkan.so.1", "libvulkan.so"]
    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    raise VulkanSmokeError("libvulkan.so.1 was not found")


def _fn(lib: ctypes.CDLL, name: str, restype: object, argtypes: list[object]):
    try:
        function = getattr(lib, name)
    except AttributeError as exc:
        raise VulkanSmokeError(f"Vulkan loader does not export {name}") from exc
    function.restype = restype
    function.argtypes = argtypes
    return function


def _compile_shader(directory: Path) -> bytes:
    glslc = shutil.which("glslc")
    if not glslc:
        raise VulkanSmokeError("glslc is required for the compute smoke test")
    source_path = directory / "smoke.comp"
    binary_path = directory / "smoke.comp.spv"
    source_path.write_text(
        "#version 450\n"
        "layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;\n"
        "layout(set = 0, binding = 0, std430) readonly buffer Params { uint data[]; };\n"
        "layout(set = 0, binding = 1, std430) buffer Output { uint values[]; };\n"
        "void main() {\n"
        "    uint index = gl_GlobalInvocationID.x;\n"
        "    values[index] = index + 1u;\n"
        "}\n",
        encoding="ascii",
    )
    completed = subprocess.run(
        [glslc, "-fshader-stage=compute", str(source_path), "-o", str(binary_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise VulkanSmokeError(
            f"glslc failed with {completed.returncode}: {(completed.stderr or completed.stdout).strip()}"
        )
    code = binary_path.read_bytes()
    if len(code) == 0 or len(code) % 4:
        raise VulkanSmokeError("glslc produced an invalid SPIR-V byte stream")
    return code


def run_smoke(
    shader_path: Path | None = None,
    *,
    execute: bool = True,
    output_words: int = 64,
    verify: bool = True,
    dump_output: bool = False,
    disable_optimization: bool = False,
) -> dict:
    if output_words <= 0:
        raise VulkanSmokeError("output_words must be positive")
    if shader_path is None:
        with tempfile.TemporaryDirectory(prefix="amdlss-vulkan-smoke-") as temp:
            shader_code = _compile_shader(Path(temp))
    else:
        shader_code = shader_path.read_bytes()
        if len(shader_code) == 0 or len(shader_code) % 4:
            raise VulkanSmokeError("input SPIR-V is empty or not word aligned")

    lib = _load_vulkan()
    vkCreateInstance = _fn(lib, "vkCreateInstance", VkResult, [ctypes.POINTER(VkInstanceCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
    vkDestroyInstance = _fn(lib, "vkDestroyInstance", None, [VkHandle, VkHandle])
    vkEnumeratePhysicalDevices = _fn(lib, "vkEnumeratePhysicalDevices", VkResult, [VkHandle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(VkHandle)])
    vkGetPhysicalDeviceProperties = _fn(lib, "vkGetPhysicalDeviceProperties", None, [VkHandle, VkHandle])
    vkGetPhysicalDeviceQueueFamilyProperties = _fn(lib, "vkGetPhysicalDeviceQueueFamilyProperties", None, [VkHandle, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(VkQueueFamilyProperties)])
    vkGetPhysicalDeviceMemoryProperties = _fn(lib, "vkGetPhysicalDeviceMemoryProperties", None, [VkHandle, ctypes.POINTER(VkPhysicalDeviceMemoryProperties)])
    vkCreateDevice = _fn(lib, "vkCreateDevice", VkResult, [VkHandle, ctypes.POINTER(VkDeviceCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])

    app_name = ctypes.c_char_p(b"amdlss-vulkan-smoke")
    engine_name = ctypes.c_char_p(b"amdlss")
    app_info = VkApplicationInfo(0, None, app_name, 1, engine_name, 1, _version(1, 2))
    instance_info = VkInstanceCreateInfo(1, None, 0, ctypes.pointer(app_info), 0, None, 0, None)
    instance = VkHandle()
    _check(vkCreateInstance(ctypes.byref(instance_info), None, ctypes.byref(instance)), "vkCreateInstance")

    physical = VkHandle()
    device = VkHandle()
    queue = VkHandle()
    command_pool = VkHandle()
    command_buffer = VkHandle()
    shader_module = VkHandle()
    buffer = VkHandle()
    memory = VkHandle()
    descriptor_layout = VkHandle()
    pipeline_layout = VkHandle()
    pipeline = VkHandle()
    descriptor_pool = VkHandle()
    descriptor_set = VkHandle()

    try:
        count = ctypes.c_uint32()
        _check(vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None), "vkEnumeratePhysicalDevices(count)")
        if count.value == 0:
            raise VulkanSmokeError("Vulkan reports no physical devices")
        physical_devices = (VkHandle * count.value)()
        _check(vkEnumeratePhysicalDevices(instance, ctypes.byref(count), physical_devices), "vkEnumeratePhysicalDevices")
        physical = physical_devices[0]

        raw_properties = ctypes.create_string_buffer(2048)
        vkGetPhysicalDeviceProperties(physical, ctypes.byref(raw_properties))
        device_name = bytes(raw_properties[20:276]).split(b"\x00", 1)[0].decode("utf-8", "replace")

        queue_count = ctypes.c_uint32()
        vkGetPhysicalDeviceQueueFamilyProperties(physical, ctypes.byref(queue_count), None)
        queue_properties = (VkQueueFamilyProperties * queue_count.value)()
        vkGetPhysicalDeviceQueueFamilyProperties(physical, ctypes.byref(queue_count), queue_properties)
        queue_family = next(
            (index for index, props in enumerate(queue_properties) if props.queueCount and props.queueFlags & VK_QUEUE_COMPUTE_BIT),
            None,
        )
        if queue_family is None:
            raise VulkanSmokeError("no compute-capable Vulkan queue family")

        priority = ctypes.c_float(1.0)
        queue_info = VkDeviceQueueCreateInfo(2, None, 0, queue_family, 1, ctypes.pointer(priority))
        bda_features = VkPhysicalDeviceBufferDeviceAddressFeatures(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
            None,
            1,
            0,
            0,
        )
        device_extensions = (ctypes.c_char_p * 1)(b"VK_KHR_buffer_device_address")
        device_info = VkDeviceCreateInfo(
            3,
            ctypes.cast(ctypes.byref(bda_features), VkHandle),
            0,
            1,
            ctypes.pointer(queue_info),
            0,
            None,
            1,
            device_extensions,
            None,
        )
        _check(vkCreateDevice(physical, ctypes.byref(device_info), None, ctypes.byref(device)), "vkCreateDevice")

        vkGetDeviceQueue = _fn(lib, "vkGetDeviceQueue", None, [VkHandle, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(VkHandle)])
        vkGetDeviceQueue(device, queue_family, 0, ctypes.byref(queue))
        vkCreateShaderModule = _fn(lib, "vkCreateShaderModule", VkResult, [VkHandle, ctypes.POINTER(VkShaderModuleCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyShaderModule = _fn(lib, "vkDestroyShaderModule", None, [VkHandle, VkHandle])
        code_words = (ctypes.c_uint32 * (len(shader_code) // 4)).from_buffer_copy(shader_code)
        shader_info = VkShaderModuleCreateInfo(15, None, 0, len(shader_code), ctypes.cast(code_words, ctypes.POINTER(ctypes.c_uint32)))
        _check(vkCreateShaderModule(device, ctypes.byref(shader_info), None, ctypes.byref(shader_module)), "vkCreateShaderModule")

        vkCreateBuffer = _fn(lib, "vkCreateBuffer", VkResult, [VkHandle, ctypes.POINTER(VkBufferCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyBuffer = _fn(lib, "vkDestroyBuffer", None, [VkHandle, VkHandle])
        vkGetBufferMemoryRequirements = _fn(lib, "vkGetBufferMemoryRequirements", None, [VkHandle, VkHandle, ctypes.POINTER(VkMemoryRequirements)])
        vkAllocateMemory = _fn(lib, "vkAllocateMemory", VkResult, [VkHandle, ctypes.POINTER(VkMemoryAllocateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkFreeMemory = _fn(lib, "vkFreeMemory", None, [VkHandle, VkHandle, VkHandle])
        vkBindBufferMemory = _fn(lib, "vkBindBufferMemory", VkResult, [VkHandle, VkHandle, VkHandle, VkDeviceSize])
        vkMapMemory = _fn(lib, "vkMapMemory", VkResult, [VkHandle, VkHandle, VkDeviceSize, VkDeviceSize, ctypes.c_uint32, ctypes.POINTER(VkHandle)])
        vkUnmapMemory = _fn(lib, "vkUnmapMemory", None, [VkHandle, VkHandle])

        word_count = output_words
        parameter_byte_count = word_count * 4
        output_byte_count = word_count * 4
        output_offset = parameter_byte_count
        byte_count = parameter_byte_count + output_byte_count
        buffer_info = VkBufferCreateInfo(
            12,
            None,
            0,
            byte_count,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_SHARING_MODE_EXCLUSIVE,
            0,
            None,
        )
        _check(vkCreateBuffer(device, ctypes.byref(buffer_info), None, ctypes.byref(buffer)), "vkCreateBuffer")
        requirements = VkMemoryRequirements()
        vkGetBufferMemoryRequirements(device, buffer, ctypes.byref(requirements))
        memory_properties = VkPhysicalDeviceMemoryProperties()
        vkGetPhysicalDeviceMemoryProperties(physical, ctypes.byref(memory_properties))
        memory_type = next(
            (
                index
                for index in range(memory_properties.memoryTypeCount)
                if requirements.memoryTypeBits & (1 << index)
                and memory_properties.memoryTypes[index].propertyFlags
                & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            ),
            None,
        )
        if memory_type is None:
            raise VulkanSmokeError("no host-visible/coherent memory type for smoke buffer")
        allocation_info = VkMemoryAllocateInfo(5, None, requirements.size, memory_type)
        _check(vkAllocateMemory(device, ctypes.byref(allocation_info), None, ctypes.byref(memory)), "vkAllocateMemory")
        _check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory")

        vkGetBufferDeviceAddress = _fn(
            lib,
            "vkGetBufferDeviceAddress",
            ctypes.c_uint64,
            [VkHandle, ctypes.POINTER(VkBufferDeviceAddressInfo)],
        )
        device_address = vkGetBufferDeviceAddress(
            device,
            ctypes.byref(VkBufferDeviceAddressInfo(VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, None, buffer)),
        )
        if not device_address:
            raise VulkanSmokeError("vkGetBufferDeviceAddress returned zero")
        parameter_mapping = VkHandle()
        _check(
            vkMapMemory(device, memory, 0, parameter_byte_count, 0, ctypes.byref(parameter_mapping)),
            "vkMapMemory(parameters)",
        )
        ctypes.memmove(
            parameter_mapping.value,
            struct.pack("<Q", int(device_address) + output_offset),
            8,
        )
        vkUnmapMemory(device, memory)

        vkCreateDescriptorSetLayout = _fn(lib, "vkCreateDescriptorSetLayout", VkResult, [VkHandle, ctypes.POINTER(VkDescriptorSetLayoutCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyDescriptorSetLayout = _fn(lib, "vkDestroyDescriptorSetLayout", None, [VkHandle, VkHandle])
        bindings = (VkDescriptorSetLayoutBinding * 2)()
        bindings[0] = VkDescriptorSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, None)
        bindings[1] = VkDescriptorSetLayoutBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, None)
        layout_info = VkDescriptorSetLayoutCreateInfo(30, None, 0, 2, bindings)
        _check(vkCreateDescriptorSetLayout(device, ctypes.byref(layout_info), None, ctypes.byref(descriptor_layout)), "vkCreateDescriptorSetLayout")

        vkCreatePipelineLayout = _fn(lib, "vkCreatePipelineLayout", VkResult, [VkHandle, ctypes.POINTER(VkPipelineLayoutCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyPipelineLayout = _fn(lib, "vkDestroyPipelineLayout", None, [VkHandle, VkHandle])
        layouts = (VkHandle * 1)(descriptor_layout)
        pipeline_layout_info = VkPipelineLayoutCreateInfo(30, None, 0, 1, ctypes.cast(layouts, ctypes.POINTER(VkHandle)), 0, None)
        _check(vkCreatePipelineLayout(device, ctypes.byref(pipeline_layout_info), None, ctypes.byref(pipeline_layout)), "vkCreatePipelineLayout")

        vkCreateComputePipelines = _fn(lib, "vkCreateComputePipelines", VkResult, [VkHandle, VkHandle, ctypes.c_uint32, ctypes.POINTER(VkComputePipelineCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyPipeline = _fn(lib, "vkDestroyPipeline", None, [VkHandle, VkHandle])
        stage = VkPipelineShaderStageCreateInfo(18, None, 0, VK_SHADER_STAGE_COMPUTE_BIT, shader_module, b"main", None)
        pipeline_flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT if disable_optimization else 0
        pipeline_info = VkComputePipelineCreateInfo(28, None, pipeline_flags, stage, pipeline_layout, None, -1)
        _check(vkCreateComputePipelines(device, None, 1, ctypes.byref(pipeline_info), None, ctypes.byref(pipeline)), "vkCreateComputePipelines")
        if not execute:
            return {
                "device_name": device_name,
                "queue_family": queue_family,
                "shader": str(shader_path) if shader_path else "built-in",
                "status": "pipeline-pass",
            }

        vkCreateDescriptorPool = _fn(lib, "vkCreateDescriptorPool", VkResult, [VkHandle, ctypes.POINTER(VkDescriptorPoolCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyDescriptorPool = _fn(lib, "vkDestroyDescriptorPool", None, [VkHandle, VkHandle])
        pool_size = VkDescriptorPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2)
        pool_info = VkDescriptorPoolCreateInfo(33, None, 0, 1, 1, ctypes.pointer(pool_size))
        _check(vkCreateDescriptorPool(device, ctypes.byref(pool_info), None, ctypes.byref(descriptor_pool)), "vkCreateDescriptorPool")
        allocate_info = VkDescriptorSetAllocateInfo(34, None, descriptor_pool, 1, ctypes.cast(layouts, ctypes.POINTER(VkHandle)))
        vkAllocateDescriptorSets = _fn(lib, "vkAllocateDescriptorSets", VkResult, [VkHandle, ctypes.POINTER(VkDescriptorSetAllocateInfo), ctypes.POINTER(VkHandle)])
        _check(vkAllocateDescriptorSets(device, ctypes.byref(allocate_info), ctypes.byref(descriptor_set)), "vkAllocateDescriptorSets")
        descriptor_buffers = (VkDescriptorBufferInfo * 2)()
        descriptor_buffers[0] = VkDescriptorBufferInfo(buffer, 0, parameter_byte_count)
        descriptor_buffers[1] = VkDescriptorBufferInfo(buffer, output_offset, output_byte_count)
        writes = (VkWriteDescriptorSet * 2)()
        writes[0] = VkWriteDescriptorSet(35, None, descriptor_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, None, ctypes.pointer(descriptor_buffers[0]), None)
        writes[1] = VkWriteDescriptorSet(35, None, descriptor_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, None, ctypes.pointer(descriptor_buffers[1]), None)
        vkUpdateDescriptorSets = _fn(lib, "vkUpdateDescriptorSets", None, [VkHandle, ctypes.c_uint32, ctypes.POINTER(VkWriteDescriptorSet), ctypes.c_uint32, VkHandle])
        vkUpdateDescriptorSets(device, 2, writes, 0, None)

        vkCreateCommandPool = _fn(lib, "vkCreateCommandPool", VkResult, [VkHandle, ctypes.POINTER(VkCommandPoolCreateInfo), VkHandle, ctypes.POINTER(VkHandle)])
        vkDestroyCommandPool = _fn(lib, "vkDestroyCommandPool", None, [VkHandle, VkHandle])
        command_pool_info = VkCommandPoolCreateInfo(39, None, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queue_family)
        _check(vkCreateCommandPool(device, ctypes.byref(command_pool_info), None, ctypes.byref(command_pool)), "vkCreateCommandPool")
        command_allocate_info = VkCommandBufferAllocateInfo(40, None, command_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1)
        vkAllocateCommandBuffers = _fn(lib, "vkAllocateCommandBuffers", VkResult, [VkHandle, ctypes.POINTER(VkCommandBufferAllocateInfo), ctypes.POINTER(VkHandle)])
        _check(vkAllocateCommandBuffers(device, ctypes.byref(command_allocate_info), ctypes.byref(command_buffer)), "vkAllocateCommandBuffers")
        vkBeginCommandBuffer = _fn(lib, "vkBeginCommandBuffer", VkResult, [VkHandle, ctypes.POINTER(VkCommandBufferBeginInfo)])
        vkEndCommandBuffer = _fn(lib, "vkEndCommandBuffer", VkResult, [VkHandle])
        vkCmdBindPipeline = _fn(lib, "vkCmdBindPipeline", None, [VkHandle, ctypes.c_int32, VkHandle])
        vkCmdBindDescriptorSets = _fn(lib, "vkCmdBindDescriptorSets", None, [VkHandle, ctypes.c_int32, VkHandle, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(VkHandle), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)])
        vkCmdDispatch = _fn(lib, "vkCmdDispatch", None, [VkHandle, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32])
        begin_info = VkCommandBufferBeginInfo(42, None, 0, None)
        _check(vkBeginCommandBuffer(command_buffer, ctypes.byref(begin_info)), "vkBeginCommandBuffer")
        vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)
        vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, ctypes.byref(descriptor_set), 0, None)
        vkCmdDispatch(command_buffer, 1, 1, 1)
        _check(vkEndCommandBuffer(command_buffer), "vkEndCommandBuffer")

        vkQueueSubmit = _fn(lib, "vkQueueSubmit", VkResult, [VkHandle, ctypes.c_uint32, ctypes.POINTER(VkSubmitInfo), VkHandle])
        vkQueueWaitIdle = _fn(lib, "vkQueueWaitIdle", VkResult, [VkHandle])
        command_buffers = (VkHandle * 1)(command_buffer)
        submit = VkSubmitInfo(4, None, 0, None, None, 1, ctypes.cast(command_buffers, ctypes.POINTER(VkHandle)), 0, None)
        _check(vkQueueSubmit(queue, 1, ctypes.byref(submit), None), "vkQueueSubmit")
        _check(vkQueueWaitIdle(queue), "vkQueueWaitIdle")

        mapped = VkHandle()
        _check(vkMapMemory(device, memory, 0, byte_count, 0, ctypes.byref(mapped)), "vkMapMemory")
        values = struct.unpack(f"<{word_count}I", ctypes.string_at(mapped.value + output_offset, output_byte_count))
        vkUnmapMemory(device, memory)
        expected = tuple(range(1, word_count + 1))
        if verify and values != expected:
            raise VulkanSmokeError(f"compute output mismatch: first values={values[:8]!r}")

        report = {
            "device_name": device_name,
            "queue_family": queue_family,
            "workgroup": [64, 1, 1],
            "shader": str(shader_path) if shader_path else "built-in",
            "output_first": list(values[:8]),
            "output_last": list(values[-8:]),
            "status": "pass",
        }
        if dump_output:
            report["output"] = list(values)
        return report
    finally:
        vkDeviceWaitIdle = None
        if device:
            try:
                vkDeviceWaitIdle = _fn(lib, "vkDeviceWaitIdle", VkResult, [VkHandle])
                vkDeviceWaitIdle(device)
            except VulkanSmokeError:
                pass
        for name, handle in [
            ("vkDestroyCommandPool", command_pool),
            ("vkDestroyDescriptorPool", descriptor_pool),
            ("vkDestroyPipeline", pipeline),
            ("vkDestroyPipelineLayout", pipeline_layout),
            ("vkDestroyDescriptorSetLayout", descriptor_layout),
            ("vkDestroyBuffer", buffer),
            ("vkFreeMemory", memory),
            ("vkDestroyShaderModule", shader_module),
        ]:
            if not handle or not device:
                continue
            try:
                if name == "vkFreeMemory":
                    function = _fn(lib, name, None, [VkHandle, VkHandle, VkHandle])
                else:
                    function = _fn(lib, name, None, [VkHandle, VkHandle])
                function(device, handle, None)
            except VulkanSmokeError:
                pass
        if device:
            vkDestroyDevice = _fn(lib, "vkDestroyDevice", None, [VkHandle, VkHandle])
            vkDestroyDevice(device, None)
        vkDestroyInstance(instance, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute a minimal Vulkan compute dispatch")
    parser.add_argument("--spirv", type=Path, help="use an existing compute SPIR-V module")
    parser.add_argument(
        "--pipeline-only",
        action="store_true",
        help="create and validate the compute pipeline without dispatching it",
    )
    parser.add_argument("--output-words", type=int, default=64)
    parser.add_argument("--no-verify", action="store_true", help="do not compare output against 1..N")
    parser.add_argument("--dump-output", action="store_true", help="include all output words in the JSON report")
    parser.add_argument(
        "--disable-optimization",
        action="store_true",
        help="set VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT",
    )
    args = parser.parse_args(argv)
    try:
        import json

        print(json.dumps(
            run_smoke(
                args.spirv,
                execute=not args.pipeline_only,
                output_words=args.output_words,
                verify=not args.no_verify,
                dump_output=args.dump_output,
                disable_optimization=args.disable_optimization,
            ),
            indent=2,
            sort_keys=True,
        ))
    except (OSError, VulkanSmokeError, subprocess.SubprocessError) as exc:
        print(f"vulkan_compute_smoke: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
