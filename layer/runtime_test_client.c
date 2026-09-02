/*
 * End-to-end client for the opt-in translated-PTX layer path.
 *
 * The module is a tiny public PTX fixture.  It reads a buffer device address
 * from its parameter block, copies one value through global memory, and the
 * client verifies the result after a real Vulkan queue submission.  This
 * proves module -> translator helper -> SPIR-V pipeline -> NVX command-buffer
 * dispatch without involving proprietary game data.
 */

#define _POSIX_C_SOURCE 200809L
#define VK_ENABLE_BETA_EXTENSIONS
#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef VkResult (VKAPI_PTR *PFN_vkRegisterD3D12GpuVirtualAddressAMDLSS)(
        VkDevice device, uint64_t d3d12_gpu_va, VkBuffer buffer,
        VkDeviceAddress target_address, VkDeviceSize size);

static void check(VkResult result, const char *name)
{
    if (result != VK_SUCCESS) {
        fprintf(stderr, "%s failed: %d\n", name, result);
        exit(2);
    }
}

static uint32_t find_memory_type(
        const VkPhysicalDeviceMemoryProperties *properties,
        uint32_t type_bits, VkMemoryPropertyFlags required)
{
    uint32_t i;
    for (i = 0; i < properties->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (properties->memoryTypes[i].propertyFlags & required) == required)
            return i;
    }
    return UINT32_MAX;
}

static unsigned char *read_file(const char *path, size_t *size_out)
{
    FILE *file;
    long size;
    unsigned char *data;

    if (size_out)
        *size_out = 0;
    file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END) != 0) {
        if (file)
            fclose(file);
        return NULL;
    }
    size = ftell(file);
    if (size <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return NULL;
    }
    data = malloc((size_t)size);
    if (!data || fread(data, 1, (size_t)size, file) != (size_t)size) {
        free(data);
        fclose(file);
        return NULL;
    }
    fclose(file);
    if (size_out)
        *size_out = (size_t)size;
    return data;
}

static uint32_t env_u32(const char *name, uint32_t fallback)
{
    const char *text = getenv(name);
    char *end = NULL;
    unsigned long value;
    if (!text || !text[0])
        return fallback;
    value = strtoul(text, &end, 10);
    if (end == text || *end || value == 0 || value > UINT32_MAX)
        return fallback;
    return (uint32_t)value;
}

static const char runtime_ptx[] =
        ".version 8.7\n"
        ".target sm_89\n"
        ".address_size 64\n"
        ".visible .entry memory_scalar_kernel(\n"
        ".param .u64 memory_scalar_kernel_param_0\n"
        ")\n"
        ".maxntid 64, 1, 1\n"
        "{\n"
        ".reg .b64 %rd<2>;\n"
        ".reg .b32 %r<2>;\n"
        "ld.param.u64 %rd1, [memory_scalar_kernel_param_0];\n"
        "ld.global.u32 %r1, [%rd1];\n"
        "st.global.u32 [%rd1+4], %r1;\n"
        "ret;\n"
        "}\n";

int main(void)
{
    const char *module_path = getenv("DLSSAMD_RUNTIME_MODULE_PATH");
    const char *entry_name = getenv("DLSSAMD_RUNTIME_ENTRY");
    const char *pipeline_only_text = getenv("DLSSAMD_TRANSLATED_PIPELINE_ONLY");
    const void *module_payload = runtime_ptx;
    size_t module_payload_size = sizeof(runtime_ptx) - 1;
    unsigned char *module_data = NULL;
    uint32_t grid_x = env_u32("DLSSAMD_RUNTIME_GRID_X", 1);
    uint32_t grid_y = env_u32("DLSSAMD_RUNTIME_GRID_Y", 1);
    uint32_t grid_z = env_u32("DLSSAMD_RUNTIME_GRID_Z", 1);
    uint32_t block_x = env_u32("DLSSAMD_RUNTIME_BLOCK_X", 64);
    uint32_t block_y = env_u32("DLSSAMD_RUNTIME_BLOCK_Y", 1);
    uint32_t block_z = env_u32("DLSSAMD_RUNTIME_BLOCK_Z", 1);
    int pipeline_only = pipeline_only_text && strcmp(pipeline_only_text, "0") != 0;
    int skip_verify = getenv("DLSSAMD_RUNTIME_SKIP_VERIFY") != NULL;
    uint32_t dump_words = env_u32("DLSSAMD_RUNTIME_DUMP_WORDS", 0);
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "amdlss-runtime-client",
        .applicationVersion = 1,
        .pEngineName = "amdlss",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkPhysicalDeviceProperties physical_properties;
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .bufferDeviceAddress = VK_TRUE,
    };
    uint32_t queue_family = UINT32_MAX;
    uint32_t queue_family_count = 0;
    VkQueueFamilyProperties *queue_families = NULL;
    uint32_t physical_count = 0;
    uint32_t value[128] = { 123u, 0u };
    void *mapped = NULL;
    VkDeviceAddress address;
    uint64_t launch_address;
    uint64_t source_address = UINT64_C(0x400000000);
    int gpu_va_map_test = getenv("DLSSAMD_RUNTIME_GPU_VA_MAP") != NULL;
    VkBufferDeviceAddressInfo address_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
    };
    VkCuModuleNVX module = VK_NULL_HANDLE;
    VkCuFunctionNVX function = VK_NULL_HANDLE;
    VkResult result;

    PFN_vkCreateCuModuleNVX create_module;
    PFN_vkDestroyCuModuleNVX destroy_module;
    PFN_vkCreateCuFunctionNVX create_function;
    PFN_vkDestroyCuFunctionNVX destroy_function;
    PFN_vkCmdCuLaunchKernelNVX launch_kernel;
    PFN_vkGetBufferDeviceAddress get_buffer_device_address;

    if (!entry_name || !entry_name[0])
        entry_name = "memory_scalar_kernel";
    if (gpu_va_map_test)
        setenv("DLSSAMD_TRANSLATED_ADDRESS_MAP", "1", 1);
    if (module_path && module_path[0]) {
        module_data = read_file(module_path, &module_payload_size);
        if (!module_data) {
            fprintf(stderr, "unable to read runtime module: %s\n", module_path);
            return 2;
        }
        module_payload = module_data;
    }

    check(vkCreateInstance(&instance_info, NULL, &instance), "vkCreateInstance");
    check(vkEnumeratePhysicalDevices(instance, &physical_count, NULL),
          "vkEnumeratePhysicalDevices(count)");
    if (!physical_count)
        return 2;
    check(vkEnumeratePhysicalDevices(instance, &physical_count, &physical),
          "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceProperties(physical, &physical_properties);
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_properties);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &queue_family_count, NULL);
    queue_families = calloc(queue_family_count, sizeof(*queue_families));
    if (!queue_families)
        return 2;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &queue_family_count, queue_families);
    for (uint32_t i = 0; i < queue_family_count; i++) {
        if (queue_families[i].queueCount &&
            (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
            queue_family = i;
            break;
        }
    }
    free(queue_families);
    if (queue_family == UINT32_MAX)
        return 2;

    {
        const char *extensions[] = {
            VK_NVX_BINARY_IMPORT_EXTENSION_NAME,
            VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME,
            VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
        };
        float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = queue_family,
            .queueCount = 1,
            .pQueuePriorities = &priority,
        };
        VkDeviceCreateInfo device_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &bda_features,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queue_info,
            .enabledExtensionCount = sizeof(extensions) / sizeof(extensions[0]),
            .ppEnabledExtensionNames = extensions,
        };
        check(vkCreateDevice(physical, &device_info, NULL, &device), "vkCreateDevice");
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    {
        VkBufferCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = sizeof(value),
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkMemoryRequirements requirements;
        VkMemoryAllocateInfo allocate_info = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        };
        uint32_t memory_type;
        check(vkCreateBuffer(device, &info, NULL, &buffer), "vkCreateBuffer");
        vkGetBufferMemoryRequirements(device, buffer, &requirements);
        memory_type = find_memory_type(&memory_properties, requirements.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (memory_type == UINT32_MAX) {
            fprintf(stderr, "host-coherent buffer memory is unavailable\n");
            return 2;
        }
        allocate_info.allocationSize = requirements.size;
        allocate_info.memoryTypeIndex = memory_type;
        check(vkAllocateMemory(device, &allocate_info, NULL, &memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device, buffer, memory, 0), "vkBindBufferMemory");
        check(vkMapMemory(device, memory, 0, sizeof(value), 0, &mapped), "vkMapMemory");
        memcpy(mapped, value, sizeof(value));
    }

    get_buffer_device_address = (PFN_vkGetBufferDeviceAddress)
            vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddress");
    if (!get_buffer_device_address)
        return 2;
    address_info.buffer = buffer;
    address = get_buffer_device_address(device, &address_info);
    if (!address)
        return 2;
    launch_address = address;
    if (gpu_va_map_test) {
        PFN_vkRegisterD3D12GpuVirtualAddressAMDLSS register_gpu_va =
                (PFN_vkRegisterD3D12GpuVirtualAddressAMDLSS)vkGetDeviceProcAddr(
                        device, "vkRegisterD3D12GpuVirtualAddressAMDLSS");
        if (!register_gpu_va ||
            register_gpu_va(device, source_address, buffer, 0,
                            sizeof(value)) != VK_SUCCESS) {
            fprintf(stderr, "vkRegisterD3D12GpuVirtualAddressAMDLSS failed\n");
            return 2;
        }
        launch_address = source_address;
    }

    {
        VkCommandPoolCreateInfo pool_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex = queue_family,
        };
        VkCommandBufferAllocateInfo allocate_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = command_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        check(vkCreateCommandPool(device, &pool_info, NULL, &command_pool),
              "vkCreateCommandPool");
        allocate_info.commandPool = command_pool;
        check(vkAllocateCommandBuffers(device, &allocate_info, &command_buffer),
              "vkAllocateCommandBuffers");
    }

    create_module = (PFN_vkCreateCuModuleNVX)vkGetDeviceProcAddr(device, "vkCreateCuModuleNVX");
    destroy_module = (PFN_vkDestroyCuModuleNVX)vkGetDeviceProcAddr(device, "vkDestroyCuModuleNVX");
    create_function = (PFN_vkCreateCuFunctionNVX)vkGetDeviceProcAddr(device, "vkCreateCuFunctionNVX");
    destroy_function = (PFN_vkDestroyCuFunctionNVX)vkGetDeviceProcAddr(device, "vkDestroyCuFunctionNVX");
    launch_kernel = (PFN_vkCmdCuLaunchKernelNVX)vkGetDeviceProcAddr(device, "vkCmdCuLaunchKernelNVX");
    if (!create_module || !destroy_module || !create_function || !destroy_function || !launch_kernel)
        return 2;

    {
        VkCuModuleCreateInfoNVX module_info = {
            .sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX,
            .dataSize = module_payload_size,
            .pData = module_payload,
        };
        VkCuFunctionCreateInfoNVX function_info = {
            .sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX,
            .pName = entry_name,
        };
        check(create_module(device, &module_info, NULL, &module), "vkCreateCuModuleNVX");
        function_info.module = module;
        check(create_function(device, &function_info, NULL, &function), "vkCreateCuFunctionNVX");
    }

    {
        uint64_t params[1] = { launch_address };
        uint32_t param_size = sizeof(params);
        const void *extras[] = {
            (const void *)(uintptr_t)1u, params,
            (const void *)(uintptr_t)2u, &param_size,
            (const void *)(uintptr_t)0u,
        };
        VkCuLaunchInfoNVX launch_info = {
            .sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX,
            .function = function,
            .gridDimX = grid_x,
            .gridDimY = grid_y,
            .gridDimZ = grid_z,
            .blockDimX = block_x,
            .blockDimY = block_y,
            .blockDimZ = block_z,
            .paramCount = 0,
            .pParams = NULL,
            .extraCount = 1,
            .pExtras = extras,
        };
        VkCommandBufferBeginInfo begin_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        };
        VkSubmitInfo submit_info = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &command_buffer,
        };
        check(vkBeginCommandBuffer(command_buffer, &begin_info), "vkBeginCommandBuffer");
        launch_kernel(command_buffer, &launch_info);
        check(vkEndCommandBuffer(command_buffer), "vkEndCommandBuffer");
        check(vkQueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE), "vkQueueSubmit");
        check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    }

    result = pipeline_only || skip_verify || ((const uint32_t *)mapped)[1] == 123u
            ? VK_SUCCESS : VK_ERROR_UNKNOWN;
    if (pipeline_only) {
        printf("runtime_pipeline=%s device=%s entry=%s block=%u,%u,%u\n",
               result == VK_SUCCESS ? "pass" : "fail", physical_properties.deviceName,
               entry_name, block_x, block_y, block_z);
    } else {
        if (skip_verify) {
            const uint32_t *output = (const uint32_t *)mapped;
            printf("runtime_launch=%s device=%s output=%08x,%08x,%08x,%08x "
                   "address=0x%" PRIx64 "\n",
                   result == VK_SUCCESS ? "pass" : "fail",
                   physical_properties.deviceName, output[0], output[1],
                   output[2], output[3], (uint64_t)address);
            if (dump_words) {
                if (dump_words > sizeof(value) / sizeof(value[0]))
                    dump_words = sizeof(value) / sizeof(value[0]);
                printf("runtime_dump=");
                for (uint32_t index = 0; index < dump_words; index++)
                    printf("%s%08x", index ? "," : "", output[index]);
                printf("\n");
            }
        } else {
            printf("runtime_launch=%s device=%s value=%u address=0x%" PRIx64 "\n",
                   result == VK_SUCCESS ? "pass" : "fail",
                   physical_properties.deviceName, ((const uint32_t *)mapped)[1],
                   (uint64_t)launch_address);
        }
        if (gpu_va_map_test)
            printf("runtime_gpu_va_map=%s source=0x%" PRIx64
                   " target=0x%" PRIx64 "\n",
                   result == VK_SUCCESS ? "pass" : "fail",
                   source_address, (uint64_t)address);
    }

    destroy_function(device, function, NULL);
    destroy_module(device, module, NULL);
    vkUnmapMemory(device, memory);
    vkDestroyCommandPool(device, command_pool, NULL);
    vkDestroyBuffer(device, buffer, NULL);
    vkFreeMemory(device, memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    free(module_data);
    return result == VK_SUCCESS ? 0 : 1;
}
