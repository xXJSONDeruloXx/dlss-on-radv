/*
 * End-to-end image test for the opt-in translated-PTX layer path.
 *
 * A tiny public PTX kernel fetches an RGBA32F texel through a CUDA-style
 * texture handle and stores its bit pattern through a CUDA-style surface
 * handle.  A second kernel exercises the unformatted b32 surface-store path
 * against an R16_SFLOAT image with byte offsets.  The client submits both
 * generated Vulkan dispatches and verifies the copied results.  This
 * exercises the layer's logical image-token table and checked tex/sust
 * lowering without using game data.
 */

#define VK_ENABLE_BETA_EXTENSIONS
#include <vulkan/vulkan.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static const char runtime_ptx[] =
        ".version 8.7\n"
        ".target sm_89\n"
        ".address_size 64\n"
        ".visible .entry image_kernel(\n"
        ".param .u64 image_kernel_param_0,\n"
        ".param .u64 image_kernel_param_1,\n"
        ".param .u64 image_kernel_param_2,\n"
        ".param .u32 image_kernel_param_3,\n"
        ".param .u32 image_kernel_param_4\n"
        ")\n"
        ".maxntid 8, 8, 1\n"
        "{\n"
        ".reg .b64 %rd<4>;\n"
        ".reg .b32 %r<3>;\n"
        ".reg .f32 %f<5>;\n"
        "ld.param.u64 %rd1, [image_kernel_param_0];\n"
        "ld.param.u64 %rd2, [image_kernel_param_1];\n"
        "mov.u32 %r1, %tid.x;\n"
        "mov.u32 %r2, %tid.y;\n"
        "tex.base.2d.v4.f32.s32 {%f1, %f2, %f3, %f4}, [%rd2, {%r1, %r2}];\n"
        "sust.p.2d.v4.b32.zero [%rd1, {%r1, %r2}], {%f1, %f2, %f3, %f4};\n"
        "ret;\n"
        "}\n"
        ".visible .entry surface_b32_kernel(\n"
        ".param .u64 surface_b32_kernel_param_0\n"
        ")\n"
        ".maxntid 1, 1, 1\n"
        "{\n"
        ".reg .b64 %rd<2>;\n"
        ".reg .b32 %r<4>;\n"
        "ld.param.u64 %rd1, [surface_b32_kernel_param_0];\n"
        "mov.u32 %r1, 0;\n"
        "mov.u32 %r2, 0;\n"
        "mov.u32 %r3, 0x40003c00;\n"
        "sust.b.2d.b32.zero [%rd1, {%r1, %r2}], %r3;\n"
        "mov.u32 %r1, 4;\n"
        "mov.u32 %r3, 0x44004200;\n"
        "sust.b.2d.b32.zero [%rd1, {%r1, %r2}], %r3;\n"
        "ret;\n"
        "}\n";

static void create_image(
        VkDevice device, const VkPhysicalDeviceMemoryProperties *memory_properties,
        VkFormat format, VkImageUsageFlags usage, VkImage *image,
        VkDeviceMemory *memory)
{
    VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = { 8, 8, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkMemoryRequirements requirements;
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    };
    uint32_t memory_type;
    check(vkCreateImage(device, &image_info, NULL, image), "vkCreateImage");
    vkGetImageMemoryRequirements(device, *image, &requirements);
    memory_type = find_memory_type(memory_properties, requirements.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memory_type == UINT32_MAX)
        memory_type = find_memory_type(memory_properties, requirements.memoryTypeBits, 0);
    if (memory_type == UINT32_MAX)
        exit(2);
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = memory_type;
    check(vkAllocateMemory(device, &allocate_info, NULL, memory), "vkAllocateMemory(image)");
    check(vkBindImageMemory(device, *image, *memory, 0), "vkBindImageMemory");
}

static VkImageView create_image_view(VkDevice device, VkImage image, VkFormat format)
{
    VkImageViewCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
        },
    };
    VkImageView view;
    check(vkCreateImageView(device, &info, NULL, &view), "vkCreateImageView");
    return view;
}

static void create_buffer(
        VkDevice device, const VkPhysicalDeviceMemoryProperties *memory_properties,
        VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *buffer,
        VkDeviceMemory *memory, void **mapped)
{
    VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkMemoryRequirements requirements;
    VkMemoryAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    };
    uint32_t memory_type;
    check(vkCreateBuffer(device, &buffer_info, NULL, buffer), "vkCreateBuffer");
    vkGetBufferMemoryRequirements(device, *buffer, &requirements);
    memory_type = find_memory_type(memory_properties, requirements.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memory_type == UINT32_MAX)
        exit(2);
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = memory_type;
    check(vkAllocateMemory(device, &allocate_info, NULL, memory), "vkAllocateMemory(buffer)");
    check(vkBindBufferMemory(device, *buffer, *memory, 0), "vkBindBufferMemory");
    if (mapped)
        check(vkMapMemory(device, *memory, 0, size, 0, mapped), "vkMapMemory");
}

static void image_barrier(
        VkCommandBuffer command_buffer, VkImage image,
        VkImageLayout old_layout, VkImageLayout new_layout,
        VkAccessFlags source_access, VkAccessFlags destination_access,
        VkPipelineStageFlags source_stage, VkPipelineStageFlags destination_stage)
{
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = source_access,
        .dstAccessMask = destination_access,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .levelCount = 1,
            .layerCount = 1,
        },
    };
    vkCmdPipelineBarrier(command_buffer, source_stage, destination_stage, 0,
                         0, NULL, 0, NULL, 1, &barrier);
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "amdlss-runtime-image-client",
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
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkImage input_image = VK_NULL_HANDLE;
    VkImage output_image = VK_NULL_HANDLE;
    VkImage surface_image = VK_NULL_HANDLE;
    VkDeviceMemory input_memory = VK_NULL_HANDLE;
    VkDeviceMemory output_memory = VK_NULL_HANDLE;
    VkDeviceMemory surface_memory = VK_NULL_HANDLE;
    VkImageView input_view = VK_NULL_HANDLE;
    VkImageView output_view = VK_NULL_HANDLE;
    VkImageView surface_view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkBuffer readback_buffer = VK_NULL_HANDLE;
    VkDeviceMemory readback_memory = VK_NULL_HANDLE;
    void *readback = NULL;
    uint32_t queue_family = UINT32_MAX;
    uint32_t family_count = 0;
    uint32_t physical_count = 0;
    VkCuModuleNVX module = VK_NULL_HANDLE;
    VkCuFunctionNVX function = VK_NULL_HANDLE;
    VkCuFunctionNVX surface_function = VK_NULL_HANDLE;
    PFN_vkCreateCuModuleNVX create_module;
    PFN_vkDestroyCuModuleNVX destroy_module;
    PFN_vkCreateCuFunctionNVX create_function;
    PFN_vkDestroyCuFunctionNVX destroy_function;
    PFN_vkGetImageViewHandle64NVX get_image_handle;
    PFN_vkCmdCuLaunchKernelNVX launch_kernel;

    check(vkCreateInstance(&instance_info, NULL, &instance), "vkCreateInstance");
    check(vkEnumeratePhysicalDevices(instance, &physical_count, NULL),
          "vkEnumeratePhysicalDevices(count)");
    if (!physical_count)
        return 2;
    check(vkEnumeratePhysicalDevices(instance, &physical_count, &physical),
          "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceMemoryProperties(physical, &memory_properties);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, NULL);
    {
        VkQueueFamilyProperties *families = calloc(family_count, sizeof(*families));
        if (!families)
            return 2;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families);
        for (uint32_t i = 0; i < family_count; i++) {
            if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                queue_family = i;
                break;
            }
        }
        free(families);
    }
    if (queue_family == UINT32_MAX)
        return 2;

    {
        const char *extensions[] = {
            VK_NVX_BINARY_IMPORT_EXTENSION_NAME,
            VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME,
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
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queue_info,
            .enabledExtensionCount = sizeof(extensions) / sizeof(extensions[0]),
            .ppEnabledExtensionNames = extensions,
        };
        check(vkCreateDevice(physical, &device_info, NULL, &device), "vkCreateDevice");
    }
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    create_image(device, &memory_properties, VK_FORMAT_R32G32B32A32_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                 &input_image, &input_memory);
    create_image(device, &memory_properties, VK_FORMAT_R32G32B32A32_UINT,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 &output_image, &output_memory);
    input_view = create_image_view(device, input_image, VK_FORMAT_R32G32B32A32_SFLOAT);
    output_view = create_image_view(device, output_image, VK_FORMAT_R32G32B32A32_UINT);

    {
        VkSamplerCreateInfo sampler_info = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST,
            .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .maxLod = 1.0f,
        };
        check(vkCreateSampler(device, &sampler_info, NULL, &sampler), "vkCreateSampler");
    }
    create_buffer(device, &memory_properties, 8u * 8u * 16u,
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback_buffer,
                  &readback_memory, &readback);

    create_module = (PFN_vkCreateCuModuleNVX)vkGetDeviceProcAddr(device, "vkCreateCuModuleNVX");
    destroy_module = (PFN_vkDestroyCuModuleNVX)vkGetDeviceProcAddr(device, "vkDestroyCuModuleNVX");
    create_function = (PFN_vkCreateCuFunctionNVX)vkGetDeviceProcAddr(device, "vkCreateCuFunctionNVX");
    destroy_function = (PFN_vkDestroyCuFunctionNVX)vkGetDeviceProcAddr(device, "vkDestroyCuFunctionNVX");
    get_image_handle = (PFN_vkGetImageViewHandle64NVX)vkGetDeviceProcAddr(device, "vkGetImageViewHandle64NVX");
    launch_kernel = (PFN_vkCmdCuLaunchKernelNVX)vkGetDeviceProcAddr(device, "vkCmdCuLaunchKernelNVX");
    if (!create_module || !destroy_module || !create_function || !destroy_function ||
        !get_image_handle || !launch_kernel)
        return 2;

    {
        VkImageViewHandleInfoNVX output_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX,
            .imageView = output_view,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        };
        VkImageViewHandleInfoNVX input_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX,
            .imageView = input_view,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .sampler = sampler,
        };
        uint64_t handles[3];
        handles[0] = get_image_handle(device, &output_info);
        handles[1] = get_image_handle(device, &input_info);
        handles[2] = get_image_handle(device, &input_info);
        {
            VkCuModuleCreateInfoNVX module_info = {
                .sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX,
                .dataSize = sizeof(runtime_ptx) - 1,
                .pData = runtime_ptx,
            };
            VkCuFunctionCreateInfoNVX function_info = {
                .sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX,
                .pName = "image_kernel",
            };
            check(create_module(device, &module_info, NULL, &module), "vkCreateCuModuleNVX");
            function_info.module = module;
            check(create_function(device, &function_info, NULL, &function), "vkCreateCuFunctionNVX");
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

        {
            VkClearColorValue clear = { .float32 = { 1.25f, 2.5f, 3.75f, 5.0f } };
            uint64_t params[4] = { handles[0], handles[1], handles[2], 0 };
            uint32_t dimensions[2] = { 8, 8 };
            unsigned char parameter_block[32] = { 0 };
            uint32_t param_size = sizeof(parameter_block);
            const void *extras[] = {
                (const void *)(uintptr_t)1u, params,
                (const void *)(uintptr_t)2u, &param_size,
                (const void *)(uintptr_t)0u,
            };
            VkCuLaunchInfoNVX launch_info = {
                .sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX,
                .function = function,
                .gridDimX = 1,
                .gridDimY = 1,
                .gridDimZ = 1,
                .blockDimX = 8,
                .blockDimY = 8,
                .blockDimZ = 1,
                .pParams = NULL,
                .extraCount = 1,
                .pExtras = extras,
            };
            VkSubmitInfo submit_info = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &command_buffer,
            };
            memcpy(parameter_block, params, sizeof(params));
            memcpy(parameter_block + 24, dimensions, sizeof(dimensions));
            extras[1] = parameter_block;
            {
                VkCommandBufferBeginInfo begin_info = {
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                };
                check(vkBeginCommandBuffer(command_buffer, &begin_info), "vkBeginCommandBuffer");
                image_barrier(command_buffer, input_image, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                              VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT);
                image_barrier(command_buffer, output_image, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                vkCmdClearColorImage(command_buffer, input_image,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1,
                                     &(VkImageSubresourceRange){
                                         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                         .levelCount = 1,
                                         .layerCount = 1,
                                     });
                image_barrier(command_buffer, input_image,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                launch_info.pExtras = extras;
                launch_kernel(command_buffer, &launch_info);
                image_barrier(command_buffer, output_image, VK_IMAGE_LAYOUT_GENERAL,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT);
                vkCmdCopyImageToBuffer(command_buffer, output_image,
                                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buffer,
                                       1, &(VkBufferImageCopy){
                                           .imageSubresource = {
                                               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                               .layerCount = 1,
                                           },
                                           .imageExtent = { 8, 8, 1 },
                                       });
                check(vkEndCommandBuffer(command_buffer), "vkEndCommandBuffer");
            }
            check(vkQueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE), "vkQueueSubmit");
            check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
        }
    }

    {
        const uint32_t *pixels = readback;
        uint32_t expected[4];
        float values[4] = { 1.25f, 2.5f, 3.75f, 5.0f };
        memcpy(expected, values, sizeof(expected));
        if (memcmp(pixels, expected, sizeof(expected)) != 0) {
            fprintf(stderr, "runtime_image_launch=fail got=%08x,%08x,%08x,%08x\n",
                    pixels[0], pixels[1], pixels[2], pixels[3]);
            return 1;
        }
        printf("runtime_image_launch=pass pixels=%08x,%08x,%08x,%08x\n",
               pixels[0], pixels[1], pixels[2], pixels[3]);
    }

    create_image(device, &memory_properties, VK_FORMAT_R16_SFLOAT,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 &surface_image, &surface_memory);
    surface_view = create_image_view(device, surface_image, VK_FORMAT_R16_SFLOAT);
    {
        VkImageViewHandleInfoNVX surface_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX,
            .imageView = surface_view,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        };
        VkCuFunctionCreateInfoNVX surface_function_info = {
            .sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX,
            .module = module,
            .pName = "surface_b32_kernel",
        };
        uint64_t surface_handle = get_image_handle(device, &surface_info);
        check(create_function(device, &surface_function_info, NULL,
                              &surface_function),
              "vkCreateCuFunctionNVX(surface_b32_kernel)");

        {
            uint64_t params[1] = { surface_handle };
            unsigned char parameter_block[sizeof(params)] = { 0 };
            uint32_t param_size = sizeof(parameter_block);
            const void *extras[] = {
                (const void *)(uintptr_t)1u, params,
                (const void *)(uintptr_t)2u, &param_size,
                (const void *)(uintptr_t)0u,
            };
            VkCuLaunchInfoNVX launch_info = {
                .sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX,
                .function = surface_function,
                .gridDimX = 1,
                .gridDimY = 1,
                .gridDimZ = 1,
                .blockDimX = 1,
                .blockDimY = 1,
                .blockDimZ = 1,
                .pParams = NULL,
                .extraCount = 1,
                .pExtras = extras,
            };
            VkSubmitInfo submit_info = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1,
                .pCommandBuffers = &command_buffer,
            };
            memcpy(parameter_block, params, sizeof(params));
            extras[1] = parameter_block;
            check(vkResetCommandPool(device, command_pool, 0),
                  "vkResetCommandPool(surface_b32_kernel)");
            {
                VkCommandBufferBeginInfo begin_info = {
                    .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                };
                check(vkBeginCommandBuffer(command_buffer, &begin_info),
                      "vkBeginCommandBuffer(surface_b32_kernel)");
                image_barrier(command_buffer, surface_image,
                              VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_GENERAL, 0,
                              VK_ACCESS_SHADER_WRITE_BIT,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                launch_kernel(command_buffer, &launch_info);
                image_barrier(command_buffer, surface_image,
                              VK_IMAGE_LAYOUT_GENERAL,
                              VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT);
                vkCmdCopyImageToBuffer(
                        command_buffer, surface_image,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buffer,
                        1, &(VkBufferImageCopy){
                            .imageSubresource = {
                                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                .layerCount = 1,
                            },
                            .imageExtent = { 8, 8, 1 },
                        });
                check(vkEndCommandBuffer(command_buffer),
                      "vkEndCommandBuffer(surface_b32_kernel)");
            }
            check(vkQueueSubmit(queue, 1, &submit_info, VK_NULL_HANDLE),
                  "vkQueueSubmit(surface_b32_kernel)");
            check(vkQueueWaitIdle(queue), "vkQueueWaitIdle(surface_b32_kernel)");
        }

        {
            const uint16_t *pixels = readback;
            const uint16_t expected[4] = { 0x3c00, 0x4000, 0x4200, 0x4400 };
            if (memcmp(pixels, expected, sizeof(expected)) != 0) {
                fprintf(stderr,
                        "runtime_surface_b32_launch=fail got=%04x,%04x,%04x,%04x\n",
                        pixels[0], pixels[1], pixels[2], pixels[3]);
                return 1;
            }
            printf("runtime_surface_b32_launch=pass pixels=%04x,%04x,%04x,%04x\n",
                   pixels[0], pixels[1], pixels[2], pixels[3]);
        }
    }

    destroy_function(device, surface_function, NULL);
    destroy_function(device, function, NULL);
    destroy_module(device, module, NULL);
    vkUnmapMemory(device, readback_memory);
    vkDestroyCommandPool(device, command_pool, NULL);
    vkDestroySampler(device, sampler, NULL);
    vkDestroyImageView(device, input_view, NULL);
    vkDestroyImageView(device, output_view, NULL);
    vkDestroyImageView(device, surface_view, NULL);
    vkDestroyImage(device, input_image, NULL);
    vkDestroyImage(device, output_image, NULL);
    vkDestroyImage(device, surface_image, NULL);
    vkDestroyBuffer(device, readback_buffer, NULL);
    vkFreeMemory(device, input_memory, NULL);
    vkFreeMemory(device, output_memory, NULL);
    vkFreeMemory(device, surface_memory, NULL);
    vkFreeMemory(device, readback_memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 0;
}
