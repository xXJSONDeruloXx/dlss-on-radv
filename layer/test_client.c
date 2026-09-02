/*
 * Synthetic client for the capture layer. It verifies the loader-visible NVX
 * contract without requiring a game or a valid CUDA module.
 */

#include <vulkan/vulkan.h>
#include <inttypes.h>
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

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "amdlss-layer-client",
        .applicationVersion = 1,
        .pEngineName = "amdlss",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_0,
    };
    VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t count = 0;
    uint32_t extension_count = 0;
    VkExtensionProperties *extensions;
    uint32_t i;

    fprintf(stderr, "step=vkCreateInstance.begin\n");
    check(vkCreateInstance(&instance_info, NULL, &instance), "vkCreateInstance");
    fprintf(stderr, "step=vkCreateInstance.done\n");
    fprintf(stderr, "step=vkEnumeratePhysicalDevices.begin\n");
    check(vkEnumeratePhysicalDevices(instance, &count, NULL), "vkEnumeratePhysicalDevices(count)");
    fprintf(stderr, "step=vkEnumeratePhysicalDevices.count=%u\n", count);
    if (!count) {
        fprintf(stderr, "no physical devices\n");
        return 2;
    }
    check(vkEnumeratePhysicalDevices(instance, &count, &physical), "vkEnumeratePhysicalDevices");
    fprintf(stderr, "step=vkEnumeratePhysicalDevices.done\n");
    fprintf(stderr, "step=vkEnumerateDeviceExtensionProperties.begin\n");
    check(vkEnumerateDeviceExtensionProperties(physical, NULL, &extension_count, NULL),
          "vkEnumerateDeviceExtensionProperties(count)");
    fprintf(stderr, "step=vkEnumerateDeviceExtensionProperties.count=%u\n", extension_count);
    extensions = calloc(extension_count, sizeof(*extensions));
    if (!extensions)
        return 2;
    check(vkEnumerateDeviceExtensionProperties(physical, NULL, &extension_count, extensions),
          "vkEnumerateDeviceExtensionProperties");
    fprintf(stderr, "step=vkEnumerateDeviceExtensionProperties.done\n");
    for (i = 0; i < extension_count; i++) {
        if (!strcmp(extensions[i].extensionName, VK_NVX_BINARY_IMPORT_EXTENSION_NAME) ||
            !strcmp(extensions[i].extensionName, VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME))
            printf("fake_extension=%s\n", extensions[i].extensionName);
    }
    free(extensions);

    {
        const char *enabled[] = {
            VK_NVX_BINARY_IMPORT_EXTENSION_NAME,
            VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME,
        };
        float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = 0,
            .queueCount = 1,
            .pQueuePriorities = &priority,
        };
        VkDeviceCreateInfo device_info = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queue_info,
            .enabledExtensionCount = 2,
            .ppEnabledExtensionNames = enabled,
        };
        fprintf(stderr, "step=vkCreateDevice.begin\n");
        check(vkCreateDevice(physical, &device_info, NULL, &device), "vkCreateDevice");
        fprintf(stderr, "step=vkCreateDevice.done\n");
    }
    vkGetDeviceQueue(device, 0, 0, &queue);

    {
        static const unsigned char dummy[] = "synthetic-fatbin";
        VkCuModuleCreateInfoNVX module_info = {
            .sType = VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX,
            .dataSize = sizeof(dummy),
            .pData = dummy,
        };
        VkCuModuleNVX module = VK_NULL_HANDLE;
        VkCuFunctionCreateInfoNVX function_info;
        VkCuFunctionNVX function = VK_NULL_HANDLE;
        VkImageViewHandleInfoNVX image_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        };
        VkCuLaunchInfoNVX launch_info;
        PFN_vkCreateCuModuleNVX create_module;
        PFN_vkDestroyCuModuleNVX destroy_module;
        PFN_vkCreateCuFunctionNVX create_function;
        PFN_vkDestroyCuFunctionNVX destroy_function;
        PFN_vkGetImageViewHandleNVX get_image;
        PFN_vkGetImageViewAddressNVX get_address;
        PFN_vkCmdCuLaunchKernelNVX launch;
        uint32_t image_handle;

        create_module = (PFN_vkCreateCuModuleNVX)vkGetDeviceProcAddr(device, "vkCreateCuModuleNVX");
        destroy_module = (PFN_vkDestroyCuModuleNVX)vkGetDeviceProcAddr(device, "vkDestroyCuModuleNVX");
        create_function = (PFN_vkCreateCuFunctionNVX)vkGetDeviceProcAddr(device, "vkCreateCuFunctionNVX");
        destroy_function = (PFN_vkDestroyCuFunctionNVX)vkGetDeviceProcAddr(device, "vkDestroyCuFunctionNVX");
        get_image = (PFN_vkGetImageViewHandleNVX)vkGetDeviceProcAddr(device, "vkGetImageViewHandleNVX");
        get_address = (PFN_vkGetImageViewAddressNVX)vkGetDeviceProcAddr(device, "vkGetImageViewAddressNVX");
        launch = (PFN_vkCmdCuLaunchKernelNVX)vkGetDeviceProcAddr(device, "vkCmdCuLaunchKernelNVX");
        if (!create_module || !destroy_module || !create_function || !destroy_function ||
            !get_image || !get_address || !launch) {
            fprintf(stderr, "capture layer did not expose all NVX entry points\n");
            return 3;
        }
        check(create_module(device, &module_info, NULL, &module), "vkCreateCuModuleNVX");
        memset(&function_info, 0, sizeof(function_info));
        function_info.sType = VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX;
        function_info.module = module;
        function_info.pName = "synthetic_kernel";
        check(create_function(device, &function_info, NULL, &function), "vkCreateCuFunctionNVX");
        image_handle = get_image(device, &image_info);
        if (!image_handle) {
            fprintf(stderr, "image handle allocation failed\n");
            return 3;
        }
        {
            VkImageViewAddressPropertiesNVX address = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_ADDRESS_PROPERTIES_NVX,
            };
            check(get_address(device, image_info.imageView, &address), "vkGetImageViewAddressNVX");
            printf("synthetic_image_address=0x%" PRIx64 "\n", address.deviceAddress);
        }
        memset(&launch_info, 0, sizeof(launch_info));
        launch_info.sType = VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX;
        launch_info.function = function;
        launch_info.gridDimX = 2;
        launch_info.gridDimY = 3;
        launch_info.gridDimZ = 1;
        launch_info.blockDimX = 32;
        launch_info.blockDimY = 1;
        launch_info.blockDimZ = 1;
        launch_info.sharedMemBytes = 256;
        launch_info.paramCount = 0;
        launch_info.extraCount = 0;
        launch(VK_NULL_HANDLE, &launch_info);
        printf("synthetic_launch=pass image_handle=%u\n", image_handle);
        destroy_function(device, function, NULL);
        destroy_module(device, module, NULL);
    }
    vkDeviceWaitIdle(device);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return 0;
}
