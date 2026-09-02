/*
 * Diagnostic Vulkan layer for the DLSS-on-RADV project.
 *
 * It emulates the two NVX extension entry points that VKD3D-Proton uses to
 * hand CUDA modules, functions, image handles, and launches to a Vulkan
 * driver. By default it records and no-ops launches; with
 * DLSSAMD_ENABLE_TRANSLATED_PTX=1 it can run the bounded experimental
 * PTX-to-SPIR-V helper path. Keeping capture mode independently useful lets
 * us validate the Proton call contract without changing the default game
 * behavior.
 */

#define _POSIX_C_SOURCE 200809L
#define VK_ENABLE_BETA_EXTENSIONS
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "image_copy_spv.h"

#include <inttypes.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DLSSAMD_MAX_EXTENSION_COUNT 256u
#define DLSSAMD_MAX_NAME_LENGTH 512u
#define DLSSAMD_MAX_CAPTURE_BYTES (256u * 1024u * 1024u)
#define DLSSAMD_MAX_CAPTURE_PARAM_BYTES (4u * 1024u * 1024u)
#define DLSSAMD_MAX_CAPTURE_POINTERS 1024u
#define DLSSAMD_MAX_TRANSLATOR_INPUT_BYTES (128u * 1024u * 1024u)
#define DLSSAMD_MAX_TRANSLATOR_SPV_BYTES (64u * 1024u * 1024u)
#define DLSSAMD_MAX_PIPELINE_CACHE_BYTES (128u * 1024u * 1024u)
#define DLSSAMD_MAX_RUNTIME_BUFFER_BYTES (1024u * 1024u * 1024u)
#define DLSSAMD_RUNTIME_DUMMY_OUTPUT_BYTES (16u * 1024u * 1024u)
#define DLSSAMD_RUNTIME_MAX_DESCRIPTOR_SETS 4096u
#define DLSSAMD_RUNTIME_IMAGE_SLOTS 64u
#define DLSSAMD_RUNTIME_SURFACE_FORMAT_TEXT_BYTES 1024u
#define DLSSAMD_RUNTIME_ADDRESS_MAP_MAX_ENTRIES 256u
#define DLSSAMD_MAX_CORRELATION_REFS 128u
#define DLSSAMD_RUNTIME_REGISTER_BINDING 200u
#define DLSSAMD_RUNTIME_CONTROL_BINDING 201u
#define DLSSAMD_RUNTIME_SHARED_BINDING 202u
#define DLSSAMD_RUNTIME_CONSTANT_BINDING 2u
#define DLSSAMD_RUNTIME_TEXTURE_BINDING_BASE 3u
#define DLSSAMD_RUNTIME_SURFACE_BINDING_BASE \
    (DLSSAMD_RUNTIME_TEXTURE_BINDING_BASE + DLSSAMD_RUNTIME_IMAGE_SLOTS)
#define DLSSAMD_RUNTIME_IMAGE_TABLE_BINDING \
    (DLSSAMD_RUNTIME_SURFACE_BINDING_BASE + DLSSAMD_RUNTIME_IMAGE_SLOTS)
#define DLSSAMD_RUNTIME_ADDRESS_MAP_BINDING 203u
#define DLSSAMD_RUNTIME_DISPATCH_PUSH_CONSTANT_BYTES 32u
#define DLSSAMD_WMMA_STATE_RESULT_BASE 23u
#define DLSSAMD_RUNTIME_LAST_BINDING DLSSAMD_RUNTIME_ADDRESS_MAP_BINDING
#define DLSSAMD_FAKE_DEVICE_ADDRESS_BASE UINT64_C(0x100000000)
#define DLSSAMD_STRUCTURE_TYPE_D3D12_GPU_VA_INFO ((VkStructureType)1000900000)

/* Private, launch-local side channel for the VKD3D resource seam.  VKD3D
 * prepends this record to VkBufferDeviceAddressInfo when its direct custom
 * proc lookup is unavailable.  The layer consumes it and never forwards the
 * unknown structure to the Vulkan driver. */
typedef struct DlssAmdD3d12GpuVaInfo {
    VkStructureType sType;
    const void *pNext;
    uint64_t d3d12_gpu_va;
    VkDeviceSize size;
    uint64_t d3d12_resource;
} DlssAmdD3d12GpuVaInfo;

typedef struct DlssAmdInstance {
    VkInstance instance;
    PFN_vkGetInstanceProcAddr next_gipa;
    struct DlssAmdInstance *next;
} DlssAmdInstance;

typedef struct DlssAmdPhysicalDevice {
    VkPhysicalDevice physical_device;
    DlssAmdInstance *instance;
    struct DlssAmdPhysicalDevice *next;
} DlssAmdPhysicalDevice;

typedef struct DlssAmdImageInfo {
    VkDevice device;
    VkImage image;
    VkExtent3D extent;
    uint32_t mip_levels;
    uint32_t array_layers;
    struct DlssAmdImageInfo *next;
} DlssAmdImageInfo;

typedef struct DlssAmdImageViewInfo {
    VkDevice device;
    VkImageView image_view;
    VkImage image;
    VkFormat format;
    VkExtent3D extent;
    VkImageSubresourceRange subresource_range;
    struct DlssAmdImageViewInfo *next;
} DlssAmdImageViewInfo;

typedef struct DlssAmdImageCopyProcs {
    PFN_vkCreateShaderModule create_shader_module;
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout;
    PFN_vkCreatePipelineLayout create_pipeline_layout;
    PFN_vkCreateDescriptorPool create_descriptor_pool;
    PFN_vkCreatePipelineCache create_pipeline_cache;
    PFN_vkGetPipelineCacheData get_pipeline_cache_data;
    PFN_vkDestroyPipelineCache destroy_pipeline_cache;
    PFN_vkCreateComputePipelines create_compute_pipelines;
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets;
    PFN_vkUpdateDescriptorSets update_descriptor_sets;
    PFN_vkCmdBindPipeline cmd_bind_pipeline;
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets;
    PFN_vkCmdPushConstants cmd_push_constants;
    PFN_vkCmdFillBuffer cmd_fill_buffer;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier;
    PFN_vkCmdDispatch cmd_dispatch;
    PFN_vkCmdCopyImageToBuffer cmd_copy_image_to_buffer;
    PFN_vkCmdCopyBuffer cmd_copy_buffer;
    PFN_vkDestroyShaderModule destroy_shader_module;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout;
    PFN_vkDestroyPipeline destroy_pipeline;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool;
    PFN_vkCreateBuffer create_buffer;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements;
    PFN_vkAllocateMemory allocate_memory;
    PFN_vkFreeMemory free_memory;
    PFN_vkBindBufferMemory bind_buffer_memory;
    PFN_vkMapMemory map_memory;
    PFN_vkUnmapMemory unmap_memory;
    PFN_vkFlushMappedMemoryRanges flush_mapped_memory_ranges;
    PFN_vkInvalidateMappedMemoryRanges invalidate_mapped_memory_ranges;
    PFN_vkDestroyBuffer destroy_buffer;
} DlssAmdImageCopyProcs;

typedef struct DlssAmdRuntimeBuffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize size;
    uint32_t memory_type;
    VkMemoryPropertyFlags memory_flags;
    struct DlssAmdRuntimeBuffer *next;
} DlssAmdRuntimeBuffer;

struct DlssAmdDevice;

typedef struct DlssAmdReadback {
    DlssAmdRuntimeBuffer *buffer;
    VkImage image;
    VkImageSubresourceRange subresource_range;
    VkExtent3D extent;
    VkFormat format;
    uint64_t sequence;
    uint32_t image_index;
    char kind[16];
    char function_name[DLSSAMD_MAX_NAME_LENGTH];
    char path[4096];
    struct DlssAmdReadback *next;
} DlssAmdReadback;

typedef struct DlssAmdGlobalReadback {
    DlssAmdRuntimeBuffer *buffer;
    VkBuffer source;
    VkDeviceSize source_offset;
    VkDeviceSize size;
    VkDeviceAddress address;
    uint64_t sequence;
    uint32_t parameter_offset;
    char path[4096];
    struct DlssAmdGlobalReadback *next;
} DlssAmdGlobalReadback;

typedef struct DlssAmdQueueInfo {
    VkQueue queue;
    struct DlssAmdDevice *device;
    struct DlssAmdQueueInfo *next;
} DlssAmdQueueInfo;

typedef struct DlssAmdBufferAddress {
    VkBuffer buffer;
    VkDeviceAddress address;
    VkDeviceSize size;
    struct DlssAmdBufferAddress *next;
} DlssAmdBufferAddress;

typedef struct DlssAmdGpuVaMapping {
    uint64_t source_address;
    VkDeviceAddress target_address;
    VkDeviceSize size;
    VkBuffer buffer;
    uint64_t d3d12_resource;
    struct DlssAmdGpuVaMapping *next;
} DlssAmdGpuVaMapping;

typedef struct DlssAmdDevice {
    VkDevice device;
    VkPhysicalDevice physical_device;
    PFN_vkGetDeviceProcAddr next_gdpa;
    DlssAmdInstance *instance;
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkBool32 memory_properties_valid;
    VkShaderModule image_copy_shader_module;
    VkDescriptorSetLayout image_copy_descriptor_layout;
    VkPipelineLayout image_copy_pipeline_layout;
    VkPipeline image_copy_pipeline;
    VkDescriptorPool image_copy_descriptor_pool;
    VkPipelineCache translated_pipeline_cache;
    VkBool32 translated_pipeline_cache_attempted;
    DlssAmdImageCopyProcs image_copy_procs;
    VkBool32 image_copy_runtime_ready;
    VkBool32 image_copy_runtime_attempted;
    pthread_mutex_t runtime_buffer_lock;
    DlssAmdRuntimeBuffer *runtime_dummy_output;
    DlssAmdRuntimeBuffer *runtime_buffers;
    VkDeviceSize runtime_buffer_bytes;
    DlssAmdBufferAddress *buffer_addresses;
    DlssAmdGpuVaMapping *gpu_va_mappings;
    DlssAmdReadback *readbacks;
    uint32_t readback_count;
    DlssAmdGlobalReadback *global_readbacks;
    uint32_t global_readback_count;
    struct DlssAmdDevice *next;
} DlssAmdDevice;

typedef struct DlssAmdModule {
    VkCuModuleNVX handle;
    VkDevice device;
    uint64_t token;
    size_t data_size;
    void *data;
    struct DlssAmdModule *next;
} DlssAmdModule;

typedef struct DlssAmdTranslatedSegment {
    VkShaderModule shader_module;
    VkPipeline pipeline;
    uint32_t wmma_count;
    struct DlssAmdTranslatedSegment *next;
} DlssAmdTranslatedSegment;

typedef struct DlssAmdTranslatedRetired {
    VkShaderModule shader_module;
    VkShaderModule wmma_shader_module;
    VkDescriptorSetLayout descriptor_layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline;
    VkPipeline wmma_pipeline;
    VkDescriptorPool descriptor_pool;
    DlssAmdTranslatedSegment *segments;
    struct DlssAmdTranslatedRetired *next;
} DlssAmdTranslatedRetired;

typedef struct DlssAmdFunction {
    VkCuFunctionNVX handle;
    VkDevice device;
    DlssAmdModule *module;
    uint64_t token;
    char name[DLSSAMD_MAX_NAME_LENGTH];
    VkShaderModule translated_shader_module;
    VkShaderModule translated_wmma_shader_module;
    VkDescriptorSetLayout translated_descriptor_layout;
    VkPipelineLayout translated_pipeline_layout;
    VkPipeline translated_pipeline;
    VkPipeline translated_wmma_pipeline;
    VkDescriptorPool translated_descriptor_pool;
    DlssAmdTranslatedSegment *translated_segments;
    VkBool32 translated_runtime_ready;
    VkBool32 translated_split_runtime_ready;
    VkBool32 translated_scalar_segmented_runtime_ready;
    VkBool32 translated_scalar_tiled_dispatch;
    VkBool32 translated_scalar_shader_reset;
    VkBool32 translated_runtime_attempted;
    VkBool32 translated_attempted_split_wmma;
    VkBool32 translated_attempted_scalar_segmented;
    VkBool32 translated_attempted_scalar_tiled;
    VkBool32 translated_attempted_scalar_shader_reset;
    uint32_t translated_block[3];
    uint32_t translated_register_words;
    uint32_t translated_register_storage_words;
    uint32_t translated_wmma_count;
    uint32_t translated_segment_count;
    uint32_t translated_segment_wmma_limit;
    uint32_t translated_segment_instruction_limit;
    uint32_t translated_instruction_count;
    uint32_t translated_shared_words;
    uint32_t translated_scalar_dispatches;
    char translated_surface_format[8];
    char translated_surface_image_formats[
            DLSSAMD_RUNTIME_SURFACE_FORMAT_TEXT_BYTES];
    DlssAmdTranslatedRetired *translated_retired;
    struct DlssAmdFunction *next;
} DlssAmdFunction;

typedef struct DlssAmdImageHandle {
    uint64_t token;
    VkDevice device;
    VkImageView image_view;
    VkImage image;
    VkSampler sampler;
    VkDescriptorType descriptor_type;
    VkFormat format;
    VkExtent3D extent;
    VkImageSubresourceRange subresource_range;
    struct DlssAmdImageHandle *next;
} DlssAmdImageHandle;

typedef struct DlssAmdRuntimeImage {
    uint64_t token;
    uint32_t parameter_offset;
    VkImageView image_view;
    VkImage image;
    VkSampler sampler;
    VkDescriptorType descriptor_type;
    VkFormat format;
    VkExtent3D extent;
    VkImageSubresourceRange subresource_range;
} DlssAmdRuntimeImage;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static DlssAmdInstance *g_instances;
static DlssAmdPhysicalDevice *g_physical_devices;
static DlssAmdDevice *g_devices;
static DlssAmdImageInfo *g_images;
static DlssAmdImageViewInfo *g_image_views;
static DlssAmdModule *g_modules;
static DlssAmdFunction *g_functions;
static DlssAmdImageHandle *g_image_handles;
static DlssAmdQueueInfo *g_queues;
static uint64_t g_next_token = 1;
static uint64_t g_next_launch = 1;
static FILE *g_log;
static pthread_once_t g_log_once = PTHREAD_ONCE_INIT;
static int g_debug = -1;
static FILE *g_debug_log;
static pthread_once_t g_debug_log_once = PTHREAD_ONCE_INIT;
static FILE *g_stats_log;
static pthread_once_t g_stats_log_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_stats_lock = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_next_scalar_epoch = 1;

static unsigned long long dlssamd_env_limit(const char *name,
        unsigned long long fallback)
{
    const char *value = getenv(name);
    char *end;
    unsigned long long result;

    if (!value || !value[0])
        return fallback;
    errno = 0;
    end = NULL;
    result = strtoull(value, &end, 10);
    if (errno || end == value || (end && *end))
        return fallback;
    return result;
}

static uint32_t dlssamd_scalar_tile_dimension(
        const char *name, uint32_t fallback, uint32_t maximum)
{
    unsigned long long value = dlssamd_env_limit(name, fallback);
    if (!value || value > maximum)
        return fallback;
    return (uint32_t)value;
}

static void dlssamd_open_debug_log(void)
{
    const char *path = getenv("DLSSAMD_LAYER_DEBUG_LOG");

    if (path && path[0])
        g_debug_log = fopen(path, "a");
}

static int dlssamd_env_enabled(const char *name)
{
    const char *value = getenv(name);
    return value && value[0] && strcmp(value, "0");
}

static uint32_t dlssamd_next_scalar_epoch(void)
{
    uint32_t epoch = __sync_fetch_and_add(&g_next_scalar_epoch, 1u);

    if (!epoch)
        epoch = __sync_fetch_and_add(&g_next_scalar_epoch, 1u);
    return epoch ? epoch : 1u;
}

static int dlssamd_segmented_replay_for(const char *function_name)
{
    const char *list = getenv("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY_FUNCTIONS");
    const char *cursor;

    if (!list || !list[0])
        return 1;
    cursor = list;
    while (*cursor) {
        const char *end = strchr(cursor, ',');
        const char *token_end = end ? end : cursor + strlen(cursor);
        size_t length = (size_t)(token_end - cursor);
        while (length && (*cursor == ' ' || *cursor == '\t')) {
            cursor++;
            length--;
        }
        while (length && (cursor[length - 1] == ' ' || cursor[length - 1] == '\t'))
            length--;
        if ((length == 1u && cursor[0] == '*') ||
            (function_name && strlen(function_name) == length &&
             !strncmp(cursor, function_name, length)))
            return 1;
        cursor = end ? end + 1 : token_end;
    }
    return 0;
}

static int dlssamd_scalar_segmented_replay_for(const char *function_name)
{
    const char *list = getenv("DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY_FUNCTIONS");
    const char *cursor;

    if (!list || !list[0])
        return 0;
    cursor = list;
    while (*cursor) {
        const char *end = strchr(cursor, ',');
        const char *token_end = end ? end : cursor + strlen(cursor);
        size_t length = (size_t)(token_end - cursor);
        while (length && (*cursor == ' ' || *cursor == '\t')) {
            cursor++;
            length--;
        }
        while (length && (cursor[length - 1] == ' ' || cursor[length - 1] == '\t'))
            length--;
        if ((length == 1u && cursor[0] == '*') ||
            (function_name && strlen(function_name) == length &&
             !strncmp(cursor, function_name, length)))
            return 1;
        cursor = end ? end + 1 : token_end;
    }
    return 0;
}

static int dlssamd_replay_register_storage_for(const char *function_name)
{
    if (!function_name ||
        (!dlssamd_env_enabled("DLSSAMD_TRANSLATOR_REPLAY_REGISTER_STORAGE") &&
         !dlssamd_env_enabled("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY")))
        return 0;
    if (dlssamd_env_enabled("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY") &&
        dlssamd_segmented_replay_for(function_name))
        return !strncmp(function_name, "dltss_pwin_", 11);
    if (dlssamd_env_enabled("DLSSAMD_TRANSLATOR_REPLAY_REGISTER_STORAGE_ALL"))
        return !strncmp(function_name, "dltss_pwin_", 11);
    /* These three captured stages contain the bounded repeated-WMMA loops.
     * The forward-only stages stay on private registers so enc0 does not
     * require a multi-gigabyte per-invocation register SSBO. */
    return !strcmp(function_name, "dltss_pwin_enc4_layer") ||
           !strcmp(function_name, "dltss_pwin_dec5_layer") ||
           !strcmp(function_name, "dltss_pwin_dec4_layer");
}

static int dlssamd_is_replay_phase(const char *phase)
{
    return phase && (!strcmp(phase, "replay") ||
                     !strcmp(phase, "replay_segment") ||
                     !strcmp(phase, "scalar_replay") ||
                     !strcmp(phase, "scalar_segment"));
}

static uint32_t dlssamd_segment_wmma_limit(void)
{
    const char *text = getenv("DLSSAMD_TRANSLATOR_SEGMENT_WMMA_LIMIT");
    char *end = NULL;
    unsigned long value;

    if (!text || !text[0])
        return 8u;
    value = strtoul(text, &end, 10);
    if (end == text || *end || value < 1u || value > 64u)
        return 8u;
    return (uint32_t)value;
}

static uint32_t dlssamd_segment_instruction_limit(void)
{
    const char *text = getenv("DLSSAMD_TRANSLATOR_SEGMENT_INSTRUCTION_LIMIT");
    char *end = NULL;
    unsigned long value;

    if (!text || !text[0])
        return 256u;
    value = strtoul(text, &end, 10);
    if (end == text || *end || value < 32u || value > 4096u)
        return 256u;
    return (uint32_t)value;
}

void dlssamd_debug(const char *format, ...)
{
    const char *value;
    va_list args;
    if (g_debug < 0) {
        value = getenv("DLSSAMD_LAYER_DEBUG");
        g_debug = value && value[0] && strcmp(value, "0");
    }
    if (!g_debug)
        return;

    pthread_once(&g_debug_log_once, dlssamd_open_debug_log);
    va_start(args, format);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    fflush(stderr);
    va_end(args);

    if (g_debug_log) {
        va_start(args, format);
        vfprintf(g_debug_log, format, args);
        fputc('\n', g_debug_log);
        fflush(g_debug_log);
        va_end(args);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(
        const VkInstanceCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkInstance *instance);
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(
        VkInstance instance, const VkAllocationCallbacks *allocator);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(
        VkPhysicalDevice physical_device, const VkDeviceCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkDevice *device);
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(
        VkDevice device, const VkAllocationCallbacks *allocator);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(
        VkDevice device, const VkImageCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkImage *image);
VKAPI_ATTR void VKAPI_CALL vkDestroyImage(
        VkDevice device, VkImage image, const VkAllocationCallbacks *allocator);
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(
        VkDevice device, const VkImageViewCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkImageView *image_view);
VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(
        VkDevice device, VkImageView image_view,
        const VkAllocationCallbacks *allocator);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(
        VkInstance instance, const char *name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
        VkDevice device, const char *name);
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(
        VkDevice device, uint32_t queue_family_index, uint32_t queue_index,
        VkQueue *queue);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(
        VkQueue queue, uint32_t submit_count, const VkSubmitInfo *submits,
        VkFence fence);
VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2(
        VkQueue queue, uint32_t submit_count, const VkSubmitInfo2 *submits,
        VkFence fence);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetPhysicalDeviceProcAddr(
        VkInstance instance, const char *name);
VKAPI_ATTR VkResult VKAPI_CALL vkRegisterD3D12GpuVirtualAddressAMDLSS(
        VkDevice device, uint64_t d3d12_gpu_va, VkBuffer buffer,
        VkDeviceAddress target_address, VkDeviceSize size);

typedef struct DlssAmdFakeExtension {
    const char *name;
    uint32_t spec_version;
} DlssAmdFakeExtension;

static const DlssAmdFakeExtension g_fake_extensions[] = {
    { VK_NVX_BINARY_IMPORT_EXTENSION_NAME, VK_NVX_BINARY_IMPORT_SPEC_VERSION },
    { VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME, VK_NVX_IMAGE_VIEW_HANDLE_SPEC_VERSION },
};

static void dlssamd_open_log(void)
{
    const char *path = getenv("DLSSAMD_CAPTURE_LOG");
    if (!path || !path[0])
        path = "/tmp/dlssamd-capture.jsonl";
    g_log = fopen(path, "a");
}

static void dlssamd_json_string(FILE *file, const char *value)
{
    size_t i;
    if (!value)
        value = "";
    fputc('"', file);
    for (i = 0; value[i] && i < DLSSAMD_MAX_NAME_LENGTH; i++) {
        unsigned char c = (unsigned char)value[i];
        if (c == '\\' || c == '"') {
            fputc('\\', file);
            fputc(c, file);
        } else if (c >= 0x20 && c < 0x7f) {
            fputc(c, file);
        } else {
            fprintf(file, "\\u%04x", c);
        }
    }
    fputc('"', file);
}

static void dlssamd_open_stats_log(void)
{
    const char *path = getenv("DLSSAMD_LAYER_STATS_LOG");

    if (path && path[0])
        g_stats_log = fopen(path, "a");
}

static uint64_t dlssamd_monotonic_ns(void)
{
    struct timespec timestamp;

    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0)
        return 0;
    return (uint64_t)timestamp.tv_sec * UINT64_C(1000000000) +
            (uint64_t)timestamp.tv_nsec;
}

static void dlssamd_write_runtime_stats(
        const char *function_name, const VkCuLaunchInfoNVX *info,
        const char *mode, const char *surface_format, uint32_t image_count,
        uint32_t tile_x, uint32_t tile_y, uint32_t tile_z,
        uint32_t tile_count, uint32_t segment_count,
        uint64_t dispatch_count, uint64_t elapsed_ns)
{
    const char *path = getenv("DLSSAMD_LAYER_STATS_LOG");

    if (!path || !path[0] || !info)
        return;
    pthread_once(&g_stats_log_once, dlssamd_open_stats_log);
    if (!g_stats_log)
        return;

    pthread_mutex_lock(&g_stats_lock);
    fputs("{\"event\":\"translated_dispatch\",\"function\":",
          g_stats_log);
    dlssamd_json_string(g_stats_log, function_name);
    fputs(",\"mode\":", g_stats_log);
    dlssamd_json_string(g_stats_log, mode);
    fputs(",\"surface\":", g_stats_log);
    dlssamd_json_string(g_stats_log, surface_format);
    fprintf(g_stats_log,
            ",\"images\":%u,\"full_grid\":[%u,%u,%u],"
            "\"tile_grid\":[%u,%u,%u],\"tiles\":%u,\"segments\":%u,"
            "\"dispatches\":%" PRIu64 ",\"elapsed_ns\":%" PRIu64 "}\n",
            image_count, info->gridDimX, info->gridDimY, info->gridDimZ,
            tile_x, tile_y, tile_z, tile_count, segment_count,
            dispatch_count, elapsed_ns);
    fflush(g_stats_log);
    pthread_mutex_unlock(&g_stats_lock);
}

static void dlssamd_capture_module_bytes(
        const DlssAmdModule *module, const VkCuModuleCreateInfoNVX *info,
        char *path, size_t path_size)
{
    const char *directory = getenv("DLSSAMD_CAPTURE_DIR");
    FILE *file;

    if (path_size)
        path[0] = '\0';
    if (!directory || !directory[0] || !info || !info->pData || !info->dataSize)
        return;
    if (info->dataSize > DLSSAMD_MAX_CAPTURE_BYTES)
        return;
    if (snprintf(path, path_size, "%s/module-%016" PRIx64 ".bin",
                 directory, module->token) >= (int)path_size) {
        if (path_size)
            path[0] = '\0';
        return;
    }

    file = fopen(path, "wb");
    if (!file)
        return;
    if (fwrite(info->pData, 1, info->dataSize, file) != info->dataSize) {
        fclose(file);
        unlink(path);
        path[0] = '\0';
        return;
    }
    if (fclose(file) != 0) {
        unlink(path);
        path[0] = '\0';
    }
}

static void dlssamd_capture_launch_params(
        const VkCuLaunchInfoNVX *info, uint64_t sequence,
        char *path, size_t path_size, uint32_t *captured_size)
{
    const char *directory = getenv("DLSSAMD_CAPTURE_DIR");
    const void *buffer = NULL;
    uint32_t size = 0;
    const void *const *values;
    size_t index;
    FILE *file;

    if (path_size)
        path[0] = '\0';
    if (captured_size)
        *captured_size = 0;
    if (!directory || !directory[0] || !info || !info->pExtras)
        return;
    if (!dlssamd_env_limit("DLSSAMD_CAPTURE_PARAM_LIMIT", 512) ||
        sequence > dlssamd_env_limit("DLSSAMD_CAPTURE_PARAM_LIMIT", 512))
        return;

    /* VKD3D-Proton supplies the CUDA-style
     * [BUFFER_POINTER, ptr, BUFFER_SIZE, &size, END] list through pExtras.
     * The values are only dereferenced for this known ABI pattern. */
    values = info->pExtras;
    index = 0;
    while (index < DLSSAMD_MAX_CAPTURE_POINTERS) {
        uintptr_t key = (uintptr_t)values[index++];
        dlssamd_debug("launch extra index=%zu key=0x%" PRIxPTR, index - 1, key);
        if (!key)
            break;
        if (index >= DLSSAMD_MAX_CAPTURE_POINTERS)
            return;
        if (key == 1u) {
            buffer = values[index++];
        } else if (key == 2u) {
            const uint32_t *size_pointer = (const uint32_t *)values[index++];
            if (!size_pointer)
                return;
            size = *size_pointer;
        } else {
            return;
        }
    }
    if (!buffer || !size || size > DLSSAMD_MAX_CAPTURE_PARAM_BYTES)
        return;
    if (snprintf(path, path_size, "%s/launch-%016" PRIx64 "-params.bin",
                 directory, sequence) >= (int)path_size) {
        if (path_size)
            path[0] = '\0';
        return;
    }

    file = fopen(path, "wb");
    if (!file)
        return;
    if (fwrite(buffer, 1, size, file) != size) {
        fclose(file);
        unlink(path);
        path[0] = '\0';
        return;
    }
    if (fclose(file) != 0) {
        unlink(path);
        path[0] = '\0';
        return;
    }
    if (captured_size)
        *captured_size = size;
}

static void dlssamd_log_module(const DlssAmdModule *module, const VkCuModuleCreateInfoNVX *info)
{
    char capture_path[4096];

    dlssamd_capture_module_bytes(module, info, capture_path, sizeof(capture_path));
    pthread_once(&g_log_once, dlssamd_open_log);
    if (!g_log)
        return;
    pthread_mutex_lock(&g_lock);
    fprintf(g_log, "{\"event\":\"module\",\"token\":\"0x%" PRIx64
                   "\",\"data_size\":%zu,\"first_bytes\":\"",
            module->token, info ? info->dataSize : 0);
    if (info && info->pData) {
        const unsigned char *bytes = info->pData;
        size_t count = info->dataSize < 16 ? info->dataSize : 16;
        size_t i;
        for (i = 0; i < count; i++)
            fprintf(g_log, "%02x", bytes[i]);
    }
    fputs("\",\"capture_file\":", g_log);
    dlssamd_json_string(g_log, capture_path);
    fputs("}\n", g_log);
    fflush(g_log);
    pthread_mutex_unlock(&g_lock);
}

static void dlssamd_log_function(const DlssAmdFunction *function)
{
    pthread_once(&g_log_once, dlssamd_open_log);
    if (!g_log)
        return;
    pthread_mutex_lock(&g_lock);
    fprintf(g_log, "{\"event\":\"function\",\"token\":\"0x%" PRIx64
                   "\",\"module\":\"0x%" PRIx64 "\",\"name\":",
            function->token, function->module ? function->module->token : 0);
    dlssamd_json_string(g_log, function->name);
    fputs("}\n", g_log);
    fflush(g_log);
    pthread_mutex_unlock(&g_lock);
}

static void dlssamd_log_image(const DlssAmdImageHandle *handle, const char *kind)
{
    pthread_once(&g_log_once, dlssamd_open_log);
    if (!g_log)
        return;
    pthread_mutex_lock(&g_lock);
    fprintf(g_log, "{\"event\":\"image_handle\",\"kind\":");
    dlssamd_json_string(g_log, kind);
    fprintf(g_log, ",\"token\":\"0x%" PRIx64
                   "\",\"descriptor_type\":%d,\"format\":%d,\"image_view\":\"%p\",\"image\":\"%p\",\"sampler\":\"%p\",\"extent\":[%u,%u,%u],\"aspect\":%u}\n",
            handle->token, handle->descriptor_type,
            handle->format,
            (const void *)handle->image_view, (const void *)handle->image,
            (const void *)handle->sampler, handle->extent.width,
            handle->extent.height, handle->extent.depth,
            handle->subresource_range.aspectMask);
    fflush(g_log);
    pthread_mutex_unlock(&g_lock);
}

static void dlssamd_log_launch(const VkCuLaunchInfoNVX *info,
        const DlssAmdFunction *function, const char *execution)
{
    char params_path[4096];
    uint32_t params_size;
    uint64_t sequence;

    pthread_once(&g_log_once, dlssamd_open_log);
    if (!g_log)
        return;
    pthread_mutex_lock(&g_lock);
    sequence = g_next_launch++;
    pthread_mutex_unlock(&g_lock);
    if (!dlssamd_env_limit("DLSSAMD_CAPTURE_LAUNCH_LIMIT", 8192) ||
        sequence > dlssamd_env_limit("DLSSAMD_CAPTURE_LAUNCH_LIMIT", 8192))
        return;
    dlssamd_capture_launch_params(info, sequence, params_path, sizeof(params_path), &params_size);
    pthread_mutex_lock(&g_lock);
    fprintf(g_log,
            "{\"event\":\"launch\",\"sequence\":%" PRIu64 ",\"function\":\"0x%" PRIx64
            "\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],"
            "\"shared_memory\":%u,\"param_count\":%zu,\"extra_count\":%zu,\"function_name\":",
            sequence,
            function ? function->token : 0,
            info ? info->gridDimX : 0,
            info ? info->gridDimY : 0,
            info ? info->gridDimZ : 0,
            info ? info->blockDimX : 0,
            info ? info->blockDimY : 0,
            info ? info->blockDimZ : 0,
            info ? info->sharedMemBytes : 0,
            info ? info->paramCount : 0,
            info ? info->extraCount : 0);
    dlssamd_json_string(g_log, function ? function->name : "");
    if (info) {
        /* The NVX ABI carries argument arrays as process-local pointers.  The
         * pointer identities are useful for correlating a trace without
         * dereferencing arbitrary application memory in the layer. */
        fputs(",\"execution\":", g_log);
        dlssamd_json_string(g_log, execution ? execution : "unknown");
        fprintf(g_log, ",\"p_params\":\"%p\",\"p_extras\":\"%p\",\"params_size\":%u,\"params_file\":",
                (const void *)info->pParams, (const void *)info->pExtras, params_size);
        dlssamd_json_string(g_log, params_path);
        fputs("}\n", g_log);
    } else {
        fputs(",\"execution\":", g_log);
        dlssamd_json_string(g_log, execution ? execution : "unknown");
        fputs("}\n", g_log);
    }
    fflush(g_log);
    pthread_mutex_unlock(&g_lock);
}

static int dlssamd_is_fake_extension(const char *name)
{
    size_t i;
    for (i = 0; i < sizeof(g_fake_extensions) / sizeof(g_fake_extensions[0]); i++) {
            if (!strcmp(name, g_fake_extensions[i].name))
            return 1;
    }
    return 0;
}

static DlssAmdInstance *dlssamd_find_instance(VkInstance instance)
{
    DlssAmdInstance *value;
    for (value = g_instances; value; value = value->next) {
        if (value->instance == instance)
            return value;
    }
    return NULL;
}

static DlssAmdPhysicalDevice *dlssamd_find_physical(VkPhysicalDevice physical_device)
{
    DlssAmdPhysicalDevice *value;
    for (value = g_physical_devices; value; value = value->next) {
        if (value->physical_device == physical_device)
            return value;
    }
    return NULL;
}

static DlssAmdDevice *dlssamd_find_device(VkDevice device)
{
    DlssAmdDevice *value;
    for (value = g_devices; value; value = value->next) {
        if (value->device == device)
            return value;
    }
    return NULL;
}

static DlssAmdImageInfo *dlssamd_find_image_info(VkDevice device, VkImage image)
{
    DlssAmdImageInfo *value;
    for (value = g_images; value; value = value->next) {
        if (value->device == device && value->image == image)
            return value;
    }
    return NULL;
}

static DlssAmdQueueInfo *dlssamd_find_queue(VkQueue queue)
{
    DlssAmdQueueInfo *value;
    for (value = g_queues; value; value = value->next) {
        if (value->queue == queue)
            return value;
    }
    return NULL;
}

static DlssAmdImageViewInfo *dlssamd_find_image_view_info(
        VkDevice device, VkImageView image_view)
{
    DlssAmdImageViewInfo *value;
    for (value = g_image_views; value; value = value->next) {
        if (value->device == device && value->image_view == image_view)
            return value;
    }
    return NULL;
}

static DlssAmdModule *dlssamd_find_module(VkCuModuleNVX handle)
{
    DlssAmdModule *value;
    for (value = g_modules; value; value = value->next) {
        if (value->handle == handle)
            return value;
    }
    return NULL;
}

static DlssAmdFunction *dlssamd_find_function(VkCuFunctionNVX handle)
{
    DlssAmdFunction *value;
    for (value = g_functions; value; value = value->next) {
        if (value->handle == handle)
            return value;
    }
    return NULL;
}

static DlssAmdImageHandle *dlssamd_find_image_handle(VkDevice device, uint64_t token)
{
    DlssAmdImageHandle *value;
    for (value = g_image_handles; value; value = value->next) {
        if (value->device == device && value->token == token)
            return value;
    }
    return NULL;
}

static void dlssamd_set_gpu_va_resource_id(
        DlssAmdDevice *device, uint64_t source_address, VkBuffer buffer,
        uint64_t d3d12_resource)
{
    DlssAmdGpuVaMapping *mapping;

    if (!device || !source_address || !buffer || !d3d12_resource)
        return;
    pthread_mutex_lock(&g_lock);
    for (mapping = device->gpu_va_mappings; mapping; mapping = mapping->next) {
        if (mapping->source_address == source_address &&
                mapping->buffer == buffer) {
            mapping->d3d12_resource = d3d12_resource;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static int dlssamd_get_launch_buffer(
        const VkCuLaunchInfoNVX *info, const void **buffer, uint32_t *size)
{
    const void *const *values;
    size_t index;

    if (!info || !info->pExtras || !buffer || !size)
        return 0;
    *buffer = NULL;
    *size = 0;
    values = info->pExtras;
    index = 0;
    while (index < DLSSAMD_MAX_CAPTURE_POINTERS) {
        uintptr_t key = (uintptr_t)values[index++];
        if (!key)
            break;
        if (index >= DLSSAMD_MAX_CAPTURE_POINTERS)
            return 0;
        if (key == 1u) {
            *buffer = values[index++];
            dlssamd_debug("launch buffer pointer=%p", *buffer);
        } else if (key == 2u) {
            const uint32_t *size_pointer = (const uint32_t *)values[index++];
            if (!size_pointer)
                return 0;
            *size = *size_pointer;
            dlssamd_debug("launch buffer size=%u", *size);
        } else {
            return 0;
        }
    }
    return *buffer != NULL && *size != 0;
}

static int dlssamd_prepare_image_copy(DlssAmdDevice *device)
{
    DlssAmdImageCopyProcs *procs = &device->image_copy_procs;
    VkDescriptorSetLayoutBinding bindings[3] = { 0 };
    VkDescriptorPoolSize pool_sizes[2] = { 0 };
    VkDescriptorSetLayout set_layouts[1];
    VkPushConstantRange push_range;
    VkShaderModuleCreateInfo shader_info = { 0 };
    VkDescriptorSetLayoutCreateInfo set_layout_info = { 0 };
    VkPipelineLayoutCreateInfo pipeline_layout_info = { 0 };
    VkDescriptorPoolCreateInfo pool_info = { 0 };
    VkPipelineShaderStageCreateInfo stage_info = { 0 };
    VkComputePipelineCreateInfo pipeline_info = { 0 };
    uint32_t *shader_code;
    VkResult result;

    if (device->image_copy_runtime_ready)
        return 1;
    if (device->image_copy_runtime_attempted)
        return 0;
    device->image_copy_runtime_attempted = VK_TRUE;
    if (!device->next_gdpa)
        return 0;

    procs->create_shader_module = (PFN_vkCreateShaderModule)
            device->next_gdpa(device->device, "vkCreateShaderModule");
    procs->create_descriptor_set_layout = (PFN_vkCreateDescriptorSetLayout)
            device->next_gdpa(device->device, "vkCreateDescriptorSetLayout");
    procs->create_pipeline_layout = (PFN_vkCreatePipelineLayout)
            device->next_gdpa(device->device, "vkCreatePipelineLayout");
    procs->create_descriptor_pool = (PFN_vkCreateDescriptorPool)
            device->next_gdpa(device->device, "vkCreateDescriptorPool");
    procs->create_pipeline_cache = (PFN_vkCreatePipelineCache)
            device->next_gdpa(device->device, "vkCreatePipelineCache");
    procs->get_pipeline_cache_data = (PFN_vkGetPipelineCacheData)
            device->next_gdpa(device->device, "vkGetPipelineCacheData");
    procs->destroy_pipeline_cache = (PFN_vkDestroyPipelineCache)
            device->next_gdpa(device->device, "vkDestroyPipelineCache");
    procs->create_compute_pipelines = (PFN_vkCreateComputePipelines)
            device->next_gdpa(device->device, "vkCreateComputePipelines");
    procs->allocate_descriptor_sets = (PFN_vkAllocateDescriptorSets)
            device->next_gdpa(device->device, "vkAllocateDescriptorSets");
    procs->update_descriptor_sets = (PFN_vkUpdateDescriptorSets)
            device->next_gdpa(device->device, "vkUpdateDescriptorSets");
    procs->cmd_bind_pipeline = (PFN_vkCmdBindPipeline)
            device->next_gdpa(device->device, "vkCmdBindPipeline");
    procs->cmd_bind_descriptor_sets = (PFN_vkCmdBindDescriptorSets)
            device->next_gdpa(device->device, "vkCmdBindDescriptorSets");
    procs->cmd_push_constants = (PFN_vkCmdPushConstants)
            device->next_gdpa(device->device, "vkCmdPushConstants");
    procs->cmd_pipeline_barrier = (PFN_vkCmdPipelineBarrier)
            device->next_gdpa(device->device, "vkCmdPipelineBarrier");
    procs->cmd_dispatch = (PFN_vkCmdDispatch)
            device->next_gdpa(device->device, "vkCmdDispatch");
    procs->cmd_copy_image_to_buffer = (PFN_vkCmdCopyImageToBuffer)
            device->next_gdpa(device->device, "vkCmdCopyImageToBuffer");
    procs->cmd_copy_buffer = (PFN_vkCmdCopyBuffer)
            device->next_gdpa(device->device, "vkCmdCopyBuffer");
    if (!procs->cmd_copy_image_to_buffer && device->instance &&
            device->instance->next_gipa) {
        /* Some lower Vulkan dispatch tables only expose the command names
         * their caller requested through vkGetDeviceProcAddr.  The loader's
         * instance lookup is also valid for core command entry points and
         * gives the readback harness a normal dispatch trampoline. */
        procs->cmd_copy_image_to_buffer = (PFN_vkCmdCopyImageToBuffer)
                device->instance->next_gipa(device->instance->instance,
                                            "vkCmdCopyImageToBuffer");
        dlssamd_debug("runtime copy-image fallback via instance proc=%p",
                      (void *)procs->cmd_copy_image_to_buffer);
    }
    if (!procs->cmd_copy_buffer && device->instance &&
            device->instance->next_gipa) {
        procs->cmd_copy_buffer = (PFN_vkCmdCopyBuffer)
                device->instance->next_gipa(device->instance->instance,
                                            "vkCmdCopyBuffer");
        dlssamd_debug("runtime copy-buffer fallback via instance proc=%p",
                      (void *)procs->cmd_copy_buffer);
    }
    procs->destroy_shader_module = (PFN_vkDestroyShaderModule)
            device->next_gdpa(device->device, "vkDestroyShaderModule");
    procs->destroy_descriptor_set_layout = (PFN_vkDestroyDescriptorSetLayout)
            device->next_gdpa(device->device, "vkDestroyDescriptorSetLayout");
    procs->destroy_pipeline_layout = (PFN_vkDestroyPipelineLayout)
            device->next_gdpa(device->device, "vkDestroyPipelineLayout");
    procs->destroy_pipeline = (PFN_vkDestroyPipeline)
            device->next_gdpa(device->device, "vkDestroyPipeline");
    procs->destroy_descriptor_pool = (PFN_vkDestroyDescriptorPool)
            device->next_gdpa(device->device, "vkDestroyDescriptorPool");
    if (!procs->create_shader_module || !procs->create_descriptor_set_layout ||
        !procs->create_pipeline_layout || !procs->create_descriptor_pool ||
        !procs->create_compute_pipelines || !procs->allocate_descriptor_sets ||
        !procs->update_descriptor_sets || !procs->cmd_bind_pipeline ||
        !procs->cmd_bind_descriptor_sets || !procs->cmd_push_constants ||
        !procs->cmd_pipeline_barrier || !procs->cmd_dispatch)
        return 0;

    shader_code = malloc(image_copy_spv_len);
    if (!shader_code)
        return 0;
    memcpy(shader_code, image_copy_spv, image_copy_spv_len);
    shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_info.codeSize = image_copy_spv_len;
    shader_info.pCode = shader_code;
    result = procs->create_shader_module(device->device, &shader_info, NULL,
                                         &device->image_copy_shader_module);
    free(shader_code);
    if (result != VK_SUCCESS)
        return 0;

    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = 3;
    set_layout_info.pBindings = bindings;
    result = procs->create_descriptor_set_layout(device->device, &set_layout_info,
                                                 NULL, &device->image_copy_descriptor_layout);
    if (result != VK_SUCCESS)
        return 0;

    set_layouts[0] = device->image_copy_descriptor_layout;
    push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push_range.offset = 0;
    push_range.size = 8;
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = set_layouts;
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &push_range;
    result = procs->create_pipeline_layout(device->device, &pipeline_layout_info,
                                           NULL, &device->image_copy_pipeline_layout);
    if (result != VK_SUCCESS)
        return 0;

    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[0].descriptorCount = 64;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_sizes[1].descriptorCount = 128;
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 64;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    result = procs->create_descriptor_pool(device->device, &pool_info, NULL,
                                           &device->image_copy_descriptor_pool);
    if (result != VK_SUCCESS)
        return 0;

    stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_info.module = device->image_copy_shader_module;
    stage_info.pName = "main";
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage_info;
    pipeline_info.layout = device->image_copy_pipeline_layout;
    result = procs->create_compute_pipelines(device->device, VK_NULL_HANDLE, 1,
                                              &pipeline_info, NULL,
                                              &device->image_copy_pipeline);
    if (result != VK_SUCCESS)
        return 0;

    device->image_copy_runtime_ready = VK_TRUE;
    return 1;
}

static int dlssamd_dispatch_image_copy(
        DlssAmdDevice *device, VkCommandBuffer command_buffer,
        const VkCuLaunchInfoNVX *info)
{
    const DlssAmdImageCopyProcs *procs = &device->image_copy_procs;
    const void *parameter_buffer;
    uint32_t parameter_size;
    uint64_t image_tokens[3];
    uint32_t dimensions[2];
    DlssAmdImageHandle *output;
    DlssAmdImageHandle *input_0;
    DlssAmdImageHandle *input_1;
    VkDescriptorSetAllocateInfo allocate_info = { 0 };
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkDescriptorImageInfo image_infos[3] = { 0 };
    VkWriteDescriptorSet writes[3] = { 0 };
    VkMemoryBarrier memory_barrier = { 0 };

    if (!dlssamd_get_launch_buffer(info, &parameter_buffer, &parameter_size) ||
        parameter_size < 32)
        return 0;
    memcpy(image_tokens, parameter_buffer, sizeof(image_tokens));
    memcpy(&dimensions[0], (const unsigned char *)parameter_buffer + 24, sizeof(dimensions));
    if (!dimensions[0] || !dimensions[1] || dimensions[0] > 16384 || dimensions[1] > 16384)
        return 0;
    if (!dlssamd_prepare_image_copy(device))
        return 0;

    pthread_mutex_lock(&g_lock);
    output = dlssamd_find_image_handle(device->device, image_tokens[0]);
    input_0 = dlssamd_find_image_handle(device->device, image_tokens[1]);
    input_1 = dlssamd_find_image_handle(device->device, image_tokens[2]);
    pthread_mutex_unlock(&g_lock);
    if (!output || !input_0 || !input_1 || !output->image_view ||
        !input_0->image_view || !input_0->sampler || !input_1->image_view ||
        !input_1->sampler)
        return 0;

    allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = device->image_copy_descriptor_pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &device->image_copy_descriptor_layout;
    if (procs->allocate_descriptor_sets(device->device, &allocate_info, &descriptor_set) != VK_SUCCESS)
        return 0;

    image_infos[0].imageView = output->image_view;
    image_infos[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    image_infos[1].sampler = input_0->sampler;
    image_infos[1].imageView = input_0->image_view;
    image_infos[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    image_infos[2].sampler = input_1->sampler;
    image_infos[2].imageView = input_1->image_view;
    image_infos[2].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    for (unsigned int i = 0; i < 3; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptor_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                     : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &image_infos[i];
    }
    procs->update_descriptor_sets(device->device, 3, writes, 0, NULL);
    memory_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    procs->cmd_pipeline_barrier(command_buffer,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                &memory_barrier, 0, NULL, 0, NULL);
    procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                             device->image_copy_pipeline);
    procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    device->image_copy_pipeline_layout, 0, 1,
                                    &descriptor_set, 0, NULL);
    procs->cmd_push_constants(command_buffer, device->image_copy_pipeline_layout,
                              VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dimensions), dimensions);
    procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY, info->gridDimZ);
    return 1;
}

static int dlssamd_write_all(int file_descriptor, const void *data, size_t size)
{
    const unsigned char *bytes = data;
    while (size) {
        ssize_t written = write(file_descriptor, bytes, size);
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
            return 0;
        bytes += written;
        size -= (size_t)written;
    }
    return 1;
}

static uint64_t dlssamd_hash_bytes(const void *data, size_t size)
{
    const unsigned char *bytes = data;
    uint64_t hash = UINT64_C(1469598103934665603);

    while (data && size--) {
        hash ^= *bytes++;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int dlssamd_spv_cache_path(
        const DlssAmdModule *module, const char *function_name,
        const VkCuLaunchInfoNVX *launch_info, const char *surface_format,
        const char *phase, char *path, size_t path_size)
{
    const char *directory = getenv("DLSSAMD_TRANSLATED_SPV_CACHE_DIR");
    const char *cache_version = getenv("DLSSAMD_TRANSLATED_SPV_CACHE_VERSION");
    const char *segment_index = getenv("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX");
    const char *segment_limit = getenv("DLSSAMD_TRANSLATOR_SEGMENT_WMMA_LIMIT");
    const char *instruction_limit = getenv(
            "DLSSAMD_TRANSLATOR_SEGMENT_INSTRUCTION_LIMIT");
    const char *scalar_shader_reset = getenv(
            "DLSSAMD_TRANSLATED_SCALAR_SHADER_RESET");
    char cache_version_key[256];
    uint64_t module_hash;
    uint64_t function_hash;
    uint64_t phase_hash;
    uint64_t version_hash;
    uint64_t segment_limit_hash;
    uint64_t surface_image_formats_hash;

    if (!directory || !directory[0] || !module || !module->data ||
        !function_name || !launch_info || !surface_format || !path || !path_size)
        return 0;
    if (!cache_version || !cache_version[0])
        cache_version = "legacy";
    if (snprintf(cache_version_key, sizeof(cache_version_key),
                 "%s:scalar-reset=%s", cache_version,
                 scalar_shader_reset && scalar_shader_reset[0]
                         ? scalar_shader_reset : "0") >=
            (int)sizeof(cache_version_key))
        return 0;
    module_hash = dlssamd_hash_bytes(module->data, module->data_size);
    function_hash = dlssamd_hash_bytes(function_name, strlen(function_name));
    phase_hash = dlssamd_hash_bytes(phase ? phase : "normal", phase ? strlen(phase) : 6u);
    version_hash = dlssamd_hash_bytes(cache_version_key,
                                      strlen(cache_version_key));
    if (instruction_limit && instruction_limit[0] &&
        dlssamd_scalar_segmented_replay_for(function_name))
        segment_limit = instruction_limit;
    segment_limit_hash = dlssamd_hash_bytes(
            segment_limit ? segment_limit : "-",
            segment_limit ? strlen(segment_limit) : 1u);
    {
        const char *surface_image_formats = getenv(
                "DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS");
        surface_image_formats_hash = dlssamd_hash_bytes(
                surface_image_formats ? surface_image_formats : "-",
                surface_image_formats ? strlen(surface_image_formats) : 1u);
    }
    if (snprintf(path, path_size,
                 "%s/%016" PRIx64 "-%016" PRIx64 "-%016" PRIx64
                 "-%016" PRIx64 "-%016" PRIx64 "-%016" PRIx64
                 "-%016" PRIx64
                 "-%u-%u-%u-%s.spv",
                 directory, version_hash, module_hash, function_hash, phase_hash,
                 segment_limit_hash,
                 dlssamd_hash_bytes(segment_index ? segment_index : "-",
                                    segment_index ? strlen(segment_index) : 1u),
                 surface_image_formats_hash,
                 launch_info->blockDimX, launch_info->blockDimY,
                 launch_info->blockDimZ, surface_format) >= (int)path_size)
        return 0;
    return 1;
}

static int dlssamd_read_spv_cache(
        const char *path, unsigned char **output, size_t *output_size,
        uint32_t *register_words, uint32_t *storage_words, uint32_t *wmma_count,
        uint32_t *instruction_count, uint32_t *shared_words)
{
    char metadata_path[1100];
    struct stat file_stat;
    FILE *file;
    unsigned char *data;
    size_t size;
    uint32_t magic;
    unsigned int metadata_register_words;
    unsigned int metadata_storage_words;
    unsigned int metadata_wmma_count;
    unsigned int metadata_instruction_count = 0;
    unsigned int metadata_shared_words = 0;

    if (output)
        *output = NULL;
    if (output_size)
        *output_size = 0;
    if (register_words)
        *register_words = 0;
    if (storage_words)
        *storage_words = 0;
    if (wmma_count)
        *wmma_count = 0;
    if (instruction_count)
        *instruction_count = 0;
    if (shared_words)
        *shared_words = 0;
    if (!path || !output || !output_size || stat(path, &file_stat) != 0 ||
        file_stat.st_size <= 0 ||
        (uintmax_t)file_stat.st_size > DLSSAMD_MAX_TRANSLATOR_SPV_BYTES ||
        (file_stat.st_size % (off_t)sizeof(uint32_t)) != 0)
        return 0;
    if (snprintf(metadata_path, sizeof(metadata_path), "%s.meta", path) >=
        (int)sizeof(metadata_path))
        return 0;
    file = fopen(metadata_path, "r");
    if (!file || fscanf(file, "%u %u %u", &metadata_register_words,
                        &metadata_storage_words, &metadata_wmma_count) != 3) {
        if (file)
            fclose(file);
        return 0;
    }
    (void)fscanf(file, "%u %u", &metadata_instruction_count,
                 &metadata_shared_words);
    fclose(file);
    size = (size_t)file_stat.st_size;
    file = fopen(path, "rb");
    if (!file)
        return 0;
    data = malloc(size);
    if (!data || fread(data, 1, size, file) != size) {
        free(data);
        fclose(file);
        return 0;
    }
    fclose(file);
    memcpy(&magic, data, sizeof(magic));
    if (magic != 0x07230203u) {
        free(data);
        return 0;
    }
    *output = data;
    *output_size = size;
    if (register_words)
        *register_words = metadata_register_words;
    if (storage_words)
        *storage_words = metadata_storage_words;
    if (wmma_count)
        *wmma_count = metadata_wmma_count;
    if (instruction_count)
        *instruction_count = metadata_instruction_count;
    if (shared_words)
        *shared_words = metadata_shared_words;
    return 1;
}

static void dlssamd_write_spv_cache(
        const char *path, const unsigned char *data, size_t size,
        uint32_t register_words, uint32_t storage_words, uint32_t wmma_count,
        uint32_t instruction_count, uint32_t shared_words)
{
    char metadata_path[1100];
    char temporary_path[1100];
    char temporary_metadata_path[1100];
    const char *slash;
    int file_descriptor;
    FILE *metadata_file;

    if (!path || !data || !size || !strstr(path, ".spv") ||
        snprintf(metadata_path, sizeof(metadata_path), "%s.meta", path) >=
            (int)sizeof(metadata_path) ||
        snprintf(temporary_path, sizeof(temporary_path), "%s.%ld.tmp", path,
                 (long)getpid()) >= (int)sizeof(temporary_path) ||
        snprintf(temporary_metadata_path, sizeof(temporary_metadata_path),
                 "%s.%ld.tmp", metadata_path, (long)getpid()) >=
            (int)sizeof(temporary_metadata_path))
        return;
    slash = strrchr(path, '/');
    if (slash) {
        char directory[1024];
        size_t length = (size_t)(slash - path);
        if (length >= sizeof(directory))
            return;
        memcpy(directory, path, length);
        directory[length] = '\0';
        mkdir(directory, 0755);
    }
    file_descriptor = open(temporary_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file_descriptor < 0)
        return;
    if (!dlssamd_write_all(file_descriptor, data, size)) {
        close(file_descriptor);
        unlink(temporary_path);
        return;
    }
    close(file_descriptor);
    metadata_file = fopen(temporary_metadata_path, "w");
    if (!metadata_file) {
        unlink(temporary_path);
        return;
    }
    fprintf(metadata_file, "%u %u %u %u %u\n", register_words, storage_words,
            wmma_count, instruction_count, shared_words);
    fclose(metadata_file);
    if (rename(temporary_path, path) != 0 ||
        rename(temporary_metadata_path, metadata_path) != 0) {
        unlink(temporary_path);
        unlink(temporary_metadata_path);
    }
}

static int dlssamd_read_runtime_metadata(
        const char *path, uint32_t *register_words, uint32_t *storage_words,
        uint32_t *wmma_count, uint32_t *instruction_count, uint32_t *shared_words)
{
    FILE *file;
    char line[256];
    int found_registers = 0;
    int found_wmma = 0;

    if (register_words)
        *register_words = 0;
    if (storage_words)
        *storage_words = 0;
    if (wmma_count)
        *wmma_count = 0;
    if (instruction_count)
        *instruction_count = 0;
    if (shared_words)
        *shared_words = 0;
    if (!path || !path[0])
        return 0;
    file = fopen(path, "r");
    if (!file)
        return 0;
    while (fgets(line, sizeof(line), file)) {
        char *field;
        char *colon;
        unsigned int value;
        field = strstr(line, "\"r_count\"");
        colon = field ? strchr(field, ':') : NULL;
        if (colon && sscanf(colon + 1, "%u", &value) == 1) {
            if (register_words)
                *register_words = value;
            found_registers = 1;
        }
        field = strstr(line, "\"storage_words\"");
        colon = field ? strchr(field, ':') : NULL;
        if (colon && sscanf(colon + 1, "%u", &value) == 1) {
            if (storage_words)
                *storage_words = value;
        }
        field = strstr(line, "\"wmma_count\"");
        colon = field ? strchr(field, ':') : NULL;
        if (colon && sscanf(colon + 1, "%u", &value) == 1) {
            if (wmma_count)
                *wmma_count = value;
            found_wmma = 1;
        }
        field = strstr(line, "\"instruction_count\"");
        colon = field ? strchr(field, ':') : NULL;
        if (colon && sscanf(colon + 1, "%u", &value) == 1) {
            if (instruction_count)
                *instruction_count = value;
        }
        field = strstr(line, "\"shared_words\"");
        colon = field ? strchr(field, ':') : NULL;
        if (colon && sscanf(colon + 1, "%u", &value) == 1) {
            if (shared_words)
                *shared_words = value;
        }
    }
    fclose(file);
    unlink(path);
    return found_registers && found_wmma;
}

static int dlssamd_compile_translated_spirv(
        const DlssAmdModule *module, const char *function_name,
        const VkCuLaunchInfoNVX *launch_info, const char *surface_format,
        const char *phase,
        unsigned char **output,
        size_t *output_size,
        uint32_t *register_words,
        uint32_t *storage_words,
        uint32_t *wmma_count,
        uint32_t *instruction_count,
        uint32_t *shared_words)
{
    int input_pipe[2] = { -1, -1 };
    int output_pipe[2] = { -1, -1 };
    const char *python;
    const char *compiler_script;
    const char *glslc;
    char block_x[32];
    char block_y[32];
    char block_z[32];
    char metadata_path[256];
    char spv_cache_path[1100];
    unsigned char *spv = NULL;
    size_t spv_size = 0;
    size_t spv_capacity = 0;
    pid_t child;
    int status;
    int valid = 0;

    if (output)
        *output = NULL;
    if (output_size)
        *output_size = 0;
    if (register_words)
        *register_words = 0;
    if (storage_words)
        *storage_words = 0;
    if (wmma_count)
        *wmma_count = 0;
    if (instruction_count)
        *instruction_count = 0;
    if (shared_words)
        *shared_words = 0;
    if (!module || !module->data || !module->data_size || !function_name ||
        !launch_info || !surface_format || !output || !output_size)
        return 0;
    if (dlssamd_spv_cache_path(module, function_name, launch_info,
                               surface_format, phase, spv_cache_path,
                               sizeof(spv_cache_path)) &&
        dlssamd_read_spv_cache(spv_cache_path, output, output_size,
                               register_words, storage_words, wmma_count,
                               instruction_count, shared_words)) {
        dlssamd_debug("runtime SPIR-V cache hit function=%s phase=%s bytes=%zu",
                      function_name, phase ? phase : "normal", *output_size);
        return 1;
    }
    if (pipe(input_pipe) != 0 || pipe(output_pipe) != 0) {
        if (input_pipe[0] >= 0) {
            close(input_pipe[0]);
            close(input_pipe[1]);
        }
        return 0;
    }

    python = getenv("DLSSAMD_PYTHON");
    if (!python || !python[0])
        python = "python3";
    compiler_script = getenv("DLSSAMD_RUNTIME_COMPILER");
    if (!compiler_script || !compiler_script[0])
        compiler_script = "ptx_runtime_compile.py";
    glslc = getenv("DLSSAMD_GLSLC");
    if (!glslc || !glslc[0])
        glslc = "glslc";
    snprintf(block_x, sizeof(block_x), "%u", launch_info->blockDimX);
    snprintf(block_y, sizeof(block_y), "%u", launch_info->blockDimY);
    snprintf(block_z, sizeof(block_z), "%u", launch_info->blockDimZ);
    snprintf(metadata_path, sizeof(metadata_path),
             "/tmp/amdlss-runtime-%ld-%" PRIx64 ".meta",
             (long)getpid(), module->token);
    unlink(metadata_path);

    /* A translator process can exit before consuming the module.  Ignore
     * SIGPIPE so that a malformed module reports a clean runtime rejection
     * instead of terminating the game process that owns the layer. */
    signal(SIGPIPE, SIG_IGN);
    child = fork();
    if (child < 0) {
        close(input_pipe[0]);
        close(input_pipe[1]);
        close(output_pipe[0]);
        close(output_pipe[1]);
        return 0;
    }
    if (child == 0) {
        const char *debug_path;
        int debug_fd;

        close(input_pipe[1]);
        close(output_pipe[0]);
        if (dup2(input_pipe[0], STDIN_FILENO) < 0 ||
            dup2(output_pipe[1], STDOUT_FILENO) < 0)
            _exit(126);
        close(input_pipe[0]);
        close(output_pipe[1]);

        /* Keep translator stderr with the layer diagnostics.  The compiler
         * is a child of the Proton/VKD3D process, so its ordinary stderr is
         * usually swallowed by Steam; redirecting only this child preserves
         * the parent process's stderr behavior and exposes the exact reason
         * a captured module was rejected. */
        debug_path = getenv("DLSSAMD_LAYER_DEBUG_LOG");
        debug_fd = debug_path && debug_path[0]
                ? open(debug_path, O_WRONLY | O_CREAT | O_APPEND, 0644)
                : -1;
        if (debug_fd >= 0) {
            if (dup2(debug_fd, STDERR_FILENO) < 0)
                _exit(126);
            if (debug_fd > STDERR_FILENO)
                close(debug_fd);
        }
        if (phase && phase[0]) {
            setenv("DLSSAMD_RUNTIME_PHASE", phase, 1);
            if (dlssamd_is_replay_phase(phase))
                setenv("DLSSAMD_TRANSLATOR_WMMA_MODE", "replay", 1);
            else
                unsetenv("DLSSAMD_TRANSLATOR_WMMA_MODE");
        } else {
            unsetenv("DLSSAMD_RUNTIME_PHASE");
        }
        setenv("DLSSAMD_RUNTIME_METADATA_PATH", metadata_path, 1);
        if (phase && phase[0]) {
            setenv("DLSSAMD_TRANSLATOR_REGISTER_STORAGE", "1", 1);
            setenv("DLSSAMD_TRANSLATOR_PAGE_SIZE", "64", 1);
            if (dlssamd_is_replay_phase(phase))
                setenv("DLSSAMD_TRANSLATOR_INTERPRETER_PAGE_SIZE", "128", 1);
        }
        if (dlssamd_is_replay_phase(phase) &&
            dlssamd_replay_register_storage_for(function_name) &&
            dlssamd_env_enabled("DLSSAMD_TRANSLATED_LOOP_GLSLC_O0"))
            setenv("DLSSAMD_GLSLC_O0", "1", 1);
        if (dlssamd_is_replay_phase(phase) &&
            dlssamd_replay_register_storage_for(function_name))
            setenv("DLSSAMD_TRANSLATOR_REPLAY_REGISTER_STORAGE", "1", 1);
        else
            unsetenv("DLSSAMD_TRANSLATOR_REPLAY_REGISTER_STORAGE");
        if ((!phase || !phase[0]) &&
            dlssamd_env_enabled("DLSSAMD_TRANSLATED_SPLIT_SCALAR"))
            setenv("DLSSAMD_TRANSLATED_SPLIT_SCALAR", "1", 1);
        if (dlssamd_env_enabled("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY") &&
            !dlssamd_segmented_replay_for(function_name))
            unsetenv("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY");
        if (dlssamd_env_enabled("DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY") &&
            !dlssamd_scalar_segmented_replay_for(function_name))
            unsetenv("DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY");
        if (dlssamd_env_enabled("DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH") &&
            dlssamd_scalar_segmented_replay_for(function_name))
            setenv("DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH", "1", 1);
        else
            unsetenv("DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH");
        execlp(python, python, compiler_script,
               "--entry", function_name,
               "--block-x", block_x,
               "--block-y", block_y,
               "--block-z", block_z,
               "--surface-format", surface_format,
               "--glslc", glslc,
               (char *)NULL);
        _exit(127);
    }

    close(input_pipe[0]);
    close(output_pipe[1]);
    if (!dlssamd_write_all(input_pipe[1], module->data, module->data_size)) {
        kill(child, SIGKILL);
        close(input_pipe[1]);
        close(output_pipe[0]);
        waitpid(child, NULL, 0);
        return 0;
    }
    close(input_pipe[1]);

    for (;;) {
        unsigned char chunk[65536];
        ssize_t count = read(output_pipe[0], chunk, sizeof(chunk));
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            break;
        if ((size_t)count > DLSSAMD_MAX_TRANSLATOR_SPV_BYTES - spv_size) {
            kill(child, SIGKILL);
            break;
        }
        if (spv_size + (size_t)count > spv_capacity) {
            size_t new_capacity = spv_capacity ? spv_capacity * 2 : 65536;
            unsigned char *new_spv;
            while (new_capacity < spv_size + (size_t)count)
                new_capacity *= 2;
            if (new_capacity > DLSSAMD_MAX_TRANSLATOR_SPV_BYTES)
                new_capacity = DLSSAMD_MAX_TRANSLATOR_SPV_BYTES;
            new_spv = realloc(spv, new_capacity);
            if (!new_spv) {
                kill(child, SIGKILL);
                break;
            }
            spv = new_spv;
            spv_capacity = new_capacity;
        }
        memcpy(spv + spv_size, chunk, (size_t)count);
        spv_size += (size_t)count;
    }
    close(output_pipe[0]);
    while (waitpid(child, &status, 0) < 0 && errno == EINTR)
        ;
    dlssamd_read_runtime_metadata(metadata_path, register_words, storage_words,
                                  wmma_count, instruction_count, shared_words);
    dlssamd_debug("runtime compiler status=%d output_bytes=%zu", status, spv_size);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
        spv_size >= sizeof(uint32_t) && (spv_size % sizeof(uint32_t)) == 0) {
        uint32_t magic;
        memcpy(&magic, spv, sizeof(magic));
        valid = magic == 0x07230203u;
    }
    if (!valid) {
        dlssamd_debug("runtime compiler rejected output status=%d bytes=%zu", status, spv_size);
        free(spv);
        return 0;
    }
    *output = spv;
    *output_size = spv_size;
    if (dlssamd_spv_cache_path(module, function_name, launch_info,
                               surface_format, phase, spv_cache_path,
                               sizeof(spv_cache_path)))
        dlssamd_write_spv_cache(spv_cache_path, spv, spv_size,
                                register_words ? *register_words : 0u,
                                storage_words ? *storage_words : 0u,
                                wmma_count ? *wmma_count : 0u,
                                instruction_count ? *instruction_count : 0u,
                                shared_words ? *shared_words : 0u);
    return 1;
}

static const char *dlssamd_pipeline_cache_path(void)
{
    const char *path = getenv("DLSSAMD_PIPELINE_CACHE_PATH");
    return path && path[0] ? path : NULL;
}

static uint32_t dlssamd_pipeline_cache_autosave_interval(void)
{
    unsigned long long value = dlssamd_env_limit(
            "DLSSAMD_TRANSLATED_PIPELINE_CACHE_AUTOSAVE_INTERVAL", 0);
    return value > UINT32_MAX ? 0u : (uint32_t)value;
}

static unsigned char *dlssamd_read_pipeline_cache(const char *path, size_t *size_out)
{
    struct stat file_stat;
    FILE *file;
    unsigned char *data;
    size_t size;

    if (size_out)
        *size_out = 0;
    if (!path || stat(path, &file_stat) != 0 || file_stat.st_size <= 0 ||
        (uintmax_t)file_stat.st_size > DLSSAMD_MAX_PIPELINE_CACHE_BYTES)
        return NULL;
    size = (size_t)file_stat.st_size;
    file = fopen(path, "rb");
    if (!file)
        return NULL;
    data = malloc(size);
    if (!data || fread(data, 1, size, file) != size) {
        free(data);
        fclose(file);
        return NULL;
    }
    fclose(file);
    if (size_out)
        *size_out = size;
    return data;
}

static VkPipelineCache dlssamd_ensure_pipeline_cache(DlssAmdDevice *device)
{
    DlssAmdImageCopyProcs *procs;
    VkPipelineCacheCreateInfo cache_info = { 0 };
    const char *path;
    unsigned char *initial_data = NULL;
    size_t initial_size = 0;
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkResult result;

    if (!device)
        return VK_NULL_HANDLE;
    if (device->translated_pipeline_cache_attempted)
        return device->translated_pipeline_cache;
    device->translated_pipeline_cache_attempted = VK_TRUE;
    procs = &device->image_copy_procs;
    if (!procs->create_pipeline_cache || !procs->get_pipeline_cache_data)
        return VK_NULL_HANDLE;

    path = dlssamd_pipeline_cache_path();
    if (path)
        initial_data = dlssamd_read_pipeline_cache(path, &initial_size);
    cache_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    cache_info.initialDataSize = initial_size;
    cache_info.pInitialData = initial_data;
    result = procs->create_pipeline_cache(device->device, &cache_info, NULL, &cache);
    if (result != VK_SUCCESS && initial_data) {
        dlssamd_debug("pipeline cache rejected %s: %d; retrying empty cache",
                      path, result);
        cache_info.initialDataSize = 0;
        cache_info.pInitialData = NULL;
        result = procs->create_pipeline_cache(device->device, &cache_info, NULL, &cache);
        initial_size = 0;
    }
    free(initial_data);
    if (result != VK_SUCCESS) {
        dlssamd_debug("pipeline cache creation failed: %d", result);
        return VK_NULL_HANDLE;
    }
    device->translated_pipeline_cache = cache;
    dlssamd_debug("pipeline cache ready path=%s initial_bytes=%zu",
                  path ? path : "(memory-only)", initial_size);
    return cache;
}

static void dlssamd_save_pipeline_cache(DlssAmdDevice *device)
{
    DlssAmdImageCopyProcs *procs;
    const char *path;
    size_t size = 0;
    unsigned char *data = NULL;
    char *temporary_path = NULL;
    FILE *file = NULL;
    int write_ok = 1;
    VkResult result;

    if (!device || !device->translated_pipeline_cache)
        return;
    path = dlssamd_pipeline_cache_path();
    procs = &device->image_copy_procs;
    if (!path || !procs->get_pipeline_cache_data)
        return;
    result = procs->get_pipeline_cache_data(device->device,
                                             device->translated_pipeline_cache,
                                             &size, NULL);
    if (result != VK_SUCCESS || !size || size > DLSSAMD_MAX_PIPELINE_CACHE_BYTES) {
        dlssamd_debug("pipeline cache size query failed: %d bytes=%zu", result, size);
        return;
    }
    data = malloc(size);
    if (!data)
        return;
    result = procs->get_pipeline_cache_data(device->device,
                                             device->translated_pipeline_cache,
                                             &size, data);
    if (result != VK_SUCCESS) {
        dlssamd_debug("pipeline cache data query failed: %d", result);
        free(data);
        return;
    }
    temporary_path = malloc(strlen(path) + 48);
    if (!temporary_path) {
        free(data);
        return;
    }
    snprintf(temporary_path, strlen(path) + 48, "%s.tmp.%ld", path, (long)getpid());
    file = fopen(temporary_path, "wb");
    if (!file) {
        write_ok = 0;
    } else {
        if (fwrite(data, 1, size, file) != size || fflush(file) != 0 ||
            fsync(fileno(file)) != 0)
            write_ok = 0;
        if (fclose(file) != 0)
            write_ok = 0;
        file = NULL;
    }
    if (!write_ok) {
        unlink(temporary_path);
        dlssamd_debug("pipeline cache write failed path=%s bytes=%zu", path, size);
        free(temporary_path);
        free(data);
        return;
    }
    if (rename(temporary_path, path) != 0) {
        unlink(temporary_path);
        dlssamd_debug("pipeline cache rename failed path=%s errno=%d", path, errno);
        free(temporary_path);
        free(data);
        return;
    }
    dlssamd_debug("pipeline cache saved path=%s bytes=%zu", path, size);
    free(temporary_path);
    free(data);
}

static int dlssamd_load_translated_procs(DlssAmdDevice *device)
{
    DlssAmdImageCopyProcs *procs;
    if (!device || !device->next_gdpa)
        return 0;
    procs = &device->image_copy_procs;
    procs->create_shader_module = (PFN_vkCreateShaderModule)
            device->next_gdpa(device->device, "vkCreateShaderModule");
    procs->create_descriptor_set_layout = (PFN_vkCreateDescriptorSetLayout)
            device->next_gdpa(device->device, "vkCreateDescriptorSetLayout");
    procs->create_pipeline_layout = (PFN_vkCreatePipelineLayout)
            device->next_gdpa(device->device, "vkCreatePipelineLayout");
    procs->create_descriptor_pool = (PFN_vkCreateDescriptorPool)
            device->next_gdpa(device->device, "vkCreateDescriptorPool");
    procs->create_pipeline_cache = (PFN_vkCreatePipelineCache)
            device->next_gdpa(device->device, "vkCreatePipelineCache");
    procs->get_pipeline_cache_data = (PFN_vkGetPipelineCacheData)
            device->next_gdpa(device->device, "vkGetPipelineCacheData");
    procs->destroy_pipeline_cache = (PFN_vkDestroyPipelineCache)
            device->next_gdpa(device->device, "vkDestroyPipelineCache");
    procs->create_compute_pipelines = (PFN_vkCreateComputePipelines)
            device->next_gdpa(device->device, "vkCreateComputePipelines");
    procs->allocate_descriptor_sets = (PFN_vkAllocateDescriptorSets)
            device->next_gdpa(device->device, "vkAllocateDescriptorSets");
    procs->update_descriptor_sets = (PFN_vkUpdateDescriptorSets)
            device->next_gdpa(device->device, "vkUpdateDescriptorSets");
    procs->cmd_bind_pipeline = (PFN_vkCmdBindPipeline)
            device->next_gdpa(device->device, "vkCmdBindPipeline");
    procs->cmd_bind_descriptor_sets = (PFN_vkCmdBindDescriptorSets)
            device->next_gdpa(device->device, "vkCmdBindDescriptorSets");
    procs->cmd_pipeline_barrier = (PFN_vkCmdPipelineBarrier)
            device->next_gdpa(device->device, "vkCmdPipelineBarrier");
    procs->cmd_dispatch = (PFN_vkCmdDispatch)
            device->next_gdpa(device->device, "vkCmdDispatch");
    procs->cmd_push_constants = (PFN_vkCmdPushConstants)
            device->next_gdpa(device->device, "vkCmdPushConstants");
    procs->cmd_fill_buffer = (PFN_vkCmdFillBuffer)
            device->next_gdpa(device->device, "vkCmdFillBuffer");
    procs->cmd_copy_image_to_buffer = (PFN_vkCmdCopyImageToBuffer)
            device->next_gdpa(device->device, "vkCmdCopyImageToBuffer");
    procs->cmd_copy_buffer = (PFN_vkCmdCopyBuffer)
            device->next_gdpa(device->device, "vkCmdCopyBuffer");
    procs->create_buffer = (PFN_vkCreateBuffer)
            device->next_gdpa(device->device, "vkCreateBuffer");
    procs->get_buffer_memory_requirements = (PFN_vkGetBufferMemoryRequirements)
            device->next_gdpa(device->device, "vkGetBufferMemoryRequirements");
    procs->allocate_memory = (PFN_vkAllocateMemory)
            device->next_gdpa(device->device, "vkAllocateMemory");
    procs->free_memory = (PFN_vkFreeMemory)
            device->next_gdpa(device->device, "vkFreeMemory");
    procs->bind_buffer_memory = (PFN_vkBindBufferMemory)
            device->next_gdpa(device->device, "vkBindBufferMemory");
    procs->map_memory = (PFN_vkMapMemory)
            device->next_gdpa(device->device, "vkMapMemory");
    procs->unmap_memory = (PFN_vkUnmapMemory)
            device->next_gdpa(device->device, "vkUnmapMemory");
    procs->flush_mapped_memory_ranges = (PFN_vkFlushMappedMemoryRanges)
            device->next_gdpa(device->device, "vkFlushMappedMemoryRanges");
    procs->invalidate_mapped_memory_ranges = (PFN_vkInvalidateMappedMemoryRanges)
            device->next_gdpa(device->device, "vkInvalidateMappedMemoryRanges");
    procs->destroy_buffer = (PFN_vkDestroyBuffer)
            device->next_gdpa(device->device, "vkDestroyBuffer");
    if (!procs->cmd_copy_image_to_buffer && device->instance &&
            device->instance->next_gipa) {
        /* Some lower Vulkan dispatch tables only expose the command names
         * their caller requested through vkGetDeviceProcAddr.  The loader's
         * instance lookup is also valid for core command entry points and
         * gives the readback harness a normal dispatch trampoline. */
        procs->cmd_copy_image_to_buffer = (PFN_vkCmdCopyImageToBuffer)
                device->instance->next_gipa(device->instance->instance,
                                            "vkCmdCopyImageToBuffer");
        dlssamd_debug("runtime copy-image fallback via instance proc=%p",
                      (void *)procs->cmd_copy_image_to_buffer);
    }
    if (!procs->cmd_copy_buffer && device->instance &&
            device->instance->next_gipa) {
        procs->cmd_copy_buffer = (PFN_vkCmdCopyBuffer)
                device->instance->next_gipa(device->instance->instance,
                                            "vkCmdCopyBuffer");
        dlssamd_debug("runtime copy-buffer fallback via instance proc=%p",
                      (void *)procs->cmd_copy_buffer);
    }

    dlssamd_debug("runtime procs shader=%p layout=%p pipeline_layout=%p pool=%p pipeline=%p "
                  "alloc_set=%p update=%p bind=%p barrier=%p dispatch=%p buffer=%p "
                  "copy_image=%p copy_buffer=%p req=%p alloc_mem=%p bind_mem=%p map=%p unmap=%p "
                  "destroy_buffer=%p invalidate=%p",
                  (void *)procs->create_shader_module,
                  (void *)procs->create_descriptor_set_layout,
                  (void *)procs->create_pipeline_layout,
                  (void *)procs->create_descriptor_pool,
                  (void *)procs->create_compute_pipelines,
                  (void *)procs->allocate_descriptor_sets,
                  (void *)procs->update_descriptor_sets,
                  (void *)procs->cmd_bind_descriptor_sets,
                  (void *)procs->cmd_pipeline_barrier,
                  (void *)procs->cmd_dispatch,
                  (void *)procs->create_buffer,
                  (void *)procs->cmd_copy_image_to_buffer,
                  (void *)procs->cmd_copy_buffer,
                  (void *)procs->get_buffer_memory_requirements,
                  (void *)procs->allocate_memory,
                  (void *)procs->bind_buffer_memory,
                  (void *)procs->map_memory,
                  (void *)procs->unmap_memory,
                  (void *)procs->destroy_buffer,
                  (void *)procs->invalidate_mapped_memory_ranges);
    dlssamd_debug("runtime procs extra bind_pipeline=%p destroy_shader=%p destroy_layout=%p "
                  "destroy_pipeline_layout=%p destroy_pipeline=%p destroy_pool=%p "
                  "free_memory=%p flush=%p memory_valid=%u",
                  (void *)procs->cmd_bind_pipeline,
                  (void *)procs->destroy_shader_module,
                  (void *)procs->destroy_descriptor_set_layout,
                  (void *)procs->destroy_pipeline_layout,
                  (void *)procs->destroy_pipeline,
                  (void *)procs->destroy_descriptor_pool,
                  (void *)procs->free_memory,
                  (void *)procs->flush_mapped_memory_ranges,
                  device->memory_properties_valid);

    return procs->create_shader_module && procs->create_descriptor_set_layout &&
           procs->create_pipeline_layout && procs->create_descriptor_pool &&
           procs->create_compute_pipelines && procs->allocate_descriptor_sets &&
           procs->update_descriptor_sets && procs->cmd_bind_pipeline &&
           procs->cmd_bind_descriptor_sets && procs->cmd_push_constants &&
           procs->cmd_fill_buffer && procs->cmd_pipeline_barrier &&
           procs->cmd_dispatch && procs->create_buffer &&
           procs->get_buffer_memory_requirements && procs->allocate_memory &&
           procs->free_memory && procs->bind_buffer_memory && procs->map_memory &&
           procs->unmap_memory && procs->destroy_buffer &&
           device->memory_properties_valid;
}

static uint32_t dlssamd_find_memory_type(
        const DlssAmdDevice *device, uint32_t type_bits,
        VkMemoryPropertyFlags required)
{
    uint32_t i;
    if (!device || !device->memory_properties_valid)
        return UINT32_MAX;
    for (i = 0; i < device->memory_properties.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) &&
            (device->memory_properties.memoryTypes[i].propertyFlags & required) == required)
            return i;
    }
    return UINT32_MAX;
}

static DlssAmdRuntimeBuffer *dlssamd_create_runtime_buffer(
        DlssAmdDevice *device, const void *source, size_t size)
{
    DlssAmdImageCopyProcs *procs;
    VkBufferCreateInfo buffer_info = { 0 };
    VkMemoryRequirements requirements = { 0 };
    VkMemoryAllocateInfo allocate_info = { 0 };
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkMemoryPropertyFlags memory_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t memory_type;
    void *mapped = NULL;
    DlssAmdRuntimeBuffer *record;
    VkResult result;

    if (!device || !size || (uintmax_t)size > DLSSAMD_MAX_RUNTIME_BUFFER_BYTES ||
        !dlssamd_load_translated_procs(device))
        return NULL;
    procs = &device->image_copy_procs;
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = (VkDeviceSize)size;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    result = procs->create_buffer(device->device, &buffer_info, NULL, &buffer);
    if (result != VK_SUCCESS)
        return NULL;
    procs->get_buffer_memory_requirements(device->device, buffer, &requirements);
    memory_type = dlssamd_find_memory_type(device, requirements.memoryTypeBits, memory_flags);
    if (memory_type == UINT32_MAX) {
        memory_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        memory_type = dlssamd_find_memory_type(device, requirements.memoryTypeBits, memory_flags);
    }
    if (memory_type == UINT32_MAX ||
        (!(memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
         !procs->flush_mapped_memory_ranges)) {
        procs->destroy_buffer(device->device, buffer, NULL);
        return NULL;
    }
    allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate_info.allocationSize = requirements.size;
    allocate_info.memoryTypeIndex = memory_type;
    result = procs->allocate_memory(device->device, &allocate_info, NULL, &memory);
    if (result != VK_SUCCESS) {
        procs->destroy_buffer(device->device, buffer, NULL);
        return NULL;
    }
    result = procs->bind_buffer_memory(device->device, buffer, memory, 0);
    if (result != VK_SUCCESS) {
        procs->free_memory(device->device, memory, NULL);
        procs->destroy_buffer(device->device, buffer, NULL);
        return NULL;
    }
    result = procs->map_memory(device->device, memory, 0, (VkDeviceSize)size, 0, &mapped);
    if (result != VK_SUCCESS || !mapped) {
        procs->free_memory(device->device, memory, NULL);
        procs->destroy_buffer(device->device, buffer, NULL);
        return NULL;
    }
    if (source)
        memcpy(mapped, source, size);
    else
        memset(mapped, 0, size);
    if (!(memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        VkMappedMemoryRange range = { 0 };
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory;
        range.offset = 0;
        range.size = (VkDeviceSize)size;
        if (procs->flush_mapped_memory_ranges(device->device, 1, &range) != VK_SUCCESS) {
            procs->unmap_memory(device->device, memory);
            procs->free_memory(device->device, memory, NULL);
            procs->destroy_buffer(device->device, buffer, NULL);
            return NULL;
        }
    }
    procs->unmap_memory(device->device, memory);
    record = calloc(1, sizeof(*record));
    if (!record) {
        procs->free_memory(device->device, memory, NULL);
        procs->destroy_buffer(device->device, buffer, NULL);
        return NULL;
    }
    record->buffer = buffer;
    record->memory = memory;
    record->size = (VkDeviceSize)size;
    record->memory_type = memory_type;
    record->memory_flags = memory_flags;
    pthread_mutex_lock(&g_lock);
    record->next = device->runtime_buffers;
    device->runtime_buffers = record;
    device->runtime_buffer_bytes += record->size;
    pthread_mutex_unlock(&g_lock);
    return record;
}

static void dlssamd_release_runtime_buffer_list(
        DlssAmdDevice *device, DlssAmdRuntimeBuffer *buffers)
{
    DlssAmdImageCopyProcs *procs;

    if (!device)
        return;
    procs = &device->image_copy_procs;
    while (buffers) {
        DlssAmdRuntimeBuffer *next = buffers->next;
        if (procs->destroy_buffer)
            procs->destroy_buffer(device->device, buffers->buffer, NULL);
        if (procs->free_memory)
            procs->free_memory(device->device, buffers->memory, NULL);
        free(buffers);
        buffers = next;
    }
}

static void dlssamd_reset_translated_descriptor_pools(
        DlssAmdDevice *device)
{
    PFN_vkResetDescriptorPool reset_descriptor_pool;
    VkDescriptorPool *pools = NULL;
    DlssAmdFunction *function;
    size_t pool_count = 0;
    size_t index = 0;

    if (!device || !device->next_gdpa)
        return;
    reset_descriptor_pool = (PFN_vkResetDescriptorPool)
            device->next_gdpa(device->device, "vkResetDescriptorPool");
    if (!reset_descriptor_pool)
        return;
    pthread_mutex_lock(&g_lock);
    for (function = g_functions; function; function = function->next) {
        if (function->device == device->device &&
            function->translated_descriptor_pool)
            pool_count++;
    }
    if (pool_count)
        pools = calloc(pool_count, sizeof(*pools));
    if (pool_count && !pools) {
        pthread_mutex_unlock(&g_lock);
        return;
    }
    for (function = g_functions; function; function = function->next) {
        if (function->device == device->device &&
            function->translated_descriptor_pool)
            pools[index++] = function->translated_descriptor_pool;
    }
    pthread_mutex_unlock(&g_lock);
    for (index = 0; index < pool_count; index++) {
        VkResult result = reset_descriptor_pool(
                device->device, pools[index], 0);
        if (result != VK_SUCCESS)
            dlssamd_debug("runtime descriptor pool reset failed: %d", result);
    }
    free(pools);
}

static int dlssamd_runtime_buffers_over_limit(DlssAmdDevice *device)
{
    VkDeviceSize limit;
    VkDeviceSize bytes;

    if (!device)
        return 0;
    limit = (VkDeviceSize)dlssamd_env_limit(
            "DLSSAMD_RUNTIME_BUFFER_TRIM_BYTES", 0);
    if (!limit)
        return 0;
    pthread_mutex_lock(&g_lock);
    bytes = device->runtime_buffer_bytes;
    pthread_mutex_unlock(&g_lock);
    return bytes >= limit;
}

static void dlssamd_trim_runtime_buffers(DlssAmdDevice *device)
{
    DlssAmdRuntimeBuffer *buffers;
    VkDeviceSize bytes;
    VkDeviceSize limit;

    if (!device)
        return;
    limit = (VkDeviceSize)dlssamd_env_limit(
            "DLSSAMD_RUNTIME_BUFFER_TRIM_BYTES", 0);
    if (!limit)
        return;
    pthread_mutex_lock(&g_lock);
    bytes = device->runtime_buffer_bytes;
    if (bytes < limit) {
        pthread_mutex_unlock(&g_lock);
        return;
    }
    buffers = device->runtime_buffers;
    device->runtime_buffers = NULL;
    device->runtime_dummy_output = NULL;
    device->runtime_buffer_bytes = 0;
    pthread_mutex_unlock(&g_lock);
    dlssamd_reset_translated_descriptor_pools(device);
    dlssamd_release_runtime_buffer_list(device, buffers);
    dlssamd_debug("runtime transient buffers trimmed bytes=%" PRIu64,
                  (uint64_t)bytes);
}

static void dlssamd_drain_readbacks(DlssAmdDevice *device);
static void dlssamd_drain_global_readbacks(DlssAmdDevice *device);

static void dlssamd_maybe_reclaim_after_submit(
        DlssAmdDevice *device, VkQueue queue, int readback_pending)
{
    PFN_vkQueueWaitIdle wait_idle;
    int readback_enabled;
    int reclaim_needed;

    if (!device || !device->next_gdpa)
        return;
    readback_enabled = readback_pending &&
            (dlssamd_env_enabled("DLSSAMD_RUNTIME_OUTPUT_READBACK") ||
             dlssamd_env_enabled("DLSSAMD_RUNTIME_INPUT_READBACK") ||
             dlssamd_env_enabled("DLSSAMD_RUNTIME_GLOBAL_READBACK"));
    reclaim_needed = readback_enabled ||
            dlssamd_runtime_buffers_over_limit(device);
    if (!reclaim_needed)
        return;
    wait_idle = (PFN_vkQueueWaitIdle)device->next_gdpa(
            device->device, "vkQueueWaitIdle");
    if (!wait_idle || wait_idle(queue) != VK_SUCCESS) {
        dlssamd_debug("runtime reclaim queue wait failed");
        return;
    }
    if (readback_enabled) {
        dlssamd_drain_readbacks(device);
        dlssamd_drain_global_readbacks(device);
    }
    if (dlssamd_runtime_buffers_over_limit(device))
        dlssamd_trim_runtime_buffers(device);
}

static void dlssamd_destroy_runtime_buffers(DlssAmdDevice *device)
{
    DlssAmdRuntimeBuffer *buffers;
    if (!device)
        return;
    pthread_mutex_lock(&g_lock);
    buffers = device->runtime_buffers;
    device->runtime_buffers = NULL;
    device->runtime_dummy_output = NULL;
    device->runtime_buffer_bytes = 0;
    pthread_mutex_unlock(&g_lock);
    dlssamd_release_runtime_buffer_list(device, buffers);
}

static void dlssamd_destroy_readbacks(DlssAmdDevice *device)
{
    DlssAmdReadback *readbacks;

    if (!device)
        return;
    pthread_mutex_lock(&g_lock);
    readbacks = device->readbacks;
    device->readbacks = NULL;
    pthread_mutex_unlock(&g_lock);
    while (readbacks) {
        DlssAmdReadback *next = readbacks->next;
        free(readbacks);
        readbacks = next;
    }
}

static void dlssamd_destroy_global_readbacks(DlssAmdDevice *device)
{
    DlssAmdGlobalReadback *readbacks;

    if (!device)
        return;
    pthread_mutex_lock(&g_lock);
    readbacks = device->global_readbacks;
    device->global_readbacks = NULL;
    pthread_mutex_unlock(&g_lock);
    while (readbacks) {
        DlssAmdGlobalReadback *next = readbacks->next;
        free(readbacks);
        readbacks = next;
    }
}

static void dlssamd_destroy_buffer_addresses(DlssAmdDevice *device)
{
    DlssAmdBufferAddress *addresses;

    if (!device)
        return;
    addresses = device->buffer_addresses;
    device->buffer_addresses = NULL;
    while (addresses) {
        DlssAmdBufferAddress *next = addresses->next;
        free(addresses);
        addresses = next;
    }
}

static void dlssamd_destroy_gpu_va_mappings(DlssAmdDevice *device)
{
    DlssAmdGpuVaMapping *mappings;

    if (!device)
        return;
    pthread_mutex_lock(&g_lock);
    mappings = device->gpu_va_mappings;
    device->gpu_va_mappings = NULL;
    pthread_mutex_unlock(&g_lock);
    while (mappings) {
        DlssAmdGpuVaMapping *next = mappings->next;
        free(mappings);
        mappings = next;
    }
}

/* Build the shader-visible address table from the optional VKD3D bridge.
 * Entry zero is the count.  Each following record is four uint64_t values:
 * D3D12 GPU-VA base, Vulkan buffer-device-address base, byte size, and a
 * reserved word.  A zero-count table is still allocated so shaders that use
 * global memory can keep one stable descriptor ABI. */
static DlssAmdRuntimeBuffer *dlssamd_create_runtime_address_map(
        DlssAmdDevice *device)
{
    DlssAmdGpuVaMapping *mapping;
    uint64_t *data;
    size_t count = 0;
    size_t words;
    size_t bytes;
    size_t index = 1;
    DlssAmdRuntimeBuffer *buffer;

    if (!device)
        return NULL;
    pthread_mutex_lock(&g_lock);
    for (mapping = device->gpu_va_mappings;
         mapping && count < DLSSAMD_RUNTIME_ADDRESS_MAP_MAX_ENTRIES;
         mapping = mapping->next) {
        if (mapping->source_address && mapping->target_address && mapping->size)
            count++;
    }
    words = 1u + count * 4u;
    if (words > SIZE_MAX / sizeof(*data)) {
        pthread_mutex_unlock(&g_lock);
        return NULL;
    }
    bytes = words * sizeof(*data);
    data = calloc(words, sizeof(*data));
    if (!data) {
        pthread_mutex_unlock(&g_lock);
        return NULL;
    }
    data[0] = (uint64_t)count;
    count = 0;
    for (mapping = device->gpu_va_mappings;
         mapping && count < DLSSAMD_RUNTIME_ADDRESS_MAP_MAX_ENTRIES;
         mapping = mapping->next) {
        if (!mapping->source_address || !mapping->target_address || !mapping->size)
            continue;
        data[index++] = mapping->source_address;
        data[index++] = mapping->target_address;
        data[index++] = (uint64_t)mapping->size;
        data[index++] = 0;
        count++;
    }
    pthread_mutex_unlock(&g_lock);

    buffer = dlssamd_create_runtime_buffer(device, data, bytes);
    free(data);
    if (buffer)
        dlssamd_debug("translated runtime GPU-VA map entries=%zu bytes=%zu",
                      count, bytes);
    return buffer;
}

static size_t dlssamd_readback_format_bpp(VkFormat format)
{
    switch (format) {
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8_UINT:
        return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_UINT:
        return 2;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32_UINT:
        return 4;
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R16_UINT:
        return 2;
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32_UINT:
        return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UINT:
        return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_UINT:
        return 16;
    default:
        return 0;
    }
}

static int dlssamd_readback_format_allowed(
        VkFormat format, const char *filter_name)
{
    const char *filter = filter_name ? getenv(filter_name) : NULL;

    if (!filter || !filter[0] || !strcmp(filter, "any"))
        return 1;
    if (!strcmp(filter, "rgba16f"))
        return format == VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!strcmp(filter, "r16f"))
        return format == VK_FORMAT_R16_SFLOAT;
    return 1;
}

static VkExtent3D dlssamd_readback_mip_extent(
        VkExtent3D extent, uint32_t mip_level)
{
    while (mip_level--) {
        extent.width = extent.width > 1 ? extent.width >> 1 : 1;
        extent.height = extent.height > 1 ? extent.height >> 1 : 1;
        extent.depth = extent.depth > 1 ? extent.depth >> 1 : 1;
    }
    return extent;
}

static void dlssamd_write_readback(
        const DlssAmdReadback *readback, const void *data)
{
    char raw_path[4096];
    char info_path[4096];
    const unsigned char *bytes = data;
    size_t byte_count;
    size_t i;
    size_t bpp;
    uint64_t nonzero = 0;
    uint64_t hash = UINT64_C(1469598103934665603);
    unsigned int minimum = 255;
    unsigned int maximum = 0;
    FILE *file;

    if (!readback || !data || !readback->extent.width ||
            !readback->extent.height || !(bpp = dlssamd_readback_format_bpp(readback->format)))
        return;
    if ((size_t)readback->extent.width > SIZE_MAX / readback->extent.height ||
            (size_t)readback->extent.width * readback->extent.height > SIZE_MAX / bpp)
        return;
    byte_count = (size_t)readback->extent.width * readback->extent.height * bpp;
    if (byte_count > (size_t)readback->buffer->size)
        return;
    if (snprintf(raw_path, sizeof(raw_path), "%s-%016" PRIx64 "-image%u.raw",
                 readback->path, readback->sequence, readback->image_index) >=
            (int)sizeof(raw_path) ||
            snprintf(info_path, sizeof(info_path), "%s-%016" PRIx64 "-image%u.txt",
                 readback->path, readback->sequence, readback->image_index) >=
            (int)sizeof(info_path))
        return;
    file = fopen(raw_path, "wb");
    if (!file)
        return;
    if (fwrite(data, 1, byte_count, file) != byte_count) {
        fclose(file);
        unlink(raw_path);
        return;
    }
    if (fclose(file) != 0) {
        unlink(raw_path);
        return;
    }
    for (i = 0; i < byte_count; i++) {
        if (bytes[i])
            nonzero++;
        if (bytes[i] < minimum)
            minimum = bytes[i];
        if (bytes[i] > maximum)
            maximum = bytes[i];
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    file = fopen(info_path, "w");
    if (!file)
        return;
    fprintf(file, "image=%p\nformat=%d\nextent=%ux%ux%u\nbpp=%zu\nbytes=%zu\n"
                  "nonzero_bytes=%" PRIu64 "\nmin_byte=%u\nmax_byte=%u\nfnv1a64=%016" PRIx64 "\n",
            (void *)(uintptr_t)readback->image, readback->format,
            readback->extent.width, readback->extent.height, readback->extent.depth,
            bpp, byte_count, nonzero, minimum, maximum, hash);
    fclose(file);
    pthread_once(&g_log_once, dlssamd_open_log);
    if (g_log) {
        pthread_mutex_lock(&g_lock);
        fprintf(g_log, "{\"event\":\"readback_complete\",\"sequence\":%" PRIu64
                       ",\"kind\":", readback->sequence);
        dlssamd_json_string(g_log, readback->kind);
        fputs(",\"function_name\":", g_log);
        dlssamd_json_string(g_log, readback->function_name);
        fprintf(g_log, ",\"image_index\":%u,\"format\":%d"
                       ",\"extent\":[%u,%u,%u],\"bytes\":%zu"
                       ",\"nonzero_bytes\":%" PRIu64
                       ",\"min_byte\":%u,\"max_byte\":%u"
                       ",\"fnv1a64\":\"%016" PRIx64 "\"}\n",
                readback->image_index, readback->format,
                readback->extent.width, readback->extent.height, readback->extent.depth,
                byte_count, nonzero, minimum, maximum, hash);
        fflush(g_log);
        pthread_mutex_unlock(&g_lock);
    }
    dlssamd_debug("output readback written %s bytes=%zu nonzero=%" PRIu64
                  " format=%d extent=%ux%u",
                  raw_path, byte_count, nonzero, readback->format,
                  readback->extent.width, readback->extent.height);
}

static void dlssamd_drain_readbacks(DlssAmdDevice *device)
{
    DlssAmdReadback *readbacks;
    DlssAmdImageCopyProcs *procs;

    if (!device)
        return;
    pthread_mutex_lock(&g_lock);
    readbacks = device->readbacks;
    device->readbacks = NULL;
    pthread_mutex_unlock(&g_lock);
    procs = &device->image_copy_procs;
    while (readbacks) {
        DlssAmdReadback *next = readbacks->next;
        void *mapped = NULL;
        VkResult result = procs->map_memory(device->device,
                readbacks->buffer->memory, 0, readbacks->buffer->size, 0, &mapped);
        if (result == VK_SUCCESS && mapped) {
            if (!(readbacks->buffer->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
                    procs->invalidate_mapped_memory_ranges) {
                VkMappedMemoryRange range = { 0 };
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = readbacks->buffer->memory;
                range.offset = 0;
                range.size = readbacks->buffer->size;
                result = procs->invalidate_mapped_memory_ranges(
                        device->device, 1, &range);
            }
            if (result == VK_SUCCESS)
                dlssamd_write_readback(readbacks, mapped);
            procs->unmap_memory(device->device, readbacks->buffer->memory);
        } else {
            dlssamd_debug("output readback map failed: %d", result);
        }
        free(readbacks);
        readbacks = next;
    }
}

static void dlssamd_write_global_readback(
        const DlssAmdGlobalReadback *readback, const void *data)
{
    char raw_path[4096];
    char info_path[4096];
    const unsigned char *bytes = data;
    uint64_t nonzero = 0;
    uint64_t hash = UINT64_C(1469598103934665603);
    unsigned int minimum = 255;
    unsigned int maximum = 0;
    size_t i;
    FILE *file;

    if (!readback || !data || !readback->size)
        return;
    if (snprintf(raw_path, sizeof(raw_path), "%s-%016" PRIx64
                 "-param%u.raw", readback->path, readback->sequence,
                 readback->parameter_offset) >= (int)sizeof(raw_path) ||
            snprintf(info_path, sizeof(info_path), "%s-%016" PRIx64
                     "-param%u.txt", readback->path, readback->sequence,
                     readback->parameter_offset) >= (int)sizeof(info_path))
        return;
    file = fopen(raw_path, "wb");
    if (!file)
        return;
    if (fwrite(data, 1, (size_t)readback->size, file) != (size_t)readback->size) {
        fclose(file);
        unlink(raw_path);
        return;
    }
    if (fclose(file) != 0) {
        unlink(raw_path);
        return;
    }
    for (i = 0; i < (size_t)readback->size; i++) {
        if (bytes[i])
            nonzero++;
        if (bytes[i] < minimum)
            minimum = bytes[i];
        if (bytes[i] > maximum)
            maximum = bytes[i];
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    file = fopen(info_path, "w");
    if (!file)
        return;
    fprintf(file, "source=%p\naddress=0x%" PRIx64 "\nsource_offset=%" PRIu64
                  "\nparameter_offset=%u\nbytes=%" PRIu64
                  "\nnonzero_bytes=%" PRIu64 "\nmin_byte=%u\nmax_byte=%u\n"
                  "fnv1a64=%016" PRIx64 "\n",
            (void *)(uintptr_t)readback->source, (uint64_t)readback->address,
            (uint64_t)readback->source_offset, readback->parameter_offset,
            (uint64_t)readback->size, nonzero, minimum, maximum, hash);
    fclose(file);
    dlssamd_debug("global readback written %s bytes=%" PRIu64
                  " nonzero=%" PRIu64 " address=0x%" PRIx64,
                  raw_path, (uint64_t)readback->size, nonzero,
                  (uint64_t)readback->address);
}

static void dlssamd_drain_global_readbacks(DlssAmdDevice *device)
{
    DlssAmdGlobalReadback *readbacks;
    DlssAmdImageCopyProcs *procs;

    if (!device)
        return;
    pthread_mutex_lock(&g_lock);
    readbacks = device->global_readbacks;
    device->global_readbacks = NULL;
    pthread_mutex_unlock(&g_lock);
    procs = &device->image_copy_procs;
    while (readbacks) {
        DlssAmdGlobalReadback *next = readbacks->next;
        void *mapped = NULL;
        VkResult result = procs->map_memory(device->device,
                readbacks->buffer->memory, 0, readbacks->buffer->size, 0, &mapped);
        if (result == VK_SUCCESS && mapped) {
            if (!(readbacks->buffer->memory_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
                    procs->invalidate_mapped_memory_ranges) {
                VkMappedMemoryRange range = { 0 };
                range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                range.memory = readbacks->buffer->memory;
                range.offset = 0;
                range.size = readbacks->buffer->size;
                result = procs->invalidate_mapped_memory_ranges(
                        device->device, 1, &range);
            }
            if (result == VK_SUCCESS)
                dlssamd_write_global_readback(readbacks, mapped);
            procs->unmap_memory(device->device, readbacks->buffer->memory);
        } else {
            dlssamd_debug("global readback map failed: %d", result);
        }
        free(readbacks);
        readbacks = next;
    }
}

typedef struct DlssAmdGlobalReadbackRange {
    VkBuffer buffer;
    VkDeviceAddress address;
    VkDeviceSize source_offset;
    VkDeviceSize available;
    uint32_t parameter_offset;
} DlssAmdGlobalReadbackRange;

static int dlssamd_global_readback_range_locked(
        DlssAmdDevice *device, VkDeviceAddress address,
        DlssAmdGlobalReadbackRange *range)
{
    DlssAmdBufferAddress *buffer_address;
    DlssAmdGpuVaMapping *mapping;

    if (!device || !address || !range)
        return 0;
    for (buffer_address = device->buffer_addresses; buffer_address;
         buffer_address = buffer_address->next) {
        if (address >= buffer_address->address &&
                address - buffer_address->address < buffer_address->size) {
            range->buffer = buffer_address->buffer;
            range->address = address;
            range->source_offset = address - buffer_address->address;
            range->available = buffer_address->size - range->source_offset;
            return 1;
        }
    }
    for (mapping = device->gpu_va_mappings; mapping; mapping = mapping->next) {
        if (address >= mapping->source_address &&
                address - mapping->source_address < mapping->size) {
            range->buffer = mapping->buffer;
            range->address = address;
            range->source_offset = address - mapping->source_address;
            range->available = mapping->size - range->source_offset;
            return range->buffer != VK_NULL_HANDLE;
        }
    }
    return 0;
}

static int dlssamd_global_readback_duplicate_locked(
        const DlssAmdDevice *device, VkBuffer buffer, VkDeviceSize offset)
{
    const DlssAmdGlobalReadback *readback;

    for (readback = device ? device->global_readbacks : NULL;
         readback; readback = readback->next) {
        if (readback->source == buffer && readback->source_offset == offset)
            return 1;
    }
    return 0;
}

static void dlssamd_schedule_global_readbacks(
        DlssAmdDevice *device, VkCommandBuffer command_buffer,
        const void *parameters, size_t parameter_size,
        const DlssAmdImageCopyProcs *procs, const char *function_name)
{
    DlssAmdGlobalReadbackRange ranges[16] = { 0 };
    uint32_t range_count = 0;
    uint32_t limit;
    size_t capture_size;
    size_t offset;
    uint32_t existing_count;
    uint32_t i;

    if (!device || !command_buffer || !parameters || !parameter_size || !procs ||
            !dlssamd_env_enabled("DLSSAMD_RUNTIME_GLOBAL_READBACK"))
        return;
    limit = (uint32_t)dlssamd_env_limit(
            "DLSSAMD_RUNTIME_GLOBAL_READBACK_LIMIT", 4);
    capture_size = (size_t)dlssamd_env_limit(
            "DLSSAMD_RUNTIME_GLOBAL_READBACK_BYTES", 65536);
    if (!limit || !capture_size || capture_size > 8u * 1024u * 1024u ||
            !procs->cmd_copy_buffer || !procs->cmd_pipeline_barrier)
        return;
    pthread_mutex_lock(&g_lock);
    existing_count = device->global_readback_count;
    if (existing_count >= limit) {
        pthread_mutex_unlock(&g_lock);
        return;
    }
    for (offset = 0; offset + sizeof(uint64_t) <= parameter_size &&
         range_count < sizeof(ranges) / sizeof(ranges[0]) &&
         range_count < limit - existing_count; offset += sizeof(uint64_t)) {
        uint64_t address;
        DlssAmdGlobalReadbackRange range = { 0 };
        memcpy(&address, (const unsigned char *)parameters + offset, sizeof(address));
        if (!dlssamd_global_readback_range_locked(
                device, (VkDeviceAddress)address, &range) || !range.available ||
                dlssamd_global_readback_duplicate_locked(
                    device, range.buffer, range.source_offset))
            continue;
        range.parameter_offset = (uint32_t)offset;
        ranges[range_count++] = range;
    }
    pthread_mutex_unlock(&g_lock);
    if (!range_count)
        return;
    dlssamd_debug("global readback scan function=%s ranges=%u bytes=%zu",
                  function_name ? function_name : "<unknown>", range_count,
                  capture_size);
    for (i = 0; i < range_count; i++) {
        DlssAmdGlobalReadback *readback;
        VkDeviceSize bytes = ranges[i].available < (VkDeviceSize)capture_size
                ? ranges[i].available : (VkDeviceSize)capture_size;
        VkBufferCopy copy = { 0 };
        VkBufferMemoryBarrier before = { 0 };
        VkBufferMemoryBarrier after = { 0 };

        if (!bytes)
            continue;
        readback = calloc(1, sizeof(*readback));
        if (!readback)
            continue;
        readback->buffer = dlssamd_create_runtime_buffer(device, NULL, (size_t)bytes);
        if (!readback->buffer) {
            free(readback);
            continue;
        }
        readback->source = ranges[i].buffer;
        readback->source_offset = ranges[i].source_offset;
        readback->size = bytes;
        readback->address = ranges[i].address;
        readback->parameter_offset = ranges[i].parameter_offset;
        snprintf(readback->path, sizeof(readback->path), "%s",
                 getenv("DLSSAMD_RUNTIME_GLOBAL_READBACK_PATH") ?
                 getenv("DLSSAMD_RUNTIME_GLOBAL_READBACK_PATH") :
                 "/tmp/amdlss-global-readback");
        copy.srcOffset = ranges[i].source_offset;
        copy.dstOffset = 0;
        copy.size = bytes;
        before.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT |
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        before.buffer = readback->source;
        before.offset = readback->source_offset;
        before.size = readback->size;
        after.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        after.buffer = readback->buffer->buffer;
        after.offset = 0;
        after.size = readback->buffer->size;
        procs->cmd_pipeline_barrier(command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &before, 0, NULL);
        procs->cmd_copy_buffer(command_buffer, readback->source,
                readback->buffer->buffer, 1, &copy);
        procs->cmd_pipeline_barrier(command_buffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                0, 0, NULL, 1, &after, 0, NULL);
        pthread_mutex_lock(&g_lock);
        readback->sequence = ++device->global_readback_count;
        readback->next = device->global_readbacks;
        device->global_readbacks = readback;
        pthread_mutex_unlock(&g_lock);
        dlssamd_debug("global readback scheduled function=%s param_offset=%u "
                      "address=0x%" PRIx64 " source_offset=%" PRIu64
                      " bytes=%" PRIu64,
                      function_name ? function_name : "<unknown>",
                      readback->parameter_offset, (uint64_t)readback->address,
                      (uint64_t)readback->source_offset, (uint64_t)readback->size);
    }
}

static void dlssamd_schedule_output_readback(
        DlssAmdDevice *device, VkCommandBuffer command_buffer,
        const DlssAmdRuntimeImage *images, uint32_t image_count,
        const DlssAmdImageCopyProcs *procs, const char *function_name,
        const char *enable_name, const char *limit_name,
        const char *path_name, const char *format_name,
        VkImageLayout image_layout, VkBool32 storage_only)
{
    DlssAmdReadback *readback = NULL;
    const DlssAmdRuntimeImage *selected = NULL;
    VkExtent3D extent = { 0 };
    VkExtent3D selected_extent = { 0 };
    size_t selected_area = 0;
    size_t bpp;
    size_t bytes;
    uint32_t selected_index = 0;
    uint32_t limit;
    uint32_t i;

    if (!device || !command_buffer || !images || !procs || !enable_name ||
            !dlssamd_env_enabled(enable_name))
        return;
    dlssamd_debug("image readback scan function=%s images=%u copy_image=%p barrier=%p "
                  "layout=%d storage_only=%u",
                  function_name ? function_name : "<unknown>", image_count,
                  (void *)procs->cmd_copy_image_to_buffer,
                  (void *)procs->cmd_pipeline_barrier, image_layout, storage_only);
    if (!procs->cmd_copy_image_to_buffer || !procs->cmd_pipeline_barrier) {
        dlssamd_debug("image readback unavailable: required Vulkan procedure missing");
        return;
    }
    limit = (uint32_t)dlssamd_env_limit(limit_name, 1);
    if (!limit)
        return;
    pthread_mutex_lock(&g_lock);
    if (device->readback_count >= limit) {
        pthread_mutex_unlock(&g_lock);
        return;
    }
    pthread_mutex_unlock(&g_lock);

    for (i = 0; i < image_count; i++) {
        size_t area;
        if ((storage_only && images[i].descriptor_type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ||
                (!storage_only && (images[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                                   !images[i].sampler)) ||
                !images[i].image || !images[i].extent.width || !images[i].extent.height ||
                !dlssamd_readback_format_allowed(images[i].format, format_name) ||
                !(bpp = dlssamd_readback_format_bpp(images[i].format))) {
            if (images[i].image)
                dlssamd_debug("output readback skip image[%u] descriptor=%d image=%p "
                              "extent=%ux%ux%u format=%d aspect=0x%x bpp=%zu",
                              i, images[i].descriptor_type,
                              (void *)(uintptr_t)images[i].image,
                              images[i].extent.width, images[i].extent.height,
                              images[i].extent.depth, images[i].format,
                              images[i].subresource_range.aspectMask,
                              dlssamd_readback_format_bpp(images[i].format));
            continue;
        }
        dlssamd_debug("output readback candidate image[%u] descriptor=%d image=%p "
                      "extent=%ux%ux%u format=%d aspect=0x%x bpp=%zu",
                      i, images[i].descriptor_type,
                      (void *)(uintptr_t)images[i].image,
                      images[i].extent.width, images[i].extent.height,
                      images[i].extent.depth, images[i].format,
                      images[i].subresource_range.aspectMask, bpp);
        extent = dlssamd_readback_mip_extent(
                images[i].extent, images[i].subresource_range.baseMipLevel);
        if (!extent.width || !extent.height ||
                (size_t)extent.width > SIZE_MAX / extent.height)
            continue;
        area = (size_t)extent.width * extent.height;
        if (!selected ||
                ((uint64_t)extent.width * 9u == (uint64_t)extent.height * 16u &&
                 !((uint64_t)selected_extent.width * 9u ==
                   (uint64_t)selected_extent.height * 16u)) ||
                (((uint64_t)extent.width * 9u == (uint64_t)extent.height * 16u) ==
                 ((uint64_t)selected_extent.width * 9u ==
                  (uint64_t)selected_extent.height * 16u) && area > selected_area)) {
            selected = &images[i];
            selected_index = i;
            selected_area = area;
            selected_extent = extent;
        }
    }
    if (!selected || !(bpp = dlssamd_readback_format_bpp(selected->format)) ||
            (size_t)selected_extent.width > SIZE_MAX / selected_extent.height ||
            (size_t)selected_extent.width * selected_extent.height > SIZE_MAX / bpp)
        return;
    extent = selected_extent;
    bytes = (size_t)extent.width * extent.height * bpp;
    readback = calloc(1, sizeof(*readback));
    if (!readback)
        return;
    readback->buffer = dlssamd_create_runtime_buffer(device, NULL, bytes);
    if (!readback->buffer) {
        free(readback);
        return;
    }
    readback->image = selected->image;
    readback->subresource_range = selected->subresource_range;
    readback->extent = extent;
    readback->format = selected->format;
    readback->image_index = selected_index;
    if (strstr(enable_name, "INPUT_READBACK_BEFORE"))
        snprintf(readback->kind, sizeof(readback->kind), "input_before");
    else if (strstr(enable_name, "INPUT_READBACK"))
        snprintf(readback->kind, sizeof(readback->kind), "input_after");
    else
        snprintf(readback->kind, sizeof(readback->kind), "output_after");
    snprintf(readback->function_name, sizeof(readback->function_name), "%s",
             function_name ? function_name : "");
    pthread_mutex_lock(&g_lock);
    readback->sequence = ++device->readback_count;
    pthread_mutex_unlock(&g_lock);
    snprintf(readback->path, sizeof(readback->path), "%s",
             path_name && getenv(path_name) ? getenv(path_name) :
             "/tmp/amdlss-output-readback");
    readback->next = NULL;
    {
        VkBufferImageCopy region = { 0 };
        VkImageMemoryBarrier image_barrier = { 0 };
        VkBufferMemoryBarrier buffer_barrier = { 0 };
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = selected->subresource_range.aspectMask &
                (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT |
                 VK_IMAGE_ASPECT_STENCIL_BIT);
        region.imageSubresource.mipLevel = selected->subresource_range.baseMipLevel;
        region.imageSubresource.baseArrayLayer = selected->subresource_range.baseArrayLayer;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = extent;
        if (!region.imageSubresource.aspectMask) {
            free(readback);
            return;
        }
        image_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        image_barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        image_barrier.oldLayout = image_layout;
        image_barrier.newLayout = image_layout;
        image_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        image_barrier.image = selected->image;
        image_barrier.subresourceRange = selected->subresource_range;
        procs->cmd_pipeline_barrier(command_buffer,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL,
                1, &image_barrier);
        procs->cmd_copy_image_to_buffer(command_buffer, selected->image,
                image_layout, readback->buffer->buffer, 1, &region);
        buffer_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        buffer_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        buffer_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        buffer_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        buffer_barrier.buffer = readback->buffer->buffer;
        buffer_barrier.offset = 0;
        buffer_barrier.size = readback->buffer->size;
        procs->cmd_pipeline_barrier(command_buffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                0, 0, NULL, 1, &buffer_barrier, 0, NULL);
    }
    pthread_mutex_lock(&g_lock);
    readback->next = device->readbacks;
    device->readbacks = readback;
    pthread_mutex_unlock(&g_lock);
    dlssamd_debug("image readback scheduled function=%s image_index=%u image=%p "
                  "extent=%ux%u format=%d layout=%d storage_only=%u",
                  function_name ? function_name : "<unknown>", selected_index,
                  (void *)(uintptr_t)selected->image,
                  extent.width, extent.height, selected->format,
                  image_layout, storage_only);
}

static uint32_t dlssamd_collect_runtime_images(
        DlssAmdDevice *device, const void *parameters, size_t parameter_size,
        DlssAmdRuntimeImage *images);

static void dlssamd_schedule_skipped_input_readback(
        DlssAmdDevice *device, VkCommandBuffer command_buffer,
        const VkCuLaunchInfoNVX *info, const char *function_name)
{
    const void *parameter_buffer;
    uint32_t parameter_size;
    DlssAmdRuntimeImage images[DLSSAMD_RUNTIME_IMAGE_SLOTS];
    uint32_t image_count;

    if (!device || !command_buffer || !info || !dlssamd_env_enabled(
            "DLSSAMD_RUNTIME_INPUT_READBACK"))
        return;
    if (!dlssamd_get_launch_buffer(info, &parameter_buffer, &parameter_size) ||
            !parameter_size || !dlssamd_prepare_image_copy(device))
        return;
    image_count = dlssamd_collect_runtime_images(
            device, parameter_buffer, parameter_size, images);
    dlssamd_schedule_output_readback(device, command_buffer, images, image_count,
            &device->image_copy_procs, function_name,
            "DLSSAMD_RUNTIME_INPUT_READBACK",
            "DLSSAMD_RUNTIME_INPUT_READBACK_LIMIT",
            "DLSSAMD_RUNTIME_INPUT_READBACK_PATH",
            "DLSSAMD_RUNTIME_INPUT_READBACK_FORMAT",
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_FALSE);
    dlssamd_debug("skipped input readback capture scheduled function=%s",
                  function_name ? function_name : "<unknown>");
}

static DlssAmdRuntimeBuffer *dlssamd_get_runtime_dummy_output(
        DlssAmdDevice *device)
{
    DlssAmdRuntimeBuffer *dummy_output;

    if (!device)
        return NULL;
    pthread_mutex_lock(&device->runtime_buffer_lock);
    dummy_output = device->runtime_dummy_output;
    if (!dummy_output) {
        /* The dummy binding is deliberately large enough for the bounded
         * translated shaders' placeholder global/register accesses, but it
         * must be shared across launches.  Allocating it per launch exhausts
         * RADV's host-visible GTT after a few hundred DLSS calls. */
        dummy_output = dlssamd_create_runtime_buffer(
                device, NULL, DLSSAMD_RUNTIME_DUMMY_OUTPUT_BYTES);
        device->runtime_dummy_output = dummy_output;
    }
    pthread_mutex_unlock(&device->runtime_buffer_lock);
    return dummy_output;
}

static void dlssamd_remove_image_views_for_device(VkDevice device)
{
    DlssAmdImageViewInfo **cursor;

    pthread_mutex_lock(&g_lock);
    cursor = &g_image_views;
    while (*cursor) {
        DlssAmdImageViewInfo *record = *cursor;
        if (record->device == device) {
            *cursor = record->next;
            free(record);
        } else {
            cursor = &record->next;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static void dlssamd_remove_images_for_device(VkDevice device)
{
    DlssAmdImageInfo **cursor;

    pthread_mutex_lock(&g_lock);
    cursor = &g_images;
    while (*cursor) {
        DlssAmdImageInfo *record = *cursor;
        if (record->device == device) {
            *cursor = record->next;
            free(record);
        } else {
            cursor = &record->next;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static void dlssamd_remove_queues_for_device(DlssAmdDevice *device)
{
    DlssAmdQueueInfo **cursor;

    pthread_mutex_lock(&g_lock);
    cursor = &g_queues;
    while (*cursor) {
        DlssAmdQueueInfo *record = *cursor;
        if (record->device == device) {
            *cursor = record->next;
            free(record);
        } else {
            cursor = &record->next;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

static int dlssamd_retire_translated_variant(DlssAmdFunction *function)
{
    DlssAmdTranslatedRetired *retired;

    if (!function)
        return 0;
    if (!function->translated_shader_module &&
        !function->translated_wmma_shader_module &&
        !function->translated_descriptor_layout &&
        !function->translated_pipeline_layout &&
        !function->translated_pipeline &&
        !function->translated_wmma_pipeline &&
        !function->translated_descriptor_pool &&
        !function->translated_segments)
        return 1;
    retired = calloc(1, sizeof(*retired));
    if (!retired)
        return 0;
    retired->shader_module = function->translated_shader_module;
    retired->wmma_shader_module = function->translated_wmma_shader_module;
    retired->descriptor_layout = function->translated_descriptor_layout;
    retired->pipeline_layout = function->translated_pipeline_layout;
    retired->pipeline = function->translated_pipeline;
    retired->wmma_pipeline = function->translated_wmma_pipeline;
    retired->descriptor_pool = function->translated_descriptor_pool;
    retired->segments = function->translated_segments;
    retired->next = function->translated_retired;
    function->translated_shader_module = VK_NULL_HANDLE;
    function->translated_wmma_shader_module = VK_NULL_HANDLE;
    function->translated_descriptor_layout = VK_NULL_HANDLE;
    function->translated_pipeline_layout = VK_NULL_HANDLE;
    function->translated_pipeline = VK_NULL_HANDLE;
    function->translated_wmma_pipeline = VK_NULL_HANDLE;
    function->translated_descriptor_pool = VK_NULL_HANDLE;
    function->translated_segments = NULL;
    function->translated_retired = retired;
    return 1;
}

static int dlssamd_prepare_translated(
        DlssAmdDevice *device, DlssAmdFunction *function,
        const VkCuLaunchInfoNVX *launch_info, const char *surface_format,
        uint32_t image_count)
{
    const char *surface_image_formats = getenv(
            "DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS");
    DlssAmdImageCopyProcs *procs;
    DlssAmdModule *module;
    unsigned char *spv = NULL;
    size_t spv_size = 0;
    VkShaderModule shader_module = VK_NULL_HANDLE;
    VkShaderModule wmma_shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline wmma_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo shader_info = { 0 };
    VkDescriptorSetLayoutBinding bindings[DLSSAMD_RUNTIME_LAST_BINDING + 1u] = { 0 };
    VkDescriptorSetLayoutCreateInfo descriptor_info = { 0 };
    VkPipelineLayoutCreateInfo layout_info = { 0 };
    VkPushConstantRange push_range = { 0 };
    VkDescriptorPoolSize pool_sizes[3] = { 0 };
    VkDescriptorPoolCreateInfo pool_info = { 0 };
    VkPipelineShaderStageCreateInfo stage_info = { 0 };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_size_info = { 0 };
    VkComputePipelineCreateInfo pipeline_info = { 0 };
    DlssAmdTranslatedSegment *segments = NULL;
    DlssAmdTranslatedSegment *segment_tail = NULL;
    VkResult result;
    uint32_t i;
    uint32_t register_words = 0;
    uint32_t storage_words = 0;
    uint32_t wmma_count = 0;
    uint32_t instruction_count = 0;
    uint32_t shared_words = 0;
    uint32_t second_register_words = 0;
    uint32_t second_storage_words = 0;
    uint32_t second_wmma_count = 0;
    uint32_t second_instruction_count = 0;
    uint32_t second_shared_words = 0;
    uint32_t segment_wmma_limit = 0;
    uint32_t segment_count = 0;
    uint32_t segment_instruction_limit = 0;
    uint32_t cache_autosave_interval;
    char segment_index_text[32];
    int split_wmma = 0;
    int segmented_replay = 0;
    int scalar_segmented = 0;
    int scalar_tiled = 0;
    int scalar_shader_reset = 0;
    int variant_matches;
    int runtime_mode_matches;
    uint32_t image_slots;
    char image_slots_text[16];

    if (!surface_image_formats)
        surface_image_formats = "";

    if (!device || !function || !launch_info || !surface_format ||
        !dlssamd_env_enabled("DLSSAMD_ENABLE_TRANSLATED_PTX"))
        return 0;
    split_wmma = dlssamd_env_enabled("DLSSAMD_TRANSLATED_SPLIT_WMMA") &&
            !strncmp(function->name, "dltss_pwin_", 11);
    segmented_replay = split_wmma &&
            dlssamd_env_enabled("DLSSAMD_TRANSLATED_SEGMENTED_REPLAY") &&
            dlssamd_segmented_replay_for(function->name);
    scalar_segmented = dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SCALAR_SEGMENTED_REPLAY") &&
            dlssamd_scalar_segmented_replay_for(function->name);
    scalar_tiled = scalar_segmented && dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SCALAR_TILED_DISPATCH");
    scalar_shader_reset = scalar_tiled && dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SCALAR_SHADER_RESET");
    variant_matches = function->translated_block[0] == launch_info->blockDimX &&
            function->translated_block[1] == launch_info->blockDimY &&
            function->translated_block[2] == launch_info->blockDimZ &&
            !strcmp(function->translated_surface_format, surface_format) &&
            !strcmp(function->translated_surface_image_formats,
                    surface_image_formats);
    runtime_mode_matches =
            function->translated_split_runtime_ready == (VkBool32)split_wmma &&
            function->translated_scalar_segmented_runtime_ready ==
                    (VkBool32)scalar_segmented &&
            function->translated_scalar_tiled_dispatch == (VkBool32)scalar_tiled &&
            function->translated_scalar_shader_reset ==
                    (VkBool32)scalar_shader_reset;
    if (function->translated_runtime_ready &&
        runtime_mode_matches && variant_matches)
        return 1;
    if (function->translated_runtime_attempted &&
        function->translated_attempted_split_wmma == (VkBool32)split_wmma &&
        function->translated_attempted_scalar_segmented ==
                (VkBool32)scalar_segmented &&
        function->translated_attempted_scalar_tiled == (VkBool32)scalar_tiled &&
        function->translated_attempted_scalar_shader_reset ==
                (VkBool32)scalar_shader_reset &&
        variant_matches)
        return 0;
    if (function->translated_runtime_attempted ||
        function->translated_runtime_ready) {
        dlssamd_debug("translated runtime variant changed for %s: "
                      "block=%u,%u,%u surface=%s images=%s mode=%u/%u/%u",
                      function->name, launch_info->blockDimX,
                      launch_info->blockDimY, launch_info->blockDimZ,
                      surface_format, surface_image_formats,
                      split_wmma, scalar_segmented, scalar_tiled);
        if (!dlssamd_retire_translated_variant(function)) {
            dlssamd_debug("translated runtime could not retire prior variant for %s",
                          function->name);
            return 0;
        }
        function->translated_runtime_ready = VK_FALSE;
        function->translated_split_runtime_ready = VK_FALSE;
        function->translated_scalar_segmented_runtime_ready = VK_FALSE;
        function->translated_scalar_tiled_dispatch = VK_FALSE;
        function->translated_scalar_shader_reset = VK_FALSE;
        function->translated_scalar_dispatches = 0;
    }
    function->translated_runtime_attempted = VK_TRUE;
    function->translated_attempted_split_wmma = (VkBool32)split_wmma;
    function->translated_attempted_scalar_segmented = (VkBool32)scalar_segmented;
    function->translated_attempted_scalar_tiled = (VkBool32)scalar_tiled;
    function->translated_attempted_scalar_shader_reset =
            (VkBool32)scalar_shader_reset;
    function->translated_block[0] = launch_info->blockDimX;
    function->translated_block[1] = launch_info->blockDimY;
    function->translated_block[2] = launch_info->blockDimZ;
    snprintf(function->translated_surface_format,
             sizeof(function->translated_surface_format), "%s", surface_format);
    snprintf(function->translated_surface_image_formats,
             sizeof(function->translated_surface_image_formats), "%s",
             surface_image_formats);
    module = function->module;
    if (!module || !module->data) {
        dlssamd_debug("translated runtime missing module payload for %s", function->name);
        return 0;
    }
    if (!dlssamd_load_translated_procs(device)) {
        dlssamd_debug("translated runtime Vulkan procedure loading failed for %s", function->name);
        return 0;
    }
    image_slots = 1u;
    while (image_slots < image_count &&
           image_slots < DLSSAMD_RUNTIME_IMAGE_SLOTS)
        image_slots <<= 1;
    if (image_slots > DLSSAMD_RUNTIME_IMAGE_SLOTS)
        image_slots = DLSSAMD_RUNTIME_IMAGE_SLOTS;
    snprintf(image_slots_text, sizeof(image_slots_text), "%u", image_slots);
    setenv("DLSSAMD_TRANSLATED_IMAGE_SLOTS", image_slots_text, 1);
    if (segmented_replay)
        unsetenv("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX");
    if (!dlssamd_compile_translated_spirv(module, function->name, launch_info,
                                          surface_format,
                                          split_wmma ? "replay" :
                                          scalar_segmented ? "scalar_replay" : NULL,
                                          &spv, &spv_size,
                                          &register_words, &storage_words,
                                          &wmma_count, &instruction_count,
                                          &shared_words)) {
        dlssamd_debug("translated runtime compilation failed for %s", function->name);
        return 0;
    }
    procs = &device->image_copy_procs;
    dlssamd_ensure_pipeline_cache(device);
    cache_autosave_interval = dlssamd_pipeline_cache_autosave_interval();

    if (!segmented_replay && !scalar_segmented) {
        shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        shader_info.codeSize = spv_size;
        shader_info.pCode = (const uint32_t *)spv;
        dlssamd_debug("translated runtime creating shader module for %s bytes=%zu",
                      function->name, spv_size);
        result = procs->create_shader_module(device->device, &shader_info, NULL, &shader_module);
        free(spv);
        spv = NULL;
        if (result != VK_SUCCESS) {
            dlssamd_debug("translated runtime shader module failed for %s: %d", function->name, result);
            return 0;
        }
        dlssamd_debug("translated runtime shader module ready for %s", function->name);
    } else {
        /* The first replay compile supplies metadata and validates the full
         * PTX lowering.  Its monolithic SPIR-V is deliberately not given to
         * RADV; independently compiled segment modules follow below. */
        free(spv);
        spv = NULL;
        /* The full replay artifact is only a validation pass here.  Its
         * storage stride may come from an older cache entry or from the
         * non-segmented lowering; the first segment is authoritative for the
         * checkpoint layout shared by every segment. */
        if (segmented_replay)
            storage_words = 0;
    }

    for (i = 0; i <= DLSSAMD_RUNTIME_LAST_BINDING; i++) {
        bindings[i].binding = i;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].descriptorCount = 1;
    }
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[DLSSAMD_RUNTIME_CONSTANT_BINDING].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[DLSSAMD_RUNTIME_REGISTER_BINDING].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[DLSSAMD_RUNTIME_CONTROL_BINDING].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[DLSSAMD_RUNTIME_SHARED_BINDING].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[DLSSAMD_RUNTIME_ADDRESS_MAP_BINDING].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    for (i = 0; i < DLSSAMD_RUNTIME_IMAGE_SLOTS; i++) {
        bindings[DLSSAMD_RUNTIME_TEXTURE_BINDING_BASE + i].descriptorType =
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[DLSSAMD_RUNTIME_SURFACE_BINDING_BASE + i].descriptorType =
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    bindings[DLSSAMD_RUNTIME_IMAGE_TABLE_BINDING].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptor_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    descriptor_info.bindingCount = DLSSAMD_RUNTIME_LAST_BINDING + 1u;
    descriptor_info.pBindings = bindings;
    result = procs->create_descriptor_set_layout(device->device, &descriptor_info,
                                                 NULL, &descriptor_layout);
    if (result != VK_SUCCESS) {
        dlssamd_debug("translated runtime descriptor layout failed for %s: %d", function->name, result);
        goto fail;
    }
    dlssamd_debug("translated runtime descriptor layout ready for %s", function->name);

    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_layout;
    if (scalar_tiled) {
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = DLSSAMD_RUNTIME_DISPATCH_PUSH_CONSTANT_BYTES;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push_range;
    }
    result = procs->create_pipeline_layout(device->device, &layout_info, NULL, &pipeline_layout);
    if (result != VK_SUCCESS) {
        dlssamd_debug("translated runtime pipeline layout failed for %s: %d", function->name, result);
        goto fail;
    }
    dlssamd_debug("translated runtime pipeline layout ready for %s", function->name);

    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sizes[0].descriptorCount = DLSSAMD_RUNTIME_MAX_DESCRIPTOR_SETS * 8u;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_sizes[1].descriptorCount = DLSSAMD_RUNTIME_MAX_DESCRIPTOR_SETS * DLSSAMD_RUNTIME_IMAGE_SLOTS;
    pool_sizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[2].descriptorCount = DLSSAMD_RUNTIME_MAX_DESCRIPTOR_SETS * DLSSAMD_RUNTIME_IMAGE_SLOTS;
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = DLSSAMD_RUNTIME_MAX_DESCRIPTOR_SETS;
    pool_info.poolSizeCount = 3;
    pool_info.pPoolSizes = pool_sizes;
    result = procs->create_descriptor_pool(device->device, &pool_info, NULL, &descriptor_pool);
    if (result != VK_SUCCESS) {
        dlssamd_debug("translated runtime descriptor pool failed for %s: %d", function->name, result);
        goto fail;
    }
    dlssamd_debug("translated runtime descriptor pool ready for %s", function->name);

    stage_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_info.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_info.module = shader_module;
    stage_info.pName = "main";
    if (launch_info->blockDimX == 32 && launch_info->blockDimY == 1 &&
        launch_info->blockDimZ >= 1) {
        subgroup_size_info.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        subgroup_size_info.requiredSubgroupSize = 32;
        stage_info.pNext = &subgroup_size_info;
        dlssamd_debug("translated runtime requiring subgroup size 32 for %s",
                      function->name);
    }
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage = stage_info;
    pipeline_info.layout = pipeline_layout;
    if (dlssamd_env_enabled("DLSSAMD_TRANSLATED_DISABLE_OPTIMIZATION")) {
        pipeline_info.flags |= VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        dlssamd_debug("translated runtime disabling pipeline optimization for %s",
                      function->name);
    }
    if (!segmented_replay && !scalar_segmented) {
        dlssamd_debug("translated runtime creating compute pipeline for %s", function->name);
        result = procs->create_compute_pipelines(device->device,
                                                  device->translated_pipeline_cache, 1,
                                                  &pipeline_info, NULL, &pipeline);
        if (result != VK_SUCCESS) {
            dlssamd_debug("translated runtime pipeline failed for %s: %d", function->name, result);
            goto fail;
        }
        dlssamd_debug("translated runtime compute pipeline ready for %s", function->name);
    } else {
        if (scalar_segmented) {
            segment_instruction_limit = dlssamd_segment_instruction_limit();
            segment_count = (instruction_count + segment_instruction_limit - 1u) /
                    segment_instruction_limit;
        } else {
            segment_wmma_limit = dlssamd_segment_wmma_limit();
            segment_count = (wmma_count + segment_wmma_limit - 1u) /
                    segment_wmma_limit;
        }
        if (!register_words || !segment_count ||
            (scalar_segmented ? !instruction_count : !wmma_count)) {
            dlssamd_debug("translated segmented replay metadata missing for %s: "
                          "r=%u storage=%u wmma=%u instructions=%u",
                          function->name, register_words, storage_words, wmma_count,
                          instruction_count);
            goto fail;
        }
        if (scalar_segmented)
            dlssamd_debug("translated scalar segmented replay preparing %s "
                          "segments=%u instruction_limit=%u instructions=%u "
                          "storage_words=%u shared_words=%u", function->name,
                          segment_count, segment_instruction_limit,
                          instruction_count, storage_words, shared_words);
        else
            dlssamd_debug("translated segmented replay preparing %s segments=%u "
                          "wmma_limit=%u storage_words=%u", function->name,
                          segment_count, segment_wmma_limit, storage_words);
        for (i = 0; i < segment_count; i++) {
            unsigned char *segment_spv = NULL;
            size_t segment_spv_size = 0;
            VkShaderModule segment_shader_module = VK_NULL_HANDLE;
            VkPipeline segment_pipeline = VK_NULL_HANDLE;
            uint32_t segment_register_words = 0;
            uint32_t segment_storage_words = 0;
            uint32_t segment_total_wmma_count = 0;
            uint32_t segment_instruction_count = 0;
            uint32_t segment_shared_words = 0;

            snprintf(segment_index_text, sizeof(segment_index_text), "%u", i);
            setenv("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX",
                   segment_index_text, 1);
            if (!dlssamd_compile_translated_spirv(
                        module, function->name, launch_info, surface_format,
                        scalar_segmented ? "scalar_segment" : "replay_segment",
                        &segment_spv, &segment_spv_size,
                        &segment_register_words, &segment_storage_words,
                        &segment_total_wmma_count, &segment_instruction_count,
                        &segment_shared_words) ||
                segment_register_words != register_words ||
                (storage_words && segment_storage_words != storage_words) ||
                (scalar_segmented
                    ? (segment_instruction_count != instruction_count ||
                       segment_shared_words != shared_words ||
                       segment_total_wmma_count != 0u)
                    : segment_total_wmma_count != wmma_count)) {
                dlssamd_debug("translated replay segment compilation failed for %s "
                              "segment=%u r=%u/%u storage=%u/%u wmma=%u/%u",
                              function->name, i, segment_register_words,
                              register_words, segment_storage_words, storage_words,
                              segment_total_wmma_count, wmma_count);
                free(segment_spv);
                unsetenv("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX");
                goto fail;
            }
            if (!storage_words)
                storage_words = segment_storage_words;
            shader_info.codeSize = segment_spv_size;
            shader_info.pCode = (const uint32_t *)segment_spv;
            result = procs->create_shader_module(device->device, &shader_info,
                                                 NULL, &segment_shader_module);
            free(segment_spv);
            segment_spv = NULL;
            if (result != VK_SUCCESS) {
                dlssamd_debug("translated replay segment shader module failed for %s "
                              "segment=%u: %d", function->name, i, result);
                goto fail;
            }
            stage_info.module = segment_shader_module;
            pipeline_info.stage = stage_info;
            dlssamd_debug("translated runtime creating replay segment pipeline for %s "
                          "segment=%u/%u bytes=%zu", function->name, i + 1u,
                          segment_count, segment_spv_size);
            result = procs->create_compute_pipelines(
                    device->device, device->translated_pipeline_cache, 1,
                    &pipeline_info, NULL, &segment_pipeline);
            if (result != VK_SUCCESS) {
                dlssamd_debug("translated replay segment pipeline failed for %s "
                              "segment=%u: %d", function->name, i, result);
                if (procs->destroy_shader_module)
                    procs->destroy_shader_module(device->device,
                                                 segment_shader_module, NULL);
                goto fail;
            }
            {
                DlssAmdTranslatedSegment *record = calloc(1, sizeof(*record));
                if (!record) {
                    if (procs->destroy_pipeline)
                        procs->destroy_pipeline(device->device, segment_pipeline, NULL);
                    if (procs->destroy_shader_module)
                        procs->destroy_shader_module(device->device,
                                                     segment_shader_module, NULL);
                    goto fail;
                }
                record->shader_module = segment_shader_module;
                record->pipeline = segment_pipeline;
                record->wmma_count = scalar_segmented ? 0u :
                        (i + 1u == segment_count
                            ? wmma_count - i * segment_wmma_limit
                            : segment_wmma_limit);
                if (segment_tail)
                    segment_tail->next = record;
                else
                    segments = record;
                segment_tail = record;
            }
            dlssamd_debug("translated runtime replay segment pipeline ready for %s "
                          "segment=%u/%u wmma=%u", function->name, i + 1u,
                          segment_count, segment_tail->wmma_count);
            if (cache_autosave_interval &&
                (((i + 1u) % cache_autosave_interval) == 0u ||
                 i + 1u == segment_count))
                dlssamd_save_pipeline_cache(device);
        }
        unsetenv("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX");
        stage_info.module = shader_module;
        pipeline_info.stage = stage_info;
    }

    if (split_wmma) {
        if (!register_words || !wmma_count) {
            dlssamd_debug("translated split metadata missing for %s: r=%u wmma=%u",
                          function->name, register_words, wmma_count);
            goto fail;
        }
        if (!dlssamd_compile_translated_spirv(module, function->name, launch_info,
                                              surface_format, "wmma_dispatch",
                                              &spv, &spv_size,
                                              &second_register_words,
                                              &second_storage_words,
                                              &second_wmma_count,
                                              &second_instruction_count,
                                              &second_shared_words) ||
            second_register_words != register_words ||
            second_wmma_count != wmma_count) {
            dlssamd_debug("translated WMMA dispatcher compilation failed for %s",
                          function->name);
            goto fail;
        }
        shader_info.codeSize = spv_size;
        shader_info.pCode = (const uint32_t *)spv;
        dlssamd_debug("translated runtime creating WMMA dispatcher for %s bytes=%zu",
                      function->name, spv_size);
        result = procs->create_shader_module(device->device, &shader_info, NULL,
                                             &wmma_shader_module);
        free(spv);
        spv = NULL;
        if (result != VK_SUCCESS) {
            dlssamd_debug("translated WMMA dispatcher shader module failed for %s: %d",
                          function->name, result);
            goto fail;
        }
        stage_info.module = wmma_shader_module;
        pipeline_info.stage = stage_info;
        dlssamd_debug("translated runtime creating WMMA dispatcher pipeline for %s",
                      function->name);
        result = procs->create_compute_pipelines(device->device,
                                                  device->translated_pipeline_cache, 1,
                                                  &pipeline_info, NULL, &wmma_pipeline);
        if (result != VK_SUCCESS) {
            dlssamd_debug("translated WMMA dispatcher pipeline failed for %s: %d",
                          function->name, result);
            goto fail;
        }
        dlssamd_debug("translated runtime WMMA dispatcher pipeline ready for %s",
                      function->name);
        if (cache_autosave_interval)
            dlssamd_save_pipeline_cache(device);
    }

    function->translated_shader_module = shader_module;
    function->translated_wmma_shader_module = wmma_shader_module;
    function->translated_descriptor_layout = descriptor_layout;
    function->translated_pipeline_layout = pipeline_layout;
    function->translated_pipeline = (segmented_replay || scalar_segmented)
            ? VK_NULL_HANDLE : pipeline;
    function->translated_wmma_pipeline = wmma_pipeline;
    function->translated_descriptor_pool = descriptor_pool;
    function->translated_segments = segments;
    function->translated_block[0] = launch_info->blockDimX;
    function->translated_block[1] = launch_info->blockDimY;
    function->translated_block[2] = launch_info->blockDimZ;
    function->translated_register_words = register_words;
    function->translated_register_storage_words = storage_words
            ? storage_words : register_words;
    function->translated_wmma_count = wmma_count;
    function->translated_segment_count = (segmented_replay || scalar_segmented)
            ? segment_count : 0u;
    function->translated_segment_wmma_limit = segmented_replay
            ? segment_wmma_limit : 0u;
    function->translated_segment_instruction_limit = scalar_segmented
            ? segment_instruction_limit : 0u;
    function->translated_instruction_count = instruction_count;
    function->translated_shared_words = shared_words;
    snprintf(function->translated_surface_format,
             sizeof(function->translated_surface_format), "%s", surface_format);
    snprintf(function->translated_surface_image_formats,
             sizeof(function->translated_surface_image_formats), "%s",
             surface_image_formats);
    function->translated_runtime_ready = VK_TRUE;
    function->translated_split_runtime_ready = split_wmma ? VK_TRUE : VK_FALSE;
    function->translated_scalar_segmented_runtime_ready =
            scalar_segmented ? VK_TRUE : VK_FALSE;
    function->translated_scalar_tiled_dispatch = scalar_tiled ? VK_TRUE : VK_FALSE;
    function->translated_scalar_shader_reset =
            scalar_shader_reset ? VK_TRUE : VK_FALSE;
    return 1;

fail:
    unsetenv("DLSSAMD_TRANSLATOR_REPLAY_SEGMENT_INDEX");
    while (segments) {
        DlssAmdTranslatedSegment *next = segments->next;
        if (segments->pipeline && procs->destroy_pipeline)
            procs->destroy_pipeline(device->device, segments->pipeline, NULL);
        if (segments->shader_module && procs->destroy_shader_module)
            procs->destroy_shader_module(device->device, segments->shader_module, NULL);
        free(segments);
        segments = next;
    }
    if (wmma_pipeline && procs->destroy_pipeline)
        procs->destroy_pipeline(device->device, wmma_pipeline, NULL);
    if (pipeline && procs->destroy_pipeline)
        procs->destroy_pipeline(device->device, pipeline, NULL);
    if (descriptor_pool && procs->destroy_descriptor_pool)
        procs->destroy_descriptor_pool(device->device, descriptor_pool, NULL);
    if (pipeline_layout && procs->destroy_pipeline_layout)
        procs->destroy_pipeline_layout(device->device, pipeline_layout, NULL);
    if (descriptor_layout && procs->destroy_descriptor_set_layout)
        procs->destroy_descriptor_set_layout(device->device, descriptor_layout, NULL);
    if (shader_module && procs->destroy_shader_module)
        procs->destroy_shader_module(device->device, shader_module, NULL);
    if (wmma_shader_module && procs->destroy_shader_module)
        procs->destroy_shader_module(device->device, wmma_shader_module, NULL);
    free(spv);
    return 0;
}

static uint32_t dlssamd_collect_runtime_images(
        DlssAmdDevice *device, const void *parameters, size_t parameter_size,
        DlssAmdRuntimeImage *images)
{
    size_t offset;
    uint32_t count = 0;

    if (!device || !parameters || !images)
        return 0;
    memset(images, 0, sizeof(*images) * DLSSAMD_RUNTIME_IMAGE_SLOTS);
    pthread_mutex_lock(&g_lock);
    for (offset = 0; offset + sizeof(uint64_t) <= parameter_size; offset += sizeof(uint64_t)) {
        uint64_t token;
        DlssAmdImageHandle *handle;
        uint32_t i;
        int duplicate = 0;

        memcpy(&token, (const unsigned char *)parameters + offset, sizeof(token));
        handle = dlssamd_find_image_handle(device->device, token);
        if (!handle || !handle->image_view)
            continue;
        for (i = 0; i < count; i++) {
            if (images[i].token == token) {
                duplicate = 1;
                break;
            }
        }
        if (duplicate)
            continue;
        if (count >= DLSSAMD_RUNTIME_IMAGE_SLOTS) {
            dlssamd_debug("translated runtime image table truncated at %u entries",
                          DLSSAMD_RUNTIME_IMAGE_SLOTS);
            break;
        }
        images[count].token = token;
        images[count].parameter_offset = (uint32_t)offset;
        images[count].image_view = handle->image_view;
        images[count].image = handle->image;
        images[count].sampler = handle->sampler;
        images[count].descriptor_type = handle->descriptor_type;
        images[count].format = handle->format;
        images[count].extent = handle->extent;
        images[count].subresource_range = handle->subresource_range;
        count++;
    }
    pthread_mutex_unlock(&g_lock);
    return count;
}

typedef struct DlssAmdGpuVaReference {
    uint32_t parameter_offset;
    uint64_t raw_value;
    uint64_t source_address;
    VkDeviceAddress target_address;
    VkDeviceSize byte_offset;
    VkDeviceSize byte_range;
    VkBuffer buffer;
    uint64_t d3d12_resource;
} DlssAmdGpuVaReference;

static void dlssamd_log_translated_resource_correlation(
        DlssAmdDevice *device, const DlssAmdFunction *function,
        const VkCuLaunchInfoNVX *info, const void *parameters,
        size_t parameter_size, const DlssAmdRuntimeImage *images,
        uint32_t image_count)
{
    DlssAmdGpuVaReference references[DLSSAMD_MAX_CORRELATION_REFS];
    uint32_t reference_count = 0;
    size_t offset;
    DlssAmdGpuVaMapping *mapping;
    uint32_t i;

    if (!device || !function || !info || !parameters || !parameter_size ||
            !images || !dlssamd_env_enabled("DLSSAMD_TRANSLATED_CORRELATION"))
        return;

    memset(references, 0, sizeof(references));
    pthread_mutex_lock(&g_lock);
    for (offset = 0;
         offset + sizeof(uint64_t) <= parameter_size &&
         reference_count < DLSSAMD_MAX_CORRELATION_REFS;
         offset += sizeof(uint64_t)) {
        uint64_t raw_value;

        memcpy(&raw_value, (const unsigned char *)parameters + offset,
                sizeof(raw_value));
        if (!raw_value)
            continue;
        for (mapping = device->gpu_va_mappings; mapping;
             mapping = mapping->next) {
            if (!mapping->source_address || !mapping->size ||
                    raw_value < mapping->source_address ||
                    raw_value - mapping->source_address >= mapping->size)
                continue;
            references[reference_count].parameter_offset = (uint32_t)offset;
            references[reference_count].raw_value = raw_value;
            references[reference_count].source_address = mapping->source_address;
            references[reference_count].target_address = mapping->target_address;
            references[reference_count].byte_offset =
                    raw_value - mapping->source_address;
            references[reference_count].byte_range = mapping->size;
            references[reference_count].buffer = mapping->buffer;
            references[reference_count].d3d12_resource = mapping->d3d12_resource;
            reference_count++;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);

    pthread_once(&g_log_once, dlssamd_open_log);
    if (!g_log)
        return;
    pthread_mutex_lock(&g_lock);
    fprintf(g_log,
            "{\"event\":\"translated_resource_correlation\","
            "\"function_token\":\"0x%" PRIx64 "\",\"function_name\":",
            function->token);
    dlssamd_json_string(g_log, function->name);
    fprintf(g_log, ",\"p_extras\":\"%p\",\"parameter_size\":%zu"
                   ",\"reference_count\":%u,\"gpu_va_refs\":[",
            (const void *)info->pExtras, parameter_size, reference_count);
    for (i = 0; i < reference_count; i++) {
        const DlssAmdGpuVaReference *reference = &references[i];
        if (i)
            fputc(',', g_log);
        fprintf(g_log,
                "{\"parameter_offset\":%u,\"raw_value\":\"0x%" PRIx64
                "\",\"d3d12_gpu_va\":\"0x%" PRIx64
                "\",\"vk_buffer\":\"%p\""
                ",\"vk_buffer_device_address\":\"0x%" PRIx64
                "\",\"byte_offset\":%" PRIu64
                ",\"byte_range\":%" PRIu64
                ",\"d3d12_resource\":\"0x%" PRIx64 "\"}",
                reference->parameter_offset, reference->raw_value,
                reference->source_address, (void *)(uintptr_t)reference->buffer,
                (uint64_t)reference->target_address,
                (uint64_t)reference->byte_offset,
                (uint64_t)reference->byte_range,
                reference->d3d12_resource);
    }
    fputs("],\"image_bindings\":[", g_log);
    for (i = 0; i < image_count; i++) {
        const DlssAmdRuntimeImage *image = &images[i];
        VkImageLayout layout = image->descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkAccessFlags access = image->descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                : VK_ACCESS_SHADER_READ_BIT;
        if (i)
            fputc(',', g_log);
        fprintf(g_log,
                "{\"parameter_offset\":%u,\"token\":\"0x%" PRIx64
                "\",\"vk_image_view\":\"%p\",\"vk_image\":\"%p\""
                ",\"vk_sampler\":\"%p\",\"descriptor_type\":%d"
                ",\"format\":%d,\"extent\":[%u,%u,%u]"
                ",\"subresource\":{\"aspect\":%u,\"base_mip\":%u"
                ",\"level_count\":%u,\"base_layer\":%u,\"layer_count\":%u}"
                ",\"vk_layout\":%d,\"vk_access\":%u,\"d3d12_state\":null}",
                image->parameter_offset, image->token,
                (void *)(uintptr_t)image->image_view,
                (void *)(uintptr_t)image->image,
                (void *)(uintptr_t)image->sampler, image->descriptor_type,
                image->format, image->extent.width, image->extent.height,
                image->extent.depth, image->subresource_range.aspectMask,
                image->subresource_range.baseMipLevel,
                image->subresource_range.levelCount,
                image->subresource_range.baseArrayLayer,
                image->subresource_range.layerCount, layout, access);
    }
    fprintf(g_log, "],\"readback_policy\":{\"input_before\":%d,"
                   "\"input_after\":%d,\"output_after\":%d}}\n",
            dlssamd_env_enabled("DLSSAMD_RUNTIME_INPUT_READBACK_BEFORE"),
            dlssamd_env_enabled("DLSSAMD_RUNTIME_INPUT_READBACK"),
            dlssamd_env_enabled("DLSSAMD_RUNTIME_OUTPUT_READBACK"));
    fflush(g_log);
    pthread_mutex_unlock(&g_lock);
}

static const char *dlssamd_surface_format_for_images(
        const DlssAmdRuntimeImage *images, uint32_t image_count)
{
    const char *override = getenv("DLSSAMD_SURFACE_FORMAT");
    int saw_storage = 0;
    int saw_float = 0;
    int saw_non_float = 0;
    uint32_t i;

    if (override && (!strcmp(override, "uint") || !strcmp(override, "float")))
        return override;
    for (i = 0; i < image_count; i++) {
        if (images[i].descriptor_type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            continue;
        saw_storage = 1;
        switch (images[i].format) {
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            saw_float = 1;
            break;
        default:
            saw_non_float = 1;
            break;
        }
    }
    if (saw_storage && saw_float && !saw_non_float)
        return "float";
    return "uint";
}

static const char *dlssamd_glsl_surface_image_format(VkFormat format,
        const char *surface_format)
{
    switch (format) {
    case VK_FORMAT_R16_SFLOAT:
        return "r16f";
    case VK_FORMAT_R16G16_SFLOAT:
        return "rg16f";
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return "rgba16f";
    case VK_FORMAT_R32_SFLOAT:
        return "r32f";
    case VK_FORMAT_R32G32_SFLOAT:
        return "rg32f";
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return "rgba32f";
    case VK_FORMAT_R8_UINT:
        return "r8ui";
    case VK_FORMAT_R8G8_UINT:
        return "rg8ui";
    case VK_FORMAT_R8G8B8A8_UINT:
        return "rgba8ui";
    case VK_FORMAT_R16_UINT:
        return "r16ui";
    case VK_FORMAT_R16G16_UINT:
        return "rg16ui";
    case VK_FORMAT_R16G16B16A16_UINT:
        return "rgba16ui";
    case VK_FORMAT_R32_UINT:
        return "r32ui";
    case VK_FORMAT_R32G32_UINT:
        return "rg32ui";
    case VK_FORMAT_R32G32B32A32_UINT:
        return "rgba32ui";
    default:
        return !strcmp(surface_format, "float") ? "rgba32f" : "rgba32ui";
    }
}

static void dlssamd_set_surface_image_formats(
        const DlssAmdRuntimeImage *images, uint32_t image_count,
        const char *surface_format)
{
    char formats[DLSSAMD_RUNTIME_SURFACE_FORMAT_TEXT_BYTES];
    size_t used = 0;
    uint32_t i;

    if (!images || !image_count || !surface_format) {
        unsetenv("DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS");
        return;
    }
    formats[0] = '\0';
    for (i = 0; i < image_count && i < DLSSAMD_RUNTIME_IMAGE_SLOTS; i++) {
        const char *format = dlssamd_glsl_surface_image_format(
                images[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                    ? images[i].format : VK_FORMAT_UNDEFINED,
                surface_format);
        int written = snprintf(formats + used, sizeof(formats) - used,
                               "%s%s", i ? "," : "", format);
        if (written < 0 || (size_t)written >= sizeof(formats) - used) {
            unsetenv("DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS");
            return;
        }
        used += (size_t)written;
    }
    setenv("DLSSAMD_TRANSLATED_SURFACE_IMAGE_FORMATS", formats, 1);
    dlssamd_debug("translated runtime surface image formats=%s", formats);
}

static int dlssamd_dispatch_translated(
        DlssAmdDevice *device, DlssAmdFunction *function,
        VkCommandBuffer command_buffer, const VkCuLaunchInfoNVX *info)
{
    DlssAmdImageCopyProcs *procs;
    const void *parameter_buffer;
    uint32_t parameter_size;
    DlssAmdRuntimeBuffer *parameters;
    DlssAmdRuntimeBuffer *dummy_output;
    DlssAmdRuntimeBuffer *address_map;
    DlssAmdRuntimeBuffer *wmma_state = NULL;
    DlssAmdRuntimeBuffer *register_state = NULL;
    DlssAmdRuntimeBuffer *shared_state = NULL;
    DlssAmdRuntimeBuffer *image_table;
    DlssAmdRuntimeImage images[DLSSAMD_RUNTIME_IMAGE_SLOTS];
    uint64_t image_tokens[DLSSAMD_RUNTIME_IMAGE_SLOTS] = { 0 };
    uint32_t image_count;
    const char *surface_format;
    VkDescriptorSetAllocateInfo allocate_info = { 0 };
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    VkDescriptorBufferInfo parameter_info = { 0 };
    VkDescriptorBufferInfo output_info = { 0 };
    VkDescriptorBufferInfo wmma_state_info = { 0 };
    VkDescriptorBufferInfo register_info = { 0 };
    VkDescriptorBufferInfo shared_info = { 0 };
    VkDescriptorBufferInfo image_table_info = { 0 };
    VkDescriptorBufferInfo address_map_info = { 0 };
    VkImageMemoryBarrier before_images[DLSSAMD_RUNTIME_IMAGE_SLOTS] = { 0 };
    VkImageMemoryBarrier after_images[DLSSAMD_RUNTIME_IMAGE_SLOTS] = { 0 };
    VkDescriptorImageInfo sampled_infos[DLSSAMD_RUNTIME_IMAGE_SLOTS] = { 0 };
    VkDescriptorImageInfo storage_infos[DLSSAMD_RUNTIME_IMAGE_SLOTS] = { 0 };
    VkWriteDescriptorSet writes[DLSSAMD_RUNTIME_LAST_BINDING + 1u] = { 0 };
    VkMemoryBarrier before = { 0 };
    VkMemoryBarrier between = { 0 };
    VkMemoryBarrier after = { 0 };
    uint32_t write_count = 0;
    uint32_t *wmma_state_data = NULL;
    uint64_t invocation_count;
    uint64_t workgroup_count;
    uint64_t state_words64;
    size_t state_words;
    size_t state_bytes;
    size_t register_bytes;
    size_t shared_bytes;
    int split_wmma;
    int segmented_replay;
    int scalar_segmented;
    int scalar_tiled;
    int scalar_shader_reset;
    int replay_register_storage;
    uint32_t dispatch_grid_x;
    uint32_t dispatch_grid_y;
    uint32_t dispatch_grid_z;
    uint32_t scalar_max_tiles;
    uint32_t scalar_epoch = 0;
    uint32_t image_barrier_count = 0;
    uint64_t stats_start_ns = dlssamd_monotonic_ns();
    uint64_t runtime_dispatch_count = 0;
    uint64_t stats_end_ns;
    uint32_t scalar_tile_count = 0;

    if (!device || !function || !command_buffer || !info) {
        dlssamd_debug("translated runtime missing launch object");
        return 0;
    }
    if (!dlssamd_get_launch_buffer(info, &parameter_buffer, &parameter_size) ||
        !parameter_size) {
        dlssamd_debug("translated runtime missing parameter buffer");
        return 0;
    }
    if (!info->gridDimX || !info->gridDimY || !info->gridDimZ)
        return 0;

    image_count = dlssamd_collect_runtime_images(device, parameter_buffer, parameter_size, images);
    dlssamd_log_translated_resource_correlation(
            device, function, info, parameter_buffer, parameter_size,
            images, image_count);
    surface_format = dlssamd_surface_format_for_images(images, image_count);
    dlssamd_set_surface_image_formats(images, image_count, surface_format);
    for (uint32_t i = 0; i < image_count; i++) {
        dlssamd_debug("translated runtime image[%u] function=%s param_offset=%u "
                      "token=0x%" PRIx64 " view=%p image=%p sampler=%p "
                      "descriptor=%d format=%d extent=%ux%ux%u aspect=0x%x",
                      i, function->name, images[i].parameter_offset,
                      images[i].token, (void *)(uintptr_t)images[i].image_view,
                      (void *)(uintptr_t)images[i].image,
                      (void *)(uintptr_t)images[i].sampler,
                      images[i].descriptor_type, images[i].format,
                      images[i].extent.width, images[i].extent.height,
                      images[i].extent.depth,
                      images[i].subresource_range.aspectMask);
    }
    for (uint32_t i = 0; i < image_count; i++) {
        VkImageLayout layout;
        VkAccessFlags shader_access;
        int duplicate = 0;

        if (!images[i].image || !images[i].subresource_range.aspectMask ||
            !images[i].subresource_range.levelCount ||
            !images[i].subresource_range.layerCount)
            continue;
        for (uint32_t j = 0; j < image_barrier_count; j++) {
            const VkImageMemoryBarrier *existing = &before_images[j];
            const VkImageSubresourceRange *a = &existing->subresourceRange;
            const VkImageSubresourceRange *b = &images[i].subresource_range;
            if (existing->image == images[i].image &&
                a->aspectMask == b->aspectMask &&
                a->baseMipLevel == b->baseMipLevel &&
                a->levelCount == b->levelCount &&
                a->baseArrayLayer == b->baseArrayLayer &&
                a->layerCount == b->layerCount) {
                duplicate = 1;
                break;
            }
        }
        if (duplicate || image_barrier_count >= DLSSAMD_RUNTIME_IMAGE_SLOTS)
            continue;
        layout = images[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                ? VK_IMAGE_LAYOUT_GENERAL
                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        shader_access = images[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                : VK_ACCESS_SHADER_READ_BIT;
        before_images[image_barrier_count].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        before_images[image_barrier_count].srcAccessMask =
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        before_images[image_barrier_count].dstAccessMask = shader_access;
        before_images[image_barrier_count].oldLayout = layout;
        before_images[image_barrier_count].newLayout = layout;
        before_images[image_barrier_count].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        before_images[image_barrier_count].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        before_images[image_barrier_count].image = images[i].image;
        before_images[image_barrier_count].subresourceRange = images[i].subresource_range;
        after_images[image_barrier_count].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        after_images[image_barrier_count].srcAccessMask = shader_access;
        after_images[image_barrier_count].dstAccessMask =
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        after_images[image_barrier_count].oldLayout = layout;
        after_images[image_barrier_count].newLayout = layout;
        after_images[image_barrier_count].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        after_images[image_barrier_count].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        after_images[image_barrier_count].image = images[i].image;
        after_images[image_barrier_count].subresourceRange = images[i].subresource_range;
        image_barrier_count++;
    }
    if (image_barrier_count)
        dlssamd_debug("translated runtime image barriers=%u", image_barrier_count);
    dlssamd_debug("translated runtime image_count=%u surface_format=%s",
                  image_count, surface_format);
    if (!dlssamd_prepare_translated(device, function, info, surface_format,
                                    image_count)) {
        dlssamd_debug("translated runtime pipeline unavailable for %s", function->name);
        return 0;
    }
    split_wmma = function->translated_split_runtime_ready;
    segmented_replay = split_wmma && function->translated_segment_count != 0u;
    scalar_segmented = function->translated_scalar_segmented_runtime_ready;
    scalar_tiled = scalar_segmented && function->translated_scalar_tiled_dispatch;
    scalar_shader_reset = scalar_tiled && dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SCALAR_SHADER_RESET");
    if (scalar_tiled && dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SCALAR_SKIP")) {
        dlssamd_debug("translated scalar output skip enabled for %s",
                      function->name);
        return 1;
    }
    if (scalar_tiled && dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SCALAR_FIRST_FRAME_ONLY")) {
        if (function->translated_scalar_dispatches++) {
            dlssamd_debug("translated scalar first-frame-only skipping %s",
                          function->name);
            return 1;
        }
    }
    replay_register_storage = (split_wmma &&
            dlssamd_replay_register_storage_for(function->name)) ||
            scalar_segmented;
    dispatch_grid_x = info->gridDimX;
    dispatch_grid_y = info->gridDimY;
    dispatch_grid_z = info->gridDimZ;
    scalar_max_tiles = (uint32_t)dlssamd_env_limit(
            "DLSSAMD_TRANSLATED_SCALAR_MAX_TILES", 0);
    if (scalar_tiled) {
        dispatch_grid_x = dlssamd_scalar_tile_dimension(
                "DLSSAMD_TRANSLATED_SCALAR_TILE_X", 8u, 64u);
        dispatch_grid_y = dlssamd_scalar_tile_dimension(
                "DLSSAMD_TRANSLATED_SCALAR_TILE_Y", 4u, 64u);
        dispatch_grid_z = dlssamd_scalar_tile_dimension(
                "DLSSAMD_TRANSLATED_SCALAR_TILE_Z", 1u, 64u);
        if (dispatch_grid_x > info->gridDimX)
            dispatch_grid_x = info->gridDimX;
        if (dispatch_grid_y > info->gridDimY)
            dispatch_grid_y = info->gridDimY;
        if (dispatch_grid_z > info->gridDimZ)
            dispatch_grid_z = info->gridDimZ;
        if (!dispatch_grid_x || !dispatch_grid_y || !dispatch_grid_z) {
            dlssamd_debug("translated scalar tiled dispatch dimensions are invalid for %s",
                          function->name);
            return 0;
        }
    }
    if (dlssamd_env_enabled("DLSSAMD_TRANSLATED_PIPELINE_ONLY")) {
        dlssamd_debug("translated runtime pipeline-only mode skipping dispatch for %s",
                      function->name);
        return 1;
    }

    parameters = dlssamd_create_runtime_buffer(device, parameter_buffer, parameter_size);
    dummy_output = dlssamd_get_runtime_dummy_output(device);
    address_map = dlssamd_create_runtime_address_map(device);
    if (!parameters || !dummy_output || !address_map) {
        dlssamd_debug("translated runtime buffer allocation failed for %s", function->name);
        return 0;
    }

    if (split_wmma || scalar_segmented) {
        invocation_count = (uint64_t)dispatch_grid_x * info->blockDimX;
        invocation_count *= (uint64_t)dispatch_grid_y * info->blockDimY;
        invocation_count *= (uint64_t)dispatch_grid_z * info->blockDimZ;
        state_words64 = split_wmma
                ? DLSSAMD_WMMA_STATE_RESULT_BASE +
                        (uint64_t)function->translated_wmma_count * 4u
                : scalar_shader_reset ? 3u : 2u;
        if ((split_wmma && !function->translated_wmma_count) ||
            state_words64 > (uint64_t)SIZE_MAX) {
            dlssamd_debug("translated split state size overflow for %s invocations=%" PRIu64
                          " wmma=%u scalar=%d", function->name, invocation_count,
                          function->translated_wmma_count, scalar_segmented);
            return 0;
        }
        state_words = (size_t)state_words64;
        if (invocation_count > SIZE_MAX / state_words ||
            invocation_count * state_words > SIZE_MAX / sizeof(uint32_t)) {
            dlssamd_debug("translated split state byte size overflow for %s "
                          "invocations=%" PRIu64 " words=%zu", function->name,
                          invocation_count, state_words);
            return 0;
        }
        state_bytes = (size_t)(invocation_count * state_words) * sizeof(uint32_t);
        wmma_state_data = calloc(1, state_bytes);
        if (!wmma_state_data) {
            dlssamd_debug("translated split state allocation failed for %s bytes=%zu",
                          function->name, state_bytes);
            return 0;
        }
        if (split_wmma) {
            for (uint64_t invocation = 0; invocation < invocation_count; invocation++)
                wmma_state_data[invocation * state_words + 1u] = UINT32_MAX;
        }
        wmma_state = dlssamd_create_runtime_buffer(device, wmma_state_data, state_bytes);
        free(wmma_state_data);
        wmma_state_data = NULL;
        if (!wmma_state) {
            dlssamd_debug("translated split state buffer allocation failed for %s "
                          "state_bytes=%zu", function->name, state_bytes);
            return 0;
        }
        if (replay_register_storage) {
            size_t register_storage_words = function->translated_register_storage_words
                    ? function->translated_register_storage_words
                    : function->translated_register_words;
            if (!register_storage_words ||
                invocation_count > SIZE_MAX / register_storage_words ||
                invocation_count * register_storage_words >
                    SIZE_MAX / sizeof(uint32_t)) {
                dlssamd_debug("translated replay register state size overflow for %s",
                              function->name);
                return 0;
            }
            register_bytes = (size_t)(invocation_count *
                                      register_storage_words) *
                    sizeof(uint32_t);
            register_state = dlssamd_create_runtime_buffer(device, NULL, register_bytes);
            if (!register_state) {
                dlssamd_debug("translated replay register state allocation failed for %s "
                              "bytes=%zu", function->name, register_bytes);
                return 0;
            }
                dlssamd_debug("translated replay register state ready for %s words=%u bytes=%zu",
                          function->name, (unsigned int)register_storage_words,
                          register_bytes);
        }
        if (scalar_segmented && function->translated_shared_words) {
            workgroup_count = (uint64_t)dispatch_grid_x *
                    dispatch_grid_y * dispatch_grid_z;
            if (workgroup_count > SIZE_MAX / function->translated_shared_words ||
                workgroup_count * function->translated_shared_words >
                    SIZE_MAX / sizeof(uint32_t)) {
                dlssamd_debug("translated scalar shared state size overflow for %s",
                              function->name);
                return 0;
            }
            shared_bytes = (size_t)(workgroup_count * function->translated_shared_words) *
                    sizeof(uint32_t);
            shared_state = dlssamd_create_runtime_buffer(device, NULL, shared_bytes);
            if (!shared_state) {
                dlssamd_debug("translated scalar shared state allocation failed for %s "
                              "bytes=%zu", function->name, shared_bytes);
                return 0;
            }
            dlssamd_debug("translated scalar shared state ready for %s workgroups=%" PRIu64
                          " words=%u bytes=%zu", function->name, workgroup_count,
                          function->translated_shared_words, shared_bytes);
        }
        if (split_wmma)
            dlssamd_debug("translated split state ready for %s invocations=%" PRIu64
                          " state_words=%zu state_bytes=%zu rounds=%u",
                          function->name, invocation_count, state_words, state_bytes,
                          function->translated_wmma_count + 1u);
        else
            dlssamd_debug("translated scalar segment state ready for %s invocations=%" PRIu64
                          " state_words=%zu state_bytes=%zu segments=%u",
                          function->name, invocation_count, state_words, state_bytes,
                          function->translated_segment_count);
    }

    for (uint32_t i = 0; i < image_count; i++)
        image_tokens[i] = images[i].token;
    image_table = dlssamd_create_runtime_buffer(device, image_tokens, sizeof(image_tokens));
    if (!image_table) {
        dlssamd_debug("translated runtime image-table allocation failed for %s", function->name);
        return 0;
    }

    procs = &device->image_copy_procs;
    allocate_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = function->translated_descriptor_pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &function->translated_descriptor_layout;
    if (procs->allocate_descriptor_sets(device->device, &allocate_info, &descriptor_set) != VK_SUCCESS)
        return 0;

    parameter_info.buffer = parameters->buffer;
    parameter_info.offset = 0;
    parameter_info.range = parameter_size;
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = 0;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[write_count++].pBufferInfo = &parameter_info;

    output_info.buffer = dummy_output->buffer;
    output_info.offset = 0;
    output_info.range = dummy_output->size;
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = 1;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[write_count++].pBufferInfo = &output_info;

    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = DLSSAMD_RUNTIME_CONTROL_BINDING;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    register_info.buffer = replay_register_storage ? register_state->buffer : output_info.buffer;
    register_info.offset = 0;
    register_info.range = replay_register_storage ? register_state->size : output_info.range;
    writes[write_count++].pBufferInfo = replay_register_storage ? &register_info : &output_info;

    /* Large WMMA kernels may opt into an SSBO-backed PTX register file to
     * keep RADV's pipeline compiler from expanding thousands of private
     * register variables.  Loop-stage replay binds the dispatch-sized file;
     * other modes retain the bounded dummy binding. */
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = DLSSAMD_RUNTIME_REGISTER_BINDING;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wmma_state_info.buffer = (split_wmma || scalar_segmented)
            ? wmma_state->buffer : dummy_output->buffer;
    wmma_state_info.offset = 0;
    wmma_state_info.range = (split_wmma || scalar_segmented)
            ? wmma_state->size : output_info.range;
    writes[write_count++].pBufferInfo = (split_wmma || scalar_segmented)
            ? &wmma_state_info : &output_info;

    shared_info.buffer = scalar_segmented && shared_state
            ? shared_state->buffer : dummy_output->buffer;
    shared_info.offset = 0;
    shared_info.range = scalar_segmented && shared_state
            ? shared_state->size : output_info.range;
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = DLSSAMD_RUNTIME_SHARED_BINDING;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[write_count++].pBufferInfo = &shared_info;

    /* Binding two is a zero-filled placeholder until module-level constant
     * data is plumbed through the runtime protocol.  It is harmless for
     * shaders that do not access constant memory and makes descriptor
     * validation deterministic for the prototype. */
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = DLSSAMD_RUNTIME_CONSTANT_BINDING;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[write_count++].pBufferInfo = &output_info;

    image_table_info.buffer = image_table->buffer;
    image_table_info.offset = 0;
    image_table_info.range = image_table->size;
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = DLSSAMD_RUNTIME_IMAGE_TABLE_BINDING;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[write_count++].pBufferInfo = &image_table_info;

    address_map_info.buffer = address_map->buffer;
    address_map_info.offset = 0;
    address_map_info.range = address_map->size;
    writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[write_count].dstSet = descriptor_set;
    writes[write_count].dstBinding = DLSSAMD_RUNTIME_ADDRESS_MAP_BINDING;
    writes[write_count].descriptorCount = 1;
    writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[write_count++].pBufferInfo = &address_map_info;

    for (uint32_t i = 0; i < image_count; i++) {
        if (images[i].sampler) {
            sampled_infos[i].sampler = images[i].sampler;
            sampled_infos[i].imageView = images[i].image_view;
            sampled_infos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[write_count].dstSet = descriptor_set;
            writes[write_count].dstBinding = DLSSAMD_RUNTIME_TEXTURE_BINDING_BASE + i;
            writes[write_count].descriptorCount = 1;
            writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[write_count++].pImageInfo = &sampled_infos[i];
        }
        if (images[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            storage_infos[i].imageView = images[i].image_view;
            storage_infos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[write_count].dstSet = descriptor_set;
            writes[write_count].dstBinding = DLSSAMD_RUNTIME_SURFACE_BINDING_BASE + i;
            writes[write_count].descriptorCount = 1;
            writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[write_count++].pImageInfo = &storage_infos[i];
        }
    }
    procs->update_descriptor_sets(device->device, write_count, writes, 0, NULL);

    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    between.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    procs->cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &before,
                                0, NULL, image_barrier_count, before_images);
    if (strstr(function->name, "hiluma_engine_input"))
        dlssamd_schedule_output_readback(
                device, command_buffer, images, image_count, procs,
                function->name, "DLSSAMD_RUNTIME_INPUT_READBACK_BEFORE",
                "DLSSAMD_RUNTIME_INPUT_READBACK_BEFORE_LIMIT",
                "DLSSAMD_RUNTIME_INPUT_READBACK_BEFORE_PATH",
                "DLSSAMD_RUNTIME_INPUT_READBACK_FORMAT",
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_FALSE);
    if (!split_wmma && !scalar_segmented) {
        procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                 function->translated_pipeline);
        procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        function->translated_pipeline_layout, 0, 1,
                                        &descriptor_set, 0, NULL);
        dlssamd_debug("translated runtime dispatching %s grid=%u,%u,%u",
                      function->name, info->gridDimX, info->gridDimY, info->gridDimZ);
        procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY, info->gridDimZ);
        runtime_dispatch_count++;
    } else if (segmented_replay) {
        DlssAmdTranslatedSegment *segment = function->translated_segments;
        uint32_t segment_index = 0;
        dlssamd_debug("translated segmented dispatching %s segments=%u rounds=%u",
                      function->name, function->translated_segment_count,
                      function->translated_wmma_count + 1u);
        while (segment) {
            for (uint32_t operation = 0; operation < segment->wmma_count; operation++) {
                procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         segment->pipeline);
                procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                function->translated_pipeline_layout, 0, 1,
                                                &descriptor_set, 0, NULL);
                procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY,
                                    info->gridDimZ);
                runtime_dispatch_count++;
                procs->cmd_pipeline_barrier(command_buffer,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                            &between, 0, NULL, 0, NULL);
                procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         function->translated_wmma_pipeline);
                procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                function->translated_pipeline_layout, 0, 1,
                                                &descriptor_set, 0, NULL);
                procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY,
                                    info->gridDimZ);
                runtime_dispatch_count++;
                procs->cmd_pipeline_barrier(command_buffer,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                            &between, 0, NULL, 0, NULL);
            }
            /* One final scalar pass advances the register checkpoint past
             * the segment's last WMMA without asking the matrix dispatcher
             * to consume a nonexistent operation. */
            procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     segment->pipeline);
            procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            function->translated_pipeline_layout, 0, 1,
                                            &descriptor_set, 0, NULL);
            procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY,
                                info->gridDimZ);
            runtime_dispatch_count++;
            procs->cmd_pipeline_barrier(command_buffer,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                        &between, 0, NULL, 0, NULL);
            dlssamd_debug("translated replay segment dispatched %s segment=%u wmma=%u",
                          function->name, segment_index++, segment->wmma_count);
            segment = segment->next;
        }
    } else if (scalar_segmented) {
        if (scalar_tiled) {
            VkMemoryBarrier reset_before = { 0 };
            VkMemoryBarrier reset_after = { 0 };
            uint32_t tile_count = 0;

            if (!procs->cmd_push_constants ||
                (!scalar_shader_reset && !procs->cmd_fill_buffer)) {
                dlssamd_debug("translated scalar tiled dispatch missing Vulkan reset/push procedures for %s",
                              function->name);
                return 0;
            }
            reset_before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            reset_before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT |
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            reset_before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            reset_after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            reset_after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            reset_after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                    VK_ACCESS_SHADER_WRITE_BIT;
            dlssamd_debug("translated scalar tiled dispatching %s tile=%u,%u,%u full_grid=%u,%u,%u segments=%u",
                          function->name, dispatch_grid_x, dispatch_grid_y,
                          dispatch_grid_z, info->gridDimX, info->gridDimY,
                          info->gridDimZ, function->translated_segment_count);
            if (scalar_shader_reset)
                scalar_epoch = dlssamd_next_scalar_epoch();
            for (uint32_t base_z = 0; base_z < info->gridDimZ &&
                 (!scalar_max_tiles || tile_count < scalar_max_tiles);
                 base_z += dispatch_grid_z) {
                uint32_t tile_grid_z = info->gridDimZ - base_z;
                if (tile_grid_z > dispatch_grid_z)
                    tile_grid_z = dispatch_grid_z;
                for (uint32_t base_y = 0; base_y < info->gridDimY &&
                     (!scalar_max_tiles || tile_count < scalar_max_tiles);
                     base_y += dispatch_grid_y) {
                    uint32_t tile_grid_y = info->gridDimY - base_y;
                    if (tile_grid_y > dispatch_grid_y)
                        tile_grid_y = dispatch_grid_y;
                    for (uint32_t base_x = 0; base_x < info->gridDimX &&
                         (!scalar_max_tiles || tile_count < scalar_max_tiles);
                         base_x += dispatch_grid_x) {
                        uint32_t tile_grid_x = info->gridDimX - base_x;
                        uint32_t push_data[8] = {
                            base_x, base_y, base_z,
                            scalar_shader_reset
                                    ? scalar_epoch + tile_count + 1u : 0u,
                            info->gridDimX, info->gridDimY, info->gridDimZ, 0u,
                        };
                        DlssAmdTranslatedSegment *segment;
                        uint32_t segment_index = 0;

                        if (tile_grid_x > dispatch_grid_x)
                            tile_grid_x = dispatch_grid_x;
                        if (!scalar_shader_reset) {
                            procs->cmd_pipeline_barrier(
                                    command_buffer,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                    &reset_before, 0, NULL, 0, NULL);
                            procs->cmd_fill_buffer(command_buffer,
                                    wmma_state->buffer, 0, wmma_state->size, 0u);
                            if (register_state)
                                procs->cmd_fill_buffer(command_buffer,
                                        register_state->buffer, 0,
                                        register_state->size, 0u);
                            if (shared_state)
                                procs->cmd_fill_buffer(command_buffer,
                                        shared_state->buffer, 0,
                                        shared_state->size, 0u);
                            procs->cmd_pipeline_barrier(
                                    command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                    &reset_after, 0, NULL, 0, NULL);
                        }
                        procs->cmd_push_constants(
                                command_buffer, function->translated_pipeline_layout,
                                VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                DLSSAMD_RUNTIME_DISPATCH_PUSH_CONSTANT_BYTES,
                                push_data);
                        segment = function->translated_segments;
                        while (segment) {
                            procs->cmd_bind_pipeline(
                                    command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    segment->pipeline);
                            procs->cmd_bind_descriptor_sets(
                                    command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    function->translated_pipeline_layout, 0, 1,
                                    &descriptor_set, 0, NULL);
                            procs->cmd_dispatch(command_buffer, tile_grid_x,
                                                tile_grid_y, tile_grid_z);
                            runtime_dispatch_count++;
                            procs->cmd_pipeline_barrier(
                                    command_buffer,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                    &between, 0, NULL, 0, NULL);
                            dlssamd_debug(
                                    "translated scalar replay tile segment dispatched %s tile=%u,%u,%u segment=%u",
                                    function->name, base_x, base_y, base_z,
                                    segment_index++);
                            segment = segment->next;
                        }
                        tile_count++;
                    }
                }
            }
            scalar_tile_count = tile_count;
            dlssamd_debug("translated scalar tiled dispatch complete %s tiles=%u%s",
                          function->name, tile_count,
                          scalar_max_tiles ? " (bounded)" : "");
        } else {
            DlssAmdTranslatedSegment *segment = function->translated_segments;
            uint32_t segment_index = 0;
            dlssamd_debug("translated scalar segmented dispatching %s segments=%u",
                          function->name, function->translated_segment_count);
            while (segment) {
                procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                         segment->pipeline);
                procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                function->translated_pipeline_layout, 0, 1,
                                                &descriptor_set, 0, NULL);
                procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY,
                                    info->gridDimZ);
                runtime_dispatch_count++;
                procs->cmd_pipeline_barrier(command_buffer,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                            &between, 0, NULL, 0, NULL);
                dlssamd_debug("translated scalar replay segment dispatched %s segment=%u",
                              function->name, segment_index++);
                segment = segment->next;
            }
        }
    } else {
        dlssamd_debug("translated split dispatching %s grid=%u,%u,%u rounds=%u",
                      function->name, info->gridDimX, info->gridDimY, info->gridDimZ,
                      function->translated_wmma_count + 1u);
        for (uint32_t round = 0; round <= function->translated_wmma_count; round++) {
            procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     function->translated_pipeline);
            procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            function->translated_pipeline_layout, 0, 1,
                                            &descriptor_set, 0, NULL);
            procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY,
                                info->gridDimZ);
            runtime_dispatch_count++;
            procs->cmd_pipeline_barrier(command_buffer,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                        &between, 0, NULL, 0, NULL);
            procs->cmd_bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                     function->translated_wmma_pipeline);
            procs->cmd_bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                            function->translated_pipeline_layout, 0, 1,
                                            &descriptor_set, 0, NULL);
            procs->cmd_dispatch(command_buffer, info->gridDimX, info->gridDimY,
                                info->gridDimZ);
            if (round != function->translated_wmma_count) {
                procs->cmd_pipeline_barrier(command_buffer,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                            &between, 0, NULL, 0, NULL);
            }
        }
    }
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    procs->cmd_pipeline_barrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &after,
                                0, NULL, image_barrier_count, after_images);
    if (strstr(function->name, "hiluma_engine_output") ||
            strstr(function->name, "cuda_copy_exposure_kernel"))
        dlssamd_schedule_output_readback(device, command_buffer, images,
                                         image_count, procs, function->name,
                                         "DLSSAMD_RUNTIME_OUTPUT_READBACK",
                                         "DLSSAMD_RUNTIME_OUTPUT_READBACK_LIMIT",
                                         "DLSSAMD_RUNTIME_OUTPUT_READBACK_PATH",
                                         "DLSSAMD_RUNTIME_OUTPUT_READBACK_FORMAT",
                                         VK_IMAGE_LAYOUT_GENERAL, VK_TRUE);
    if (strstr(function->name, "hiluma_engine_input"))
        dlssamd_schedule_output_readback(device, command_buffer, images,
                                         image_count, procs, function->name,
                                         "DLSSAMD_RUNTIME_INPUT_READBACK",
                                         "DLSSAMD_RUNTIME_INPUT_READBACK_LIMIT",
                                         "DLSSAMD_RUNTIME_INPUT_READBACK_PATH",
                                         "DLSSAMD_RUNTIME_INPUT_READBACK_FORMAT",
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_FALSE);
    if (strstr(function->name, "hiluma_engine_output") ||
            !strcmp(function->name, "dltss_pwin_enc0_layer") ||
            strstr(function->name, "hiluma_engine_input"))
        dlssamd_schedule_global_readbacks(device, command_buffer,
                                          parameter_buffer, parameter_size,
                                          procs, function->name);
    stats_end_ns = dlssamd_monotonic_ns();
    dlssamd_write_runtime_stats(
            function->name, info,
            scalar_tiled ? "scalar_tiled" :
            scalar_segmented ? "scalar_segmented" :
            split_wmma ? "wmma_split" : "direct",
            surface_format, image_count,
            scalar_tiled ? dispatch_grid_x : info->gridDimX,
            scalar_tiled ? dispatch_grid_y : info->gridDimY,
            scalar_tiled ? dispatch_grid_z : info->gridDimZ,
            scalar_tiled ? scalar_tile_count : runtime_dispatch_count ? 1u : 0u,
            function->translated_segment_count
                    ? function->translated_segment_count : 1u,
            runtime_dispatch_count,
            stats_end_ns >= stats_start_ns
                    ? stats_end_ns - stats_start_ns : 0u);
    dlssamd_debug("translated runtime dispatch recorded for %s", function->name);
    return 1;
}

static void dlssamd_destroy_translated_resources(
        DlssAmdDevice *device, VkShaderModule shader_module,
        VkShaderModule wmma_shader_module,
        VkDescriptorSetLayout descriptor_layout,
        VkPipelineLayout pipeline_layout, VkPipeline pipeline,
        VkPipeline wmma_pipeline, VkDescriptorPool descriptor_pool,
        DlssAmdTranslatedSegment *segments)
{
    PFN_vkDestroyPipeline destroy_pipeline;
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool;
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout;
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout;
    PFN_vkDestroyShaderModule destroy_shader_module;
    if (!device || !device->next_gdpa)
        return;
    destroy_pipeline = (PFN_vkDestroyPipeline)
            device->next_gdpa(device->device, "vkDestroyPipeline");
    destroy_descriptor_pool = (PFN_vkDestroyDescriptorPool)
            device->next_gdpa(device->device, "vkDestroyDescriptorPool");
    destroy_pipeline_layout = (PFN_vkDestroyPipelineLayout)
            device->next_gdpa(device->device, "vkDestroyPipelineLayout");
    destroy_descriptor_set_layout = (PFN_vkDestroyDescriptorSetLayout)
            device->next_gdpa(device->device, "vkDestroyDescriptorSetLayout");
    destroy_shader_module = (PFN_vkDestroyShaderModule)
            device->next_gdpa(device->device, "vkDestroyShaderModule");
    if (destroy_pipeline && pipeline)
        destroy_pipeline(device->device, pipeline, NULL);
    if (destroy_pipeline && wmma_pipeline)
        destroy_pipeline(device->device, wmma_pipeline, NULL);
    if (destroy_descriptor_pool && descriptor_pool)
        destroy_descriptor_pool(device->device, descriptor_pool, NULL);
    if (destroy_pipeline_layout && pipeline_layout)
        destroy_pipeline_layout(device->device, pipeline_layout, NULL);
    if (destroy_descriptor_set_layout && descriptor_layout)
        destroy_descriptor_set_layout(device->device, descriptor_layout, NULL);
    if (destroy_shader_module && shader_module)
        destroy_shader_module(device->device, shader_module, NULL);
    if (destroy_shader_module && wmma_shader_module)
        destroy_shader_module(device->device, wmma_shader_module, NULL);
    while (segments) {
        DlssAmdTranslatedSegment *next = segments->next;
        if (destroy_pipeline && segments->pipeline)
            destroy_pipeline(device->device, segments->pipeline, NULL);
        if (destroy_shader_module && segments->shader_module)
            destroy_shader_module(device->device,
                                  segments->shader_module, NULL);
        free(segments);
        segments = next;
    }
}

static void dlssamd_destroy_translated_function(
        DlssAmdDevice *device, DlssAmdFunction *function)
{
    DlssAmdTranslatedRetired *retired;

    if (!device || !function)
        return;
    dlssamd_destroy_translated_resources(
            device, function->translated_shader_module,
            function->translated_wmma_shader_module,
            function->translated_descriptor_layout,
            function->translated_pipeline_layout,
            function->translated_pipeline,
            function->translated_wmma_pipeline,
            function->translated_descriptor_pool,
            function->translated_segments);
    retired = function->translated_retired;
    while (retired) {
        DlssAmdTranslatedRetired *next = retired->next;
        dlssamd_destroy_translated_resources(
                device, retired->shader_module, retired->wmma_shader_module,
                retired->descriptor_layout, retired->pipeline_layout,
                retired->pipeline, retired->wmma_pipeline,
                retired->descriptor_pool, retired->segments);
        free(retired);
        retired = next;
    }
}

static VkCuModuleNVX dlssamd_module_handle(DlssAmdModule *module)
{
    return (VkCuModuleNVX)(uintptr_t)module;
}

static VkCuFunctionNVX dlssamd_function_handle(DlssAmdFunction *function)
{
    return (VkCuFunctionNVX)(uintptr_t)function;
}

static void dlssamd_add_physical_devices(
        DlssAmdInstance *instance, uint32_t count, const VkPhysicalDevice *devices)
{
    uint32_t i;
    pthread_mutex_lock(&g_lock);
    for (i = 0; i < count; i++) {
        DlssAmdPhysicalDevice *record = dlssamd_find_physical(devices[i]);
        if (record)
            continue;
        record = calloc(1, sizeof(*record));
        if (!record)
            continue;
        record->physical_device = devices[i];
        record->instance = instance;
        record->next = g_physical_devices;
        g_physical_devices = record;
    }
    pthread_mutex_unlock(&g_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(
        VkInstance instance, uint32_t *count, VkPhysicalDevice *devices)
{
    DlssAmdInstance *record;
    PFN_vkEnumeratePhysicalDevices next_function;
    VkResult result;
    uint32_t requested;

    if (!count)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_instance(instance);
    pthread_mutex_unlock(&g_lock);
    if (!record)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_function = (PFN_vkEnumeratePhysicalDevices)
            record->next_gipa(instance, "vkEnumeratePhysicalDevices");
    if (!next_function)
        return VK_ERROR_INITIALIZATION_FAILED;

    requested = *count;
    result = next_function(instance, count, devices);
    if (result == VK_SUCCESS || result == VK_INCOMPLETE) {
        if (devices)
            dlssamd_add_physical_devices(record, *count < requested ? *count : requested, devices);
        else if (*count > 0) {
            VkPhysicalDevice *temporary = calloc(*count, sizeof(*temporary));
            if (temporary) {
                uint32_t temporary_count = *count;
                if (next_function(instance, &temporary_count, temporary) == VK_SUCCESS)
                    dlssamd_add_physical_devices(record, temporary_count, temporary);
                free(temporary);
            }
        }
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
        VkPhysicalDevice physical_device, const char *layer_name,
        uint32_t *count, VkExtensionProperties *properties)
{
    DlssAmdPhysicalDevice *physical;
    PFN_vkEnumerateDeviceExtensionProperties next_function;
    VkExtensionProperties existing[DLSSAMD_MAX_EXTENSION_COUNT];
    uint32_t existing_count = DLSSAMD_MAX_EXTENSION_COUNT;
    uint32_t fake_count = (uint32_t)(sizeof(g_fake_extensions) / sizeof(g_fake_extensions[0]));
    uint32_t available;
    uint32_t copied;
    uint32_t i;
    VkResult result;

    if (!count)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    physical = dlssamd_find_physical(physical_device);
    pthread_mutex_unlock(&g_lock);
    if (!physical)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_function = (PFN_vkEnumerateDeviceExtensionProperties)
            physical->instance->next_gipa(physical->instance->instance,
                                           "vkEnumerateDeviceExtensionProperties");
    if (!next_function)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (layer_name)
        return next_function(physical_device, layer_name, count, properties);

    result = next_function(physical_device, NULL, &existing_count, existing);
    if (result != VK_SUCCESS && result != VK_INCOMPLETE)
        return result;
    available = existing_count;
    for (i = 0; i < fake_count; i++) {
        uint32_t j;
        int duplicate = 0;
        for (j = 0; j < existing_count; j++) {
            if (!strcmp(existing[j].extensionName, g_fake_extensions[i].name)) {
                duplicate = 1;
                break;
            }
        }
        if (!duplicate)
            available++;
    }
    if (!properties) {
        *count = available;
        return VK_SUCCESS;
    }

    copied = 0;
    for (i = 0; i < existing_count && copied < *count; i++)
        properties[copied++] = existing[i];
    for (i = 0; i < fake_count && copied < *count; i++) {
        uint32_t j;
        int duplicate = 0;
        for (j = 0; j < existing_count; j++) {
            if (!strcmp(existing[j].extensionName, g_fake_extensions[i].name)) {
                duplicate = 1;
                break;
            }
        }
        if (duplicate)
            continue;
        memset(&properties[copied], 0, sizeof(properties[copied]));
        strncpy(properties[copied].extensionName, g_fake_extensions[i].name, VK_MAX_EXTENSION_NAME_SIZE - 1);
        properties[copied].specVersion = g_fake_extensions[i].spec_version;
        copied++;
    }
    *count = copied;
    return copied < available ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateCuModuleNVX(
        VkDevice device, const VkCuModuleCreateInfoNVX *info,
        const VkAllocationCallbacks *allocator, VkCuModuleNVX *module)
{
    DlssAmdModule *record;
    (void)allocator;
    if (!info || !module || !info->pData || !info->dataSize)
        return VK_ERROR_INITIALIZATION_FAILED;
    record = calloc(1, sizeof(*record));
    if (!record)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    pthread_mutex_lock(&g_lock);
    record->device = device;
    record->token = g_next_token++;
    record->data_size = info->dataSize;
    if (dlssamd_env_enabled("DLSSAMD_ENABLE_TRANSLATED_PTX") &&
        info->dataSize <= DLSSAMD_MAX_TRANSLATOR_INPUT_BYTES) {
        record->data = malloc(info->dataSize);
        if (!record->data) {
            free(record);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        memcpy(record->data, info->pData, info->dataSize);
    }
    record->handle = dlssamd_module_handle(record);
    record->next = g_modules;
    g_modules = record;
    pthread_mutex_unlock(&g_lock);
    *module = record->handle;
    dlssamd_log_module(record, info);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyCuModuleNVX(
        VkDevice device, VkCuModuleNVX module, const VkAllocationCallbacks *allocator)
{
    DlssAmdModule **cursor;
    (void)device;
    (void)allocator;
    pthread_mutex_lock(&g_lock);
    for (cursor = &g_modules; *cursor; cursor = &(*cursor)->next) {
        if ((*cursor)->handle == module) {
            DlssAmdModule *removed = *cursor;
            *cursor = removed->next;
            free(removed->data);
            free(removed);
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateCuFunctionNVX(
        VkDevice device, const VkCuFunctionCreateInfoNVX *info,
        const VkAllocationCallbacks *allocator, VkCuFunctionNVX *function)
{
    DlssAmdFunction *record;
    DlssAmdModule *module;
    (void)allocator;
    if (!info || !function || !info->pName)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    module = dlssamd_find_module(info->module);
    pthread_mutex_unlock(&g_lock);
    if (!module)
        return VK_ERROR_INITIALIZATION_FAILED;
    record = calloc(1, sizeof(*record));
    if (!record)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    record->device = device;
    record->module = module;
    record->token = g_next_token++;
    strncpy(record->name, info->pName, sizeof(record->name) - 1);
    record->handle = dlssamd_function_handle(record);
    pthread_mutex_lock(&g_lock);
    record->next = g_functions;
    g_functions = record;
    pthread_mutex_unlock(&g_lock);
    *function = record->handle;
    dlssamd_log_function(record);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyCuFunctionNVX(
        VkDevice device, VkCuFunctionNVX function, const VkAllocationCallbacks *allocator)
{
    DlssAmdFunction **cursor;
    DlssAmdFunction *removed = NULL;
    DlssAmdDevice *device_record;
    (void)device;
    (void)allocator;
    pthread_mutex_lock(&g_lock);
    for (cursor = &g_functions; *cursor; cursor = &(*cursor)->next) {
        if ((*cursor)->handle == function) {
            removed = *cursor;
            *cursor = removed->next;
            break;
        }
    }
    device_record = removed ? dlssamd_find_device(removed->device) : NULL;
    pthread_mutex_unlock(&g_lock);
    if (removed) {
        dlssamd_destroy_translated_function(device_record, removed);
        free(removed);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(
        VkDevice device, const VkImageCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkImage *image)
{
    DlssAmdDevice *device_record;
    PFN_vkCreateImage next_create;
    DlssAmdImageInfo *image_info;
    VkResult result;

    if (!create_info || !image)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    device_record = dlssamd_find_device(device);
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_create = (PFN_vkCreateImage)device_record->next_gdpa(
            device, "vkCreateImage");
    if (!next_create)
        return VK_ERROR_INITIALIZATION_FAILED;
    result = next_create(device, create_info, allocator, image);
    if (result != VK_SUCCESS)
        return result;

    image_info = calloc(1, sizeof(*image_info));
    if (!image_info)
        return VK_SUCCESS;
    image_info->device = device;
    image_info->image = *image;
    image_info->extent = create_info->extent;
    image_info->mip_levels = create_info->mipLevels;
    image_info->array_layers = create_info->arrayLayers;
    pthread_mutex_lock(&g_lock);
    image_info->next = g_images;
    g_images = image_info;
    pthread_mutex_unlock(&g_lock);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyImage(
        VkDevice device, VkImage image, const VkAllocationCallbacks *allocator)
{
    DlssAmdDevice *device_record;
    DlssAmdImageInfo **cursor;
    PFN_vkDestroyImage next_destroy;

    pthread_mutex_lock(&g_lock);
    device_record = dlssamd_find_device(device);
    cursor = &g_images;
    while (*cursor) {
        if ((*cursor)->device == device && (*cursor)->image == image) {
            DlssAmdImageInfo *old = *cursor;
            *cursor = old->next;
            free(old);
            break;
        }
        cursor = &(*cursor)->next;
    }
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa)
        return;
    next_destroy = (PFN_vkDestroyImage)device_record->next_gdpa(
            device, "vkDestroyImage");
    if (next_destroy)
        next_destroy(device, image, allocator);
}

VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(
        VkDevice device, uint32_t queue_family_index, uint32_t queue_index,
        VkQueue *queue)
{
    DlssAmdDevice *device_record;
    PFN_vkGetDeviceQueue next_get_queue;
    DlssAmdQueueInfo *queue_info;

    if (!queue)
        return;
    pthread_mutex_lock(&g_lock);
    device_record = dlssamd_find_device(device);
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa) {
        *queue = VK_NULL_HANDLE;
        return;
    }
    next_get_queue = (PFN_vkGetDeviceQueue)device_record->next_gdpa(
            device, "vkGetDeviceQueue");
    if (!next_get_queue) {
        *queue = VK_NULL_HANDLE;
        return;
    }
    next_get_queue(device, queue_family_index, queue_index, queue);
    if (!*queue)
        return;
    pthread_mutex_lock(&g_lock);
    queue_info = dlssamd_find_queue(*queue);
    if (queue_info) {
        queue_info->device = device_record;
    } else {
        queue_info = calloc(1, sizeof(*queue_info));
        if (queue_info) {
            queue_info->queue = *queue;
            queue_info->device = device_record;
            queue_info->next = g_queues;
            g_queues = queue_info;
        }
    }
    pthread_mutex_unlock(&g_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(
        VkQueue queue, uint32_t submit_count, const VkSubmitInfo *submits,
        VkFence fence)
{
    DlssAmdQueueInfo *queue_info;
    DlssAmdDevice *device_record = NULL;
    PFN_vkQueueSubmit next_submit;
    VkResult result;
    int readback_pending;

    pthread_mutex_lock(&g_lock);
    queue_info = dlssamd_find_queue(queue);
    if (queue_info)
        device_record = queue_info->device;
    if (!device_record)
        device_record = g_devices;
    readback_pending = device_record &&
            (device_record->readbacks || device_record->global_readbacks);
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_submit = (PFN_vkQueueSubmit)device_record->next_gdpa(
            device_record->device, "vkQueueSubmit");
    if (!next_submit)
        return VK_ERROR_INITIALIZATION_FAILED;
    result = next_submit(queue, submit_count, submits, fence);
    if (result == VK_SUCCESS)
        dlssamd_maybe_reclaim_after_submit(
                device_record, queue, readback_pending);
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2(
        VkQueue queue, uint32_t submit_count, const VkSubmitInfo2 *submits,
        VkFence fence)
{
    DlssAmdQueueInfo *queue_info;
    DlssAmdDevice *device_record = NULL;
    PFN_vkQueueSubmit2 next_submit;
    VkResult result;
    int readback_pending;

    pthread_mutex_lock(&g_lock);
    queue_info = dlssamd_find_queue(queue);
    if (queue_info)
        device_record = queue_info->device;
    if (!device_record)
        device_record = g_devices;
    readback_pending = device_record &&
            (device_record->readbacks || device_record->global_readbacks);
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_submit = (PFN_vkQueueSubmit2)device_record->next_gdpa(
            device_record->device, "vkQueueSubmit2");
    if (!next_submit)
        return VK_ERROR_INITIALIZATION_FAILED;
    result = next_submit(queue, submit_count, submits, fence);
    if (result == VK_SUCCESS)
        dlssamd_maybe_reclaim_after_submit(
                device_record, queue, readback_pending);
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateImageView(
        VkDevice device, const VkImageViewCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkImageView *image_view)
{
    DlssAmdDevice *device_record;
    PFN_vkCreateImageView next_create;
    DlssAmdImageViewInfo *view_info;
    DlssAmdImageInfo *image_info;
    VkResult result;

    if (!create_info || !image_view)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    device_record = dlssamd_find_device(device);
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_create = (PFN_vkCreateImageView)device_record->next_gdpa(
            device, "vkCreateImageView");
    if (!next_create)
        return VK_ERROR_INITIALIZATION_FAILED;
    result = next_create(device, create_info, allocator, image_view);
    if (result != VK_SUCCESS)
        return result;

    view_info = calloc(1, sizeof(*view_info));
    if (!view_info)
        return VK_SUCCESS;
    view_info->device = device;
    view_info->image_view = *image_view;
    view_info->image = create_info->image;
    view_info->format = create_info->format;
    view_info->subresource_range = create_info->subresourceRange;
    pthread_mutex_lock(&g_lock);
    image_info = dlssamd_find_image_info(device, create_info->image);
    if (image_info)
        view_info->extent = image_info->extent;
    {
        DlssAmdImageViewInfo **cursor = &g_image_views;
        while (*cursor) {
            if ((*cursor)->device == device &&
                (*cursor)->image_view == *image_view) {
                DlssAmdImageViewInfo *old = *cursor;
                *cursor = old->next;
                free(old);
                break;
            }
            cursor = &(*cursor)->next;
        }
        view_info->next = g_image_views;
        g_image_views = view_info;
    }
    pthread_mutex_unlock(&g_lock);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(
        VkDevice device, VkImageView image_view,
        const VkAllocationCallbacks *allocator)
{
    DlssAmdDevice *device_record;
    PFN_vkDestroyImageView next_destroy;
    DlssAmdImageViewInfo **cursor;

    pthread_mutex_lock(&g_lock);
    device_record = dlssamd_find_device(device);
    cursor = &g_image_views;
    while (*cursor) {
        if ((*cursor)->device == device && (*cursor)->image_view == image_view) {
            DlssAmdImageViewInfo *old = *cursor;
            *cursor = old->next;
            free(old);
            break;
        }
        cursor = &(*cursor)->next;
    }
    pthread_mutex_unlock(&g_lock);
    if (!device_record || !device_record->next_gdpa)
        return;
    next_destroy = (PFN_vkDestroyImageView)device_record->next_gdpa(
            device, "vkDestroyImageView");
    if (next_destroy)
        next_destroy(device, image_view, allocator);
}

static uint64_t dlssamd_create_image_handle(
        VkDevice device, const VkImageViewHandleInfoNVX *info)
{
    DlssAmdImageHandle *record = calloc(1, sizeof(*record));
    DlssAmdImageViewInfo *view_info;
    if (!record)
        return 0;
    record->device = device;
    record->image_view = info ? info->imageView : VK_NULL_HANDLE;
    record->sampler = info ? info->sampler : VK_NULL_HANDLE;
    record->descriptor_type = info ? info->descriptorType : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pthread_mutex_lock(&g_lock);
    view_info = dlssamd_find_image_view_info(device, record->image_view);
    record->format = view_info ? view_info->format : VK_FORMAT_UNDEFINED;
    if (view_info) {
        record->image = view_info->image;
        record->extent = view_info->extent;
        record->subresource_range = view_info->subresource_range;
    }
    record->token = g_next_token++;
    record->next = g_image_handles;
    g_image_handles = record;
    pthread_mutex_unlock(&g_lock);
    dlssamd_log_image(record, "image_view");
    return record->token;
}

VKAPI_ATTR uint32_t VKAPI_CALL vkGetImageViewHandleNVX(
        VkDevice device, const VkImageViewHandleInfoNVX *info)
{
    return (uint32_t)dlssamd_create_image_handle(device, info);
}

VKAPI_ATTR uint64_t VKAPI_CALL vkGetImageViewHandle64NVX(
        VkDevice device, const VkImageViewHandleInfoNVX *info)
{
    return dlssamd_create_image_handle(device, info);
}

VKAPI_ATTR VkResult VKAPI_CALL vkGetImageViewAddressNVX(
        VkDevice device, VkImageView image_view,
        VkImageViewAddressPropertiesNVX *properties)
{
    DlssAmdImageHandle *handle;

    if (!properties)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    handle = g_image_handles;
    while (handle && (handle->device != device || handle->image_view != image_view))
        handle = handle->next;
    pthread_mutex_unlock(&g_lock);

    /* This is a stable logical address for the capture/runtime ABI.  It is
     * deliberately not advertised as a real RADV image GPU VA; the eventual
     * translated backend resolves the logical token through its descriptor
     * table. */
    properties->deviceAddress = handle
            ? DLSSAMD_FAKE_DEVICE_ADDRESS_BASE + (handle->token << 12)
            : DLSSAMD_FAKE_DEVICE_ADDRESS_BASE;
    properties->size = 0;
    pthread_once(&g_log_once, dlssamd_open_log);
    if (g_log) {
        pthread_mutex_lock(&g_lock);
        fprintf(g_log, "{\"event\":\"image_address\",\"address\":\"0x%" PRIx64
                       "\",\"size\":%" PRIu64 "}\n",
                properties->deviceAddress, (uint64_t)properties->size);
        fflush(g_log);
        pthread_mutex_unlock(&g_lock);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR uint64_t VKAPI_CALL vkGetDeviceCombinedImageSamplerIndexNVX(
        VkDevice device, uint64_t image_view_index, uint64_t sampler_index)
{
    VkImageViewHandleInfoNVX info = { 0 };
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX;
    info.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    info.imageView = (VkImageView)(uintptr_t)image_view_index;
    info.sampler = (VkSampler)(uintptr_t)sampler_index;
    return vkGetImageViewHandle64NVX(device, &info);
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL vkGetBufferDeviceAddress(
        VkDevice device, const VkBufferDeviceAddressInfo *info)
{
    DlssAmdDevice *record;
    PFN_vkGetBufferDeviceAddress next_get_address;
    const VkBufferDeviceAddressInfo *next_info = info;
    VkBufferDeviceAddressInfo bridge_info = { 0 };
    const DlssAmdD3d12GpuVaInfo *gpu_va_info = NULL;
    PFN_vkGetBufferMemoryRequirements get_requirements;
    VkDeviceAddress address;
    VkDeviceSize size = 0;
    int changed = 0;

    if (!info)
        return 0;
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_device(device);
    pthread_mutex_unlock(&g_lock);
    if (!record || !record->next_gdpa)
        return 0;
    next_get_address = (PFN_vkGetBufferDeviceAddress)
            record->next_gdpa(device, "vkGetBufferDeviceAddress");
    if (!next_get_address)
        next_get_address = (PFN_vkGetBufferDeviceAddress)
                record->next_gdpa(device, "vkGetBufferDeviceAddressKHR");
    if (!next_get_address)
        return 0;
    if (info->pNext) {
        const DlssAmdD3d12GpuVaInfo *candidate =
                (const DlssAmdD3d12GpuVaInfo *)info->pNext;
        if (candidate->sType == DLSSAMD_STRUCTURE_TYPE_D3D12_GPU_VA_INFO) {
            gpu_va_info = candidate;
            bridge_info = *info;
            bridge_info.pNext = candidate->pNext;
            next_info = &bridge_info;
        }
    }
    address = next_get_address(device, next_info);
    get_requirements = (PFN_vkGetBufferMemoryRequirements)
            record->next_gdpa(device, "vkGetBufferMemoryRequirements");
    if (get_requirements) {
        VkMemoryRequirements requirements = { 0 };
        get_requirements(device, info->buffer, &requirements);
        size = requirements.size;
    }

    pthread_mutex_lock(&g_lock);
    {
        DlssAmdBufferAddress *entry = record->buffer_addresses;
        while (entry && entry->buffer != info->buffer)
            entry = entry->next;
        if (!entry) {
            entry = calloc(1, sizeof(*entry));
            if (entry) {
                entry->buffer = info->buffer;
                entry->next = record->buffer_addresses;
                record->buffer_addresses = entry;
                changed = 1;
            }
        }
        if (entry) {
            if (entry->address != address || entry->size != size)
                changed = 1;
            entry->address = address;
            entry->size = size;
        }
    }
    pthread_mutex_unlock(&g_lock);
    if (changed) {
        dlssamd_debug("buffer device address buffer=%p address=0x%" PRIx64
                      " size=%" PRIu64,
                      (void *)(uintptr_t)info->buffer, (uint64_t)address,
                      (uint64_t)size);
        pthread_once(&g_log_once, dlssamd_open_log);
        if (g_log) {
            pthread_mutex_lock(&g_lock);
            fprintf(g_log, "{\"event\":\"buffer_address\",\"buffer\":\"%p\","
                           "\"address\":\"0x%" PRIx64 "\",\"size\":%" PRIu64 "}\n",
                    (void *)(uintptr_t)info->buffer, (uint64_t)address,
                    (uint64_t)size);
            fflush(g_log);
            pthread_mutex_unlock(&g_lock);
        }
    }
    if (gpu_va_info && address && gpu_va_info->d3d12_gpu_va && gpu_va_info->size) {
        VkResult result = vkRegisterD3D12GpuVirtualAddressAMDLSS(
                device, gpu_va_info->d3d12_gpu_va, info->buffer, address,
                gpu_va_info->size);
        if (result == VK_SUCCESS && gpu_va_info->d3d12_resource)
            dlssamd_set_gpu_va_resource_id(record, gpu_va_info->d3d12_gpu_va,
                                            info->buffer,
                                            gpu_va_info->d3d12_resource);
        dlssamd_debug("BDA GPU-VA bridge source=0x%" PRIx64
                      " target=0x%" PRIx64 " size=%" PRIu64
                      " result=%d", gpu_va_info->d3d12_gpu_va,
                      (uint64_t)address, (uint64_t)gpu_va_info->size, result);
        if (result == VK_SUCCESS && gpu_va_info->d3d12_resource) {
            pthread_once(&g_log_once, dlssamd_open_log);
            if (g_log) {
                pthread_mutex_lock(&g_lock);
                fprintf(g_log,
                        "{\"event\":\"resource_handoff\",\"source\":\"vkd3d_bda_pnext\","
                        "\"d3d12_resource\":\"0x%" PRIx64 "\","
                        "\"d3d12_gpu_va\":\"0x%" PRIx64 "\","
                        "\"vk_buffer\":\"%p\","
                        "\"vk_buffer_device_address\":\"0x%" PRIx64 "\","
                        "\"byte_offset\":0,\"byte_range\":%" PRIu64 "}\n",
                        gpu_va_info->d3d12_resource,
                        gpu_va_info->d3d12_gpu_va,
                        (void *)(uintptr_t)info->buffer,
                        (uint64_t)address,
                        (uint64_t)gpu_va_info->size);
                fflush(g_log);
                pthread_mutex_unlock(&g_lock);
            }
        }
    }
    return address;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL vkGetBufferDeviceAddressKHR(
        VkDevice device, const VkBufferDeviceAddressInfo *info)
{
    return vkGetBufferDeviceAddress(device, info);
}

/* Optional bridge entry points for VKD3D.  They deliberately use only
 * handles and scalar values already owned by VKD3D: the layer resolves the
 * Vulkan buffer device address and exposes the D3D12-to-Vulkan range to the
 * translated shader on the next launch.  Keeping registration optional makes
 * ordinary Vulkan/NVX behavior unchanged when the VKD3D patch is absent. */
VKAPI_ATTR VkResult VKAPI_CALL vkRegisterD3D12GpuVirtualAddressAMDLSS(
        VkDevice device, uint64_t d3d12_gpu_va, VkBuffer buffer,
        VkDeviceAddress target_address, VkDeviceSize size)
{
    DlssAmdDevice *record;
    DlssAmdGpuVaMapping *mapping;
    VkBufferDeviceAddressInfo address_info = { 0 };

    if (!device || !d3d12_gpu_va || !buffer || !size)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_device(device);
    pthread_mutex_unlock(&g_lock);
    if (!record)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (!target_address) {
        address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        address_info.buffer = buffer;
        target_address = vkGetBufferDeviceAddress(device, &address_info);
    }
    if (!target_address)
        return VK_ERROR_FEATURE_NOT_PRESENT;

    pthread_mutex_lock(&g_lock);
    mapping = record->gpu_va_mappings;
    while (mapping && mapping->source_address != d3d12_gpu_va)
        mapping = mapping->next;
    if (!mapping) {
        mapping = calloc(1, sizeof(*mapping));
        if (mapping) {
            mapping->source_address = d3d12_gpu_va;
            mapping->next = record->gpu_va_mappings;
            record->gpu_va_mappings = mapping;
        }
    }
    if (mapping) {
        mapping->target_address = target_address;
        mapping->size = size;
        mapping->buffer = buffer;
    }
    pthread_mutex_unlock(&g_lock);
    if (!mapping)
        return VK_ERROR_OUT_OF_HOST_MEMORY;

    dlssamd_debug("registered D3D12 GPU-VA source=0x%" PRIx64
                  " target=0x%" PRIx64 " size=%" PRIu64 " buffer=%p",
                  d3d12_gpu_va, (uint64_t)target_address, (uint64_t)size,
                  (void *)(uintptr_t)buffer);
    pthread_once(&g_log_once, dlssamd_open_log);
    if (g_log) {
        pthread_mutex_lock(&g_lock);
        fprintf(g_log, "{\"event\":\"gpu_va_map\",\"source\":\"0x%" PRIx64
                       "\",\"target\":\"0x%" PRIx64
                       "\",\"size\":%" PRIu64 ",\"buffer\":\"%p\"}\n",
                d3d12_gpu_va, (uint64_t)target_address, (uint64_t)size,
                (void *)(uintptr_t)buffer);
        fflush(g_log);
        pthread_mutex_unlock(&g_lock);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkUnregisterD3D12GpuVirtualAddressAMDLSS(
        VkDevice device, uint64_t d3d12_gpu_va, VkBuffer buffer)
{
    DlssAmdDevice *record;
    DlssAmdGpuVaMapping **cursor;
    int removed = 0;

    if (!device || !d3d12_gpu_va)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_device(device);
    if (record) {
        cursor = &record->gpu_va_mappings;
        while (*cursor) {
            DlssAmdGpuVaMapping *mapping = *cursor;
            if (mapping->source_address == d3d12_gpu_va &&
                (!buffer || mapping->buffer == buffer)) {
                *cursor = mapping->next;
                free(mapping);
                removed = 1;
                break;
            }
            cursor = &mapping->next;
        }
    }
    pthread_mutex_unlock(&g_lock);
    if (!record)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (removed)
        dlssamd_debug("unregistered D3D12 GPU-VA source=0x%" PRIx64,
                      d3d12_gpu_va);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkCmdCuLaunchKernelNVX(
        VkCommandBuffer command_buffer, const VkCuLaunchInfoNVX *info)
{
    DlssAmdFunction *function;
    DlssAmdDevice *device = NULL;
    const char *execution = "noop_unsupported";
    if (!info)
        return;
    pthread_mutex_lock(&g_lock);
    function = dlssamd_find_function(info->function);
    if (function)
        device = dlssamd_find_device(function->device);
    pthread_mutex_unlock(&g_lock);
    if (function && device && getenv("DLSSAMD_ENABLE_EXPERIMENTAL_IMAGE_COPY") &&
        !strcmp(function->name, "image_copy")) {
        if (dlssamd_dispatch_image_copy(device, command_buffer, info))
            execution = "vulkan_image_copy";
        else
            execution = "noop_image_copy_setup_failed";
    } else if (function && device &&
               dlssamd_env_enabled("DLSSAMD_TRANSLATED_SKIP_PWIN") &&
               !strncmp(function->name, "dltss_pwin_", 11)) {
        execution = "translated_skip_pwin";
    } else if (function && device && dlssamd_env_enabled(
            "DLSSAMD_TRANSLATED_SKIP_ALL")) {
        if (strstr(function->name, "hiluma_engine_input"))
            dlssamd_schedule_skipped_input_readback(
                    device, command_buffer, info, function->name);
        execution = "translated_skip_all";
    } else if (function && device && dlssamd_env_enabled("DLSSAMD_ENABLE_TRANSLATED_PTX")) {
        if (dlssamd_dispatch_translated(device, function, command_buffer, info))
            execution = "translated_vulkan";
        else
            execution = "noop_translation_failed";
    }
    dlssamd_log_launch(info, function, execution);
}

static PFN_vkVoidFunction dlssamd_get_local_proc(const char *name)
{
    if (!strcmp(name, "vkCreateInstance"))
        return (PFN_vkVoidFunction)vkCreateInstance;
    if (!strcmp(name, "vkDestroyInstance"))
        return (PFN_vkVoidFunction)vkDestroyInstance;
    if (!strcmp(name, "vkCreateDevice"))
        return (PFN_vkVoidFunction)vkCreateDevice;
    if (!strcmp(name, "vkDestroyDevice"))
        return (PFN_vkVoidFunction)vkDestroyDevice;
    if (!strcmp(name, "vkCreateImage"))
        return (PFN_vkVoidFunction)vkCreateImage;
    if (!strcmp(name, "vkDestroyImage"))
        return (PFN_vkVoidFunction)vkDestroyImage;
    if (!strcmp(name, "vkCreateImageView"))
        return (PFN_vkVoidFunction)vkCreateImageView;
    if (!strcmp(name, "vkDestroyImageView"))
        return (PFN_vkVoidFunction)vkDestroyImageView;
    if (!strcmp(name, "vkGetInstanceProcAddr"))
        return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
    if (!strcmp(name, "vkGetDeviceProcAddr"))
        return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    if (!strcmp(name, "vkGetDeviceQueue"))
        return (PFN_vkVoidFunction)vkGetDeviceQueue;
    if (!strcmp(name, "vkQueueSubmit"))
        return (PFN_vkVoidFunction)vkQueueSubmit;
    if (!strcmp(name, "vkQueueSubmit2"))
        return (PFN_vkVoidFunction)vkQueueSubmit2;
    if (!strcmp(name, "vkGetPhysicalDeviceProcAddr"))
        return (PFN_vkVoidFunction)vkGetPhysicalDeviceProcAddr;
    if (!strcmp(name, "vkEnumeratePhysicalDevices"))
        return (PFN_vkVoidFunction)vkEnumeratePhysicalDevices;
    if (!strcmp(name, "vkEnumerateDeviceExtensionProperties"))
        return (PFN_vkVoidFunction)vkEnumerateDeviceExtensionProperties;
    if (!strcmp(name, "vkCreateCuModuleNVX"))
        return (PFN_vkVoidFunction)vkCreateCuModuleNVX;
    if (!strcmp(name, "vkDestroyCuModuleNVX"))
        return (PFN_vkVoidFunction)vkDestroyCuModuleNVX;
    if (!strcmp(name, "vkCreateCuFunctionNVX"))
        return (PFN_vkVoidFunction)vkCreateCuFunctionNVX;
    if (!strcmp(name, "vkDestroyCuFunctionNVX"))
        return (PFN_vkVoidFunction)vkDestroyCuFunctionNVX;
    if (!strcmp(name, "vkGetImageViewHandleNVX"))
        return (PFN_vkVoidFunction)vkGetImageViewHandleNVX;
    if (!strcmp(name, "vkGetImageViewHandle64NVX"))
        return (PFN_vkVoidFunction)vkGetImageViewHandle64NVX;
    if (!strcmp(name, "vkGetImageViewAddressNVX"))
        return (PFN_vkVoidFunction)vkGetImageViewAddressNVX;
    if (!strcmp(name, "vkGetDeviceCombinedImageSamplerIndexNVX"))
        return (PFN_vkVoidFunction)vkGetDeviceCombinedImageSamplerIndexNVX;
    if (!strcmp(name, "vkGetBufferDeviceAddress") ||
        !strcmp(name, "vkGetBufferDeviceAddressKHR"))
        return (PFN_vkVoidFunction)vkGetBufferDeviceAddress;
    if (!strcmp(name, "vkRegisterD3D12GpuVirtualAddressAMDLSS"))
        return (PFN_vkVoidFunction)vkRegisterD3D12GpuVirtualAddressAMDLSS;
    if (!strcmp(name, "vkUnregisterD3D12GpuVirtualAddressAMDLSS"))
        return (PFN_vkVoidFunction)vkUnregisterD3D12GpuVirtualAddressAMDLSS;
    if (!strcmp(name, "vkCmdCuLaunchKernelNVX"))
        return (PFN_vkVoidFunction)vkCmdCuLaunchKernelNVX;
    return NULL;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(
        VkInstance instance, const char *name)
{
    DlssAmdInstance *record = NULL;
    PFN_vkVoidFunction local;
    if (!name)
        return NULL;
    dlssamd_debug("vkGetInstanceProcAddr: instance=%p name=%s", (void *)instance, name);
    local = dlssamd_get_local_proc(name);
    if (local) {
        dlssamd_debug("vkGetInstanceProcAddr: local=%p name=%s", (void *)local, name);
        return local;
    }
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_instance(instance);
    pthread_mutex_unlock(&g_lock);
    if (record)
        return record->next_gipa(instance, name);
    return NULL;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(
        VkDevice device, const char *name)
{
    DlssAmdDevice *record = NULL;
    PFN_vkVoidFunction local;
    if (!name)
        return NULL;
    local = dlssamd_get_local_proc(name);
    if (local) {
        dlssamd_debug("vkGetDeviceProcAddr: local=%p name=%s", (void *)local, name);
        return local;
    }
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_device(device);
    pthread_mutex_unlock(&g_lock);
    if (record)
        return record->next_gdpa(device, name);
    return NULL;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetPhysicalDeviceProcAddr(
        VkInstance instance, const char *name)
{
    return vkGetInstanceProcAddr(instance, name);
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(
        const VkInstanceCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkInstance *instance)
{
    const VkLayerInstanceCreateInfo *chain;
    VkLayerInstanceLink *link;
    PFN_vkGetInstanceProcAddr next_gipa;
    PFN_vkCreateInstance next_create;
    VkInstanceCreateInfo modified;
    DlssAmdInstance *record;
    VkResult result;

    dlssamd_debug("vkCreateInstance: enter");
    if (!create_info || !instance)
        return VK_ERROR_INITIALIZATION_FAILED;
    chain = (const VkLayerInstanceCreateInfo *)create_info->pNext;
    dlssamd_debug("vkCreateInstance: pNext=%p", (const void *)chain);
    while (chain && (chain->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
                     chain->function != VK_LAYER_LINK_INFO))
        chain = (const VkLayerInstanceCreateInfo *)chain->pNext;
    dlssamd_debug("vkCreateInstance: loader chain=%p", (const void *)chain);
    if (!chain || chain->function != VK_LAYER_LINK_INFO)
        return VK_ERROR_INITIALIZATION_FAILED;
    link = chain->u.pLayerInfo;
    if (!link)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_gipa = link->pfnNextGetInstanceProcAddr;
    dlssamd_debug("vkCreateInstance: next_gipa=%p link=%p next_link=%p",
                  (void *)next_gipa, (void *)link, (void *)link->pNext);
    ((VkLayerInstanceCreateInfo *)chain)->u.pLayerInfo = link->pNext;
    next_create = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    dlssamd_debug("vkCreateInstance: next_create=%p", (void *)next_create);
    if (!next_create)
        return VK_ERROR_INITIALIZATION_FAILED;
    modified = *create_info;
    dlssamd_debug("vkCreateInstance: calling next");
    result = next_create(&modified, allocator, instance);
    dlssamd_debug("vkCreateInstance: next returned %d", result);
    if (result != VK_SUCCESS)
        return result;

    record = calloc(1, sizeof(*record));
    if (!record)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    record->instance = *instance;
    record->next_gipa = next_gipa;
    pthread_mutex_lock(&g_lock);
    record->next = g_instances;
    g_instances = record;
    pthread_mutex_unlock(&g_lock);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(
        VkInstance instance, const VkAllocationCallbacks *allocator)
{
    DlssAmdInstance *record;
    PFN_vkDestroyInstance next_destroy;
    pthread_mutex_lock(&g_lock);
    record = dlssamd_find_instance(instance);
    pthread_mutex_unlock(&g_lock);
    if (!record)
        return;
    next_destroy = (PFN_vkDestroyInstance)record->next_gipa(instance, "vkDestroyInstance");
    if (next_destroy)
        next_destroy(instance, allocator);
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(
        VkPhysicalDevice physical_device, const VkDeviceCreateInfo *create_info,
        const VkAllocationCallbacks *allocator, VkDevice *device)
{
    DlssAmdPhysicalDevice *physical;
    const VkLayerDeviceCreateInfo *chain;
    VkLayerDeviceLink *link;
    PFN_vkCreateDevice next_create;
    PFN_vkGetDeviceProcAddr next_gdpa;
    VkDeviceCreateInfo modified;
    const char **extensions = NULL;
    uint32_t extension_count = 0;
    uint32_t i;
    VkResult result;
    DlssAmdDevice *record;

    if (!create_info || !device)
        return VK_ERROR_INITIALIZATION_FAILED;
    pthread_mutex_lock(&g_lock);
    physical = dlssamd_find_physical(physical_device);
    pthread_mutex_unlock(&g_lock);
    if (!physical)
        return VK_ERROR_INITIALIZATION_FAILED;

    chain = (const VkLayerDeviceCreateInfo *)create_info->pNext;
    while (chain && (chain->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
                     chain->function != VK_LAYER_LINK_INFO))
        chain = (const VkLayerDeviceCreateInfo *)chain->pNext;
    if (!chain || chain->function != VK_LAYER_LINK_INFO)
        return VK_ERROR_INITIALIZATION_FAILED;
    link = chain->u.pLayerInfo;
    if (!link)
        return VK_ERROR_INITIALIZATION_FAILED;
    next_gdpa = link->pfnNextGetDeviceProcAddr;
    ((VkLayerDeviceCreateInfo *)chain)->u.pLayerInfo = link->pNext;
    next_create = (PFN_vkCreateDevice)physical->instance->next_gipa(
            physical->instance->instance, "vkCreateDevice");
    if (!next_create)
        return VK_ERROR_INITIALIZATION_FAILED;

    modified = *create_info;
    if (create_info->enabledExtensionCount) {
        extensions = calloc(create_info->enabledExtensionCount, sizeof(*extensions));
        if (!extensions)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        for (i = 0; i < create_info->enabledExtensionCount; i++) {
            const char *name = create_info->ppEnabledExtensionNames[i];
            if (dlssamd_is_fake_extension(name))
                continue;
            extensions[extension_count++] = name;
        }
        modified.enabledExtensionCount = extension_count;
        modified.ppEnabledExtensionNames = extensions;
    }
    result = next_create(physical_device, &modified, allocator, device);
    free(extensions);
    if (result != VK_SUCCESS)
        return result;

    record = calloc(1, sizeof(*record));
    if (!record)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    if (pthread_mutex_init(&record->runtime_buffer_lock, NULL) != 0) {
        PFN_vkDestroyDevice destroy_device = (PFN_vkDestroyDevice)
                next_gdpa(*device, "vkDestroyDevice");
        if (destroy_device)
            destroy_device(*device, allocator);
        free(record);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    record->device = *device;
    record->physical_device = physical_device;
    record->next_gdpa = next_gdpa;
    record->instance = physical->instance;
    {
        PFN_vkGetPhysicalDeviceMemoryProperties get_memory_properties =
                (PFN_vkGetPhysicalDeviceMemoryProperties)physical->instance->next_gipa(
                        physical->instance->instance, "vkGetPhysicalDeviceMemoryProperties");
        if (get_memory_properties) {
            get_memory_properties(physical_device, &record->memory_properties);
            record->memory_properties_valid = VK_TRUE;
        } else {
            /* Some loader/device chains do not expose this instance query
             * through the layer's next-GIPA after device creation.  The
             * loader-exported dispatch entry remains valid and is the same
             * query used by applications. */
            vkGetPhysicalDeviceMemoryProperties(physical_device, &record->memory_properties);
            record->memory_properties_valid = VK_TRUE;
        }
        dlssamd_debug("memory properties valid=%u types=%u",
                      record->memory_properties_valid,
                      record->memory_properties.memoryTypeCount);
    }
    pthread_mutex_lock(&g_lock);
    record->next = g_devices;
    g_devices = record;
    pthread_mutex_unlock(&g_lock);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(
        VkDevice device, const VkAllocationCallbacks *allocator)
{
    DlssAmdDevice *record;
    DlssAmdDevice **cursor;
    PFN_vkDestroyDevice next_destroy;
    pthread_mutex_lock(&g_lock);
    record = NULL;
    for (cursor = &g_devices; *cursor; cursor = &(*cursor)->next) {
        if ((*cursor)->device == device) {
            record = *cursor;
            *cursor = record->next;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    if (!record)
        return;
    dlssamd_save_pipeline_cache(record);
    dlssamd_destroy_readbacks(record);
    dlssamd_destroy_global_readbacks(record);
    dlssamd_destroy_runtime_buffers(record);
    dlssamd_destroy_buffer_addresses(record);
    dlssamd_destroy_gpu_va_mappings(record);
    pthread_mutex_destroy(&record->runtime_buffer_lock);
    dlssamd_remove_image_views_for_device(device);
    dlssamd_remove_images_for_device(device);
    dlssamd_remove_queues_for_device(record);
    if (record->translated_pipeline_cache &&
        record->image_copy_procs.destroy_pipeline_cache)
        record->image_copy_procs.destroy_pipeline_cache(
                record->device, record->translated_pipeline_cache, NULL);
    next_destroy = (PFN_vkDestroyDevice)record->next_gdpa(device, "vkDestroyDevice");
    if (next_destroy)
        next_destroy(device, allocator);
    free(record);
}

VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(
        VkNegotiateLayerInterface *version_struct)
{
    dlssamd_debug("vkNegotiateLoaderLayerInterfaceVersion: enter");
    if (!version_struct)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (version_struct->loaderLayerInterfaceVersion < 1)
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    /* Keep the first implementation on the conservative v1 layer ABI. */
    if (version_struct->loaderLayerInterfaceVersion > 1)
        version_struct->loaderLayerInterfaceVersion = 1;
    version_struct->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    version_struct->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    version_struct->pfnGetPhysicalDeviceProcAddr = NULL;
    dlssamd_debug("vkNegotiateLoaderLayerInterfaceVersion: done version=%u",
                  version_struct->loaderLayerInterfaceVersion);
    return VK_SUCCESS;
}
