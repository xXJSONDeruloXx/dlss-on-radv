CC ?= gcc
VULKAN_CFLAGS ?=
CFLAGS ?= -O2 -fPIC -std=c11 -Wall -Wextra -Wno-unused-parameter
# Bind the layer's exported entry points to its own implementations.  Without
# this, the process-wide Vulkan loader can interpose vkCreateInstance when the
# layer returns that function pointer from vkGetInstanceProcAddr.
LDFLAGS ?= -shared -pthread -Wl,-Bsymbolic
VULKAN_LIBS ?= -lvulkan

all: libVkLayer_AMDLSS_capture.so

libVkLayer_AMDLSS_capture.so: vk_layer_dlssamd_capture.c
	$(CC) $(CFLAGS) $(VULKAN_CFLAGS) -o $@ vk_layer_dlssamd_capture.c $(LDFLAGS)

layer_smoke: test_client.c
	$(CC) -O2 -std=c11 -Wall -Wextra $(VULKAN_CFLAGS) -o $@ $< $(VULKAN_LIBS)

runtime_test_client: runtime_test_client.c
	$(CC) -O2 -std=c11 -Wall -Wextra $(VULKAN_CFLAGS) -o $@ $< $(VULKAN_LIBS)

runtime_image_test_client: runtime_image_test_client.c
	$(CC) -O2 -std=c11 -Wall -Wextra $(VULKAN_CFLAGS) -o $@ $< $(VULKAN_LIBS)

clean:
	find . -maxdepth 1 -type f \( -name 'libVkLayer_AMDLSS_capture.so' -o -name 'layer_smoke' -o -name 'runtime_test_client' -o -name 'runtime_image_test_client' \) -delete

.PHONY: all clean layer_smoke runtime_test_client runtime_image_test_client
