#ifndef XPUPEAK_VULKAN_BACKEND_H
#define XPUPEAK_VULKAN_BACKEND_H

// The Vulkan backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/vulkan/vk_peak.h.

#include <common/backend_registry.h>

BackendEntry vulkanBackend();

#endif // XPUPEAK_VULKAN_BACKEND_H
