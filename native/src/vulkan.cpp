#include "vulkan.h"

#include <inferbridge/native_harness_vulkan_implementation.h>

namespace marigold_native {
namespace {

constexpr VulkanContextTraits vulkan_context_traits{
    "MARIGOLD_VULKAN_PROFILE",
    true,
    true,
};

}  // namespace

#include <inferbridge/vulkan/context/vulkan_implementation.h>

}  // namespace marigold_native
