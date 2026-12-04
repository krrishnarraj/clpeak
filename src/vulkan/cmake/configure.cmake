# The Vulkan backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option, the Vulkan SDK / loader search
# ../CMakeLists.txt gates on, and its configure-summary line.  The mobile
# superprojects set Vulkan_FOUND, Vulkan_INCLUDE_DIRS and Vulkan_LIBRARIES
# themselves instead.
option(XPUPEAK_ENABLE_VULKAN "Build Vulkan backend" ON)

if(XPUPEAK_ENABLE_VULKAN)
    find_package(Vulkan QUIET)
endif()

function(xpupeak_vulkan_summary)
    if(XPUPEAK_ENABLE_VULKAN AND Vulkan_FOUND)
        message(STATUS "  Vulkan : ENABLED  (${Vulkan_VERSION})")
    elseif(XPUPEAK_ENABLE_VULKAN)
        message(STATUS "  Vulkan : disabled (Vulkan SDK / loader not found)")
    else()
        message(STATUS "  Vulkan : disabled (XPUPEAK_ENABLE_VULKAN=OFF)")
    endif()
endfunction()
