# The Metal backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option, the framework search its
# configure-summary line reads, and that line.  ../CMakeLists.txt finds the
# frameworks again -- cached here, so a no-op on the desktop -- because the iOS
# superproject, which does not include this file, builds it too.
option(XPUPEAK_ENABLE_METAL "Build Metal backend" ON)

if(APPLE AND XPUPEAK_ENABLE_METAL)
    find_library(METAL_FRAMEWORK Metal)
    find_library(FOUNDATION_FRAMEWORK Foundation)
    find_library(IOKIT_FRAMEWORK IOKit)
    find_library(MPS_FRAMEWORK MetalPerformanceShaders)
    find_library(MPSGRAPH_FRAMEWORK MetalPerformanceShadersGraph)
endif()

function(xpupeak_metal_summary)
    if(XPUPEAK_ENABLE_METAL AND APPLE AND METAL_FRAMEWORK AND FOUNDATION_FRAMEWORK AND MPS_FRAMEWORK AND MPSGRAPH_FRAMEWORK)
        message(STATUS "  Metal  : ENABLED  (Apple silicon target, MPSGraph linked)")
    elseif(XPUPEAK_ENABLE_METAL AND APPLE)
        message(STATUS "  Metal  : disabled (Metal/Foundation/MPSGraph framework not found)")
    elseif(XPUPEAK_ENABLE_METAL)
        message(STATUS "  Metal  : disabled (non-Apple host)")
    else()
        message(STATUS "  Metal  : disabled (XPUPEAK_ENABLE_METAL=OFF)")
    endif()
endfunction()
