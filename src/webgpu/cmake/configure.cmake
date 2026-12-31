# The WebGPU backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option and its configure-summary line.
# Nothing to search for: the webgpu.h library is dlopen'd at run time.
option(XPUPEAK_ENABLE_WEBGPU "Build WebGPU backend" ON)

function(xpupeak_webgpu_summary)
    if(XPUPEAK_ENABLE_WEBGPU)
        message(STATUS "  WebGPU : ENABLED")
    else()
        message(STATUS "  WebGPU : disabled (XPUPEAK_ENABLE_WEBGPU=OFF)")
    endif()
endfunction()
