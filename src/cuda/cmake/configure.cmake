# The CUDA backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option, the CUDA Toolkit search
# ../CMakeLists.txt gates on, and its configure-summary line.
option(XPUPEAK_ENABLE_CUDA "Build CUDA backend" ON)

if(XPUPEAK_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
endif()

function(xpupeak_cuda_summary)
    if(XPUPEAK_ENABLE_CUDA AND CUDAToolkit_FOUND)
        message(STATUS "  CUDA   : ENABLED  (Toolkit ${CUDAToolkit_VERSION})")
    elseif(XPUPEAK_ENABLE_CUDA)
        message(STATUS "  CUDA   : disabled (CUDA Toolkit not found)")
    else()
        message(STATUS "  CUDA   : disabled (XPUPEAK_ENABLE_CUDA=OFF)")
    endif()
endfunction()
