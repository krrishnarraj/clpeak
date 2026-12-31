# The OpenCL backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option and its configure-summary line.
#
# Its search stays in ../CMakeLists.txt: it needs nothing beyond that scope (the
# headers and library it finds are plain paths, not imported targets), and the
# Android superproject skips it there by predefining what it would find.
option(XPUPEAK_ENABLE_OPENCL "Build OpenCL backend" ON)

function(xpupeak_opencl_summary)
    if(XPUPEAK_ENABLE_OPENCL)
        message(STATUS "  OpenCL : ENABLED")
    else()
        message(STATUS "  OpenCL : disabled (XPUPEAK_ENABLE_OPENCL=OFF)")
    endif()
endfunction()
