# The LiteRT backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option and its configure-summary line.
# Nothing to search for: libLiteRt is dlopen'd at run time.
option(XPUPEAK_ENABLE_LITERT "Build LiteRT backend (NPU / GPU / CPU accelerators; library dlopen'd at run time)" ON)

function(xpupeak_litert_summary)
    if(XPUPEAK_ENABLE_LITERT)
        message(STATUS "  LiteRT : ENABLED  (libLiteRt dlopen'd at run time)")
    else()
        message(STATUS "  LiteRT : disabled (XPUPEAK_ENABLE_LITERT=OFF)")
    endif()
endfunction()
