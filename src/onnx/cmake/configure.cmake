# The ONNX Runtime backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option and its configure-summary line.
# Nothing to search for: the runtime is dlopen'd at run time.
option(XPUPEAK_ENABLE_ONNX "Build ONNX Runtime backend (NPU/ GPU / CPU via execution providers; library dlopen'd at run time)" ON)

function(xpupeak_onnx_summary)
    if(XPUPEAK_ENABLE_ONNX)
        message(STATUS "  ONNX   : ENABLED  (onnxruntime dlopen'd at run time)")
    else()
        message(STATUS "  ONNX   : disabled (XPUPEAK_ENABLE_ONNX=OFF)")
    endif()
endfunction()
