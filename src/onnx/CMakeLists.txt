if(NOT XPUPEAK_ENABLE_ONNX)
    return()
endif()

# No find_package: the ONNX Runtime library is dlopen'd at run time (see
# onnx_runtime.cpp) and only its vendored C-API header is needed to build.
add_library(peak_onnx STATIC
    onnx_peak.cpp
    onnx_runtime.cpp
    onnx_session.cpp
    onnx_threads.cpp
    onnx_coreml_plan.cpp
    onnx_plugin.cpp
    onnx_winml.cpp
    onnx_model.cpp
    onnx_probe.cpp
    gemm_setup.cpp
    gemm.cpp
    conv.cpp
    transfer.cpp
    numeric_error.cpp
    proof.cpp
    block.cpp
    memory_bandwidth.cpp
    dispatch_latency.cpp
)

target_link_libraries(peak_onnx PUBLIC peak_common)
target_include_directories(peak_onnx PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/../../include
)
target_include_directories(peak_onnx SYSTEM PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../third_party/onnxruntime
)
target_compile_definitions(peak_onnx PRIVATE ENABLE_ONNX)
target_compile_definitions(peak_common PRIVATE ENABLE_ONNX)

# XPUPEAK_ONNX_STATIC: the runtime is linked into this binary rather than
# dlopen'd, so OrtGetApiBase is called directly and there is no library path
# to choose.  Set by the iOS build, where Microsoft's official runtime is a
# static framework and dlopen is not available to an app anyway.
if(XPUPEAK_ONNX_STATIC)
    target_compile_definitions(peak_onnx PRIVATE XPUPEAK_ONNX_STATIC)
endif()
