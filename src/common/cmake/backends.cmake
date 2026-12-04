# xpupeak_link_backends(<target>)
#
# Wires a binary that runs benchmarks -- the `xpupeak` executable, the
# `xpupeak_ffi` library behind the GUI -- to every backend in this build: it
# adds the backend registry (src/registry/backend_registry.cpp) to the
# target's sources, links each backend library whose target exists, and
# defines the matching ENABLE_* macro so the registry and the binary's own
# sources see the same set.  One function, called from both, so the CLI and
# the GUI can never be built with different backends.
#
# The registry includes each backend's public entry header alone
# (include/<backend>/<backend>_backend.h), which includes no SDK header, so
# it compiles with no backend's include paths or flags.
set(XPUPEAK_BACKEND_REGISTRY_SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/../../registry/backend_registry.cpp")

function(xpupeak_link_backends target)
    target_sources(${target} PRIVATE "${XPUPEAK_BACKEND_REGISTRY_SOURCE}")

    foreach(_backend OPENCL VULKAN WEBGPU CUDA ROCM METAL ONEAPI CPU ONNX COREML LITERT)
        string(TOLOWER "${_backend}" _lower)
        if(TARGET peak_${_lower})
            target_link_libraries(${target} PRIVATE peak_${_lower})
            target_compile_definitions(${target} PRIVATE ENABLE_${_backend})
        endif()
    endforeach()
endfunction()
