# XPUPEAK_BACKENDS -- every backend, by its directory under src/.  The order is
# the build's: the root adds the directories in it, xpupeak_link_backends()
# links the libraries in it, and the configure summary lists them in it.  Each
# backend's src/<backend>/cmake/configure.cmake holds its
# XPUPEAK_ENABLE_<BACKEND> option, its dependency search and its summary line,
# xpupeak_<backend>_summary(); the root includes them all in its own scope (see
# its CMakeLists.txt).  The mobile superprojects add the backend directories
# themselves and use only xpupeak_link_backends() from this file.
include(${CMAKE_CURRENT_LIST_DIR}/warnings.cmake)

set(XPUPEAK_BACKENDS opencl vulkan webgpu cuda rocm metal oneapi cpu onnx coreml litert)

# xpupeak_link_backends(<target>)
#
# Wires a binary that runs benchmarks -- the `xpupeak` executable, the
# `xpupeak_ffi` library behind the GUI -- to every backend in this build: it
# adds the backend registry (src/registry/backend_registry.cpp) to the
# target's sources, links each backend library whose target exists, and
# defines the matching ENABLE_* macro so the registry and the binary's own
# sources see the same set.  It also gives the target, the registry and each
# backend library the warning set (warnings.cmake).  One function, called from both, so the CLI and
# the GUI can never be built with different backends.
#
# The registry includes each backend's public entry header alone
# (include/<backend>/<backend>_backend.h), which includes no SDK header, so
# it compiles with no backend's include paths or flags.
set(XPUPEAK_BACKEND_REGISTRY_SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/../../registry/backend_registry.cpp")

function(xpupeak_link_backends target)
    target_sources(${target} PRIVATE "${XPUPEAK_BACKEND_REGISTRY_SOURCE}")
    xpupeak_enable_warnings(${target})

    foreach(_backend IN LISTS XPUPEAK_BACKENDS)
        if(TARGET peak_${_backend})
            string(TOUPPER "${_backend}" _upper)
            target_link_libraries(${target} PRIVATE peak_${_backend})
            xpupeak_enable_warnings(peak_${_backend})
            target_compile_definitions(${target} PRIVATE ENABLE_${_upper})
        endif()
    endforeach()
endfunction()
