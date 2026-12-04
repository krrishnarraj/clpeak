// The one list of backends.  Compiled into both `xpupeak` and `xpupeak_ffi` (see
// src/common/cmake/backends.cmake), with the same ENABLE_* macros as the
// backend libraries it links, so the two binaries can never disagree about
// which backends exist or in what order they run.  It sees each backend
// through its public entry header alone, so no SDK header reaches it.

#include <common/backend_registry.h>
#include <algorithm>

#ifdef ENABLE_OPENCL
#include <opencl/opencl_backend.h>
#endif
#ifdef ENABLE_VULKAN
#include <vulkan/vulkan_backend.h>
#endif
#ifdef ENABLE_CUDA
#include <cuda/cuda_backend.h>
#endif
#ifdef ENABLE_ROCM
#include <rocm/rocm_backend.h>
#endif
#ifdef ENABLE_METAL
#include <metal/metal_backend.h>
#endif
#ifdef ENABLE_ONEAPI
#include <oneapi/oneapi_backend.h>
#endif
#ifdef ENABLE_CPU
#include <cpu/cpu_backend.h>
#endif
#ifdef ENABLE_ONNX
#include <onnx/onnx_backend.h>
#endif
#ifdef ENABLE_COREML
#include <coreml/coreml_backend.h>
#endif
#ifdef ENABLE_LITERT
#include <litert/litert_backend.h>
#endif
#ifdef ENABLE_WEBGPU
#include <webgpu/webgpu_backend.h>
#endif

namespace
{

std::vector<BackendEntry> build()
{
    std::vector<BackendEntry> out;
#ifdef ENABLE_OPENCL
    out.push_back(openclBackend());
#endif
#ifdef ENABLE_VULKAN
    out.push_back(vulkanBackend());
#endif
#ifdef ENABLE_CUDA
    out.push_back(cudaBackend());
#endif
#ifdef ENABLE_ROCM
    out.push_back(rocmBackend());
#endif
#ifdef ENABLE_METAL
    out.push_back(metalBackend());
#endif
#ifdef ENABLE_ONEAPI
    out.push_back(oneapiBackend());
#endif
#ifdef ENABLE_CPU
    out.push_back(cpuBackend());
#endif
#ifdef ENABLE_ONNX
    out.push_back(onnxBackend());
#endif
#ifdef ENABLE_COREML
    out.push_back(coremlBackend());
#endif
#ifdef ENABLE_LITERT
    out.push_back(litertBackend());
#endif
#ifdef ENABLE_WEBGPU
    out.push_back(webgpuBackend());
#endif
    // The enum is the order; the push_back order above is not.
    std::sort(out.begin(), out.end(),
              [](const BackendEntry &a, const BackendEntry &b) { return a.id < b.id; });
    return out;
}

} // namespace

const std::vector<BackendEntry> &backendRegistry()
{
    static const std::vector<BackendEntry> registry = build();
    return registry;
}
