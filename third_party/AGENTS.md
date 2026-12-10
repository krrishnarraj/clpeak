# third_party — Vendored Dependencies

## Git submodules

| Directory | Purpose |
|-----------|---------|
| `libopencl-stub/` | dlopen-based `libOpenCL` stub + CL headers — lets the Android build link OpenCL without a vendor SDK; the real driver is loaded at runtime (`uses-native-library libOpenCL.so` in the app manifest) |
| `Vulkan-Headers/` | Khronos Vulkan headers, newer than the NDK sysroot copy — placed ahead of it so the Vulkan backend can compile against current spec declarations while linking the NDK loader |

Both are consumed by `src/ffi/android/CMakeLists.txt`. Run
`git submodule update --init` after cloning.

## Runtime versions

`runtimes.properties` is the one place a runtime version is written: ONNX
Runtime and its QNN plugin, QAIRT, LiteRT, wgpu-native and Windows ML.  The
headers below are those releases' headers, and the Android and iOS builds and
`tools/fetch_winml.ps1` read it.  `tools/update_runtimes.sh` changes a pin and
refetches the headers that come from it; `--check` lists what is newer
upstream.

## Checked-in headers

| Directory | Purpose |
|-----------|---------|
| `onnxruntime/` | ONNX Runtime C API headers (`onnxruntime_c_api.h` + its two includes), of the pinned release. Header-only on purpose: the ONNX backend dlopens the runtime, so no library or SDK is needed to build it. Its `ORT_API_VERSION` is the compatibility contract `src/onnx/onnx_runtime.cpp` negotiates down from |
| `litert/` | LiteRT C API headers (`litert/c/`, the include closure of what `src/litert` uses, from the pinned release's `litert_cc_sdk.zip`) plus a stand-in for the configure-generated `build_config.h`. Header-only for the same reason |
| `webgpu/` | Standard WebGPU C API header (`webgpu.h` from `webgpu-native/webgpu-headers`, at the commit the pinned wgpu-native was built against). Header-only on purpose: `src/webgpu` dlopens any conforming `webgpu.h` implementation at run time |

Deliberately **not** submodules: `microsoft/onnxruntime` is a whole runtime,
so a `--depth 1` clone costs ~814 MB (10,866 files) for three headers;
`google-ai-edge/LiteRT` is the runtime plus the converter; and `webgpu/` is a
single ~250 KB header needed by desktop and source-tarball builds that do not
initialize submodules.
