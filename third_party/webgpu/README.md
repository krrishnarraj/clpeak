# WebGPU C API header

Copied verbatim from `webgpu-native/webgpu-headers`, BSD-3-Clause licensed
(copyright notice retained in the file).

- **Upstream:** https://github.com/webgpu-native/webgpu-headers
- **Revision:** the commit `wgpu_native` in `../runtimes.properties` was
  built against (its `ffi/webgpu-headers` submodule)
- **Path:** `webgpu.h`

Header only — the WebGPU backend dlopens a conforming `webgpu.h` runtime at
run time (`src/webgpu/webgpu_runtime.cpp`), so building XpuPeak needs no WebGPU
SDK, and the shipped binary has no link-time dependency on any implementation.

## Why this is checked in, not a submodule

XpuPeak's git submodules (`libopencl-stub/`, `Vulkan-Headers/`) are only used
by the Android build (`android.yml`). Desktop CI workflows, Snap/Flatpak
builds, GitHub release source tarballs, and plain `git clone` builds do not
initialize submodules. Checking in the single ~250 KB `webgpu.h` header keeps
the WebGPU backend built out of the box everywhere (matching `onnxruntime/`
and `litert/`), while `tools/update_runtimes.sh` keeps updating cheap.

## Updating

```sh
tools/update_runtimes.sh wgpu_native=29.0.1.1
```

The header follows the runtime the apps carry, so the two cannot drift.
Because `webgpu.h` is pre-1.0, a new revision must stay ABI-compatible with
the runtimes dlopen'd at run time: after updating, rebuild and run the
WebGPU backend on wgpu-native (and on Dawn where one is at hand).
