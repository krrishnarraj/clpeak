#ifndef XPUPEAK_WEBGPU_BACKEND_H
#define XPUPEAK_WEBGPU_BACKEND_H

// The WebGPU backend as the hosts see it: its entry in the registry, and the
// runtime setup the app's settings make (src/ffi).  The backend itself is
// declared in src/webgpu/webgpu_peak.h.

#include <common/backend_registry.h>

#include <string>

BackendEntry webgpuBackend();

// Choose which WebGPU shared library to load ahead of the platform defaults;
// backs `--webgpu-lib`.  Between runs only.
void webgpuSetLibraryOverride(const std::string &path);

#endif // XPUPEAK_WEBGPU_BACKEND_H
