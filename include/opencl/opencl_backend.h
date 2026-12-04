#ifndef XPUPEAK_OPENCL_BACKEND_H
#define XPUPEAK_OPENCL_BACKEND_H

// The OpenCL backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/opencl/cl_peak.h.

#include <common/backend_registry.h>

BackendEntry openclBackend();

#endif // XPUPEAK_OPENCL_BACKEND_H
