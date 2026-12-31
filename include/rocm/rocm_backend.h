#ifndef XPUPEAK_ROCM_BACKEND_H
#define XPUPEAK_ROCM_BACKEND_H

// The ROCm/HIP backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/rocm/rocm_peak.h.

#include <common/backend_registry.h>

BackendEntry rocmBackend();

#endif // XPUPEAK_ROCM_BACKEND_H
