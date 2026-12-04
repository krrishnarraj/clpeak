#ifndef XPUPEAK_CUDA_BACKEND_H
#define XPUPEAK_CUDA_BACKEND_H

// The CUDA backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/cuda/cuda_peak.h.

#include <common/backend_registry.h>

BackendEntry cudaBackend();

#endif // XPUPEAK_CUDA_BACKEND_H
