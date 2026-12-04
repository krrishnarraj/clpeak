#ifndef XPUPEAK_METAL_BACKEND_H
#define XPUPEAK_METAL_BACKEND_H

// The Metal backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/metal/mtl_peak.h.

#include <common/backend_registry.h>

BackendEntry metalBackend();

#endif // XPUPEAK_METAL_BACKEND_H
