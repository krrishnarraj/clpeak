#ifndef XPUPEAK_CPU_BACKEND_H
#define XPUPEAK_CPU_BACKEND_H

// The native CPU backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/cpu/cpu_peak.h.

#include <common/backend_registry.h>

BackendEntry cpuBackend();

#endif // XPUPEAK_CPU_BACKEND_H
