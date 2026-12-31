#ifndef XPUPEAK_ONEAPI_BACKEND_H
#define XPUPEAK_ONEAPI_BACKEND_H

// The oneAPI/SYCL backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/oneapi/oneapi_peak.h.

#include <common/backend_registry.h>

BackendEntry oneapiBackend();

#endif // XPUPEAK_ONEAPI_BACKEND_H
