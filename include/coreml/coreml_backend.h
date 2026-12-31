#ifndef XPUPEAK_COREML_BACKEND_H
#define XPUPEAK_COREML_BACKEND_H

// The Core ML backend as the hosts see it: its entry in the registry.  The
// backend itself is declared in src/coreml/coreml_peak.h.

#include <common/backend_registry.h>

BackendEntry coremlBackend();

#endif // XPUPEAK_COREML_BACKEND_H
