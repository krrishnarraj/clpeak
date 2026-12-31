#ifndef XPUPEAK_FFI_LAUNCH_H
#define XPUPEAK_FFI_LAUNCH_H

#include "xpupeak_ffi.h"

#include <common/run_host.h>

#include <string>
#include <vector>

// What the bridge (xpupeak_ffi.cpp) and its desktop workers (engine.cpp)
// share.

// The bridge's RunHost over an event callback: a LoggerFfi per backend, an
// entry recorded between backends as the `log` event a logger would have
// sent, a refusal as an error `log` event.  A launch's is the app's own
// callback; a worker's sends each event to the supervisor as an `E` frame.
RunHost eventHost(XpuPeakEventCallback onEvent, void *userData);

// The runtime setup the xpupeak_set_* calls have stored, as the --set-*
// options a worker takes for them (xpupeak_engine_main): each worker loads
// its runtime fresh, from the setup as it was when it started.
std::vector<std::string> runtimeSetupArgs();

// Whether this library's catalog and launches run each backend in a worker
// process: desktop, with the worker host `xpupeak-engine` found beside this
// library or the executable.  The first call looks for it and, found or
// not, says so once on the log; each call sets the worker launcher with the
// runtime setup as it stands, so call it as a catalog or a launch starts.
bool appWorkersOn();

#endif // XPUPEAK_FFI_LAUNCH_H
