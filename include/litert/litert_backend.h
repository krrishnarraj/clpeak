#ifndef XPUPEAK_LITERT_BACKEND_H
#define XPUPEAK_LITERT_BACKEND_H

// The LiteRT backend as the hosts see it: its entry in the registry, and the
// runtime setup the app's settings make (src/ffi).  The backend itself is
// declared in src/litert/litert_peak.h.

#include <common/backend_registry.h>

#include <string>

BackendEntry litertBackend();

// Choose which LiteRT library to load, ahead of the platform's conventional
// names; empty clears the choice.  Backs `--litert-lib` (LitertPeak::configure)
// and the FFI's xpupeak_set_litert_library().  Re-declared here so the FFI can
// set it without the backend's private loader header.  Between runs only.
void litertSetLibraryOverride(const std::string &path);

// Where the NPU dispatch / compiler-plugin libraries live; backs
// `--litert-npu-dir`.  Empty means beside the runtime library.
void litertSetNpuDirOverride(const std::string &dir);

// A writable directory the backend may stage one vendor's NPU shims in
// (Android; the FFI's xpupeak_set_litert_npu_stage_dir).  LiteRT loads the
// first libLiteRtDispatch_* it lists in one directory, so an app that
// carries every vendor's shims gives the one for this SoC a directory of
// its own here -- links to the packaged files, remade at every launch.
// Empty (the default) leaves the runtime's own directory as it is.
void litertSetNpuStageDir(const std::string &dir);

#endif // XPUPEAK_LITERT_BACKEND_H
