#ifndef XPUPEAK_ONNX_BACKEND_H
#define XPUPEAK_ONNX_BACKEND_H

// The ONNX Runtime backend as the hosts see it: its entry in the registry,
// and the runtime setup the app's settings make (src/ffi).  The backend
// itself is declared in src/onnx/onnx_peak.h.

#include <common/backend_registry.h>

#include <string>
#include <vector>

BackendEntry onnxBackend();

// One plugin execution-provider library to register on the runtime's
// environment: `--onnx-ep NAME=PATH`, the FFI setter, or what the Windows ML
// catalog resolved.  `name` is the registration name the provider expects
// (Qualcomm's QNN insists on "QNNExecutionProvider"); `path` is what ORT
// loads, absolute or -- on Android, where a bare soname resolves out of the
// APK -- just the file name.  `named` says a person asked for it: a named
// library that will not register is reported in normal output, like a named
// runtime that will not load; an implicit one (a plugin the app bundles
// speculatively) fails into the verbose log only.
struct OnnxEpLibrary
{
  std::string name;
  std::string path;
  bool named = true;
};

// Replace the set of plugin libraries to register.  Unlike the runtime
// setup, this stays live for the whole process: the next use syncs the set
// onto the environment (what went is unregistered, what came registered),
// so it is between runs only -- no session may be using a library then.
void onnxSetEpLibraries(std::vector<OnnxEpLibrary> libs);

// Windows ML's execution-provider catalog (`--onnx-winml [PATH]`): the
// vendor providers Windows 11 installs from the Microsoft Store (Qualcomm
// QNN, Intel OpenVINO, AMD Vitis AI, NVIDIA TensorRT for RTX) resolved
// through Microsoft.Windows.AI.MachineLearning.dll and registered as
// plugin libraries.  `path` names that DLL or its directory, or is empty
// to search beside the loaded runtime and the executable.  Installing a
// provider is a download, so this is opt-in.  A no-op off Windows, where
// the status simply says so.  Part of the runtime setup, which the first
// runtime to load fixes for the process: src/onnx/onnx_runtime.h.
void onnxSetWinml(bool enabled, const std::string &path);

// Choose which onnxruntime library to load, ahead of the platform's
// conventional names; empty clears the choice.  Backs
// `--onnx-lib` (OnnxPeak::configure) and the FFI's xpupeak_set_onnx_library().
// Re-declared here so the FFI can set it without reaching into the backend's
// private loader header (and its ONNX Runtime include).  Details, including why a
// choice made after a runtime has loaded waits for the next start:
// src/onnx/onnx_runtime.h.
void onnxSetLibraryOverride(const std::string &path);

#endif // XPUPEAK_ONNX_BACKEND_H
