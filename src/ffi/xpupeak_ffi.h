#ifndef XPUPEAK_FFI_H
#define XPUPEAK_FFI_H

// ── XpuPeak C ABI ────────────────────────────────────────────────────────────
//
// The single native bridge for every XpuPeak GUI (Flutter desktop, Android,
// iOS, all through Dart FFI): device enumeration, a blocking benchmark launch
// with a streaming event callback, cooperative cancellation, and the runtime
// setup.
//
// On desktop the app's process only supervises: each backend's device scan and
// run happen in a worker process of their own (xpupeak_runs_in_workers,
// xpupeak_engine_main), so a native crash costs one backend instead of the
// app.  On Android and iOS everything runs in the app's process.
//
// String ownership: functions returning `char *` return a malloc'd UTF-8
// string the caller must release with xpupeak_free_string().  `const char *`
// returns are static and must not be freed.

#if defined(_WIN32)
#define XPUPEAK_FFI_EXPORT __declspec(dllexport)
#else
#define XPUPEAK_FFI_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---- Version / catalog ------------------------------------------------------

// XpuPeak version string (e.g. "2.0.18-3-gabc1234").  Static; do not free.
XPUPEAK_FFI_EXPORT const char *xpupeak_version(void);

// Device catalog for every backend compiled into this library, as the
// inventoryToJson() document (include/common/inventory.h has the keys):
//   {"backends":[{"name","flag","available",reason?,warnings?,notes?,
//     "devices":[<the result's device without its tests>]}],
//    system?, packages?, processors?}
// `flag` is the backend's command-line name; `--devices <flag>:<index>`
// names a device, and a run's argv narrows to exactly the devices listed.
// `reason` says why an unavailable backend is unavailable -- with workers,
// also a scan that ended without its listing: "the device scan crashed
// (signal 6, SIGABRT)"; `warnings` what the listing says of an available
// one in any case.
XPUPEAK_FFI_EXPORT char *xpupeak_copy_backend_catalog_json(void);

// Where the catalogs after this call write what they do, as they do it: a
// file in the run sidecar's form (include/common/run_log.h), each line on
// disk before the scan goes on.  Each backend's scan is on it before it
// starts, so one that never returns is the last one named; with workers, so
// is what its libraries said, as under --verbose.  NULL or "" for none.  Call
// it just before xpupeak_copy_backend_catalog_json().
XPUPEAK_FFI_EXPORT void xpupeak_set_scan_log(const char *path);

// 1 when this library runs each backend's scan and run in a worker process
// -- desktop, with the worker host `xpupeak-engine` found beside the library
// (its directory or its parent; an Apple framework's directory, or the
// app's Contents/MacOS) or beside the executable -- else 0: Android and
// iOS, and a desktop build without the host, which says so once on the log
// and runs every backend in this process.  With workers each one loads the
// runtime setup afresh, so a change applies from the next catalog or launch
// and no status ever has a `pendingRuntime`; without them the setup is fixed
// for the process by the first runtime that loads.  Cheap after its first
// call, which looks for the host.
XPUPEAK_FFI_EXPORT int xpupeak_runs_in_workers(void);

XPUPEAK_FFI_EXPORT void xpupeak_free_string(char *s);

// Choose which onnxruntime shared library the ONNX backend loads, ahead of
// the platform's conventional names: an absolute path, or NULL/"" to go back to
// searching.  Call it before the catalog is asked for, since enumeration is
// what loads the runtime, and between runs only.
//
// The library and the Windows ML catalog (xpupeak_set_onnx_winml) are one
// runtime setup.  With workers (xpupeak_runs_in_workers) every scan and run
// loads it afresh, so a choice takes effect on the next one.  In this process
// the first runtime that loads fixes it (src/onnx/onnx_runtime.h).  Until one
// has, a choice takes effect on the next enumeration or run; after, it is kept
// and loads the next time the process starts (xpupeak_copy_onnx_status_json's
// `pendingRuntime`).  A no-op on builds that link ONNX Runtime statically
// (iOS) or omit the backend.
XPUPEAK_FFI_EXPORT void xpupeak_set_onnx_library(const char *path);

// Plugin execution-provider libraries to register on the ONNX Runtime
// environment (ONNX Runtime 1.22+; src/onnx/onnx_plugin.h): `spec` is one
// `NAME=PATH` per line ('\n'-separated), NAME being the registration name
// the provider expects ("QNNExecutionProvider" for Qualcomm's plugin) and
// PATH the library -- absolute, or on Android a bare soname the APK's lib
// dir resolves.  Lines starting with '!' name an implicit library: one the
// app bundles on the off-chance the hardware is there, whose failure to
// register goes to the verbose log rather than the run's notes.  NULL/""
// clears the set.  Unlike the runtime setup this stays live: the next
// enumeration or run unregisters what went and registers what came, so it
// is between runs only -- no session may be using a library then.
XPUPEAK_FFI_EXPORT void xpupeak_set_onnx_ep_libraries(const char *spec);

// Windows ML's execution-provider catalog (Windows 11 24H2+): when
// `enabled`, the vendor providers the catalog installs from the Microsoft
// Store are registered as plugin libraries on the next enumeration or run.
// `path` names Microsoft.Windows.AI.MachineLearning.dll or its directory,
// or is NULL/"" to search beside the loaded runtime and the executable; with
// a path and no library chosen through xpupeak_set_onnx_library(), the
// onnxruntime.dll beside the catalog becomes the runtime.  Installing a
// provider is a download, which is why this is a switch and not a default.
// Part of the runtime setup, so a change after a runtime has loaded waits
// for the next start, as xpupeak_set_onnx_library()'s does (not with
// workers, which load it afresh).  Accepted everywhere; off Windows the
// status reports the catalog as unavailable.
XPUPEAK_FFI_EXPORT void xpupeak_set_onnx_winml(int enabled, const char *path);

// The three runtime statuses below share one envelope: `builtIn` (the build
// has the backend), `available`, `version`, `path`, `error` (why nothing
// loaded) and, when a choice waits for the next start, `pendingRuntime`
// {"path":str, ...}; then the runtime's own keys.  Without the backend each
// is {"builtIn":false,"available":false,"version":"","path":"",
// "error":"<backend> backend not built in"}.  With workers nothing loads in
// this process, and each is what the last catalog's worker for that backend
// loaded: nothing, with an empty `error`, before any catalog, and for a scan
// that died its end in `error`.
//
// State of the ONNX Runtime:
//   {"builtIn":true,"available":bool,"linkedIn":bool,"version":str,"path":str,"error":str,
//    "epLibraries":[{"name":str,"path":str,"named":bool,"registered":bool,
//                    "error":str,"replaces":[str]}],
//    "winml":{"enabled":bool,"path":str,"error":str},
//    "pendingRuntime"?:{"path":str,"winml":{"enabled":bool,"path":str}}}
//
//   linkedIn        the runtime is built into this binary (iOS), and
//                   xpupeak_set_onnx_library() has nothing to do
//   path            the file that was loaded, resolved even when it was found
//                   by name; empty only when statically linked
//   epLibraries     what the environment registered, so a library set since
//                   the last enumeration is absent until the next.  `replaces`
//                   names the Windows ML providers ("<name> <version>") left
//                   out because that library, added by hand, provides the same
//   winml           the catalog as the runtime was set up with it: the DLL
//                   that answered, or why it did not.  Enabled with both
//                   empty, nothing has resolved it yet
//   pendingRuntime  a setup chosen after the runtime loaded, which loads at
//                   the next start: the library (`path`, empty = the default
//                   search) and the catalog
XPUPEAK_FFI_EXPORT char *xpupeak_copy_onnx_status_json(void);

// The same two entry points for LiteRT: which libLiteRt to load (absolute
// path, or NULL/"" to search the conventional names) and, separately, the
// directory holding the NPU dispatch / compiler-plugin libraries and the
// vendor runtime (NULL/"" = beside the LiteRT library).  Between runs only;
// no-ops on a build without the backend.  The library, like ONNX Runtime's,
// loads afresh in each worker, and in this process is fixed by the first
// one that loads: a later choice loads at the next start
// (xpupeak_copy_litert_status_json's `pendingRuntime`).  The NPU directory
// stays live.  On iOS the runtime is
// dlopen'd from the app bundle's own Frameworks directory, the one place
// the platform loads a library from, so a path named here could never be
// loaded there and the settings screen does not offer one.
XPUPEAK_FFI_EXPORT void xpupeak_set_litert_library(const char *path);
XPUPEAK_FFI_EXPORT void xpupeak_set_litert_npu_dir(const char *dir);

// Android: a writable directory (the app's support directory) where the
// backend stages one vendor's NPU shims when the APK carries several.
// LiteRT loads the first libLiteRtDispatch_* it lists in a directory, so
// the shims for this SoC (ro.soc.manufacturer) get `<dir>/<vendor>/` of
// links to the packaged files, remade at every launch.  Before enumeration;
// a no-op elsewhere and with one vendor or none packaged.
XPUPEAK_FFI_EXPORT void xpupeak_set_litert_npu_stage_dir(const char *dir);

// State of the LiteRT runtime, for a settings screen:
//   {"builtIn":true,"available":bool,"version":str,"path":str,"error":str,
//    "pendingRuntime"?:{"path":str}}
// `version` is the ABI version this build was compiled against -- LiteRT
// exposes no runtime version string.  `pendingRuntime`, present only then,
// is a library chosen after one loaded, which loads at the next start
// (`path` empty = the default search).
XPUPEAK_FFI_EXPORT char *xpupeak_copy_litert_status_json(void);

// The same for WebGPU: which webgpu.h implementation to load (absolute path,
// or NULL/"" to search the conventional names: libwebgpu, wgpu-native,
// Dawn).  Between runs only; a no-op on a build without the backend.  The
// library loads afresh in each worker, and in this process is fixed by the
// first one that loads, as LiteRT's is: a later choice loads at the next
// start.
XPUPEAK_FFI_EXPORT void xpupeak_set_webgpu_library(const char *path);

// State of the WebGPU runtime, for a settings screen:
//   {"builtIn":true,"available":bool,"implementation":str,"version":str,
//    "path":str,"error":str,"pendingRuntime"?:{"path":str}}
// `implementation` and `version` are what the library says of itself
// ("wgpu-native", "29.0.1.1"), empty where it says nothing -- webgpu.h has
// no query for either.  `pendingRuntime` as for LiteRT.  Without the
// backend, `builtIn` false, which a settings screen reads as nothing to
// offer.
XPUPEAK_FFI_EXPORT char *xpupeak_copy_webgpu_status_json(void);

// ---- Event stream -------------------------------------------------------------

// Every run event arrives as one malloc'd UTF-8 JSON document.  OWNERSHIP
// TRANSFERS to the callee, which must release the string with
// xpupeak_free_string(): an asynchronous consumer (Dart's
// NativeCallable.listener) decodes it after the native call has returned.
//
// Before each scan and run attempt the host sends backend_initializing {backend},
// even if probing fails before backend_begin.
// The scoped documents mirror LogEvent (include/common/logger.h).  Every scoped event
// carries `backend`, `platform`, `device` and `device_index`: a name
// does not identify a device on its own (MoltenVK exposes one GPU twice), and
// two devices whose readings merge produce a test with two of everything.
// Kinds ("t"), with what each adds:
//
//   backend_begin {}
//   device        {platform_index, type, props:[{k,v}...], software?, facts?}
//                  -- `software` and `facts` in the result's shapes
//   test_begin    {test, title, variant, axis, category, shape,
//                  direction, quantity, unit, desc, benchmark?, revision?,
//                  dims?, reopened}
//   metric        {test, variant, metric, label,
//                  value | (status, reason),
//                  unit, quantity, direction,   // only when overriding
//                  minfo, dims?}
//   test_skipped  {... same header as test_begin ...,
//                  metrics:[...], status, reason}
//   test_end      {}          device_end {}          backend_end {}
//   log           {test, variant, level, source, elapsed_s, message}
//   done          {status, cancelled, duration_s}   // ALWAYS the last event of a launch
//
// The test header arrives once, on test_begin; `reopened` marks one that
// resumes an announced test to append readings.  `shape` says whether the
// readings may be collapsed to one number (homogeneous) or each stands alone
// (heterogeneous), `direction` which way is better.  `unit` is an SI base unit
// (flops, ops, bps, texels, s), and the presenter picks the G/T/P/µ/n prefix.
//
// A reading has a `value`, or a `status` and `reason`, and carries unit fields
// only where it overrides its test's, as in a test of both flops and ops.
// `desc` says what the test measures and `minfo` what the reading means; both
// may be empty.
//
// `log` is one line of the run's diagnostic stream, the entry the saved
// document holds in its `log` array (docs/format-v4.md): `level` is error |
// warning | info | debug, `source` names the library a message was relayed
// from ("onnxruntime", "vulkan", "opencl", "webgpu", "console") or is empty for
// XpuPeak's own, `elapsed_s` is seconds since the run started.  Its scope
// fields are empty for a message outside any backend.  Debug entries arrive
// only when argv has --verbose.
//
// Callbacks fire on the thread that called xpupeak_launch(), except `log`
// events from a vendor runtime's logging callback or a console capture, which
// fire on whatever thread produced them.  With workers a backend's events
// arrive on the launching thread, in the order they were made.
typedef void (*XpuPeakEventCallback)(void *user_data, char *event_json);

// ---- Run -----------------------------------------------------------------------

#define XPUPEAK_RUN_OK         0   /* all backends completed                  */
/* > 0: OR'd backend error statuses (driver init / runtime failures)         */
#define XPUPEAK_RUN_BAD_ARGS  (-1) /* argv rejected; nothing ran              */
#define XPUPEAK_RUN_CANCELLED (-2) /* xpupeak_request_cancel() honored         */
#define XPUPEAK_RUN_BUSY      (-3) /* another launch is already in progress   */

// Run benchmarks.  Blocking: call from a worker thread.  Events stream via
// on_event, and a final `done` is emitted before this returns, on bad args and
// on XPUPEAK_RUN_BUSY too (then the only event on this call's callback; the
// launch in flight is untouched).  Never calls exit().
//
// argv follows the CLI flag grammar (src/common/options.cpp), and
// --help/--version/--list-devices are rejected.  `-o <file>` saves at the end
// of the run as the CLI does, a cancelled run's partial results included, with
// `"cancelled": true`.  Until then `<file>` with `.json` swapped for `.log`
// holds the diagnostic stream so far (run_log.h), and with `.partial.json`
// what has finished (run_checkpoint.h).  Both are removed once the document is
// written, so ones left behind mean the process died mid-run; a cancelled run
// keeps its checkpoint.  `--resume <file>` continues that run into the same
// document, with its own options (run_resume.h).
//
// With workers a backend whose worker dies part-way keeps what it had
// finished, and one that died in a test goes on in a new worker with that test
// recorded as crashed (include/common/run_workers.h).
XPUPEAK_FFI_EXPORT int xpupeak_launch(int argc, const char **argv,
                                      XpuPeakEventCallback on_event,
                                      void *user_data);

// ---- Cancellation ----------------------------------------------------------------

// Request cooperative cancellation of the in-flight launch.  Observed at
// test boundaries (the currently-running test finishes first); remaining
// tests and devices are skipped silently.  Safe to call from any thread; a
// backend's worker is told within a moment.  The flag auto-resets at the
// start of the next xpupeak_launch().
XPUPEAK_FFI_EXPORT void xpupeak_request_cancel(void);

// ---- The app on screen -----------------------------------------------------------

// Whether the app hosting runs in this process is on screen (nonzero) or not;
// on screen until said otherwise.  While it is not, a run waits at its next
// boundary between readings -- a test starting, a row recorded -- until it
// is, or is cancelled: off screen a phone moves the app to background cores
// and clocks and then freezes it (include/common/screen_hold.h).  Each change
// during a run is recorded on its log -- the document's `log` and the
// sidecar -- with source "app".  Safe to call from any thread, at any time.
XPUPEAK_FFI_EXPORT void xpupeak_set_on_screen(int on_screen);

// ---- Pausing --------------------------------------------------------------------

// Pause the in-flight launch (nonzero) or let it go on (zero).  A paused run
// finishes the reading in flight and waits at its next boundary between
// readings, as one whose app is off screen does, until it is resumed or
// cancelled; it logs `held until the run is resumed` in the scope of the test
// it stopped in once it waits.  Each change during a run is recorded on its
// log with source "app".  Every xpupeak_launch() starts unpaused.  Safe to
// call from any thread; a backend's worker is told within a moment.
XPUPEAK_FFI_EXPORT void xpupeak_set_paused(int paused);

// ---- Facts only the app can read ----------------------------------------------------

// What the platform tells only an app, for the `conditions` of every launch
// after this call (docs/format-v4.md, Conditions): a JSON object in the
// document's words, of which this build reads
//   "power_source"    "ac" | "battery"   iOS: UIDevice.batteryState; Android:
//                                        BatteryManager, where SELinux hides
//                                        the power supplies from native code
//   "low_power_mode"  true | false       Android: PowerManager.isPowerSaveMode
// Each key the object holds replaces what the native probe read; one it
// leaves out, or whose value is not one of those words, keeps the probe's.
// Each call replaces the last, and NULL or "" clears them.  Call it just
// before xpupeak_launch(): a run records the state it started in.  Mobile
// only -- on desktop the native probe reads these itself.  Safe to call
// from any thread.
XPUPEAK_FFI_EXPORT void xpupeak_set_host_facts(const char *json);

// ---- Workers (desktop) -----------------------------------------------------------
//
// The worker host `xpupeak-engine` (src/ffi/engine_host.cpp) loads this
// library and calls this, once per worker this library's catalog or launch
// starts (include/common/run_workers.h has the frames and the phases):
//
//   xpupeak-engine <this library> [setup...] --worker <phase> <backend> ...
//
// argv here starts after <this library>.  The setup is what the xpupeak_set_*
// calls stored in the app's process, each option the call of the same name,
// applied before anything loads:
//   --set-onnx-library PATH   --set-onnx-ep [!]NAME=PATH (one per library)
//   --set-onnx-winml PATH (switches the catalog on; PATH may be "")
//   --set-litert-library PATH   --set-litert-npu-dir DIR
//   --set-webgpu-library PATH
// A `run` worker's backend reports through this library's event logger, each
// event an `E` frame that the app's process hands to the launch's callback.
// Returns only on a usage error (64).  Otherwise the process ends when the
// worker is done, without static destructors, since some runtimes crash in
// their teardown.
XPUPEAK_FFI_EXPORT int xpupeak_engine_main(int argc, const char **argv);

// ---- Saved results ------------------------------------------------------------------
//
// There is no loader here.  Result files are JSON in exactly the shape a
// consumer wants (docs/format-v4.md), so the GUI reads them directly rather
// than round-tripping a file through this library -- which also means run
// history stays readable when the native library cannot be loaded at all.

#ifdef __cplusplus
}
#endif

#endif // XPUPEAK_FFI_H
