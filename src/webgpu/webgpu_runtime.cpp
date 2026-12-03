#ifdef ENABLE_WEBGPU

#include "webgpu_runtime.h"
#include <webgpu/webgpu_peak.h>
#include <common/common.h>
#include <common/dynlib.h>
#include <common/json_writer.h>
#include <common/options.h>

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

static std::mutex g_mutex;
static WebgpuRuntime g_rt;
static bool g_loaded = false;
static bool g_attempted = false;
static std::string g_loadError;
// --webgpu-lib / xpupeak_set_webgpu_library: what was last asked for, and
// what is in effect -- the same until a runtime has loaded, fixed after.
static std::string g_requested;
static std::string g_override;

static bool resolveApi(void *lib, WebgpuRuntime &rt, const char *what)
{
  WebgpuApi &api = rt.api;
  std::string missing;
#define XPUPEAK_WEBGPU_RESOLVE_REQ(name)                                      \
  api.name = reinterpret_cast<decltype(&::name)>(xpupeak::dynSym(lib, #name)); \
  if (!api.name)                                                              \
    missing += missing.empty() ? #name : std::string(", ") + #name;
  XPUPEAK_WEBGPU_REQUIRED(XPUPEAK_WEBGPU_RESOLVE_REQ)
#undef XPUPEAK_WEBGPU_RESOLVE_REQ
#define XPUPEAK_WEBGPU_RESOLVE_OPT(name) \
  api.name = reinterpret_cast<decltype(&::name)>(xpupeak::dynSym(lib, #name));
  XPUPEAK_WEBGPU_OPTIONAL(XPUPEAK_WEBGPU_RESOLVE_OPT)
#undef XPUPEAK_WEBGPU_RESOLVE_OPT
  // wgpu-native (known by its own wgpuGetVersion) aborts the process on parts
  // of webgpu.h, so a resolved symbol proves nothing.  See NOTES.md.
  if (void *getVersion = xpupeak::dynSym(lib, "wgpuGetVersion"))
  {
    rt.wgpuNative = true;
    rt.implementation = "wgpu-native";
    // The version its build was stamped with, one byte each for major,
    // minor, patch and build, most significant first: a release's v29.0.1.1
    // returns 0x1d000101.  A build that was not stamped (Homebrew's 29.0.1.1)
    // returns 0, and writes no version rather than a wrong one.
    if (const uint32_t v = reinterpret_cast<uint32_t (*)(void)>(getVersion)())
      rt.version = std::to_string(v >> 24) + "." + std::to_string((v >> 16) & 0xff) + "." +
                   std::to_string((v >> 8) & 0xff) + "." + std::to_string(v & 0xff);
    api.wgpuHasInstanceFeature = nullptr;
    api.wgpuInstanceWaitAny = nullptr;
    api.wgpuInstanceHasWGSLLanguageFeature = nullptr;
  }
  if (!missing.empty())
  {
    g_loadError = std::string(what) + " lacks " + missing +
                  " -- not a compatible WebGPU (webgpu.h) runtime";
    return false;
  }
  return true;
}

static void loadRuntime()
{
  const char *named = g_override.empty() ? nullptr : g_override.c_str();
  const std::string absNamed =
      named ? xpupeak::absoluteModulePath(named) : std::string();

  void *lib = nullptr;
  if (named)
  {
    lib = xpupeak::dynOpen({absNamed.c_str()});
    if (!lib)
      g_loadError = std::string("could not load WebGPU library from '") + absNamed + "'";
  }
  else
  {
    // Check a generic libwebgpu soname first, then known webgpu.h
    // implementations (e.g., wgpu-native, Dawn).  Any other implementation can
    // be selected explicitly via --webgpu-lib.
    lib = xpupeak::dynOpen({
#if defined(_WIN32)
        "webgpu.dll",
        "libwebgpu.dll",
        "wgpu_native.dll",
        "webgpu_dawn.dll",
        "libwebgpu_dawn.dll",
#elif defined(__APPLE__) && TARGET_OS_IPHONE
        // iOS: the app's Frameworks directory, where the Runner's embed phase
        // puts wgpu-native (tools/build_ios_native.sh stages it).  Nothing
        // outside the signed bundle would load, so this is the whole list.
        "@executable_path/Frameworks/libwgpu_native.dylib",
#elif defined(__APPLE__)
        "libwebgpu.dylib",
        "@executable_path/libwebgpu.dylib",
        "@loader_path/libwebgpu.dylib",
        "/opt/homebrew/lib/libwebgpu.dylib",
        "/usr/local/lib/libwebgpu.dylib",
        "libwgpu_native.dylib",
        "@executable_path/libwgpu_native.dylib",
        "@loader_path/libwgpu_native.dylib",
        "/opt/homebrew/lib/libwgpu_native.dylib",
        "/usr/local/lib/libwgpu_native.dylib",
        "libwebgpu_dawn.dylib",
        "@executable_path/libwebgpu_dawn.dylib",
        "@loader_path/libwebgpu_dawn.dylib",
        "/opt/homebrew/lib/libwebgpu_dawn.dylib",
        "/usr/local/lib/libwebgpu_dawn.dylib",
#else
        // Android: the bare soname resolves out of the APK's lib dir, where
        // wgpu-native is when tools/fetch_android_libs.sh staged it.
        "libwebgpu.so",
        "libwgpu_native.so",
        "libwebgpu_dawn.so",
#endif
    });
    if (!lib)
      g_loadError = "WebGPU library not found";
  }
  if (!lib)
    return;

  WebgpuRuntime cur;
  if (!resolveApi(lib, cur, named ? named : "WebGPU library"))
    return;

  cur.lib = lib;
  cur.path = named ? absNamed
                   : xpupeak::dynPath(lib, reinterpret_cast<void *>(cur.api.wgpuCreateInstance));

  // Deliberately never dlclosed: see include/common/dynlib.h.
  g_rt = cur;
  g_loaded = true;
}

void webgpuSetLibraryOverride(const std::string &path)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  g_requested = path;
  // Once a runtime has loaded, the choice waits for the next start
  // (webgpuRuntimeStatus().pending); until then it applies at the next
  // webgpuRuntime().
  if (g_loaded || path == g_override)
    return;
  g_override = path;
  g_attempted = false;
  g_loadError.clear();
}

WebgpuRuntimeStatus webgpuRuntimeStatus()
{
  WebgpuRuntimeStatus st;
  if (const WebgpuRuntime *rt = webgpuRuntime())
  {
    st.available = true;
    st.implementation = rt->implementation;
    st.version = rt->version;
    st.path = rt->path;
  }
  else
  {
    st.error = webgpuLoadDiagnostic();
    if (st.error.empty())
      st.error = "WebGPU library not found";
  }
  std::lock_guard<std::mutex> lock(g_mutex);
  // The loaded file named by another spelling -- or named now, where the
  // default search found it -- is no change.
  if (g_loaded && g_requested != g_override &&
      !(!g_requested.empty() && xpupeak::sameModulePath(g_requested, g_rt.path)))
  {
    st.pending = true;
    st.pendingPath = g_requested;
  }
  return st;
}

void WebgpuPeak::configure(const CliOptions &opts)
{
  if (!opts.webgpuLibPath.empty())
    webgpuSetLibraryOverride(opts.webgpuLibPath);
}

void WebgpuPeak::writeRuntimeStatus(JsonWriter &w)
{
  const WebgpuRuntimeStatus st = webgpuRuntimeStatus();
  w.boolean("available", st.available);
  w.str("implementation", st.implementation);
  w.str("version", st.version);
  w.str("path", st.path);
  w.str("error", st.error);
  if (st.pending)
  {
    w.beginObject("pendingRuntime");
    w.str("path", st.pendingPath);
    w.endObject();
  }
}

std::string webgpuLoadDiagnostic()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_loadError;
}

const WebgpuRuntime *webgpuRuntime()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_attempted)
  {
    g_attempted = true;
    loadRuntime();
  }
  return g_loaded ? &g_rt : nullptr;
}

bool wgpuWaitOne(const WebgpuRuntime &rt, WGPUInstance inst, bool timedWaitAny,
                 WGPUFuture future, const std::atomic<bool> *done)
{
  if (done && done->load(std::memory_order_acquire))
    return true;
  // A null future is a failed request, except on wgpu-native, which returns
  // one for work that is still pending.
  if (future.id == 0 && !rt.wgpuNative)
    return false;
  if (timedWaitAny && rt.api.wgpuInstanceWaitAny)
  {
    WGPUFutureWaitInfo wi = WGPU_FUTURE_WAIT_INFO_INIT;
    wi.future = future;
    WGPUWaitStatus ws = rt.api.wgpuInstanceWaitAny(inst, 1, &wi, UINT64_MAX);
    return ws == WGPUWaitStatus_Success && wi.completed;
  }
  if (!done)
    return false;
  // Fallback when TimedWaitAny is unavailable: pump instance events until done.
  while (!done->load(std::memory_order_acquire))
  {
    rt.api.wgpuInstanceProcessEvents(inst);
    if (!done->load(std::memory_order_acquire))
      std::this_thread::yield();
  }
  return true;
}

#endif // ENABLE_WEBGPU
