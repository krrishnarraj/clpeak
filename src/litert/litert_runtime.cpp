#ifdef ENABLE_LITERT

#include "litert_runtime.h"

#include <common/common.h>
#include <common/dynlib.h>
#include <common/runtime_library.h>

#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "litert/c/internal/litert_runtime_c_api.h"   // LITERT_RUNTIME_ABI_VERSION

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

static std::mutex g_mutex;
// The runtime litertRuntime() hands out: written by the first successful
// load and never again, since the library is fixed for the process from
// then on (litert_runtime.h).
static LitertRuntime g_rt;
// --litert-lib / xpupeak_set_litert_library, fixed by the first library
// that loads (common/runtime_library.h).
static xpupeak::RuntimeLibrary g_lib;
static std::string g_npuDir;     // --litert-npu-dir
static std::string g_npuStage;   // xpupeak_set_litert_npu_stage_dir (Android)
static std::string g_npuResolved; // the vendor directory staged there, if any

static std::string dirOf(const std::string &path)
{
  const size_t s = path.find_last_of("/\\");
  if (s == std::string::npos)
    return "";
  return path.substr(0, s);
}

static bool resolveApi(void *lib, LitertApi &api, const char *what)
{
  std::string missing;
#define XPUPEAK_LITERT_RESOLVE_REQ(name) xpupeak::dynBind(lib, #name, api.name, &missing);
  XPUPEAK_LITERT_REQUIRED(XPUPEAK_LITERT_RESOLVE_REQ)
#undef XPUPEAK_LITERT_RESOLVE_REQ
#define XPUPEAK_LITERT_RESOLVE_OPT(name) xpupeak::dynBind(lib, #name, api.name);
  XPUPEAK_LITERT_OPTIONAL(XPUPEAK_LITERT_RESOLVE_OPT)
#undef XPUPEAK_LITERT_RESOLVE_OPT
  if (!missing.empty())
  {
    g_lib.fail(std::string(what) + " lacks " + missing +
               " -- not a LiteRT runtime this build can drive (compiled "
               "against ABI " LITERT_RUNTIME_ABI_VERSION ")");
    return false;
  }
  return true;
}

// The default search: the platform's conventional names.
static std::vector<std::string> defaultSearch()
{
#if defined(_WIN32)
  return {"libLiteRt.dll", "LiteRt.dll"};
#elif defined(__APPLE__) && TARGET_OS_IPHONE
  // iOS: the app's Frameworks directory, where the Runner's embed phase puts
  // Google's libLiteRt.dylib next to its Metal accelerator
  // (tools/build_ios_native.sh stages both).  dyld expands @executable_path
  // in a dlopen path, and dladdr in loadRuntime() turns it into the real
  // directory the accelerator is then searched in.  Nothing outside the
  // signed bundle would load, so this is the whole list.
  return {"@executable_path/Frameworks/libLiteRt.dylib"};
#elif defined(__APPLE__)
  return xpupeak::macLibrarySearch({"libLiteRt.dylib"});
#else
  // Android: the bare soname resolves out of the APK's lib dir.
  return {"libLiteRt.so"};
#endif
}

static void loadRuntime()
{
  void *lib = g_lib.open("LiteRT", defaultSearch(), "LiteRT library (libLiteRt) not found");
  if (!lib)
    return;

  // A file that lacks the required entry points stays mapped like any
  // other handle.  This is the path that found the rule in common/dynlib.h:
  // the ai-edge-litert 2.2.0 wheel's libLiteRt.so was refused here, dlclosed,
  // and took the process down at exit through the static destructors it had
  // registered and could not retire.
  LitertRuntime cur;
  const std::string &named = g_lib.active();
  if (!resolveApi(lib, cur.api, named.empty() ? "libLiteRt" : named.c_str()))
    return;

  cur.lib = lib;
  cur.path = g_lib.pathOf(lib, reinterpret_cast<void *>(cur.api.LiteRtCreateEnvironment));
  cur.libraryDir = dirOf(cur.path);
  cur.abi11 = cur.api.LiteRtCompiledModelIsNonCpuFullyAccelerated != nullptr;
  cur.abiVersion = cur.abi11 ? "1.1.0" : "1.0.0";
  const char *reported = nullptr;
  if (cur.api.LiteRtGetRuntimeAbiVersion &&
      cur.api.LiteRtGetRuntimeAbiVersion(&reported) == kLiteRtStatusOk && reported && *reported)
    cur.abiVersion = reported;

  // Deliberately never dlclosed: see the header.  The library is fixed from
  // here on.
  g_rt = cur;
  g_lib.adopt(cur.path);
}

void litertSetLibraryOverride(const std::string &path)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  g_lib.choose(path);
}

bool litertPendingLibrary(std::string &path)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_lib.pending())
    return false;
  path = g_lib.requested();
  return true;
}

void litertSetNpuDirOverride(const std::string &dir)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (dir.empty())
  {
    g_npuDir.clear();
    return;
  }
  // Absolute: LiteRT's own loader lists and loads from this directory, and
  // a relative one would name a different place after any directory change.
  // A directory is always a filesystem path (never a loader search token),
  // so this applies even to a bare name.
  std::error_code ec;
  const std::string abs = std::filesystem::absolute(dir, ec).string();
  g_npuDir = ec ? dir : abs;
}

std::string litertNpuDirOverride()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_npuDir;
}

void litertSetNpuStageDir(const std::string &dir)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  g_npuStage = dir;
}

std::string litertNpuStageDir()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_npuStage;
}

void litertSetNpuResolvedDir(const std::string &dir)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  g_npuResolved = dir;
}

std::string litertNpuDir()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_npuDir.empty())
    return g_npuDir;
  if (!g_npuResolved.empty())
    return g_npuResolved;
  return g_lib.loaded() ? g_rt.libraryDir : std::string();
}

const LitertRuntime *litertRuntime()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_lib.load(loadRuntime) ? &g_rt : nullptr;
}

std::string litertLoadDiagnostic()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_lib.error();
}

std::string litertStatusText(const LitertRuntime &rt, LiteRtStatus st)
{
  const char *s = rt.api.LiteRtGetStatusString ? rt.api.LiteRtGetStatusString(st) : nullptr;
  if (s && *s)
    return s;
  return "LiteRT status " + std::to_string((int)st);
}

#endif // ENABLE_LITERT
