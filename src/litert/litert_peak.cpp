#ifdef ENABLE_LITERT

#include "litert_peak.h"
#include "litert_bench.h"
#include "litert_model.h"
#include "litert_runtime.h"
#include "litert_session.h"

#include <common/console_mute.h>
#include <common/dynlib.h>
#include <common/hardware_link.h>
#include <common/host_gpus.h>
#include <common/hardware_names.h>
#include <common/json_writer.h>
#include <common/options.h>
#include <common/vocabulary.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <ostream>

#if defined(__ANDROID__)
#include <dlfcn.h>
#include <sys/system_properties.h>
#endif

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------
// LiteRT does not enumerate hardware.  It has three accelerator slots -- CPU,
// GPU, NPU -- and each is present when its library loads and its first model
// compiles with nothing handed back to the CPU.  So a device here is an
// accelerator that has proved itself on one tiny graph, named for the
// hardware as far as the runtime says what it is: the NPU by whose dispatch
// library is beside the runtime, the GPU by the adapter the WebGPU
// accelerator logs, and otherwise by the plain word for its kind
// (include/common/hardware_names.h).  The GPU's API is the backend reported
// in its compiled model's tensor buffer requirements (Metal, WebGPU, Vulkan,
// OpenCL, OpenGL).  Accelerators
// first, CPU last, like every other backend.

namespace
{

// Which vendor dispatch libraries sit in the NPU directory.  LiteRT loads
// libLiteRtDispatch_<Vendor>; the file name is the only place the vendor's
// identity is written down before a model compiles.
struct NpuVendor
{
  const char     *fileTag;   // in libLiteRtDispatch_<fileTag>
  xpupeak::Vendor vendor;

  const xpupeak::NpuUnit &unit() const { return *xpupeak::npuUnitOf(vendor); }
};
const NpuVendor kNpuVendors[] = {
    {"Qualcomm", xpupeak::Vendor::Qualcomm},
    {"MediaTek", xpupeak::Vendor::Mediatek},
    {"GoogleTensor", xpupeak::Vendor::Google},
    {"Samsung", xpupeak::Vendor::Samsung},
    {"IntelOpenvino", xpupeak::Vendor::Intel},
};

// Which vendors' dispatch libraries sit in `dir`, in the table's order.  A
// directory listing first; where there is no directory to list -- an
// Android app's libraries stay inside the APK ("base.apk!/lib/arm64-v8a",
// which the linker opens but no directory iterator can) -- each vendor's
// library is tried by name, the way LiteRT itself will open it.  More than
// one is normal: tools/fetch_android_libs.sh stages every vendor's shim, and
// only the one for the silicon underneath will bring up a device.
std::vector<const NpuVendor *> findNpuVendors(const std::string &dir)
{
  std::vector<const NpuVendor *> found;
  if (dir.empty())
    return found;
  std::error_code ec;
  std::filesystem::directory_iterator it(dir, ec), end;
  if (!ec)
  {
    std::vector<std::string> names;
    for (; !ec && it != end; it.increment(ec))
    {
      // On Windows string() throws for a name the ANSI code page cannot
      // spell; no shim is named that way, so such a file is passed over.
      try
      {
        names.push_back(it->path().filename().string());
      }
      catch (const std::system_error &)
      {
      }
    }
    for (const auto &v : kNpuVendors)
      for (const std::string &name : names)
        if ((name.rfind("libLiteRtDispatch_", 0) == 0 || name.rfind("LiteRtDispatch", 0) == 0) &&
            name.find(v.fileTag) != std::string::npos)
        {
          found.push_back(&v);
          break;
        }
    return found;
  }
  for (const auto &v : kNpuVendors)
  {
    const std::string name = std::string("libLiteRtDispatch_") + v.fileTag + ".so";
    const std::string full = dir + "/" + name;
    if (xpupeak::dynOpen({full.c_str(), name.c_str()}))
      found.push_back(&v);
  }
  return found;
}

// Does a file name carry a vendor's tag, however the vendor spelled it?
// The shims are not consistent among themselves: Google's dispatch library
// is libLiteRtDispatch_GoogleTensor.so and its compiler plugin
// libLiteRtCompilerPlugin_google_tensor.so.  Case and underscores are
// dropped from both sides before comparing.
bool nameCarriesTag(const std::string &name, const std::string &tag)
{
  auto squash = [](const std::string &in) {
    std::string out;
    for (char c : in)
      if (c != '_')
        out += (char)std::tolower((unsigned char)c);
    return out;
  };
  return squash(name).find(squash(tag)) != std::string::npos;
}

#if defined(__ANDROID__)
// Why one vendor's shims in `dir` would not load, or empty.  LiteRT does
// say, but as the cause of an error several layers up, beside whatever
// failed after it; the linker's own sentence is the reason a person needs
// -- a shim missing a library it is linked against reads `dlopen failed:
// library "libQnnIr.so" not found` (LiteRT 2.2.0's Qualcomm plugin, packaged
// without that QNN library) -- so each is opened here first, with the flags LiteRT opens it with on
// Android (litert_dispatch.cc, compiler_plugin.cc).  The handles stay open:
// LiteRT opens the same files next and is handed them.  Android only:
// elsewhere LiteRT opens a compiler plugin RTLD_DEEPBIND, which only the
// first load of a library decides.
std::string npuShimLoadFailure(const std::string &dir, const NpuVendor &v)
{
  std::error_code ec;
  std::filesystem::directory_iterator it(dir, ec), end;
  for (; !ec && it != end; it.increment(ec))
  {
    const std::string name = it->path().filename().string();
    const bool dispatch = name.rfind("libLiteRtDispatch_", 0) == 0;
    const bool plugin = name.rfind("libLiteRtCompilerPlugin_", 0) == 0;
    if ((!dispatch && !plugin) || !nameCarriesTag(name, v.fileTag))
      continue;
    const int flags = dispatch ? RTLD_NOW | RTLD_LOCAL : RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE;
    if (!dlopen(it->path().c_str(), flags))
    {
      const char *why = dlerror();
      return std::string(dispatch ? "the dispatch library " : "the compiler plugin ") + name +
             " does not load: " + (why ? why : "the linker gave no reason");
    }
  }
  return std::string();
}
#endif

// Which vendor's NPU this device carries, from the system's own answer.
// `ro.soc.manufacturer` (Android 12+, Build.SOC_MANUFACTURER) says "Google",
// "QTI", "Mediatek", "Samsung"; the shims are named after the same vendors.
// Null when the property is absent or names nobody in the table -- which is
// not a guess: the caller then leaves LiteRT to its own choice.
const NpuVendor *vendorOfThisSoc(std::string *socModel)
{
#if defined(__ANDROID__)
  char buf[PROP_VALUE_MAX] = {0};
  if (socModel && __system_property_get("ro.soc.model", buf) > 0)
    *socModel = buf;
  buf[0] = 0;
  if (__system_property_get("ro.soc.manufacturer", buf) <= 0)
    return nullptr;
  std::string maker;
  for (const char *c = buf; *c; c++)
    maker += (char)std::tolower((unsigned char)*c);
  using xpupeak::Vendor;
  struct { const char *needle; Vendor vendor; } const kMakers[] = {
      {"google", Vendor::Google},     {"qti", Vendor::Qualcomm},    {"qualcomm", Vendor::Qualcomm},
      {"mediatek", Vendor::Mediatek}, {"samsung", Vendor::Samsung}, {"intel", Vendor::Intel},
  };
  for (const auto &m : kMakers)
    if (maker.find(m.needle) != std::string::npos)
      for (const auto &v : kNpuVendors)
        if (v.vendor == m.vendor)
          return &v;
  return nullptr;
#else
  (void)socModel;
  return nullptr;
#endif
}

// One vendor's shims in a directory of their own (Android).  LiteRT loads
// the first libLiteRtDispatch_* it lists in the dispatch directory, so an
// app that packages every vendor's shims -- the one APK that serves a
// Pixel and a Snapdragon alike -- has to hand it a directory holding one
// vendor's, and the app's lib dir is not that.  With a stage directory
// given (litertSetNpuStageDir: the app's support directory) and more than
// one vendor beside the runtime, the SoC's vendor gets `<stage>/<tag>/`
// holding links to its packaged files.  Links, not copies: the lib dir
// moves with every install, so the links are remade at every launch, and
// nothing is duplicated.  With one vendor or none, nothing changes.
//
// The Qualcomm runtime's Hexagon-side libraries (libQnnHtpV*Skel.so) stay
// in the lib dir, and the DSP's loader finds them through
// ADSP_LIBRARY_PATH: LiteRT points that at the dispatch directory unless it
// is already set, in which case it prepends -- so it is set here first, to
// the lib dir, and the ONNX QNN plugin honours an existing value the same
// way.
void litertStageNpuVendor(const LitertRuntime &rt, std::string *socModel)
{
  litertSetNpuResolvedDir("");
  if (!litertNpuDirOverride().empty())
    return;
  const std::string stage = litertNpuStageDir();
  const std::vector<const NpuVendor *> present = findNpuVendors(rt.libraryDir);
  const NpuVendor *pick = vendorOfThisSoc(socModel);
  if (present.size() <= 1 || stage.empty())
    return;
  if (!pick)
  {
    XPUPEAK_VLOG("litert: %zu vendors' NPU shims beside the runtime and no SoC vendor "
                 "to choose by (ro.soc.manufacturer); LiteRT loads the first it lists\n",
                 present.size());
    return;
  }
  if (std::find(present.begin(), present.end(), pick) == present.end())
  {
    XPUPEAK_VLOG("litert: this SoC is %s's and no %s shim is beside the runtime\n",
                 pick->unit().maker, pick->unit().maker);
    return;
  }

  std::error_code ec;
  const std::filesystem::path dir = std::filesystem::path(stage) / pick->fileTag;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  if (ec)
  {
    XPUPEAK_VLOG("litert: cannot stage %s's shims in %s: %s\n", pick->unit().maker,
                 dir.string().c_str(), ec.message().c_str());
    return;
  }
  int linked = 0;
  std::filesystem::directory_iterator it(rt.libraryDir, ec), end;
  for (; !ec && it != end; it.increment(ec))
  {
    const std::string name = it->path().filename().string();
    const bool shim = name.rfind("libLiteRtDispatch_", 0) == 0 ||
                      name.rfind("libLiteRtCompilerPlugin_", 0) == 0;
    if (!shim || !nameCarriesTag(name, pick->fileTag))
      continue;
    std::error_code lec;
    std::filesystem::create_symlink(it->path(), dir / name, lec);
    if (lec)
      XPUPEAK_VLOG("litert: cannot link %s into %s: %s\n", name.c_str(),
                   dir.string().c_str(), lec.message().c_str());
    else
      linked++;
  }
  if (!linked)
    return;
#if !defined(_WIN32)
  if (pick->vendor == xpupeak::Vendor::Qualcomm)
    setenv("ADSP_LIBRARY_PATH", rt.libraryDir.c_str(), /*overwrite=*/0);
#endif
  XPUPEAK_VLOG("litert: staged %d of %s's shims in %s for this SoC\n", linked,
               pick->unit().maker, dir.string().c_str());
  litertSetNpuResolvedDir(dir.string());
}

// Whether LiteRT loaded the GPU accelerator library named by `stem`
// ("LiteRtWebGpuAccelerator") into this process, by its bare name or beside
// the runtime.  On Windows with and without the lib prefix: the runtime
// itself is found under both spellings there (litert_runtime.cpp).
bool gpuAcceleratorLoaded(const LitertRuntime &rt, const char *stem)
{
#if defined(_WIN32)
  const std::string names[] = {std::string("lib") + stem + ".dll", std::string(stem) + ".dll"};
#elif defined(__APPLE__)
  const std::string names[] = {std::string("lib") + stem + ".dylib"};
#else
  const std::string names[] = {std::string("lib") + stem + ".so"};
#endif
  for (const std::string &name : names)
  {
    const std::string full =
        rt.libraryDir.empty() ? std::string() : (std::filesystem::path(rt.libraryDir) / name).string();
    if (xpupeak::dynIsLoaded({name.c_str(), full.c_str()}))
      return true;
  }
  return false;
}

// Whether LiteRT loaded its OpenCL / ClGl GPU accelerator into this process.
// Used only before probing an ABI 1.0.0 (LiteRT 2.2.0) runtime, where that
// accelerator crashes inside strlen if no OpenCL library is loadable.
bool openClGpuAcceleratorLoaded(const LitertRuntime &rt)
{
  return gpuAcceleratorLoaded(rt, "LiteRtClGlAccelerator") ||
         gpuAcceleratorLoaded(rt, "LiteRtOpenClAccelerator");
}

// The GPU API from the accelerator library LiteRT loaded, for a probe whose
// buffer requirements name no GPU memory.  The WebGPU accelerator's crash
// fences (constant sharing, the composite, kWebGpuRunsPerRead) key on this
// name, so it is asked before OpenCL: LiteRT's registry may leave an OpenCL
// candidate it tried mapped, and a fence wrongly applied costs a row's speed
// where one wrongly missed costs the process.
std::string gpuBackendFromLoadedLibrary(const LitertRuntime &rt)
{
  if (gpuAcceleratorLoaded(rt, "LiteRtMetalAccelerator"))
    return "Metal";
  if (gpuAcceleratorLoaded(rt, "LiteRtWebGpuAccelerator"))
    return "WebGPU";
  if (gpuAcceleratorLoaded(rt, "LiteRtVulkanAccelerator"))
    return "Vulkan";
  if (openClGpuAcceleratorLoaded(rt))
    return "OpenCL";
  return std::string();
}

// The adapter LiteRT's WebGPU accelerator selected, from the line it logs
// as it brings its device up at an environment's first compiled model
// (LiteRT 2.3.0, Dawn on Vulkan):
//
//   ... environment.cc:532] Selected adapter: NVIDIA GeForce RTX 5060,
//   arch=blackwell, vendor=nvidia, backend=Vulkan, adapterType=Discrete GPU
//
// The C API names no adapter, and the accelerator carries its own Dawn and
// exports none of it, so this line is the only word on which GPU it took.
// Fills the name, Dawn's vendor word and whether the adapter is integrated;
// false when the log has no such line (the Metal and OpenCL accelerators).
bool litertSelectedAdapter(const std::string &log, litert_device_info_t &dev)
{
  static const std::string kTag = "Selected adapter: ";
  const size_t at = log.find(kTag);
  if (at == std::string::npos)
    return false;
  const size_t begin = at + kTag.size();
  size_t end = log.find('\n', begin);
  if (end == std::string::npos)
    end = log.size();
  const std::string line = log.substr(begin, end - begin);
  auto field = [&](const char *key) {
    const std::string k = std::string(", ") + key + "=";
    const size_t p = line.find(k);
    if (p == std::string::npos)
      return std::string();
    const size_t v = p + k.size();
    const size_t e = line.find(',', v);
    std::string s = line.substr(v, e == std::string::npos ? std::string::npos : e - v);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
      s.pop_back();
    return s;
  };
  const size_t comma = line.find(", arch=");
  std::string name = line.substr(0, comma == std::string::npos ? line.find(',') : comma);
  while (!name.empty() && std::isspace(static_cast<unsigned char>(name.back())))
    name.pop_back();
  if (name.empty())
    return false;
  dev.displayName = name;
  dev.adapterVendor = field("vendor");
  const std::string type = field("adapterType");
  if (type == "Discrete GPU")
    dev.adapterIntegrated = 0;
  else if (type == "Integrated GPU")
    dev.adapterIntegrated = 1;
  // A CPU adapter (llvmpipe, SwiftShader) is software on the host: no GPU's
  // vendor is said for it, so it links to no GPU.
  if (type == "CPU")
    dev.adapterVendor.clear();
  return true;
}

// Which of a Windows machine's GPUs the accelerator took, where its log
// leaves more than one: it said nothing, or named a vendor with two GPUs
// here.  It is given 64 MB of weights and the OS asked, before and after,
// what this process holds on each GPU (include/common/host_gpus.h): the one
// that grew by them is the one it runs on, whatever API it reached it by.
// Nothing is concluded where the answer is not one GPU.
void litertAdapterByMemory(const LitertRuntime &rt, litert_device_info_t &dev)
{
  const std::vector<xpupeak::HostGpuUse> before = xpupeak::probeHostGpuUse();
  HardwareFacts said;
  said.vendorName = dev.adapterVendor;
  xpupeak::Vendor vendor, v;
  const bool vendorSaid = xpupeak::vendorOf(said, vendor);
  auto possible = [&](const xpupeak::HostGpu &g) {
    return !vendorSaid || (xpupeak::vendorOf(g.facts, v) && v == vendor);
  };
  size_t could = 0;
  for (const xpupeak::HostGpuUse &u : before)
    could += possible(u.gpu) ? 1 : 0;
  if (could < 2)
    return;   // the linker joins it to the one there is

  const int64_t kDim = 4096, kRows = 64;
  const LitertPlan plan = litertPlanFor(LitertFormat::Fp32, dev.accel);
  xpupeak::MlBuild build({"litert-probe", "fp32", "adapter"}, xpupeak::MlBuildPlan::first(0.0));
  auto bytes = litertPlainMatMulModel(plan, kRows, kDim, kDim, nullptr);
  std::string err;
  std::unique_ptr<LitertSession> s;
  build.run(
      [&] { return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(plan), err)) != nullptr; });
  const std::vector<float> x((size_t)(kRows * kDim), 0.5f);
  if (!s || !s->onDevice() || !s->writeInput(0, x.data(), x.size() * sizeof(float), err) || !s->run(err))
  {
    XPUPEAK_VLOG("litert: which of %zu GPUs the accelerator took is not known: the graph to tell by did not run%s%s\n",
                 could, err.empty() ? "" : ": ", err.c_str());
    return;
  }
  const std::vector<xpupeak::HostGpuUse> after = xpupeak::probeHostGpuUse();
  const uint64_t weights = (uint64_t)(kDim * kDim) * sizeof(float);
  const int took = xpupeak::gpuThatTook(before, after, weights);
  for (size_t i = 0; i < after.size() && after.size() == before.size(); i++)
    XPUPEAK_VLOG("litert: given %.0f MB of weights, this process went from %.1f to %.1f MB on the %s\n",
                 (double)weights / 1048576.0, (double)before[i].bytes / 1048576.0,
                 (double)after[i].bytes / 1048576.0, after[i].gpu.name.c_str());
  if (took < 0 || !possible(after[(size_t)took].gpu))
  {
    XPUPEAK_VLOG("litert: which of %zu GPUs the accelerator took is not known: no one GPU took the weights\n", could);
    return;
  }
  const xpupeak::HostGpu &gpu = after[(size_t)took].gpu;
  dev.adapterLuid = gpu.identity.luid;
  if (!vendorSaid && !gpu.name.empty())
    dev.displayName = gpu.name;
}

// The usable-device list, probed once per runtime and NPU directory.  The
// runtime is identified by its library handle, not by the address of the
// record litertRuntime() returns: that record is the loader's one static,
// so its address is the same whichever library is loaded into it, while a
// handle is unique per mapped file and never unmapped (common/dynlib.h).
// Both can change between GUI runs (Settings: library, NPU directory), and
// each change means a fresh probe -- the accelerators a runtime brings are
// that runtime's.
std::mutex g_devMutex;
bool g_devProbed = false;
const void *g_devRuntime = nullptr;   // LitertRuntime::lib
std::string g_devNpuDir;
std::vector<litert_device_info_t> g_devs;
std::vector<std::pair<litert_device_info_t, std::string>> g_skipped;

// One tiny fp32 graph on the accelerator.  For GPU accelerators, records the
// concrete backend API from the compiled session's tensor buffer requirements,
// or failing that from the accelerator library that loaded.
bool probeAccel(const LitertRuntime &rt, litert_device_info_t &dev, std::string &reason)
{
  const LitertPlan plan = litertPlanFor(LitertFormat::Fp32, dev.accel);
  std::string err;
  // The accelerator's viability, before any device run: a first build, never
  // capped and not recorded.
  xpupeak::MlBuild build({"litert-probe", "fp32", "trivial"}, xpupeak::MlBuildPlan::first(0.0));
  auto bytes = litertTrivialModel(plan, 64);
  std::unique_ptr<LitertSession> s;
  build.run(
      [&] { return (s = LitertSession::create(rt, dev, std::move(bytes), litertConfigFor(plan), err)) != nullptr; });
  if (!s)
  {
    reason = err;
    return false;
  }
  if (!s->onDevice())
  {
    reason = "the accelerator loaded but took no operation of a one-node graph (" +
             s->offDevice() + ")";
    return false;
  }
  std::vector<float> x(64, 0.5f);
  if (!s->writeInput(0, x.data(), x.size() * 4, err) || !s->run(err))
  {
    reason = "a one-node graph did not run: " + err;
    return false;
  }
  if (dev.accel == LitertAccel::Gpu)
  {
    dev.vendor = s->gpuBackend();
    if (dev.vendor.empty())
    {
      dev.vendor = gpuBackendFromLoadedLibrary(rt);
      XPUPEAK_VLOG("litert: the GPU probe's buffer requirements name no GPU memory; %s\n",
                   dev.vendor.empty() ? "no known accelerator library is loaded either"
                                      : ("named from the loaded accelerator library: " + dev.vendor).c_str());
    }
    // The probe is the environment's first model, which is where the WebGPU
    // accelerator brings its device up.
    if (litertSelectedAdapter(s->creationLog() + litertEnvironmentLog(LitertAccel::Gpu), dev))
      XPUPEAK_VLOG("litert: the GPU accelerator selected the %s adapter (%s)\n",
                   dev.adapterIntegrated == 0   ? "discrete"
                   : dev.adapterIntegrated == 1 ? "integrated"
                                                : "unclassified",
                   dev.adapterVendor.empty() ? "no GPU vendor" : dev.adapterVendor.c_str());
    // Not while the first session lives: its memory is part of `before`.
    s.reset();
    litertAdapterByMemory(rt, dev);
  }
  return true;
}

} // namespace

std::vector<litert_device_info_t> litertUsableDevices(
    const LitertRuntime &rt, std::vector<std::pair<litert_device_info_t, std::string>> *skipped)
{
  std::lock_guard<std::mutex> lock(g_devMutex);
  if (!g_devProbed || g_devRuntime != rt.lib || g_devNpuDir != litertNpuDir())
  {
    g_devProbed = true;
    g_devRuntime = rt.lib;
    g_devNpuDir = litertNpuDir();
    g_devs.clear();
    g_skipped.clear();

    // NPU: only when a vendor dispatch library is there to be loaded; LiteRT
    // otherwise logs a request for DispatchLibraryDir and takes the graph
    // on the CPU, which the fallback guard would catch one step later.
    // LiteRT itself picks the library: it lists the directory and loads the
    // first libLiteRtDispatch_* it finds (litert_dispatch.cc, with a warning
    // when there are several), once per process.  So the device is whatever
    // it loaded -- its log names the path -- and a directory holding one
    // vendor's shim is the way to choose, which litertStageNpuVendor
    // arranges on a phone carrying several.
    {
      litert_device_info_t dev;
      dev.accel = LitertAccel::Npu;
      dev.typeStr = "NPU";
      dev.deviceType = DeviceType::Npu;
      std::string socModel;
      litertStageNpuVendor(rt, &socModel);
      g_devNpuDir = litertNpuDir();
      dev.socModel = socModel;
      const std::vector<const NpuVendor *> vendors = findNpuVendors(litertNpuDir());
      if (vendors.empty())
      {
        dev.displayName = xpupeak::kindName(dev.deviceType);
        g_skipped.emplace_back(dev, "no libLiteRtDispatch_<vendor> library in " +
                                        (litertNpuDir().empty() ? std::string("the runtime's directory")
                                                                : litertNpuDir()) +
                                        "; --litert-npu-dir names where the vendor runtime is");
      }
      else
      {
        dev.vendor = vendors.front()->unit().maker;
        dev.displayName = vendors.front()->unit().name;
        std::string reason;
#if defined(__ANDROID__)
        // With one vendor's shims they are the ones LiteRT will open.
        if (vendors.size() == 1)
          reason = npuShimLoadFailure(litertNpuDir(), *vendors.front());
        const bool ok = reason.empty() && probeAccel(rt, dev, reason);
#else
        const bool ok = probeAccel(rt, dev, reason);
#endif
        // Which shim LiteRT actually loaded, from its own log line.
        const std::string envLog = litertEnvironmentLog(LitertAccel::Npu);
        for (const auto &v : kNpuVendors)
          if (envLog.find(std::string("libLiteRtDispatch_") + v.fileTag) != std::string::npos ||
              envLog.find(std::string("LiteRtDispatch_") + v.fileTag) != std::string::npos)
          {
            dev.vendor = v.unit().maker;
            dev.displayName = v.unit().name;
            break;
          }
        if (ok)
          g_devs.push_back(dev);
        else
        {
          if (vendors.size() > 1)
            reason += " (several vendors' dispatch libraries are staged in " + litertNpuDir() +
                      " and LiteRT loads the first it lists; stage only the one for this device)";
          g_skipped.emplace_back(dev, reason);
        }
      }
    }

    // GPU: the accelerator library beside the runtime, whichever API it is
    // built on.  The environment comes up first, on its own: LiteRT 2.2.0's
    // OpenCL accelerator dereferences a null (strlen inside
    // libLiteRtClGlAccelerator) when it compiles a model on a machine with no
    // OpenCL library at all rather than declining.  So when that library is
    // loaded in an ABI 1.0.0 runtime, an OpenCL library has to be loadable
    // before a model is sent to it.  After probing, the compiled session's
    // tensor buffer requirements identify the concrete GPU API.
    {
      litert_device_info_t dev;
      dev.accel = LitertAccel::Gpu;
      dev.typeStr = "GPU";
      dev.deviceType = DeviceType::Gpu;
      dev.displayName = xpupeak::kindName(dev.deviceType);
      std::string reason;
      bool ok = litertPrepareEnvironment(rt, dev.accel, reason);
      if (ok && !rt.abi11 && openClGpuAcceleratorLoaded(rt))
      {
        void *cl = xpupeak::dynOpen({
#if defined(__ANDROID__)
            "libOpenCL.so", "libOpenCL-pixel.so", "libOpenCL-car.so",
#elif defined(_WIN32)
            "OpenCL.dll",
#else
            "libOpenCL.so.1", "libOpenCL.so",
#endif
        });
        if (!cl)
        {
          ok = false;
          reason = "LiteRT's GPU accelerator here is the OpenCL one and no OpenCL library can be "
                   "loaded; this LiteRT's accelerator crashes rather than declining in that case "
                   "(2.3.0 runs on OpenGL ES instead), so no model is sent to it";
        }
        // The handle is kept: the accelerator dlopens the same library.
      }
      if (ok && probeAccel(rt, dev, reason))
        g_devs.push_back(dev);
      else
        g_skipped.emplace_back(dev, reason);
    }

    // CPU: XNNPACK, built into the runtime.
    {
      litert_device_info_t dev;
      dev.accel = LitertAccel::Cpu;
      dev.typeStr = "CPU";
      dev.deviceType = DeviceType::Cpu;
      dev.displayName = xpupeak::kindName(dev.deviceType);
      std::string reason;
      if (probeAccel(rt, dev, reason))
        g_devs.push_back(dev);
      else
        g_skipped.emplace_back(dev, reason);
    }
  }
  if (skipped)
    *skipped = g_skipped;
  return g_devs;
}

LitertRuntimeStatus litertRuntimeStatus()
{
  LitertRuntimeStatus st;
  if (const LitertRuntime *rt = litertRuntime())
  {
    st.available = true;
    st.version = "ABI " + rt->abiVersion;
    st.path = rt->path;
  }
  else
  {
    st.error = litertLoadDiagnostic();
    if (st.error.empty())
      st.error = "LiteRT library not found";
  }
  st.pending = litertPendingLibrary(st.pendingPath);
  return st;
}

void LitertPeak::configure(const CliOptions &opts)
{
  if (!opts.litertLibPath.empty())
    litertSetLibraryOverride(opts.litertLibPath);
  if (!opts.litertNpuDir.empty())
    litertSetNpuDirOverride(opts.litertNpuDir);
}

void LitertPeak::writeRuntimeStatus(JsonWriter &w)
{
  const LitertRuntimeStatus st = litertRuntimeStatus();
  w.boolean("available", st.available);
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

// A library chosen after this one loaded: asked for and not loaded, which
// a listing and a run say out loud.
static std::string pendingNote()
{
  std::string path;
  if (!litertPendingLibrary(path))
    return std::string();
  return (path.empty() ? std::string("the library the default search finds") : path) +
         " takes effect the next time XpuPeak starts: one process keeps the "
         "LiteRT it loaded first";
}

// The API LiteRT's GPU accelerator runs on, from the backend its compiled
// model's tensor buffer requirements name (LitertSession::gpuBackend()), as a
// `software.native_api` word.  Its OpenGL path
// is the GPU delegate's GL backend, OpenGL ES 3.1 compute shaders.
static const char *litertNativeApi(const std::string &backend)
{
  using xpupeak::NativeApi;
  if (backend == "OpenCL") return xpupeak::toString(NativeApi::Opencl);
  if (backend == "OpenGL") return xpupeak::toString(NativeApi::Opengles);
  if (backend == "Metal")  return xpupeak::toString(NativeApi::Metal);
  if (backend == "WebGPU") return xpupeak::toString(NativeApi::Webgpu);
  if (backend == "Vulkan") return xpupeak::toString(NativeApi::Vulkan);
  return "";
}

// An accelerator as the listing and a run both describe it
// (include/common/AGENTS.md § What a backend describes at beginDevice()).
//
// Who it is (include/common/hardware_link.h).  LiteRT's C API names no
// adapter, so it is what the accelerator is for: the NPU is the SoC's, a GPU
// delegate on Android the SoC's GPU, and elsewhere -- Metal on Apple, WebGPU
// on a desktop -- the platform's default GPU, which joins the run's only GPU
// and never one of several.  The WebGPU accelerator's log says which adapter
// it selected (litertSelectedAdapter), and that adapter's vendor joins the
// device to the one GPU of that vendor, however many GPUs the run has.  The
// CPU is the host.  The NPU's vendor is whose dispatch library LiteRT loaded.
//
// How it is reached: the accelerator, and for the GPU the API its
// accelerator library runs on.  No driver: LiteRT reports no version of its
// own, and the vendor's NPU runtime none through it.  The properties are the
// C API's version (what the library exports says which LiteRT it is, and
// which of its faults stay fenced) and the NPU's SoC model, where Android
// gives one.
static DeviceDescription litertDescribe(const LitertRuntime &rt, const litert_device_info_t &dev,
                                        int index)
{
  DeviceDescription d;
  d.name  = dev.displayName;
  d.index = index;
  d.type  = dev.deviceType;
  switch (dev.accel)
  {
  case LitertAccel::Npu:
    d.identity.socNpu = true;
    d.facts.vendorName = dev.vendor;
    d.software.accelerator = "npu";
    break;
  case LitertAccel::Gpu:
#if defined(__ANDROID__)
    d.identity.socGpu = true;
#else
    d.identity.defaultGpu = true;
#endif
    // The adapter its WebGPU environment says it selected: its vendor is
    // what links it to the one GPU of that vendor the other backends see.
    d.facts.vendorName = dev.adapterVendor;
    d.identity.luid    = dev.adapterLuid;
    d.facts.integrated = dev.adapterIntegrated;
    d.software.accelerator = "gpu";
    d.software.nativeApi   = litertNativeApi(dev.vendor);
    break;
  case LitertAccel::Cpu:
    d.identity.host = true;
    d.software.accelerator = "cpu";
    break;
  }
  d.properties.push_back({"C API version", rt.abiVersion});
  if (!dev.socModel.empty())
    d.properties.push_back({"SoC model", dev.socModel});
  return d;
}

// ---------------------------------------------------------------------------
// LitertPeak
// ---------------------------------------------------------------------------

LitertPeak::LitertPeak() = default;
LitertPeak::~LitertPeak() = default;

void LitertPeak::applyOptions(const CliOptions &opts)
{
  Peak::applyOptions(opts);
  // This backend's budget is the longest one run may hold a GPU
  // (gpuRunCapUs): --max-time-ml-gpu, not the GPU backends' --max-time-gpu.
  targetTimeUs = opts.targetTimeUsMlGpu;
}

int LitertPeak::runAll()
{
  const LitertRuntime *rt = litertRuntime();
  if (!rt)
  {
    const std::string why = litertLoadDiagnostic();
    return unavailable(xpupeak::BackendStatus::NoRuntime,
                       why.empty() ? "LiteRT library (libLiteRt) not found" : why);
  }

  const std::string pending = pendingNote();
  if (!pending.empty())
    log->note("LiteRT: " + pending + "\n");

  std::vector<std::pair<litert_device_info_t, std::string>> skipped;
  auto devs = litertUsableDevices(*rt, &skipped);
  // Verbose only: an accelerator this machine has no library or silicon for
  // is the normal case, not a warning.
  for (const auto &sk : skipped)
    XPUPEAK_VLOG("LiteRT: skipping %s (%s)\n", sk.first.displayName.c_str(), sk.second.c_str());
  if (devs.empty())
    return unavailable(xpupeak::BackendStatus::NoDevice, "no accelerator could run a model");

  auto backendScope = log->beginBackend("LiteRT");

  // The fills round to half in hardware where there is hardware for it
  // (include/common/float_formats.h); once per run, under --verbose, say so
  // if it ever disagrees with the routine it stands in for (it should not:
  // both are IEEE round-to-nearest).
  if (xpupeak::verboseEnabled() && !xpupeak::halfConversionsAgree())
    XPUPEAK_VLOG("LiteRT: the hardware fp16 conversion disagrees with the reference routine\n");

  for (int idx = 0; idx < (int)devs.size(); idx++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(idx))
      continue;

    const litert_device_info_t &dev = devs[idx];

    benchmark_config_t cfg = benchmark_config_t::forDevice(dev.deviceType);
    cfg.targetTimeUs = targetTimeUs;

    const DeviceDescription desc = litertDescribe(*rt, dev, idx);
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;
    // Every session this accelerator builds, for the rest of its run.
    xpupeak::MlBuildDevice buildDevice(dev.displayName);

    // LiteRT's accelerator delegates narrate on stderr from their own worker
    // threads, asynchronously -- weight-upload and kernel-compile threads
    // print between and after the calls that spawned them, so no per-call mute
    // can bracket it, and the desktop wheels export no sink logger to divert
    // it either.  One stderr-only scope over the device's whole benchmark
    // silences that noise (the result table is on stdout and stays visible)
    // and watches for the phrases a lost accelerator prints.  A WebGPU device
    // that exhausts Vulkan's file descriptors is the reason this matters: it
    // is lost, keeps returning success from invokes that compute nothing, and
    // would otherwise publish an impossible rate under a clean-looking table.
    static const std::vector<std::string> kLossMarkers = {
        "is lost", "Failed to invoke", "failed to invoke",
        "OUT_OF_HOST_MEMORY", "Ran out of file descriptors",
    };
    bool deviceLost = false;
    {
      // Mute every device's scope, not just the accelerators': a lost GPU's
      // Dawn worker threads keep logging asynchronously after its own tests
      // end, into the next device's (the CPU's) scope, so leaving the CPU
      // unmuted lets that spill through.  Only an accelerator's own scope
      // watches for the loss markers, though -- a marker that leaks into the
      // CPU's scope is the GPU's dying breath, not a CPU fault.
      xpupeak::ScopedConsoleMute devMute(
          xpupeak::ScopedConsoleMute::Capture::Verbose,
          dev.accel == LitertAccel::Cpu ? std::vector<std::string>{} : kLossMarkers,
          /*stderrOnly=*/true);

      // Run one benchmark, then let a device that has just announced its loss
      // stop the rest: every later test on it would only compile models it
      // cannot run and reprint the same failure.
      auto phase = [&](Benchmark b, int (LitertPeak::*fn)(const LitertRuntime &,
                                                          const litert_device_info_t &,
                                                          benchmark_config_t &)) {
        if (deviceLost || xpupeak::cancelRequested())
          return;
        if (auto run = admit(b))
        {
          (this->*fn)(*rt, dev, cfg);
          if (devMute.sawWatched())
            deviceLost = true;
        }
      };

      // ---- Compute (FLOPS + OPS) -------------------------------------------
      phase(Benchmark::Gemm, &LitertPeak::runGemm);
      phase(Benchmark::Conv, &LitertPeak::runConv);
      // ---- What the speed rows cost in accuracy ----------------------------
      phase(Benchmark::NumericError, &LitertPeak::runNumericError);
      // ---- AI composite (whole transformer block) --------------------------
      phase(Benchmark::TransformerBlock, &LitertPeak::runBlock);
      // ---- Bandwidth -------------------------------------------------------
      phase(Benchmark::GlobalBW, &LitertPeak::runMemoryBandwidth);
      phase(Benchmark::TransferBW, &LitertPeak::runTransferBandwidth);
      // ---- Latency ---------------------------------------------------------
      phase(Benchmark::KernelLatency, &LitertPeak::runDispatchLatency);
    }

    // The accelerator's environment goes with its device.  Nothing needs it
    // once the device's tests are done -- a later run rebuilds it -- and
    // while it lives it holds the accelerator: the GPU's memory, the Dawn or
    // OpenCL device, and on Linux the file descriptors those keep.  A WebGPU
    // device that died by exhausting the process's descriptors ("Ran out of
    // file descriptors", VK_ERROR_OUT_OF_HOST_MEMORY) had, when its
    // environment lived on, taken every ONNX GPU provider that ran after it
    // in the same process down with it.  Tearing the environment down is
    // the one thing that can hand any of that back, so it happens here for
    // a lost device and a healthy one alike, and the descriptor count says
    // how much came back.
    unsigned long fdsBefore = 0, fdsAfter = 0, fdLimit = 0;
    const bool fdsKnown = xpupeak::openFileDescriptors(fdsBefore, fdLimit);
    {
      xpupeak::ScopedConsoleMute mute;
      litertResetEnvironment(*rt, dev.accel);
    }
    if (fdsKnown)
    {
      (void)xpupeak::openFileDescriptors(fdsAfter, fdLimit);
      XPUPEAK_VLOG("litert[%s]: environment released; %lu open file descriptors, %lu before"
                   "%s\n",
                   dev.displayName.c_str(), fdsAfter, fdsBefore,
                   fdLimit ? (" (limit " + std::to_string(fdLimit) + ")").c_str() : "");
    }

    // Emitted after the mute closes, so it reaches the console: a device lost
    // mid-run leaves any rates already printed for it untrustworthy, and this
    // says so rather than letting a clean table imply they are sound.
    if (deviceLost)
    {
      std::string fds;
      if (fdsKnown)
        fds = "; the process holds " + std::to_string(fdsAfter) + " open file descriptors" +
              (fdLimit ? " of a limit of " + std::to_string(fdLimit) : std::string()) +
              " after releasing its environment (" + std::to_string(fdsBefore) +
              " before), which is what every later backend in this process has left";
      XPUPEAK_LOG(Warning,
                  "LiteRT %s: the accelerator reported it was lost during the run "
                  "(a Vulkan/WebGPU file-descriptor or host-memory exhaustion on "
                  "this platform); any rates shown for it are unreliable and its "
                  "remaining tests were skipped%s",
                  dev.displayName.c_str(), fds.c_str());
    }

    currentDeviceScope = nullptr;
  }

  return 0;
}

BackendInventory LitertPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  const LitertRuntime *rt = litertRuntime();
  if (!rt)
  {
    const std::string why = litertLoadDiagnostic();
    inv.unavailable(xpupeak::BackendStatus::NoRuntime,
                    why.empty() ? "LiteRT library (libLiteRt) not found" : why);
    return inv;
  }
  inv.available = true;
  const std::string pending = pendingNote();
  if (!pending.empty())
    inv.warnings.push_back(pending);

  std::vector<std::pair<litert_device_info_t, std::string>> skipped;
  auto devs = litertUsableDevices(*rt, &skipped);
  for (const auto &sk : skipped)
    inv.notes.push_back(sk.first.displayName + ": " + sk.second);

  for (int i = 0; i < (int)devs.size(); i++)
  {
    // The run's description of the same device, so a listing links like a
    // run and reads like one.
    InventoryDevice d;
    static_cast<DeviceDescription &>(d) = litertDescribe(*rt, devs[i], i);
    inv.devices.push_back(std::move(d));
  }
  return inv;
}

BackendEntry litertBackend()
{
  return backendEntry<LitertPeak>();
}

#endif // ENABLE_LITERT
