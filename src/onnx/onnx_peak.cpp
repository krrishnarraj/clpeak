#ifdef ENABLE_ONNX

#include "onnx_peak.h"
#include "onnx_runtime.h"
#include "onnx_plugin.h"
#include "onnx_probe.h"
#include "onnx_session.h"
#include "onnx_threads.h"
#include "onnx_winml.h"

#include <common/coreml_cache.h>
#include <common/hardware_link.h>
#include <common/hardware_names.h>
#include <common/json_writer.h>
#include <common/options.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <ostream>

// ---------------------------------------------------------------------------
// Execution-provider table
// ---------------------------------------------------------------------------
// Maps ORT registration names to what XpuPeak's notes and log lines call the
// provider, and to the kind of device it runs on.  Never a device's name:
// that says what the hardware is (onnxHardwareName).  Providers not in this
// table are still listed (registration name passed through) so a new EP shows
// up rather than being silently hidden; it just carries Unknown type until
// the table learns it.  The Azure EP is the one deliberate exclusion: it proxies
// inference to a remote service, and XpuPeak measures local silicon only.

struct EpTableEntry
{
  const char *key;
  const char *display;
  const char *type;      // "NPU" / "GPU" / "CPU"
  DeviceType  deviceType;
};

static const EpTableEntry kEpTable[] = {
  // NPU-class providers (vendor AI runtimes), typed npu.  NNAPI is not an
  // NPU but Android's router to whichever unit it picks, so it stays an
  // accelerator.  OpenVINO is not listed here: one EP fronts NPU, GPU and
  // CPU behind its `device_type` option (see onnxAvailableEps below), so a
  // single table row cannot name it.
  {"QNNExecutionProvider",        "Qualcomm QNN (Hexagon NPU)",   "NPU", DeviceType::Npu},
  {"VitisAIExecutionProvider",    "AMD Vitis AI (XDNA NPU)",      "NPU", DeviceType::Npu},
  {"CoreMLExecutionProvider",     "Apple CoreML (Neural Engine)", "NPU", DeviceType::Npu},
  {"NnapiExecutionProvider",      "Android NNAPI",                "NPU", DeviceType::Accelerator},

  // GPU providers
  {"NvTensorRTRTXExecutionProvider", "NVIDIA TensorRT for RTX",   "GPU", DeviceType::Gpu},
  {"TensorrtExecutionProvider",   "NVIDIA TensorRT",              "GPU", DeviceType::Gpu},
  {"CUDAExecutionProvider",       "NVIDIA CUDA",                  "GPU", DeviceType::Gpu},
  {"MIGraphXExecutionProvider",   "AMD MIGraphX",                 "GPU", DeviceType::Gpu},
  {"ROCMExecutionProvider",       "AMD ROCm",                     "GPU", DeviceType::Gpu},
  {"DmlExecutionProvider",        "DirectML",                     "GPU", DeviceType::Gpu},
  {"WebGpuExecutionProvider",     "WebGPU (Dawn)",                "GPU", DeviceType::Gpu},

  // CPU providers
  {"DnnlExecutionProvider",       "oneDNN (Dnnl)",                "CPU", DeviceType::Cpu},
  {"XnnpackExecutionProvider",    "XNNPACK",                      "CPU", DeviceType::Cpu},
  {"CPUExecutionProvider",        "ONNX Runtime CPU",             "CPU", DeviceType::Cpu},
};

std::string onnxDeviceKey(const onnx_ep_info_t &ep)
{
  return ep.providerKey + '\x1f' + ep.epDevice + '\x1f' +
         std::to_string((uintptr_t)(const void *)ep.epDevicePtr);
}

static const EpTableEntry *epLookup(const std::string &key)
{
  for (const auto &e : kEpTable)
    if (key == e.key)
      return &e;
  return nullptr;
}

bool onnxEpTableEntry(const std::string &providerKey, std::string &display,
                      std::string &typeStr, DeviceType &deviceType)
{
  const EpTableEntry *t = epLookup(providerKey);
  if (!t)
    return false;
  display    = t->display;
  typeStr    = t->type;
  deviceType = t->deviceType;
  return true;
}

// The notes a run and a listing both make about the plugin libraries: a
// library someone named that would not register is said in normal output,
// like a named runtime that would not load; one the app bundled on the
// off-chance (`named == false`) only under --verbose, where a registered
// library is also confirmed with its path.  A registered library with no
// device here, and an uncertified Windows ML provider, are verbose-only.
// A Windows ML provider left out for a library added by hand is said out
// loud: the catalog was asked for, and that provider of it is not there.
static void pluginNotes(const OrtRuntime &rt,
                        std::vector<std::string> &loud,
                        std::vector<std::string> &quiet)
{
  const std::vector<onnx_ep_info_t> devices = onnxPluginDevices(rt);
  for (const auto &st : onnxEpLibraryStatus())
  {
    for (const auto &p : st.replaces)
      loud.push_back("Windows ML: the " + p + " execution provider is left out for the " +
                     st.lib.name + " plugin library added by hand (" + st.lib.path + ")");
    if (!st.registered)
    {
      (st.lib.named ? loud : quiet)
          .push_back("the " + st.lib.name + " plugin library (" + st.lib.path +
                     ") did not register: " + st.error);
      continue;
    }
    // A registered library with no hardware behind it is the answer, not a
    // fault, so it rides the verbose-only notes even when named.
    bool any = false;
    for (const auto &d : devices)
      any = any || d.library == st.lib.name;
    if (any)
      quiet.push_back("registered the " + st.lib.name + " plugin library from " +
                      st.lib.path);
    else
      quiet.push_back("the " + st.lib.name + " plugin library (" + st.lib.path +
                      ") registered but offers no device on this machine");
  }
  if (onnxWinmlEnabled())
  {
    const std::string hint = onnxWinmlPathHint();
    const OnnxWinmlResolution &res = onnxWinmlResolve(&rt, hint);
    if (!res.error.empty())
      loud.push_back("Windows ML: " + res.error);
    for (const auto &p : res.providers)
      if (!p.ready)
        (p.certified ? loud : quiet)
            .push_back("Windows ML: the " + p.name +
                       (p.version.empty() ? "" : " " + p.version) +
                       " execution provider is not usable: " + p.error);
    if (res.error.empty() && res.providers.empty())
      loud.push_back("Windows ML: the catalog lists no execution provider for "
                     "this machine");
  }
  // A setup chosen after this runtime loaded: asked for and not in effect,
  // which is said out loud like a library that did not register.
  OnnxPendingSetup pending;
  if (onnxPendingSetup(pending))
  {
    std::string setup =
        pending.library.empty() ? std::string("the default search") : pending.library;
    // Windows ML only where it is part of the difference.
    if (pending.winml || onnxWinmlEnabled())
      setup += pending.winml ? ", Windows ML on" + (pending.winmlPath.empty()
                                                        ? std::string()
                                                        : " at " + pending.winmlPath)
                             : std::string(", Windows ML off");
    loud.push_back("the runtime setup chosen since ONNX Runtime " + rt.versionString +
                   " loaded (" + setup +
                   ") takes effect the next time XpuPeak starts: one process keeps "
                   "the runtime it loaded first");
  }
}

std::vector<onnx_ep_info_t> onnxAvailableEps(const OrtRuntime &rt)
{
  // Plugin providers first: each is here because someone asked for it, and
  // its NPU or GPU belongs ahead of the built-in CPU providers.  A plugin's
  // own CPU-class device (QNN's reference backend, when it is enabled) goes
  // after every built-in accelerator, where a CPU belongs.
  std::vector<onnx_ep_info_t> out, pluginCpus;
  for (auto &ep : onnxPluginDevices(rt))
    (ep.deviceType == DeviceType::Cpu ? pluginCpus : out).push_back(std::move(ep));

  char **providers = nullptr;
  int    count     = 0;
  OrtStatus *st = rt.api->GetAvailableProviders(&providers, &count);
  if (st)
  {
    rt.api->ReleaseStatus(st);
    out.insert(out.end(), pluginCpus.begin(), pluginCpus.end());
    return out;
  }

  for (int i = 0; i < count; i++)
  {
    std::string key = providers[i] ? providers[i] : "";
    if (key.empty() || key == "AzureExecutionProvider")
      continue;

    // OpenVINO selects its hardware per session through `device_type`,
    // so one provider registration is three benchmarkable devices.  Each
    // carries its target in epDevice; session creation passes it through
    // (see onnx_session.cpp).  Targets with no hardware behind them are
    // filtered by onnxUsableEps below -- an Arc dGPU box with no NPU
    // lists GPU and CPU, not a phantom NPU.
    if (key == "OpenVINOExecutionProvider")
    {
      static const struct { const char *dev; const char *display; const char *type; DeviceType dt; } kOv[] = {
        {"NPU", "Intel OpenVINO (NPU)", "NPU", DeviceType::Npu},
        {"GPU", "Intel OpenVINO (GPU)", "GPU", DeviceType::Gpu},
        {"CPU", "Intel OpenVINO (CPU)", "CPU", DeviceType::Cpu},
      };
      for (const auto &t : kOv)
      {
        onnx_ep_info_t ep;
        ep.providerKey = key;
        ep.epDevice    = t.dev;
        ep.displayName = t.display;
        ep.typeStr     = t.type;
        ep.deviceType  = t.dt;
        out.push_back(std::move(ep));
      }
      continue;
    }

    onnx_ep_info_t ep;
    ep.providerKey = key;
    if (const EpTableEntry *t = epLookup(key))
    {
      ep.displayName = t->display;
      ep.typeStr     = t->type;
      ep.deviceType  = t->deviceType;
    }
    else
    {
      ep.displayName = key;   // unrecognised EP: show it as-is
    }
    // DirectML on a machine with several adapters: one device each, so a
    // row says which GPU it measured (onnxSplitByAdapter).
    std::vector<onnx_ep_info_t> split = onnxSplitByAdapter(rt, ep);
    if (!split.empty())
    {
      for (auto &e : split)
        out.push_back(std::move(e));
      continue;
    }
    out.push_back(std::move(ep));
  }
  // Documented as never failing, but it is ORT_API2_STATUS so it still
  // returns one; release it rather than leaking the status object.
  if (OrtStatus *rel = rt.api->ReleaseAvailableProviders(providers, count))
    rt.api->ReleaseStatus(rel);

  // GetAvailableProviders returns default-priority order (accelerators
  // before CPU), which is also the order we want to benchmark in.  Keep it,
  // with a plugin's CPU-class devices after the built-in accelerators and
  // before the built-in CPU providers.
  auto firstCpu = std::find_if(out.begin(), out.end(), [](const onnx_ep_info_t &e) {
    return !e.epDevicePtr && e.deviceType == DeviceType::Cpu;
  });
  out.insert(firstCpu, pluginCpus.begin(), pluginCpus.end());
  return out;
}

// Providers the box can actually run, in the same order.  This is what
// listing and benchmarking both consume; the raw capability list above is
// only the input.  Viability answers are memoized per runtime and target,
// so the second caller in a process pays nothing.
std::vector<onnx_ep_info_t> onnxUsableEps(
    const OrtRuntime &rt,
    std::vector<std::pair<onnx_ep_info_t, std::string>> *skipped)
{
  std::vector<onnx_ep_info_t> out;
  for (const auto &ep : onnxAvailableEps(rt))
  {
    std::string reason;
    if (onnxEpViable(rt, ep, reason))
    {
      out.push_back(ep);
    }
    else
    {
      XPUPEAK_VLOG("onnx: %s not usable (%s), skipping\n",
                   ep.displayName.c_str(), reason.c_str());
      if (skipped)
        skipped->emplace_back(ep, reason);
    }
  }
  // What the built-in providers run on, where the environment says so
  // unambiguously: what links them (onnxDescribe).
  onnxAttachBuiltinHardware(rt, out);
  return out;
}

OnnxRuntimeStatus onnxRuntimeStatus()
{
  OnnxRuntimeStatus st;
#ifdef XPUPEAK_ONNX_STATIC
  st.linkedIn = true;
#endif
  if (const OrtRuntime *rt = ortRuntime())
  {
    st.available = true;
    st.version   = rt->versionString;
    st.path      = rt->path;
  }
  else
  {
    st.error = onnxLoadDiagnostic();
    if (st.error.empty())
      st.error = "onnxruntime library not found";
  }
  // What the environment registered; a library configured since is not in
  // it until the next enumeration or run syncs the set onto it (settings
  // screens refresh after enumerating).
  st.epLibraries  = onnxEpLibraryStatus();
  st.winmlEnabled = onnxWinmlEnabled();
  if (st.winmlEnabled && st.available)
  {
    // Only what the last enumeration or run found: resolving the catalog
    // here could install a provider, and a status query must not.  Nothing
    // resolved yet leaves both empty -- pending, like the plugin-library
    // status -- so a settings screen shows it as such rather than an error.
    if (const OnnxWinmlResolution *res = onnxWinmlResolved(ortRuntime()))
    {
      st.winmlPath  = res->dllPath;
      st.winmlError = res->error;
    }
  }
  OnnxPendingSetup pending;
  st.pending = onnxPendingSetup(pending);
  if (st.pending)
  {
    st.pendingLibrary   = pending.library;
    st.pendingWinml     = pending.winml;
    st.pendingWinmlPath = pending.winmlPath;
  }
  return st;
}

void OnnxPeak::configure(const CliOptions &opts)
{
  if (!opts.onnxLibPath.empty())
    onnxSetLibraryOverride(opts.onnxLibPath);
  // Plugin providers register on the runtime's environment, which the
  // first enumeration creates: the set has to be in place before it.
  if (!opts.onnxEpLibraries.empty())
  {
    std::vector<OnnxEpLibrary> libs;
    for (const auto &e : opts.onnxEpLibraries)
      libs.push_back({e.first, e.second, true});
    onnxSetEpLibraries(std::move(libs));
  }
  if (opts.onnxWinml)
    onnxSetWinml(true, opts.onnxWinmlPath);
}

void OnnxPeak::writeRuntimeStatus(JsonWriter &w)
{
  const OnnxRuntimeStatus st = onnxRuntimeStatus();
  w.boolean("available", st.available);
  w.boolean("linkedIn", st.linkedIn);
  w.str("version", st.version);
  w.str("path", st.path);
  w.str("error", st.error);
  w.beginArray("epLibraries");
  for (const OnnxEpLibraryStatus &e : st.epLibraries)
  {
    w.beginObject();
    w.str("name", e.lib.name);
    w.str("path", e.lib.path);
    w.boolean("named", e.lib.named);
    w.boolean("registered", e.registered);
    w.str("error", e.error);
    w.beginArray("replaces");
    for (const std::string &r : e.replaces)
      w.rawString(r);
    w.endArray();
    w.endObject();
  }
  w.endArray();
  w.beginObject("winml");
  w.boolean("enabled", st.winmlEnabled);
  w.str("path", st.winmlPath);
  w.str("error", st.winmlError);
  w.endObject();
  if (st.pending)
  {
    w.beginObject("pendingRuntime");
    w.str("path", st.pendingLibrary);
    w.beginObject("winml");
    w.boolean("enabled", st.pendingWinml);
    w.str("path", st.pendingWinmlPath);
    w.endObject();
    w.endObject();
  }
}

// A number from a provider's metadata: decimal, or hex with "0x".
static bool metadataNumber(const std::string &v, unsigned long long &out)
{
  if (v.empty())
    return false;
  const bool hex = v.size() > 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
  const std::string digits = hex ? v.substr(2) : v;
  if (digits.empty() ||
      digits.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789") != std::string::npos)
    return false;
  out = std::strtoull(digits.c_str(), nullptr, hex ? 16 : 10);
  return true;
}

// `n` bytes from a value written as 2n hex digits, separators aside.
static bool metadataBytes(const std::string &v, unsigned char *out, size_t n)
{
  std::string hex;
  for (char c : v)
    if (std::isxdigit(static_cast<unsigned char>(c)))
      hex += c;
    else if (c != '-' && c != ':' && c != ' ' && c != '{' && c != '}')
      return false;
  if (hex.size() > 2 * n && hex.compare(0, 2, "0x") == 0)
    hex.erase(0, 2);
  if (hex.size() != 2 * n)
    return false;
  for (size_t i = 0; i < n; i++)
    out[i] = (unsigned char)std::strtoul(hex.substr(2 * i, 2).c_str(), nullptr, 16);
  return true;
}

// OpenVINO's PCI info, "{domain: 0, bus: 3, device: 0x0, function: 0}": the
// number after each word.
static std::string metadataPciInfo(const std::string &v)
{
  unsigned long long part[4] = {0, 0, 0, 0};
  const char *const words[4] = {"domain", "bus", "device", "function"};
  for (int i = 0; i < 4; i++)
  {
    size_t at = v.find(words[i]);
    if (at == std::string::npos)
      return "";
    at += std::strlen(words[i]);
    while (at < v.size() && (v[at] == ':' || v[at] == '=' || v[at] == ' '))
      at++;
    size_t end = at;
    while (end < v.size() && std::isalnum(static_cast<unsigned char>(v[end])))
      end++;
    if (!metadataNumber(v.substr(at, end - at), part[i]))
      return "";
  }
  return xpupeak::pciBusText((unsigned)part[0], (unsigned)part[1], (unsigned)part[2],
                             (unsigned)part[3]);
}

// The vendor whose NPU a provider drives, for a runtime that pairs no
// hardware device with it: these reach one vendor's and no other.
static bool onnxNpuVendor(const std::string &providerKey, xpupeak::Vendor &out)
{
  using xpupeak::Vendor;
  static const struct { const char *key; Vendor vendor; } kVendors[] = {
      {"CoreMLExecutionProvider", Vendor::Apple},
      {"OpenVINOExecutionProvider", Vendor::Intel},
      {"QNNExecutionProvider", Vendor::Qualcomm},
      {"VitisAIExecutionProvider", Vendor::Amd},
  };
  for (const auto &v : kVendors)
    if (providerKey == v.key)
    {
      out = v.vendor;
      return true;
    }
  return false;
}

// What the hardware under a provider's device is called: ONNX Runtime's own
// name for it (its hardware device's "Description", which it has on Windows)
// or OpenVINO's ("FULL_DEVICE_NAME", which ends in the kind: "Intel(R) UHD
// Graphics 630 (iGPU)"); else an NPU's unit name, by its vendor, and the
// plain word for any other kind.
static std::string onnxHardwareName(const onnx_ep_info_t &ep, const HardwareFacts &facts)
{
  for (const char *key : {"Description", "FULL_DEVICE_NAME"})
    for (const auto *kvs : {&ep.hardware, &ep.hwMetadata})
      for (const auto &kv : *kvs)
      {
        if (kv.first != key)
          continue;
        std::string name = kv.second;
        for (const std::string suffix : {" (iGPU)", " (dGPU)"})
          if (name.size() > suffix.size() &&
              name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
            name.erase(name.size() - suffix.size());
        if (xpupeak::nameWorth(name) != xpupeak::NameWorth::Kind)
          return name;
      }
  xpupeak::Vendor vendor;
  if (ep.deviceType == DeviceType::Npu && xpupeak::vendorOf(facts, vendor))
    if (const xpupeak::NpuUnit *unit = xpupeak::npuUnitOf(vendor))
      return unit->name;
  return xpupeak::kindName(ep.deviceType);
}

// A provider's device as the listing and a run both describe it
// (include/common/AGENTS.md § What a backend describes at beginDevice()).
//
// Who it is (include/common/hardware_link.h): what the runtime pairs with it
// -- a PCI address, a Windows LUID, OpenVINO's UUID -- and what it says of
// the hardware.  A CPU-class provider is the host, an NPU-class one the
// SoC's NPU (the Neural Engine, Hexagon, XDNA, Intel's NPU), QNN's GPU the
// SoC's GPU, since QNN drives nothing but a Snapdragon's, and NNAPI the SoC,
// on no one unit it names.
//
// How it is reached (`software`): the provider and ONNX Runtime's version,
// OpenVINO's device_type as its accelerator, and a plugin provider's own
// version as its driver -- a built-in one has none beyond the runtime's.
//
// Its properties are a plugin device's metadata, the only inventory an NPU
// offers (a SoC model), less what a typed field holds and the
// bus trivia, paths and identifiers a provider also reports.
static DeviceDescription onnxDescribe(const OrtRuntime &rt, const onnx_ep_info_t &ep, int index)
{
  DeviceDescription d;
  d.index = index;
  d.type  = ep.deviceType;

  SoftwareInfo &sw = d.software;
  sw.provider = ep.providerKey;
  sw.version  = rt.versionString;
  if (!ep.epDevicePtr && ep.providerKey == "OpenVINOExecutionProvider")
  {
    sw.accelerator = ep.epDevice;   // its device_type
    for (char &c : sw.accelerator)
      c = (char)std::tolower(static_cast<unsigned char>(c));
  }
  if (ep.epDevicePtr)
    sw.driver = ep.pluginVersion;

  logger::Identity &ident = d.identity;
  ident.host           = ep.deviceType == DeviceType::Cpu;
  ident.socNpu         = ep.deviceType == DeviceType::Npu;
  ident.socGpu         = ep.deviceType == DeviceType::Gpu && ep.providerKey == "QNNExecutionProvider";
  ident.socAccelerator = ep.providerKey == "NnapiExecutionProvider";

  HardwareFacts &facts = d.facts;
  facts.vendorId   = xpupeak::pciIdText(ep.hwVendorId);
  facts.deviceId   = xpupeak::pciIdText(ep.hwDeviceId);
  facts.vendorName = ep.hwVendor;
  facts.memoryBytes = ep.deviceMemoryBytes;
  xpupeak::Vendor vendor;
  if (ep.deviceType == DeviceType::Npu && !xpupeak::vendorOf(facts, vendor) &&
      onnxNpuVendor(ep.providerKey, vendor))
    facts.vendorName = xpupeak::npuUnitOf(vendor)->maker;
  d.name = onnxHardwareName(ep, facts);

  // A plugin device's metadata and its provider's (`hardware`), and the
  // device the environment pairs with a built-in one (`hwMetadata`).
  for (const auto *kvs : {&ep.hardware, &ep.hwMetadata})
    for (const auto &kv : *kvs)
    {
      const std::string &k = kv.first, &v = kv.second;
      unsigned long long n = 0;
      unsigned char bytes[16];
      if (k == "pci_bus_id" && ident.pciBus.empty())
        ident.pciBus = xpupeak::pciBusFromText(v);
      else if (k == "DEVICE_PCI_INFO" && ident.pciBus.empty())
        ident.pciBus = metadataPciInfo(v);
      else if (k == "LUID" && ident.luid.empty() && metadataNumber(v, n))
        ident.luid = xpupeak::luidText((uint32_t)(n & 0xffffffffu), (int32_t)(uint32_t)(n >> 32));
      else if (k == "DEVICE_LUID" && ident.luid.empty() && metadataBytes(v, bytes, 8))
        ident.luid = xpupeak::luidText(bytes);
      else if (k == "DEVICE_UUID" && ident.uuid.empty() && metadataBytes(v, bytes, 16))
        ident.uuid = xpupeak::uuidText(bytes);
      else if (k == "Discrete" && (v == "0" || v == "1"))
        facts.integrated = v == "1" ? 0 : 1;
      else if (k == "cuda_compute_capability" && facts.arch.empty())
      {
        const size_t dot = v.find('.');
        if (dot != std::string::npos && dot > 0 && dot + 1 < v.size())
          facts.arch = "sm_" + v.substr(0, dot) + v.substr(dot + 1);
      }
    }

  if (ep.epDevicePtr)
  {
    // What is hidden: the keys read above into identity, facts and name, the
    // provider's own version (the driver) and path, and the bus and batch
    // trivia that explain no number here.
    static const char *const kHidden[] = {
        "Device", "Description", "card_idx", "Discrete", "pci_bus_id",
        "cuda_compute_capability", "cuda_device_id", "version",
        "library_path", "LUID", "DxgiAdapterNumber",
        "DxgiHighPerformanceIndex", "DxgiVideoMemory", "ov_device",
        "ov_meta_device", "AVAILABLE_DEVICES", "DEVICE_ARCHITECTURE",
        "DEVICE_GOPS", "DEVICE_LUID", "DEVICE_PCI_INFO", "DEVICE_TYPE",
        "DEVICE_UUID", "FULL_DEVICE_NAME", "GPU_DEVICE_ID",
        "GPU_DEVICE_MAX_ALLOC_MEM_SIZE", "GPU_DEVICE_TOTAL_MEM_SIZE",
        "GPU_EXECUTION_UNITS_COUNT", "GPU_MEMORY_STATISTICS",
        "GPU_UARCH_VERSION", "MAX_BATCH_SIZE", "OPTIMAL_BATCH_SIZE",
        "OPTIMIZATION_CAPABILITIES", "RANGE_FOR_ASYNC_INFER_REQUESTS",
        "RANGE_FOR_STREAMS", "nv_ep_ort_api_version",
        "COMPATIBILITY_CHECK", "GPU_CACHELINE_SIZE", "weightless_support",
    };
    for (const auto &kv : ep.hardware)
    {
      bool hidden = false;
      for (const char *h : kHidden)
        if (kv.first == h)
        {
          hidden = true;
          break;
        }
      if (!hidden)
        d.properties.push_back({kv.first, kv.second});
    }
  }
  // Every reading of such a device ran the graph unoptimized, which explains
  // a number set beside another provider's.
  if (onnxProviderNeedsUnoptimizedGraph(ep))
    d.properties.push_back({"Graph optimization", "disabled (the provider requires it)"});
  return d;
}

// ---------------------------------------------------------------------------
// OnnxPeak
// ---------------------------------------------------------------------------

OnnxPeak::OnnxPeak() = default;
OnnxPeak::~OnnxPeak() = default;

void OnnxPeak::applyOptions(const CliOptions &opts)
{
  Peak::applyOptions(opts);
  // This backend's budget is the longest one run may hold a GPU
  // (gpuRunCapUs): --max-time-ml-gpu, not the GPU backends' --max-time-gpu.
  targetTimeUs = opts.targetTimeUsMlGpu;
}

int OnnxPeak::runAll()
{
  const OrtRuntime *rt = ortRuntime();
  if (!rt)
  {
    const std::string why = onnxLoadDiagnostic();
    return unavailable(xpupeak::BackendStatus::NoRuntime,
                       why.empty() ? "onnxruntime library not found" : why);
  }

  std::vector<std::pair<onnx_ep_info_t, std::string>> skipped;
  auto eps = onnxUsableEps(*rt, &skipped);
  // Verbose only: a provider that cannot run here is the normal case for a
  // missing accelerator (OpenVINO NPU with no NPU, a declining NNAPI), not
  // a warning, so the default output stays a device table.
  for (const auto &sk : skipped)
    XPUPEAK_VLOG("ONNX: skipping %s (%s)\n", sk.first.displayName.c_str(),
                 sk.second.c_str());
  // The plugin libraries and the Windows ML catalog: what someone asked for
  // and did not get is said in normal output (pluginNotes explains which).
  {
    std::vector<std::string> loud, quiet;
    pluginNotes(*rt, loud, quiet);
    for (const auto &n : loud)
      log->note("ONNX: " + n + "\n");
    for (const auto &n : quiet)
      XPUPEAK_VLOG("ONNX: %s\n", n.c_str());
  }
  if (eps.empty())
    return unavailable(xpupeak::BackendStatus::NoDevice, "no execution providers available");

  // A stock onnxruntime is built CPU-only, and its provider list says so.
  // Without this note the backend looks broken on a machine with an obvious
  // GPU or NPU in it -- the accelerator is fine, the runtime just cannot
  // reach it.
  bool hasAccelerator = false;
  for (const auto &ep : eps)
    if (ep.deviceType == DeviceType::Npu || ep.deviceType == DeviceType::Accelerator ||
        ep.deviceType == DeviceType::Gpu)
      hasAccelerator = true;
  if (!hasAccelerator)
    log->note("ONNX: this onnxruntime build exposes CPU providers only -- "
              "install a GPU/NPU-enabled build and point --onnx-lib at it "
              "to benchmark accelerators\n");

  auto backendScope = log->beginBackend("ONNX");

  for (int idx = 0; idx < (int)eps.size(); idx++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(idx))
      continue;

    const onnx_ep_info_t &ep = eps[idx];

    benchmark_config_t cfg = benchmark_config_t::forDevice(ep.deviceType);
    cfg.targetTimeUs = targetTimeUs;

    const DeviceDescription desc = onnxDescribe(*rt, ep, idx);
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;
    // Every session this provider builds, for the rest of its run.
    xpupeak::MlBuildDevice buildDevice(ep.providerKey);

    // A device lost under a previous provider is not this one's problem.
    onnxClearDeviceLost();

    // On a CPU provider, the thread that runs every test below takes the
    // core ONNX Runtime's pool leaves for it, until the provider is done
    // (onnx_threads.h).  Left to the scheduler it shared a core with a
    // pinned pool thread in most runs on a 16-core Threadripper, which cost
    // a matmul row up to half its rate.
    const OnnxCallerPin callerPin(*rt, ep);

    // Global tiny probe once per EP: learn which dtypes this EP can
    // actually run at 32^3 before paying 1024^3 (QNN HTP: 0.5s vs 33s).
    // Subsequent runGemm/runConv etc consult the cache instead of
    // re-probing per variant.  It runs before any Benchmark is admitted, so
    // each data type's builds are a risky step of their own: a provider that
    // ends the process on one costs that type's rows, not the device's.
    if (isAllowed(Benchmark::Gemm) || isAllowed(Benchmark::Conv) ||
        isAllowed(Benchmark::NumericError) || isAllowed(Benchmark::TransformerBlock))
    {
      (void)onnxProbeGemmCache(*rt, ep, [this](const char *label) {
        return riskyStep(std::string("probing ") + label,
                         "that data type recorded as unsupported");
      });
    }
    // Fresh folding record for this EP even when gemm itself is filtered
    // out: otherwise a stale entry from an earlier run in the same process
    // would suppress numeric-error rows that have no paired rate to stay in
    // step with.  runGemm clears again and repopulates when it runs.
    if (isAllowed(Benchmark::Gemm) || isAllowed(Benchmark::NumericError))
      onnxClearGemmFolded(ep);

    // What arithmetic the answers show, which the rows below are published
    // and named by (proof.cpp): here for the probe's reason, so that one
    // which ends the process costs a row and not a Benchmark.
    proveArithmetic(*rt, ep);

    // Only a provider with a device of its own can lose one, and the latch is
    // process-wide: ORT's device-lost callback can still fire for the GPU that
    // just died while the CPU provider is running, and that is the GPU's news,
    // not the CPU's.
    const bool canLoseDevice = (ep.deviceType != DeviceType::Cpu);
    auto deviceLost = [&] { return canLoseDevice && onnxDeviceLost(); };

    // Run one benchmark, unless the device has already been lost -- see
    // onnxDeviceLost().  The probe above can lose it before the first test:
    // on a Pixel 7a the 32^3 gemm probe hangs the GPU and the driver resets
    // it, so the whole provider is gone before a single row is measured.
    auto phase = [&](Benchmark b, int (OnnxPeak::*fn)(const OrtRuntime &,
                                                      const onnx_ep_info_t &,
                                                      benchmark_config_t &)) {
      if (xpupeak::cancelRequested() || deviceLost())
        return;
      if (auto run = admit(b))
        (this->*fn)(*rt, ep, cfg);
    };

    // ---- Compute (FLOPS + OPS) ---------------------------
    phase(Benchmark::Gemm, &OnnxPeak::runGemm);
    phase(Benchmark::Conv, &OnnxPeak::runConv);
    // ---- Phase 3: what the speed rows above cost in accuracy -------------
    phase(Benchmark::NumericError, &OnnxPeak::runNumericError);
    // ---- Phase 4: AI composite (whole transformer block) -----------------
    phase(Benchmark::TransformerBlock, &OnnxPeak::runBlock);
    // ---- Phase 5: bandwidth ----------------------------------------------
    phase(Benchmark::GlobalBW, &OnnxPeak::runMemoryBandwidth);
    phase(Benchmark::TransferBW, &OnnxPeak::runTransferBandwidth);
    // ---- Phase 6: latency ------------------------------------------------
    phase(Benchmark::KernelLatency, &OnnxPeak::runDispatchLatency);

    // One line that says what happened, in place of the dozens of rows each
    // remaining test would otherwise have filed against a device that cannot
    // answer.  An error, not a warning: those tests were never measured.
    //
    // What was measured before the loss stands.  The S24 whose WebGPU
    // provider was reset by a 4096-wide fp32 chain published 262 GFLOPS for
    // that row, from the 1024 and 2048 rungs timed before it.  The ladders
    // (gemm, conv, the block) also drop a size timed across the loss, whose
    // cut-short run can still come back a success.
    if (deviceLost())
      XPUPEAK_LOG(Error,
                  "ONNX %s: the device was lost during the run (the driver reset "
                  "it, or the provider can no longer open it), so no further tests "
                  "were attempted on it; the readings taken before the loss "
                  "stand",
                  ep.displayName.c_str());

    currentDeviceScope = nullptr;

    // The CoreML execution provider leaves every model it compiled, weights
    // included, in Core ML's compile cache, which nothing evicts; see
    // include/common/coreml_cache.h.  A no-op everywhere else.
    xpupeak::purgeCoreMLCompileCache();

    // What a plugin provider holds on the environment goes with its device.
    // Registering a plugin library makes ORT create a shared allocator for
    // each of its devices on the OrtEnv (ORT 1.23+), from the factory's own
    // implementation -- for a GPU provider a device-memory pool -- and that
    // allocator outlives every session.  Sessions are what XpuPeak releases;
    // the pool is what a provider that runs after it sees.  On an RTX 5060
    // (ORT 1.30, the CUDA provider as a plugin), every TensorRT graph with a
    // matmul or a convolution failed to build after the plugin's tests, and
    // the built-in CUDA provider after that lost its largest points, where
    // the same providers run clean alone -- the signature of a device whose
    // memory is spoken for.  Creating the shared allocator again replaces
    // the one registration made (the API's own "create/replace"), so the
    // old one is destroyed, returning what it held, and the device is left
    // exactly as registration left it for a later run.  A memory type the
    // factory does not provide is skipped; a refusal is logged, not fatal.
    if (ep.epDevicePtr && rt->apiVersion >= 23 && rt->api->CreateSharedAllocator &&
        rt->api->EpDevice_MemoryInfo)
    {
      if (OrtEnv *env = onnxEnv(*rt))
      {
        const OrtDeviceMemoryType kinds[] = {OrtDeviceMemoryType_DEFAULT,
                                             OrtDeviceMemoryType_HOST_ACCESSIBLE};
        for (OrtDeviceMemoryType kind : kinds)
        {
          if (!rt->api->EpDevice_MemoryInfo(ep.epDevicePtr, kind))
            continue;
          OrtStatus *st = rt->api->CreateSharedAllocator(env, ep.epDevicePtr, kind,
                                                         OrtDeviceAllocator, nullptr, nullptr);
          if (st)
            XPUPEAK_VLOG("onnx[%s]: could not replace the shared %s allocator: %s\n",
                         ep.displayName.c_str(),
                         kind == OrtDeviceMemoryType_DEFAULT ? "device" : "host-accessible",
                         onnxStatusText(*rt, st).c_str());
          else
            XPUPEAK_VLOG("onnx[%s]: replaced the shared %s allocator, releasing what it held\n",
                         ep.displayName.c_str(),
                         kind == OrtDeviceMemoryType_DEFAULT ? "device" : "host-accessible");
        }
      }
    }

    // The descriptor budget after each provider: a runtime that leaks them
    // (LiteRT's WebGPU accelerator does) starves everything that follows,
    // and this is the line that shows it happening.
    {
      unsigned long fds = 0, limit = 0;
      if (xpupeak::openFileDescriptors(fds, limit))
        XPUPEAK_VLOG("onnx[%s]: %lu open file descriptors%s\n", ep.displayName.c_str(), fds,
                     limit ? (" (limit " + std::to_string(limit) + ")").c_str() : "");
    }
  }

  return 0;
}

BackendInventory OnnxPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  const OrtRuntime *rt = ortRuntime();
  if (!rt)
  {
    const std::string why = onnxLoadDiagnostic();
    inv.unavailable(xpupeak::BackendStatus::NoRuntime,
                    why.empty() ? "onnxruntime library not found" : why);
    return inv;
  }
  // Capabilities, not viability: a backend with providers that all fail
  // the probe still counts as available (with an empty device list), so
  // --list-devices reports the runtime rather than "library not found".
  if (onnxAvailableEps(*rt).empty())
  {
    inv.unavailable(xpupeak::BackendStatus::NoDevice,
                    "the runtime registers no execution providers");
    return inv;
  }
  inv.available = true;

  // Providers the runtime names but nothing here can run, with the reason.
  // Answers are memoized, so asking again costs nothing.
  std::vector<std::pair<onnx_ep_info_t, std::string>> skipped;
  auto eps = onnxUsableEps(*rt, &skipped);
  for (const auto &sk : skipped)
    inv.notes.push_back("skipping " + sk.first.displayName + ": " + sk.second);
  // A plugin library someone named that did not register, or a Windows ML
  // failure, is a fact about this listing and not a verbose-only note: a
  // warning, shown where a missing runtime's reason would be.
  {
    std::vector<std::string> loud, quiet;
    pluginNotes(*rt, loud, quiet);
    for (const auto &n : loud)
      inv.warnings.push_back(n);
    for (const auto &n : quiet)
      inv.notes.push_back(n);
  }

  for (int i = 0; i < (int)eps.size(); i++)
  {
    // The run's description of the same device, so a listing links like a
    // run and reads like one.
    InventoryDevice dev;
    static_cast<DeviceDescription &>(dev) = onnxDescribe(*rt, eps[i], i);
    inv.devices.push_back(std::move(dev));
  }

  return inv;
}

BackendEntry onnxBackend()
{
  return backendEntry<OnnxPeak>();
}

#endif // ENABLE_ONNX
