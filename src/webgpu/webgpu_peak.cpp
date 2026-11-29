#ifdef ENABLE_WEBGPU

#include "webgpu_runtime.h"
#include <webgpu/webgpu_peak.h>
#include <common/common.h>
#include <common/hardware_link.h>
#include <common/inventory.h>
#include <common/options.h>
#include <common/path_scrub.h>

#include <chrono>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace
{

struct InstanceHolder
{
  const WebgpuRuntime *rt = nullptr;
  std::vector<std::shared_ptr<WebgpuDevice::CallbackState>> callbackStates;
  WGPUInstance instance = nullptr;
  bool timedWaitAny = false;
  std::vector<WGPUAdapter> adapters;

  ~InstanceHolder()
  {
    if (!rt)
      return;
    for (WGPUAdapter a : adapters)
      if (a)
        rt->api.wgpuAdapterRelease(a);
    adapters.clear();
    if (instance)
    {
      rt->api.wgpuInstanceRelease(instance);
      instance = nullptr;
    }
    // Release callback states only after wgpuInstanceRelease drains/cancels
    // all callbacks tied to this instance.
    callbackStates.clear();
  }

  bool init(const WebgpuRuntime *runtime)
  {
    rt = runtime;
    // Try requesting TimedWaitAny when supported for zero-spin blocking waits;
    // fall back to a default instance + ProcessEvents otherwise.
    const bool hasTimedWaitFeature =
        rt->api.wgpuInstanceWaitAny &&
        rt->api.wgpuHasInstanceFeature &&
        rt->api.wgpuHasInstanceFeature(WGPUInstanceFeatureName_TimedWaitAny) != 0;
    if (hasTimedWaitFeature)
    {
      WGPUInstanceFeatureName feat = WGPUInstanceFeatureName_TimedWaitAny;
      WGPUInstanceLimits limits = WGPU_INSTANCE_LIMITS_INIT;
      limits.timedWaitAnyMaxCount = 1;
      WGPUInstanceDescriptor desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
      desc.requiredFeatureCount = 1;
      desc.requiredFeatures = &feat;
      desc.requiredLimits = &limits;
      instance = rt->api.wgpuCreateInstance(&desc);
      if (instance)
        timedWaitAny = true;
    }
    if (!instance)
    {
      WGPUInstanceDescriptor desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
      instance = rt->api.wgpuCreateInstance(&desc);
      timedWaitAny = false;
    }
    if (!instance)
      return false;

    // Probe adapters via standard requestAdapter: high-performance GPU,
    // low-power GPU, and fallback (CPU), deduplicating identical adapters.
    struct Probe
    {
      WGPUPowerPreference power;
      WGPUBool fallback;
    };
    const Probe probes[] = {
      {WGPUPowerPreference_HighPerformance, WGPU_FALSE},
      {WGPUPowerPreference_LowPower, WGPU_FALSE},
      {WGPUPowerPreference_Undefined, WGPU_TRUE},
    };

    struct AdapterKey
    {
      uint32_t vendorID;
      uint32_t deviceID;
      uint32_t backendType;
      uint32_t adapterType;
      std::string device;
      bool operator==(const AdapterKey &o) const
      {
        return vendorID == o.vendorID && deviceID == o.deviceID &&
               backendType == o.backendType && adapterType == o.adapterType &&
               device == o.device;
      }
    };
    std::vector<AdapterKey> seen;

    for (const Probe &p : probes)
    {
      WGPURequestAdapterOptions opts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
      opts.powerPreference = p.power;
      opts.forceFallbackAdapter = p.fallback;

      struct ReqState
      {
        std::atomic<bool> done{false};
        WGPURequestAdapterStatus status = WGPURequestAdapterStatus_Error;
        WGPUAdapter adapter = nullptr;
      };
      auto [req, ud] = wgpuMakeCallbackState<ReqState>();

      WGPURequestAdapterCallbackInfo cb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
      cb.mode = timedWaitAny ? WGPUCallbackMode_WaitAnyOnly
                             : WGPUCallbackMode_AllowProcessEvents;
      cb.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adp,
                       WGPUStringView, void *ud1, void *)
      {
        auto s = wgpuTakeCallbackState<ReqState>(ud1);
        s->status = status;
        s->adapter = adp;
        s->done.store(true, std::memory_order_release);
      };
      cb.userdata1 = ud;

      WGPUFuture f = rt->api.wgpuInstanceRequestAdapter(instance, &opts, cb);
      bool waited = wgpuWaitOne(*rt, instance, timedWaitAny, f, &req->done);
      if (!waited || !req->done.load(std::memory_order_acquire) ||
          req->status != WGPURequestAdapterStatus_Success || !req->adapter)
        continue;

      AdapterKey key = {};
      WGPUAdapterInfo ai = WGPU_ADAPTER_INFO_INIT;
      if (rt->api.wgpuAdapterGetInfo(req->adapter, &ai) == WGPUStatus_Success)
      {
        key.vendorID = ai.vendorID;
        key.deviceID = ai.deviceID;
        key.backendType = static_cast<uint32_t>(ai.backendType);
        key.adapterType = static_cast<uint32_t>(ai.adapterType);
        key.device = wgpuToStdString(ai.device);
        rt->api.wgpuAdapterInfoFreeMembers(ai);
      }

      bool dup = false;
      for (const auto &k : seen)
        if (k == key) { dup = true; break; }
      if (dup)
      {
        rt->api.wgpuAdapterRelease(req->adapter);
        continue;
      }
      seen.push_back(std::move(key));
      adapters.push_back(req->adapter);
    }

    return true;
  }
};

std::string trimmed(const std::string &s)
{
  const size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos)
    return {};
  return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

} // namespace

// Who the adapter is, as WGPUAdapterInfo says, and what it says of the
// hardware (include/common/hardware_link.h).  webgpu.h names no UUID, LUID,
// PCI address or registry ID, so nothing here links strongly: a GPU joins
// the other backends' views of it by its vendor (the sole rule), or, where
// the implementation names no vendor -- wgpu-native over Metal reports
// vendor and device id 0 and an empty vendor string -- as the run's one GPU
// (the wildcard rule).  The adapter type is what places it: an integrated
// GPU is in the host's package, as Metal's view of it is, so a WebGPU-only
// run on a Mac still puts it on the SoC; a CPU adapter (lavapipe,
// SwiftShader, WARP) is the host CPU.  A listing asks it too.
static void webgpuIdentify(const WebgpuRuntime &rt, WGPUAdapter adapter,
                           logger::Identity &id, HardwareFacts &facts)
{
  WGPUAdapterInfo ai = WGPU_ADAPTER_INFO_INIT;
  if (rt.api.wgpuAdapterGetInfo(adapter, &ai) != WGPUStatus_Success)
    return;
  // The ids the API under it gives: PCI ids on Vulkan and D3D12 (a Khronos
  // id for a vendor with none, as Vulkan's own), 0 where it has none.  A
  // device id says which model only beside its vendor's.
  facts.vendorId = xpupeak::pciIdText(ai.vendorID);
  if (!facts.vendorId.empty())
    facts.deviceId = xpupeak::pciIdText(ai.deviceID);
#if defined(__APPLE__) && defined(__aarch64__)
  // Over Metal on Apple silicon the GPU is Apple's own -- the only one Metal
  // lists there -- under Apple's PCI vendor id, as metalIdentify() says it:
  // wgpu-native gives no ids at all.
  else if (ai.backendType == WGPUBackendType_Metal)
    facts.vendorId = xpupeak::pciIdText(0x106b);
#endif
  facts.vendorName = trimmed(wgpuToStdString(ai.vendor));
  switch (ai.adapterType)
  {
  case WGPUAdapterType_IntegratedGPU: facts.integrated = 1; break;
  case WGPUAdapterType_DiscreteGPU:   facts.integrated = 0; break;
  case WGPUAdapterType_CPU:           id.host = true; break;
  default:                            break;
  }
  rt.api.wgpuAdapterInfoFreeMembers(ai);
}

// The implementation under webgpu.h, and its version where it gives one
// (docs/format-v4.md § Device, `runtime`).  wgpu-native is known by its own
// wgpuGetVersion(), whose 0 -- an unstamped build -- writes no version
// rather than a wrong one.  webgpu.h itself names neither the
// implementation nor its version, so another one (Dawn) has no runtime.
static RuntimeInfo webgpuRuntimeInfo(const WebgpuRuntime &rt)
{
  RuntimeInfo info;
  if (!rt.wgpuNative)
    return info;
  info.implementation = "wgpu-native";
  if (const uint32_t v = rt.wgpuNativeVersion)
    info.version = std::to_string(v >> 24) + "." + std::to_string((v >> 16) & 0xff) + "." +
                   std::to_string((v >> 8) & 0xff) + "." + std::to_string(v & 0xff);
  return info;
}

WebgpuPeak::WebgpuPeak() = default;
WebgpuPeak::~WebgpuPeak() = default;

float WebgpuPeak::runKernel(WebgpuDevice &dev,
                            WGPUComputePipelineImpl *pipeline,
                            WGPUBindGroupImpl *bindGroup,
                            uint32_t groupCountX,
                            unsigned int targetTimeUsLocal,
                            unsigned int forcedIters,
                            bool serialize)
{
  const WebgpuRuntime &rt = *dev.rt;

  auto runBatch = [&](unsigned int n) -> float
  {
    WGPUCommandEncoderDescriptor encDesc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = rt.api.wgpuDeviceCreateCommandEncoder(dev.device, &encDesc);

    if (serialize)
    {
      // Separate compute passes ensure execution/memory serialization between
      // consecutive passes over the same bandwidth buffers/textures.
      for (unsigned int i = 0; i < n; i++)
      {
        WGPUComputePassDescriptor passDesc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        WGPUComputePassEncoder pass = rt.api.wgpuCommandEncoderBeginComputePass(enc, &passDesc);
        rt.api.wgpuComputePassEncoderSetPipeline(pass, pipeline);
        if (bindGroup)
          rt.api.wgpuComputePassEncoderSetBindGroup(pass, 0, bindGroup, 0, nullptr);
        rt.api.wgpuComputePassEncoderDispatchWorkgroups(pass, groupCountX, 1, 1);
        rt.api.wgpuComputePassEncoderEnd(pass);
        rt.api.wgpuComputePassEncoderRelease(pass);
      }
    }
    else
    {
      WGPUComputePassDescriptor passDesc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
      WGPUComputePassEncoder pass = rt.api.wgpuCommandEncoderBeginComputePass(enc, &passDesc);
      rt.api.wgpuComputePassEncoderSetPipeline(pass, pipeline);
      if (bindGroup)
        rt.api.wgpuComputePassEncoderSetBindGroup(pass, 0, bindGroup, 0, nullptr);
      for (unsigned int i = 0; i < n; i++)
        rt.api.wgpuComputePassEncoderDispatchWorkgroups(pass, groupCountX, 1, 1);
      rt.api.wgpuComputePassEncoderEnd(pass);
      rt.api.wgpuComputePassEncoderRelease(pass);
    }

    WGPUCommandBufferDescriptor cbDesc = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
    WGPUCommandBuffer cmdBuf = rt.api.wgpuCommandEncoderFinish(enc, &cbDesc);
    rt.api.wgpuCommandEncoderRelease(enc);

    auto start = std::chrono::high_resolution_clock::now();
    bool ok = dev.submitAndWait(cmdBuf);
    auto end = std::chrono::high_resolution_clock::now();
    rt.api.wgpuCommandBufferRelease(cmdBuf);

    if (!ok)
      return -1.0f;
    return static_cast<float>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  };

  // Phase 1: untimed warmup.
  for (unsigned int w = 0; w < warmupCount; w++)
  {
    if (runBatch(1) < 0.0f)
      return -1.0f;
  }

  // Phase 2: timed calibration probe.
  float probeUs = runBatch(1);
  if (probeUs < 0.0f)
    return -1.0f;
  if (probeUs <= 0.0f)
    probeUs = 1.0f;

  // Phase 3: timed run with calibrated iteration count.
  unsigned int iters = pickIters(static_cast<double>(probeUs), targetTimeUsLocal, forcedIters);
  float timed = runBatch(iters);
  if (timed <= 0.0f)
    return -1.0f;
  return timed / static_cast<float>(iters);
}

int WebgpuPeak::runAll()
{
  const WebgpuRuntime *rt = webgpuRuntime();
  if (!rt)
  {
    log->note("WebGPU: " + webgpuLoadDiagnostic() + "\n");
    return 0;
  }

  InstanceHolder holder;
  if (!holder.init(rt))
  {
    log->note("WebGPU: failed to create instance\n");
    return -1;
  }
  if (holder.adapters.empty())
  {
    log->note("WebGPU: no adapters found\n");
    return 0;
  }

  auto backendScope = log->beginBackend("WebGPU");

  for (size_t d = 0; d < holder.adapters.size(); d++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(static_cast<int>(d)))
      continue;

    WebgpuDevice dev;
    if (!dev.init(rt, holder.instance, holder.adapters[d], holder.timedWaitAny,
                  holder.callbackStates))
    {
      log->note("WebGPU: failed to init device " + std::to_string(d) + "\n");
      continue;
    }

    // WebGPU does not expose cache size or dedicated VRAM size, so pass 0/0
    // and let benchmark_config_t::forDevice pick the standard working-set floor.
    benchmark_config_t cfg = benchmark_config_t::forDevice(dev.info.deviceType, 0, 0);
    cfg.targetTimeUs = targetTimeUs;
    if (forceIters)
      cfg.kernelLatencyIters = specifiedIters;

    std::vector<logger::Prop> deviceProps;
    deviceProps.push_back({"WebGPU backend", dev.info.backendName});
    deviceProps.push_back({"Adapter type", dev.info.adapterTypeStr});
    if (!dev.info.architecture.empty())
      deviceProps.push_back({"Architecture", dev.info.architecture});
    deviceProps.push_back({"Max storage buf",
                           std::to_string(dev.info.maxStorageBufferBindingSize >> 20) + " MB"});
    // The path as a shared file may hold it: --webgpu-lib can point into a
    // home directory (docs/format-v4.md § Never recorded).  "Library", not
    // "Runtime": the device's `runtime` is the implementation and its version.
    if (!rt->path.empty())
      deviceProps.push_back({"Library", xpupeak::scrubPaths(rt->path)});

    logger::Identity identity;
    HardwareFacts facts;
    webgpuIdentify(*rt, holder.adapters[d], identity, facts);
    auto deviceScope = backendScope.beginDevice({
      dev.info.deviceName,
      "",
      dev.info.driverDescription,
      deviceProps,
      -1,
      static_cast<int>(d),
      dev.info.deviceType,
      identity,
      facts,
      webgpuRuntimeInfo(*rt),
    });
    currentDeviceScope = &deviceScope;

    // Run one benchmark, unless the device has been lost: a lost WebGPU
    // device never comes back, and every later test on it would only file
    // an error row per reading against a device that cannot answer.  The
    // loss is the implementation's device-lost callback (webgpu_device.cpp).
    auto phase = [&](Benchmark b, int (WebgpuPeak::*fn)(WebgpuDevice &, benchmark_config_t &)) {
      if (xpupeak::cancelRequested() || dev.isLost())
        return;
      if (auto run = admit(b))
        (this->*fn)(dev, cfg);
    };

    // ---- Compute (FLOPS / OPS) -------------------------------------------
    phase(Benchmark::ComputeSP,     &WebgpuPeak::runComputeSP);
    phase(Benchmark::ComputeHP,     &WebgpuPeak::runComputeHP);
    phase(Benchmark::ComputeMP,     &WebgpuPeak::runComputeMP);
    phase(Benchmark::ComputeInt,    &WebgpuPeak::runComputeInt32);
    phase(Benchmark::ComputeInt8DP, &WebgpuPeak::runComputeInt8DP);

    // ---- Bandwidth (B/s) -------------------------------------------------
    phase(Benchmark::GlobalBW,      &WebgpuPeak::runGlobalBandwidth);
    phase(Benchmark::LocalBW,       &WebgpuPeak::runLocalBandwidth);
    phase(Benchmark::ImageBW,       &WebgpuPeak::runImageBandwidth);
    phase(Benchmark::TransferBW,    &WebgpuPeak::runTransferBandwidth);

    // ---- Latency (s) -----------------------------------------------------
    phase(Benchmark::KernelLatency, &WebgpuPeak::runKernelLatency);

    // One line that says what happened, in place of the rows each remaining
    // test would have filed.  An error, not a warning: those tests were never
    // measured.  What was measured before the loss stands.
    if (dev.isLost())
      XPUPEAK_LOG(Error,
                  "WebGPU %s: the device was lost during the run, so no further "
                  "tests were attempted on it; the readings taken before the "
                  "loss stand",
                  dev.info.deviceName.c_str());

    currentDeviceScope = nullptr;
  }

  return 0;
}

BackendInventory WebgpuPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  const WebgpuRuntime *rt = webgpuRuntime();
  if (!rt)
  {
    // It can name a --webgpu-lib path, and a --verbose file's inventory
    // holds it (docs/format-v4.md § Never recorded).
    inv.unavailableReason = xpupeak::scrubPaths(webgpuLoadDiagnostic());
    return inv;
  }

  InstanceHolder holder;
  if (!holder.init(rt))
  {
    inv.unavailableReason = "failed to create a WebGPU instance";
    return inv;
  }

  inv.available = !holder.adapters.empty();
  if (!inv.available)
    inv.unavailableReason = "no adapters found";
  if (!rt->path.empty())
    inv.info = xpupeak::scrubPaths(rt->path);

  InventoryPlatform plat;
  plat.index = 0;
  plat.name = "WebGPU";

  for (size_t i = 0; i < holder.adapters.size(); i++)
  {
    WGPUAdapterInfo ai = WGPU_ADAPTER_INFO_INIT;
    InventoryDevice dev;
    dev.index = static_cast<int>(i);
    if (rt->api.wgpuAdapterGetInfo(holder.adapters[i], &ai) == WGPUStatus_Success)
    {
      dev.name = wgpuAdapterDisplayName(ai);
      dev.typeStr = wgpuAdapterTypeName(ai.adapterType);
      dev.type = wgpuDeviceType(ai.adapterType);
      dev.arch = wgpuToStdString(ai.architecture);
      dev.driverVersion = wgpuToStdString(ai.description);
      dev.apiVersion = wgpuBackendTypeName(ai.backendType);
      rt->api.wgpuAdapterInfoFreeMembers(ai);
    }
    // Who it is, as a run's beginDevice() says it (webgpuIdentify), so a
    // listing links like a run.
    {
      logger::Identity identity;
      webgpuIdentify(*rt, holder.adapters[i], identity, dev.facts);
      dev.evidence = xpupeak::listingEvidence(identity);
    }
    WGPULimits lim = WGPU_LIMITS_INIT;
    if (rt->api.wgpuAdapterGetLimits(holder.adapters[i], &lim) == WGPUStatus_Success)
      dev.maxAllocBytes = lim.maxStorageBufferBindingSize;
    dev.hasFp16 = rt->api.wgpuAdapterHasFeature(holder.adapters[i], WGPUFeatureName_ShaderF16) != 0;
    plat.devices.push_back(std::move(dev));
  }

  inv.platforms.push_back(std::move(plat));
  return inv;
}

#endif // ENABLE_WEBGPU
