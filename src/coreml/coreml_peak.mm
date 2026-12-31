#include "coreml_peak.h"
#include "coreml_internal.h"
#include "coreml_session.h"

#include <common/coreml_cache.h>
#include <common/hardware_link.h>
#include <common/hardware_names.h>
#include <common/options.h>

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------
// Core ML reports its compute devices since macOS 14 / iOS 17, and its
// compute plan -- the per-operation placement this backend's honesty rests on
// -- since 14.4 / 17.4.  Below that the backend declines to run rather than
// publish Neural Engine rows it cannot verify.

int coremlOsMajorVersion()
{
  return (int)NSProcessInfo.processInfo.operatingSystemVersion.majorVersion;
}

int coremlSpecVersion()
{
  if (@available(macOS 26.0, iOS 26.0, *))
    return 10;
  if (@available(macOS 15.0, iOS 18.0, *))
    return 9;
  return 8;
}

// Why coremlDevices() gave none: an OS without the API it needs, or no device.
static xpupeak::BackendStatus coremlGap()
{
  if (@available(macOS 14.4, iOS 17.4, *))
    return xpupeak::BackendStatus::NoDevice;
  return xpupeak::BackendStatus::NoRuntime;
}

std::vector<coreml_device_info_t> coremlDevices(std::string *why)
{
  std::vector<coreml_device_info_t> out;
  bool planApi = false;
  if (@available(macOS 14.4, iOS 17.4, *))
    planApi = true;
  if (!planApi)
  {
    if (why)
      *why = "the Core ML backend needs macOS 14.4 / iOS 17.4 for its compute "
             "plan, which is what proves an operation ran on the device named";
    return out;
  }
  @autoreleasepool
  {
    int gpuIndex = 0;
    std::vector<coreml_device_info_t> gpus, cpus;
    for (id<MLComputeDeviceProtocol> d in MLAllComputeDevices())
    {
      coreml_device_info_t dev;
      dev.kind = coremlKindOf(d);
      switch (dev.kind)
      {
      case CoremlDeviceKind::NeuralEngine:
        dev.coreCount = (int)[(MLNeuralEngineComputeDevice *)d totalCoreCount];
        dev.displayName = xpupeak::npuUnitOf(xpupeak::Vendor::Apple)->name;
        dev.typeStr = "NPU";
        dev.deviceType = DeviceType::Npu;
        out.push_back(dev);   // accelerators first
        break;
      case CoremlDeviceKind::Gpu:
      {
        id<MTLDevice> mtl = [(MLGPUComputeDevice *)d metalDevice];
        dev.gpuIndex = gpuIndex++;
        dev.displayName = mtl && mtl.name ? mtl.name.UTF8String : xpupeak::kindName(DeviceType::Gpu);
        dev.gpuRegistryId = mtl ? (uint64_t)mtl.registryID : 0;
        dev.gpuUnifiedMemory = mtl && mtl.hasUnifiedMemory;
        dev.typeStr = "GPU";
        dev.deviceType = DeviceType::Gpu;
        gpus.push_back(dev);
        break;
      }
      case CoremlDeviceKind::Cpu:
        dev.displayName = xpupeak::kindName(DeviceType::Cpu);
        dev.typeStr = "CPU";
        dev.deviceType = DeviceType::Cpu;
        cpus.push_back(dev);
        break;
      }
    }
    out.insert(out.end(), gpus.begin(), gpus.end());
    out.insert(out.end(), cpus.begin(), cpus.end());
  }
  if (out.empty() && why)
    *why = "Core ML reports no compute devices";
  return out;
}

// A compute device as the listing and a run both describe it
// (include/common/AGENTS.md § What a backend describes at beginDevice()).
//
// Who it is (include/common/hardware_link.h): the Neural Engine is the SoC's
// NPU, the GPU the Metal device Core ML names -- by its registry ID, which
// the Metal backend reports for the same GPU -- and the CPU the host.  What
// Core ML says of the hardware: the Neural Engine's cores, whether the GPU's
// memory is unified.
//
// How it is reached: the compute device is `software.accelerator`, and
// there is no driver -- the OS is Core ML's, and `system.os` holds its
// release.  The one property is the newest model specification this OS
// accepts, which decides which operations, and so which data types, a model
// may use: what explains a row that is not there.
static DeviceDescription coremlDescribe(const coreml_device_info_t &dev, int index)
{
  DeviceDescription d;
  d.name  = dev.displayName;
  d.index = index;
  d.type  = dev.deviceType;
  switch (dev.kind)
  {
  case CoremlDeviceKind::NeuralEngine:
    d.identity.socNpu = true;
    d.facts.vendorId  = xpupeak::pciIdText(0x106b);   // Apple's, as for its GPU
    if (dev.coreCount > 0)
    {
      d.facts.computeUnits = (unsigned)dev.coreCount;
      d.facts.computeUnit  = "core";
    }
    d.software.accelerator = "neural_engine";
    break;
  case CoremlDeviceKind::Gpu:
    d.identity.registryId = xpupeak::registryText(dev.gpuRegistryId);
    d.identity.defaultGpu = d.identity.registryId.empty();
    d.facts.vendorId      = xpupeak::pciIdText(0x106b);
    d.facts.integrated    = dev.gpuUnifiedMemory ? 1 : 0;
    if (dev.gpuUnifiedMemory) d.facts.memoryKind = "shared";
    d.software.accelerator = "gpu";
    break;
  case CoremlDeviceKind::Cpu:
    d.identity.host = true;
    d.software.accelerator = "cpu";
    break;
  }
  const int spec = coremlSpecVersion();
  d.properties.push_back(
      {"Newest model spec", "version " + std::to_string(spec) + " (" + coremlOpsetName(spec) + ")"});
  return d;
}

// ---------------------------------------------------------------------------
// CoreMLPeak
// ---------------------------------------------------------------------------

CoreMLPeak::CoreMLPeak() = default;
CoreMLPeak::~CoreMLPeak() = default;

void CoreMLPeak::applyOptions(const CliOptions &opts)
{
  Peak::applyOptions(opts);
  // This backend's budget is the longest one run may hold a GPU
  // (gpuRunCapUs): --max-time-ml-gpu, not the GPU backends' --max-time-gpu.
  targetTimeUs = opts.targetTimeUsMlGpu;
}

int CoreMLPeak::runAll()
{
  std::string why;
  auto devs = coremlDevices(&why);
  if (devs.empty())
    return unavailable(coremlGap(), why);

  // Whatever earlier runs left in Core ML's compile cache -- a crashed run's
  // models, or the ONNX backend's CoreML sessions -- goes before the first
  // model of this one is built.
  xpupeak::purgeCoreMLCompileCache();

  auto backendScope = log->beginBackend("CoreML");

  for (int idx = 0; idx < (int)devs.size(); idx++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(idx))
      continue;

    const coreml_device_info_t &dev = devs[idx];

    benchmark_config_t cfg = benchmark_config_t::forDevice(dev.deviceType);
    cfg.targetTimeUs = targetTimeUs;

    const DeviceDescription desc = coremlDescribe(dev, idx);
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;
    // Every session this compute unit builds, for the rest of its run.
    xpupeak::MlBuildDevice buildDevice(dev.displayName);

    // ---- Compute (FLOPS + OPS) ---------------------------------------------
    if (auto run = admit(Benchmark::Gemm))
      runGemm(dev, cfg);
    if (auto run = admit(Benchmark::Conv))
      runConv(dev, cfg);

    // ---- What the speed rows cost in accuracy ------------------------------
    if (auto run = admit(Benchmark::NumericError))
      runNumericError(dev, cfg);

    // ---- AI composite (whole transformer block) ----------------------------
    if (auto run = admit(Benchmark::TransformerBlock))
      runBlock(dev, cfg);

    // ---- Bandwidth ---------------------------------------------------------
    if (auto run = admit(Benchmark::GlobalBW))
      runMemoryBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::TransferBW))
      runTransferBandwidth(dev, cfg);

    // ---- Latency -----------------------------------------------------------
    if (auto run = admit(Benchmark::KernelLatency))
      runDispatchLatency(dev, cfg);

    currentDeviceScope = nullptr;
  }

  return 0;
}

BackendInventory CoreMLPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  std::string why;
  auto devs = coremlDevices(&why);
  if (devs.empty())
  {
    inv.unavailable(coremlGap(), why);
    return inv;
  }
  inv.available = true;

  for (int i = 0; i < (int)devs.size(); i++)
  {
    // The run's description of the same device, so a listing links like a
    // run and reads like one.
    InventoryDevice d;
    static_cast<DeviceDescription &>(d) = coremlDescribe(devs[i], i);
    inv.devices.push_back(std::move(d));
  }
  return inv;
}

BackendEntry coremlBackend()
{
  return backendEntry<CoreMLPeak>();
}
