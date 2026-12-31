#include "oneapi_peak.h"
#include <common/common.h>
#include <common/dynlib.h>
#include <common/hardware_link.h>
#include <common/inventory.h>
#include <common/options.h>
#include <common/text.h>
#include <common/vocabulary.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ostream>
#include <utility>

OneapiPeak::OneapiPeak()
    : initialised(false)
{
}

OneapiPeak::~OneapiPeak() {}

// The OpenCL ICD loader's platforms.  Resolved at run time, not linked: the
// loader is already in the process wherever SYCL's OpenCL adapter is, and the
// oneAPI backend then builds without an OpenCL SDK.
static std::vector<cl_platform_id> openclPlatformIds()
{
  static const auto getPlatformIds = [] {
    void *icd = xpupeak::dynOpen({
#if defined(_WIN32)
        "OpenCL.dll",
#else
        "libOpenCL.so.1", "libOpenCL.so",
#endif
    });
    return reinterpret_cast<decltype(&::clGetPlatformIDs)>(
        xpupeak::dynSym(icd, "clGetPlatformIDs"));
  }();

  cl_uint count = 0;
  if (!getPlatformIds || getPlatformIds(0, nullptr, &count) != CL_SUCCESS)
    return {};
  std::vector<cl_platform_id> ids(count);
  if (count && getPlatformIds(count, ids.data(), nullptr) != CL_SUCCESS)
    ids.clear();
  return ids;
}

// Every platform SYCL can drive.  get_platforms() is all or nothing: a backend
// whose driver fails to come up throws out of the whole call and takes every
// other backend's platforms with it.  Intel's legacy Windows driver for a UHD
// 630 (31.0.101.2121, .2141) ships a Level Zero driver that does exactly that,
// with UR_RESULT_ERROR_UNINITIALIZED -- sycl-ls itself dies on it -- while its
// OpenCL driver runs SYCL fine, the path Linux takes on the same iGPU.  So on
// a throw, each OpenCL platform goes to SYCL through interop instead:
// make_platform reaches the OpenCL adapter alone and never the one that
// failed.  The adapter rejects the platforms SYCL does not drive (NVIDIA's,
// AMD's), which is not worth more than a --verbose line.
static std::vector<sycl::platform> syclPlatforms()
{
  try
  {
    return sycl::platform::get_platforms();
  }
  catch (const sycl::exception &e)
  {
    XPUPEAK_LOG(Warning, "oneAPI: sycl::platform::get_platforms failed: %s; "
                "listing the OpenCL platforms instead", e.what());
  }

  std::vector<sycl::platform> out;
  for (cl_platform_id id : openclPlatformIds())
  {
    try
    {
      out.push_back(sycl::make_platform<sycl::backend::opencl>(id));
    }
    catch (const sycl::exception &e)
    {
      XPUPEAK_VLOG("oneAPI: an OpenCL platform SYCL does not drive was skipped: %s\n",
                   e.what());
    }
  }
  return out;
}

// Pick the SYCL devices to benchmark.  XpuPeak is primarily a GPU tool, so we
// prefer GPUs and (on a typical machine) leave the SYCL CPU device out so it
// doesn't clutter the matrix alongside the iGPU.  But SYCL kernels also run
// fine on the CPU/accelerator runtime, so if there is NO GPU visible (e.g.
// the Level Zero / Intel compute runtime isn't installed) we fall back to
// the CPU and any accelerator rather than reporting nothing.
static std::vector<sycl::device> enumerateDevices()
{
  const std::vector<sycl::platform> platforms = syclPlatforms();
  auto collect = [&](sycl::info::device_type type, std::vector<sycl::device> &out) {
    for (const auto &p : platforms)
    {
      try
      {
        for (const auto &d : p.get_devices(type))
          out.push_back(d);
      }
      catch (const sycl::exception &e)
      {
        XPUPEAK_LOG(Error, "oneAPI: sycl::platform::get_devices failed: %s", e.what());
      }
    }
  };

  std::vector<sycl::device> out;
  collect(sycl::info::device_type::gpu, out);
  if (out.empty())
  {
    collect(sycl::info::device_type::cpu, out);
    collect(sycl::info::device_type::accelerator, out);
  }
  return out;
}

static DeviceType oneapiDeviceType(const sycl::device &d)
{
  return d.is_gpu()           ? DeviceType::Gpu
       : d.is_cpu()           ? DeviceType::Cpu
       : d.is_accelerator()   ? DeviceType::Accelerator
                              : DeviceType::Unknown;
}

// The API under SYCL that reaches the device, as a NativeApi word: "" for a
// backend that has none (the offload adapter).
static std::string oneapiNativeApi(sycl::backend b)
{
  using xpupeak::NativeApi;
  switch (b)
  {
#if defined(SYCL_EXT_ONEAPI_BACKEND_LEVEL_ZERO) || defined(SYCL_BACKEND_LEVEL_ZERO)
    case sycl::backend::ext_oneapi_level_zero: return xpupeak::toString(NativeApi::LevelZero);
#endif
    case sycl::backend::opencl:                return xpupeak::toString(NativeApi::Opencl);
#if defined(SYCL_EXT_ONEAPI_BACKEND_CUDA)
    case sycl::backend::ext_oneapi_cuda:       return xpupeak::toString(NativeApi::Cuda);
#endif
#if defined(SYCL_EXT_ONEAPI_BACKEND_HIP)
    case sycl::backend::ext_oneapi_hip:        return xpupeak::toString(NativeApi::Hip);
#endif
#if defined(__LIBSYCL_MAJOR_VERSION) && __LIBSYCL_MAJOR_VERSION >= 8
    case sycl::backend::ext_oneapi_native_cpu: return xpupeak::toString(NativeApi::NativeCpu);
#endif
    default:                                   return std::string();
  }
}

// The device, described once for the listing and the run
// (include/common/AGENTS.md, What a backend describes at beginDevice()).
static DeviceDescription oneapiDescribe(int index, const sycl::device &d)
{
  DeviceDescription desc;
  desc.index = index;
  desc.type  = oneapiDeviceType(d);
  try { desc.name = d.get_info<sycl::info::device::name>(); }
  catch (const sycl::exception &) { desc.name = "<unknown>"; }

  // Who the device is, as SYCL's Intel extensions say -- its PCI address and
  // its UUID, where the device offers them (include/common/hardware_link.h).
  // A CPU device is the host CPU.  Then what it says of the hardware.
  DeviceIdentity &id = desc.identity;
  HardwareFacts &facts = desc.facts;
  id.host = desc.type == DeviceType::Cpu;
  try
  {
    if (d.has(sycl::aspect::ext_intel_pci_address))
      id.pciBus = xpupeak::pciBusFromText(
          d.get_info<sycl::ext::intel::info::device::pci_address>());
    if (d.has(sycl::aspect::ext_intel_device_info_uuid))
    {
      const auto uuid = d.get_info<sycl::ext::intel::info::device::uuid>();
      id.uuid = xpupeak::uuidText(uuid.data());
    }
    if (d.has(sycl::aspect::ext_intel_device_id))
      facts.deviceId = xpupeak::pciIdText(d.get_info<sycl::ext::intel::info::device::device_id>());
    facts.vendorId   = xpupeak::pciIdText(d.get_info<sycl::info::device::vendor_id>());
    if (!id.pciBus.empty()) xpupeak::qualifyPciPair(facts);
    facts.vendorName = d.get_info<sycl::info::device::vendor>();
    const unsigned cus = (unsigned)d.get_info<sycl::info::device::max_compute_units>();
    if (cus)
    {
      facts.computeUnits = cus;
      facts.computeUnit  = xpupeak::computeUnitName(facts, desc.type);
    }
    facts.clockMhz = (unsigned)d.get_info<sycl::info::device::max_clock_frequency>();
#if defined(SYCL_EXT_ONEAPI_DEVICE_IS_INTEGRATED_GPU)
    // A discrete GPU's memory is its own; an integrated one's is the
    // system's, and a CPU device's too.
    if (desc.type == DeviceType::Gpu)
    {
      facts.integrated = d.has(sycl::aspect::ext_oneapi_is_integrated_gpu) ? 1 : 0;
      if (!facts.integrated)
        facts.memoryBytes = d.get_info<sycl::info::device::global_mem_size>();
      if (facts.memoryBytes) facts.memoryBytesFrom = "api_global";
    }
#endif
  }
  catch (const sycl::exception &)
  {
    // What was read stands; a runtime may decline any of these.
  }

  // The path to it: the API SYCL runs on, and that driver's version.
  desc.software.nativeApi = oneapiNativeApi(d.get_backend());
  try { desc.software.driver = d.get_info<sycl::info::device::driver_version>(); }
  catch (const sycl::exception &) {}

  // What only SYCL has, and what explains its kernels' numbers: the
  // sub-group sizes the device offers (the largest is what they run at).
  try
  {
    std::vector<std::string> sizes;
    for (size_t n : d.get_info<sycl::info::device::sub_group_sizes>())
      sizes.push_back(std::to_string(n));
    if (!sizes.empty())
      desc.properties.push_back({"Sub-group sizes", xpupeak::joined(sizes)});
  }
  catch (const sycl::exception &) {}
  return desc;
}

bool OneapiPeak::initRuntime()
{
  if (initialised)
    return true;
  devices = enumerateDevices();
  initialised = true;
  return true;
}

float OneapiPeak::runKernel(OneapiDevice &dev,
                            const KernelSubmitter &submit,
                            unsigned int targetTimeUsLocal,
                            unsigned int forcedIters)
{
  auto runBatch = [&](unsigned int n) -> float {
    try
    {
      auto t0 = std::chrono::high_resolution_clock::now();
      sycl::event last;
      for (unsigned int i = 0; i < n; i++)
        last = submit(dev.stream);
      // in_order queue: waiting on the queue is equivalent to waiting on
      // every prior submission and is the recommended sync point.
      dev.stream.wait_and_throw();
      auto t1 = std::chrono::high_resolution_clock::now();
      auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
      return (float)((double)ns / 1000.0);
    }
    catch (const std::exception &e)
    {
      XPUPEAK_VLOG("SYCL submit failed: %s\n", e.what());
      // A failed submission can leave the in-order queue in a permanent error
      // state; recreate it so the next benchmark isn't a false-failure cascade.
      dev.resetQueue();
      return -1.0f;
    }
  };

  try
  {
    for (unsigned int w = 0; w < warmupCount; w++)
      submit(dev.stream);
    dev.stream.wait_and_throw();
  }
  catch (const std::exception &e)
  {
    XPUPEAK_VLOG("SYCL warmup failed: %s\n", e.what());
    dev.resetQueue();
    return -1.0f;
  }

  float probeUs = runBatch(1);
  if (probeUs <= 0.0f)
    return -1.0f;

  unsigned int iters = pickIters((double)probeUs, targetTimeUsLocal, forcedIters);
  float totalUs = runBatch(iters);
  return totalUs > 0.0f ? totalUs / static_cast<float>(iters) : -1.0f;
}

int OneapiPeak::runAll()
{
  if (!initRuntime())
    return unavailable(xpupeak::BackendStatus::Failed, "runtime init failed");
  if (devices.empty())
    return unavailable(xpupeak::BackendStatus::NoDevice,
                       "no SYCL devices found (no GPU, CPU, or accelerator "
                       "visible to the SYCL runtime)");

  auto backendScope = log->beginBackend("oneAPI");

  for (int idx = 0; idx < (int)devices.size(); idx++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(idx))
      continue;

    OneapiDevice dev;
    if (!dev.init(idx, devices[idx]))
    {
      log->note("oneAPI: failed to init device " + std::to_string(idx) + "\n");
      continue;
    }

    benchmark_config_t cfg = benchmark_config_t::forDevice(dev.info.deviceType, dev.info.globalMemCacheSize);
    cfg.targetTimeUs = targetTimeUs;
    if (forceIters)
      cfg.kernelLatencyIters = specifiedIters;

    const DeviceDescription desc = oneapiDescribe(idx, devices[idx]);
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;

    // ---- Compute (GFLOPS/TFLOPS + GOPS/TOPS) ---------------------------
    if (auto run = admit(Benchmark::ComputeSP))     runComputeSP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeHP))     runComputeHP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeDP))     runComputeDP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeMP))     runComputeMP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeBF16))   runComputeBF16(dev, cfg);
    if (auto run = admit(Benchmark::ComputeInt))         runComputeInt32(dev, cfg);
    if (auto run = admit(Benchmark::MatrixCompute)) runJointMatrix(dev, cfg);
    if (auto run = admit(Benchmark::Gemm))          runOnemkl(dev, cfg);


    if (auto run = admit(Benchmark::GlobalBW))     runGlobalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::LocalBW))      runLocalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::ImageBW))      runImageBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::TransferBW))   runTransferBandwidth(dev, cfg);

    if (auto run = admit(Benchmark::KernelLatency)) runKernelLatency(dev, cfg);

    currentDeviceScope = nullptr;
  }

  return 0;
}

// The compiler the build used ("DPC++ 2026.2.1"), from icpx's own version
// (__INTEL_LLVM_COMPILER, year * 10000 + minor * 100 + update):
// build.backends[].sdk.
std::string OneapiPeak::buildSdk()
{
#if defined(__INTEL_LLVM_COMPILER)
  const int v = __INTEL_LLVM_COMPILER;
  std::string out = "DPC++ " + std::to_string(v / 10000) + "." + std::to_string((v / 100) % 100);
  if (v % 100)
    out += "." + std::to_string(v % 100);
  return out;
#else
  return "";
#endif
}

// The listing: --list-devices and the app's catalog.
BackendInventory OneapiPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  auto devs = enumerateDevices();
  if (devs.empty())
  {
    inv.unavailable(xpupeak::BackendStatus::NoDevice, "no SYCL devices found");
    return inv;
  }
  inv.available = true;

  for (int i = 0; i < (int)devs.size(); i++)
  {
    // The device as a run's beginDevice() describes it, so a listing reads
    // and links like a run.
    InventoryDevice d;
    static_cast<DeviceDescription &>(d) = oneapiDescribe(i, devs[i]);
    inv.devices.push_back(std::move(d));
  }

  return inv;
}

BackendEntry oneapiBackend()
{
  return backendEntry<OneapiPeak>();
}
