#ifdef ENABLE_CUDA

#include "cuda_peak.h"
#include <common/options.h>
#include <common/inventory.h>
#include <common/common.h>
#include <common/hardware_link.h>
#include <common/dynlib.h>
#include <algorithm>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>

// ---------------------------------------------------------------------------
// Small helpers (also in cuda_device.cpp for CU_CHECK)
// ---------------------------------------------------------------------------

static const char *cuErrStr(CUresult r)
{
  const char *s = nullptr;
  cuGetErrorString(r, &s);
  return s ? s : "unknown CUDA error";
}

// What only NVML says, the CUDA driver API having no word for it: the
// driver's version, in NVIDIA's spelling ("615.71.09"; cuDriverGetVersion
// gives only the CUDA version it supports, the device's api_version), and
// each GPU's PCI device id, the model's, by its bus address.  NVML comes with
// the driver and is opened on demand, never linked, so the binary still runs
// where it is missing; then there is neither.  Asked once per process.
struct NvmlFacts
{
  std::string driverVersion;
  std::map<std::string, std::string> deviceIds;   // pciBusText() -> pciIdText()
};

static NvmlFacts readNvml()
{
  // nvmlPciInfo_t, as nvmlDeviceGetPciInfo_v3 fills it (nvml.h).
  struct PciInfo
  {
    char busIdLegacy[16];
    unsigned int domain, bus, device;
    unsigned int pciDeviceId;      // the device id above the vendor's
    unsigned int pciSubSystemId;
    char busId[32];
  };
  using InitFn     = int (*)();
  using VersionFn  = int (*)(char *, unsigned int);
  using CountFn    = int (*)(unsigned int *);
  using HandleFn   = int (*)(unsigned int, void **);
  using PciFn      = int (*)(void *, PciInfo *);
  using ShutdownFn = int (*)();
  NvmlFacts facts;
  void *nvml = xpupeak::dynOpen({
#if defined(_WIN32)
      "nvml.dll",
#else
      "libnvidia-ml.so.1",
#endif
  });
  const auto init     = reinterpret_cast<InitFn>(xpupeak::dynSym(nvml, "nvmlInit_v2"));
  const auto version  = reinterpret_cast<VersionFn>(xpupeak::dynSym(nvml, "nvmlSystemGetDriverVersion"));
  const auto count    = reinterpret_cast<CountFn>(xpupeak::dynSym(nvml, "nvmlDeviceGetCount_v2"));
  const auto handle   = reinterpret_cast<HandleFn>(xpupeak::dynSym(nvml, "nvmlDeviceGetHandleByIndex_v2"));
  const auto pciInfo  = reinterpret_cast<PciFn>(xpupeak::dynSym(nvml, "nvmlDeviceGetPciInfo_v3"));
  const auto shutdown = reinterpret_cast<ShutdownFn>(xpupeak::dynSym(nvml, "nvmlShutdown"));
  if (!init || !version || !shutdown)
  {
    XPUPEAK_VLOG("CUDA: NVML did not load, so no driver version\n");
    return facts;
  }
  const int ir = init();   // NVML_SUCCESS is 0
  if (ir != 0)
  {
    XPUPEAK_VLOG("CUDA: nvmlInit_v2 failed (%d), so no driver version\n", ir);
    return facts;
  }
  char buf[96] = {0};      // NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE is 80
  const int vr = version(buf, sizeof(buf));
  if (vr == 0)
    facts.driverVersion = buf;
  else
    XPUPEAK_VLOG("CUDA: nvmlSystemGetDriverVersion failed (%d)\n", vr);
  unsigned int n = 0;
  if (count && handle && pciInfo && count(&n) == 0)
    for (unsigned int i = 0; i < n; i++)
    {
      void *dev = nullptr;
      PciInfo pci = {};
      if (handle(i, &dev) == 0 && pciInfo(dev, &pci) == 0)
        facts.deviceIds[xpupeak::pciBusText(pci.domain, pci.bus, pci.device, 0)] =
            xpupeak::pciIdText(pci.pciDeviceId >> 16);
    }
  shutdown();
  return facts;
}

static const NvmlFacts &nvmlFacts()
{
  static const NvmlFacts facts = readNvml();
  return facts;
}

// A CUDA version number (13000, 12060) as written: "13.0", "12.6".
static std::string cudaVersionText(int v)
{
  return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

// The device, described once for the listing and the run
// (include/common/AGENTS.md, What a backend describes at beginDevice()).
// Needs only cuInit, so a listing asks it as a run does.
static DeviceDescription cudaDescribe(int index, CUdevice d)
{
  DeviceDescription desc;
  char name[256] = {0};
  if (cuDeviceGetName(name, sizeof(name), d) == CUDA_SUCCESS)
    desc.name = name;
  desc.index = index;
  desc.type  = DeviceType::Gpu;   // CUDA's devices are GPUs

  // Who the device is, as the driver says -- its UUID, its PCI address, on
  // Windows its adapter LUID (include/common/hardware_link.h).  NVIDIA's
  // Vulkan and OpenCL drivers report the same UUID, which is what links the
  // three.
  DeviceIdentity &id = desc.identity;
  CUuuid uuid;
  if (cuDeviceGetUuid(&uuid, d) == CUDA_SUCCESS)
    id.uuid = xpupeak::uuidText(reinterpret_cast<const unsigned char *>(uuid.bytes));
#if defined(_WIN32)
  char luid[8] = {0};
  unsigned int nodeMask = 0;
  if (cuDeviceGetLuid(luid, &nodeMask, d) == CUDA_SUCCESS)
    id.luid = xpupeak::luidText(reinterpret_cast<const unsigned char *>(luid));
#endif
  int domain = 0, bus = 0, slot = 0;
  if (cuDeviceGetAttribute(&domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, d) == CUDA_SUCCESS &&
      cuDeviceGetAttribute(&bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, d) == CUDA_SUCCESS &&
      cuDeviceGetAttribute(&slot, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, d) == CUDA_SUCCESS)
    id.pciBus = xpupeak::pciBusText((unsigned)domain, (unsigned)bus, (unsigned)slot, 0);

  // What it says of the hardware.
  HardwareFacts &facts = desc.facts;
  facts.vendorId = xpupeak::pciIdText(0x10de);   // CUDA's devices are NVIDIA's
  const NvmlFacts &nvml = nvmlFacts();
  const auto model = nvml.deviceIds.find(id.pciBus);
  if (model != nvml.deviceIds.end())
    facts.deviceId = model->second;
  int major = 0, minor = 0, sms = 0, clockKHz = 0, integrated = 0;
  if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d) == CUDA_SUCCESS &&
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d) == CUDA_SUCCESS)
    facts.arch = "sm_" + std::to_string(major) + std::to_string(minor);
  if (cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d) == CUDA_SUCCESS && sms > 0)
  {
    facts.computeUnits = (unsigned)sms;
    facts.computeUnit  = "SM";
  }
  if (cuDeviceGetAttribute(&clockKHz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, d) == CUDA_SUCCESS && clockKHz > 0)
    facts.clockMhz = (unsigned)(clockKHz / 1000);
  if (cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, d) == CUDA_SUCCESS)
  {
    facts.integrated = integrated ? 1 : 0;
    // An integrated part's memory is the system's (Jetson, GB10).
    size_t mem = 0;
    if (!integrated && cuDeviceTotalMem(&mem, d) == CUDA_SUCCESS)
      facts.memoryBytes = mem;
  }

  // The path to it: the CUDA version the driver API speaks, and NVIDIA's
  // driver.  No properties: CUDA has nothing a typed field does not hold.
  int apiVersion = 0;
  if (cuDriverGetVersion(&apiVersion) == CUDA_SUCCESS && apiVersion > 0)
    desc.software.apiVersion = cudaVersionText(apiVersion);
  desc.software.driver = nvml.driverVersion;
  return desc;
}

// ---------------------------------------------------------------------------
// CudaPeak
// ---------------------------------------------------------------------------

CudaPeak::CudaPeak()
    : initialised(false)
{
}

CudaPeak::~CudaPeak() {}

bool CudaPeak::initDriver()
{
  if (initialised)
    return true;
  CUresult r = cuInit(0);
  if (r != CUDA_SUCCESS)
  {
    m_initResult = r;
    XPUPEAK_LOG(Error, "CUDA: cuInit failed: %s", cuErrStr(r));
    return false;
  }
  int n = 0;
  r = cuDeviceGetCount(&n);
  if (r != CUDA_SUCCESS)
  {
    m_initResult = r;
    return false;
  }
  for (int i = 0; i < n; i++)
    devIndices.push_back(i);
  initialised = true;
  return true;
}

float CudaPeak::timeOnStream(CudaDevice &dev, const char *call,
                             const std::function<CUresult()> &submit,
                             unsigned int targetTimeUsLocal, unsigned int forcedIters)
{
  // Every call is checked: work the driver refuses leaves the two events a
  // moment apart, which would read as very fast work.
  auto ok = [](CUresult r, const char *name) {
    if (r != CUDA_SUCCESS)
      XPUPEAK_VLOG("CUDA: %s failed: %s\n", name, cuErrStr(r));
    return r == CUDA_SUCCESS;
  };

  CUevent start = nullptr, stop = nullptr;

  // Time `n` submits batched on the stream; returns total us, or -1.
  auto runBatch = [&](unsigned int n) -> float {
    if (!ok(cuEventRecord(start, dev.stream), "cuEventRecord"))
      return -1.0f;
    for (unsigned int i = 0; i < n; i++)
      if (!ok(submit(), call))
        return -1.0f;
    float ms = 0;
    if (!ok(cuEventRecord(stop, dev.stream), "cuEventRecord") ||
        !ok(cuEventSynchronize(stop), "cuEventSynchronize") ||
        !ok(cuEventElapsedTime(&ms, start, stop), "cuEventElapsedTime"))
      return -1.0f;
    return ms * 1000.0f;
  };

  // Returns us per submit, or -1.
  auto measure = [&]() -> float {
    // Phase 1: untimed warmup. Keep each warmup as its own completed submit so
    // slow kernels do not get batched before calibration.
    for (unsigned int w = 0; w < warmupCount; w++)
      if (!ok(submit(), call) || !ok(cuStreamSynchronize(dev.stream), "cuStreamSynchronize"))
        return -1.0f;

    // Phase 2: timed calibration probe. Keep this to one submit so warmupCount
    // does not force a multi-submit batch on slow kernels.
    const float probeUs = runBatch(1);
    if (probeUs <= 0.0f)
      return -1.0f;

    // Phase 3: real timed run with calibrated iter count.
    const unsigned int iters = pickIters((double)probeUs, targetTimeUsLocal, forcedIters);
    const float totalUs = runBatch(iters);
    return totalUs > 0.0f ? totalUs / static_cast<float>(iters) : -1.0f;
  };

  float us = -1.0f;
  if (ok(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate") &&
      ok(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate"))
    us = measure();

  // What was queued before a refusal still runs, on buffers the caller is
  // about to free.
  if (us < 0.0f)
    cuStreamSynchronize(dev.stream);
  if (start)
    cuEventDestroy(start);
  if (stop)
    cuEventDestroy(stop);
  return us;
}

float CudaPeak::runKernel(CudaDevice &dev, CUfunction fn,
                          uint32_t gridX, uint32_t blockX,
                          void **args,
                          unsigned int targetTimeUsLocal, unsigned int forcedIters)
{
  return timeOnStream(
      dev, "cuLaunchKernel",
      [&] { return cuLaunchKernel(fn, gridX, 1, 1, blockX, 1, 1, 0, dev.stream, args, nullptr); },
      targetTimeUsLocal, forcedIters);
}

// What a driver that would not start, or that counts no device, comes to:
// the same for a run and the listing.
struct CudaGap
{
  xpupeak::BackendStatus status;
  const char *reason;
};

static CudaGap cudaGap(CUresult r)
{
  if (r == CUDA_SUCCESS || r == CUDA_ERROR_NO_DEVICE)
    return {xpupeak::BackendStatus::NoDevice, "no devices found"};
  return {xpupeak::BackendStatus::Failed, "driver init failed"};
}

int CudaPeak::runAll()
{
  if (!initDriver() || devIndices.empty())
  {
    const CudaGap gap = cudaGap(m_initResult);
    return unavailable(gap.status, gap.reason);
  }

  auto backendScope = log->beginBackend("CUDA");

  for (int idx : devIndices)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(idx))
      continue;

    CudaDevice dev;
    if (!dev.init(idx))
    {
      log->note("CUDA: failed to init device " + std::to_string(idx) + "\n");
      continue;
    }

    benchmark_config_t cfg = benchmark_config_t::forDevice(DeviceType::Gpu, dev.info.l2CacheSize);
    cfg.targetTimeUs = targetTimeUs;
    if (forceIters)
      cfg.kernelLatencyIters = specifiedIters;

    const DeviceDescription desc = cudaDescribe(idx, dev.device);
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;

    // ---- Compute (GFLOPS/TFLOPS + GOPS/TOPS) ---------------------------
    if (auto run = admit(Benchmark::ComputeSP))
      runComputeSP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeHP))
      runComputeHP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeDP))
      runComputeDP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeMP))
      runComputeMP(dev, cfg);
    if (auto run = admit(Benchmark::ComputeBF16))
      runComputeBF16(dev, cfg);
    if (auto run = admit(Benchmark::ComputeInt))
      runComputeInt32(dev, cfg);
    if (auto run = admit(Benchmark::ComputeInt8DP))
      runComputeInt8DP(dev, cfg);
    if (auto run = admit(Benchmark::MatrixCompute))
      runWmma(dev, cfg);
    if (auto run = admit(Benchmark::Gemm))
      runCublas(dev, cfg);

    // ---- Bandwidth (GBPS) ----------------------------------------------
    if (auto run = admit(Benchmark::GlobalBW))
      runGlobalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::LocalBW))
      runLocalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::ImageBW))
      runImageBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::TransferBW))
      runTransferBandwidth(dev, cfg);

    // ---- Latency (us) --------------------------------------------------
    if (auto run = admit(Benchmark::KernelLatency))
      runKernelLatency(dev, cfg);

    currentDeviceScope = nullptr;
  }

  return 0;
}

// The toolkit the kernels were compiled with (CUDA_VERSION from <cuda.h>):
// the result's build.backends[].sdk.
std::string CudaPeak::buildSdk()
{
  return "CUDA " + cudaVersionText(CUDA_VERSION);
}

// The listing: --list-devices and the app's catalog.  Uses the driver API
// directly -- no CudaPeak instance, no context.
BackendInventory CudaPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  int n = 0;
  CUresult r = cuInit(0);
  if (r == CUDA_SUCCESS)
    r = cuDeviceGetCount(&n);
  if (r != CUDA_SUCCESS || n == 0)
  {
    const CudaGap gap = cudaGap(r);
    inv.unavailable(gap.status, gap.reason);
    return inv;
  }
  inv.available = true;

  for (int i = 0; i < n; i++)
  {
    CUdevice d;
    if (cuDeviceGet(&d, i) != CUDA_SUCCESS)
      continue;
    // The device as a run's beginDevice() describes it, so a listing reads
    // and links like a run.
    InventoryDevice dev;
    static_cast<DeviceDescription &>(dev) = cudaDescribe(i, d);
    inv.devices.push_back(std::move(dev));
  }

  return inv;
}

BackendEntry cudaBackend()
{
  return backendEntry<CudaPeak>();
}

#endif // ENABLE_CUDA
