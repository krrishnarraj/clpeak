#include "cuda_peak.h"
#include <common/options.h>
#include <common/inventory.h>
#include <common/common.h>
#include <common/hardware_link.h>
#include <common/nvml.h>
#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>

// A CUDA version number (13000, 12060) as written: "13.0", "12.6".
static std::string cudaVersionText(int v)
{
  return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

// The device, described once for the listing and the run
// (include/common/AGENTS.md, What a backend describes at beginDevice()).
// Needs only cuInit, so a listing asks it as a run does.  The driver's version,
// in NVIDIA's spelling, the model's PCI id and the power limit are NVML's: the
// CUDA driver API has no word for them (cuDriverGetVersion gives only the CUDA
// version the driver supports, the device's api_version).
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
  const xpupeak::NvmlFacts &nvml = xpupeak::nvmlFacts();
  for (const xpupeak::NvmlGpu &gpu : nvml.gpus)
    if (!id.pciBus.empty() && gpu.pciBus == id.pciBus)
    {
      facts.deviceId    = gpu.deviceId;
      xpupeak::qualifyPciPair(facts);
      facts.powerLimitW = gpu.powerLimitW;
    }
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
    if (facts.memoryBytes) facts.memoryBytesFrom = "api_global";
    int width = 0;
    if (!integrated && cuDeviceGetAttribute(&width, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, d) == CUDA_SUCCESS && width > 0)
      facts.memoryBusWidthBits = (unsigned)width;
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
    XPUPEAK_LOG(Error, "CUDA: cuInit failed: %s", cudaErrStr(r));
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
