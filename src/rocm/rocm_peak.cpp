#ifdef ENABLE_ROCM

#include "rocm_peak.h"
#include <common/common.h>
#include <common/hardware_link.h>
#include <common/inventory.h>
#include <common/options.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ostream>
#include <utility>

#if __has_include(<rocm-core/rocm_version.h>)
#include <rocm-core/rocm_version.h>
#endif

// A HIP version number (major * 10000000 + minor * 100000 + patch) as
// written: "7.2.53211", or "7.2" without the patch.
static std::string hipVersionText(int v, bool withPatch)
{
  if (v < 10000000)
    return v > 0 ? std::to_string(v) : std::string();
  std::string out = std::to_string(v / 10000000) + "." + std::to_string((v / 100000) % 100);
  if (withPatch)
    out += "." + std::to_string(v % 100000);
  return out;
}

// The device, described once for the listing and the run
// (include/common/AGENTS.md, What a backend describes at beginDevice()).
static DeviceDescription rocmDescribe(int index, const hipDeviceProp_t &props)
{
  DeviceDescription desc;
  desc.name  = props.name;
  desc.index = index;
  desc.type  = DeviceType::Gpu;   // HIP's devices are GPUs

  // Who the device is, as the runtime says -- its PCI address, which is what
  // links an AMD GPU across APIs, and its UUID, whose scheme is HIP's own
  // (include/common/hardware_link.h).
  desc.identity.pciBus = xpupeak::pciBusText((unsigned)props.pciDomainID, (unsigned)props.pciBusID,
                                             (unsigned)props.pciDeviceID, 0);
  hipDevice_t device;
  hipUUID uuid;
  if (hipDeviceGet(&device, index) == hipSuccess && hipDeviceGetUuid(&uuid, device) == hipSuccess)
    desc.identity.uuid = xpupeak::uuidText(reinterpret_cast<const unsigned char *>(uuid.bytes));

  // What it says of the hardware.
  HardwareFacts &facts = desc.facts;
  facts.vendorId = xpupeak::pciIdText(0x1002);   // HIP's devices here are AMD's
  facts.deviceId = xpupeak::pciDeviceIdAt(desc.identity.pciBus);   // HIP gives none
  facts.arch = rocmArchBase(props.gcnArchName);
  if (props.multiProcessorCount > 0)
  {
    facts.computeUnits = (unsigned)props.multiProcessorCount;
    facts.computeUnit  = "CU";
  }
  if (props.clockRate > 0) facts.clockMhz = (unsigned)(props.clockRate / 1000);
  facts.integrated = props.integrated ? 1 : 0;
  // An APU's "device memory" is the system's.
  if (!props.integrated) facts.memoryBytes = props.totalGlobalMem;

  // The path to it: the HIP runtime's version, and what HIP calls its
  // driver's (on AMD the same HIP version, with its patch).
  int v = 0;
  if (hipRuntimeGetVersion(&v) == hipSuccess)
    desc.software.apiVersion = hipVersionText(v, false);
  v = 0;
  if (hipDriverGetVersion(&v) == hipSuccess)
    desc.software.driver = hipVersionText(v, true);

  // What only HIP has, and what explains its kernels' numbers.
  if (props.warpSize > 0)
    desc.properties.push_back({"Wave size", std::to_string(props.warpSize)});
  return desc;
}

RocmPeak::RocmPeak()
    : initialised(false)
{
}

RocmPeak::~RocmPeak() {}

bool RocmPeak::initRuntime()
{
  if (initialised)
    return true;

  int n = 0;
  hipError_t r = hipGetDeviceCount(&n);
  if (r != hipSuccess)
  {
    m_initResult = r;
    XPUPEAK_LOG(Error, "ROCm: hipGetDeviceCount failed: %s", hipErrStr(r));
    return false;
  }
  for (int i = 0; i < n; i++)
    devIndices.push_back(i);
  initialised = true;
  return true;
}

float RocmPeak::runKernel(RocmDevice &dev, hipFunction_t fn,
                          uint32_t gridX, uint32_t blockX,
                          void **args,
                          unsigned int targetTimeUsLocal, unsigned int forcedIters)
{
  hipEvent_t start = nullptr, stop = nullptr;
  if (hipEventCreate(&start) != hipSuccess || hipEventCreate(&stop) != hipSuccess)
    return -1.0f;

  auto runBatch = [&](unsigned int n) -> float {
    hipError_t status = hipSuccess;
    (void)hipEventRecord(start, dev.stream);
    for (unsigned int i = 0; i < n; i++)
    {
      status = hipModuleLaunchKernel(fn, gridX, 1, 1, blockX, 1, 1,
                                     0, dev.stream, args, nullptr);
      if (status != hipSuccess)
        break;
    }
    if (status != hipSuccess)
    {
      XPUPEAK_VLOG("hipModuleLaunchKernel failed: %s\n", hipErrStr(status));
      return -1.0f;
    }
    (void)hipEventRecord(stop, dev.stream);
    status = hipEventSynchronize(stop);
    if (status != hipSuccess)
    {
      XPUPEAK_VLOG("hipEventSynchronize failed: %s\n", hipErrStr(status));
      return -1.0f;
    }
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, start, stop);
    return ms * 1000.0f;
  };

  for (unsigned int w = 0; w < warmupCount; w++)
  {
    hipError_t lr = hipModuleLaunchKernel(fn, gridX, 1, 1, blockX, 1, 1,
                                          0, dev.stream, args, nullptr);
    hipError_t sr = hipStreamSynchronize(dev.stream);
    if (lr != hipSuccess || sr != hipSuccess)
    {
      (void)hipEventDestroy(start);
      (void)hipEventDestroy(stop);
      return -1.0f;
    }
  }

  float probeUs = runBatch(1);
  if (probeUs <= 0.0f)
  {
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
    return -1.0f;
  }

  unsigned int iters = pickIters((double)probeUs, targetTimeUsLocal, forcedIters);
  float totalUs = runBatch(iters);

  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);

  return totalUs > 0.0f ? totalUs / static_cast<float>(iters) : -1.0f;
}

void RocmPeak::runMatrixRow(RocmDevice &dev, benchmark_config_t &cfg, logger::TestScope &test,
                            const rocm_matrix_kernel_t &mk, const std::string &id,
                            const logger::EmitOptions &opts)
{
  const RocmKernel k = dev.getKernel(*mk.blob, mk.kernelName, mk.notBuilt);
  if (!k)
  {
    test.skip(id, k.status, k.reason, opts);
    return;
  }

  const uint64_t bytesPerBlock = (uint64_t)mk.outPerBlock * sizeof(float);
  const uint64_t wantBlocks = targetGlobalThreads((uint32_t)dev.info.numCUs) / mk.blockSize;
  const uint64_t maxBlocks = dev.info.totalGlobalMem / 4 / bytesPerBlock;
  const uint32_t numBlocks = (uint32_t)std::max<uint64_t>(std::min<uint64_t>(wantBlocks, maxBlocks), 1);

  void *outBuf = nullptr;
  if (hipMalloc(&outBuf, numBlocks * bytesPerBlock) != hipSuccess)
  {
    test.skip(id, ResultStatus::Error, "Failed to allocate output buffer", opts);
    return;
  }
  void *args[1] = {&outBuf};
  const float us = runKernel(dev, k.fn, numBlocks, mk.blockSize, args,
                             cfg.targetTimeUs, forceIters ? specifiedIters : 0);
  (void)hipFree(outBuf);
  if (us <= 0.0f)
  {
    test.skip(id, ResultStatus::Error, "kernel launch failed", opts);
    return;
  }

  // Each instruction does 2*M*N*K operations.
  const double ops = (double)numBlocks * (double)mk.perWave *
                     2.0 * (double)mk.M * (double)mk.N * (double)mk.K;
  test.emit(id, (float)(ops * 1.0e6 / us), opts);
}

// What a runtime that would not start, or that counts no device, comes to:
// the same for a run and the listing.  HIP answers "no device" without the
// kernel's GPU driver too.
struct RocmGap
{
  xpupeak::BackendStatus status;
  const char *reason;
};

static RocmGap rocmGap(hipError_t r)
{
  if (r == hipSuccess || r == hipErrorNoDevice)
    return {xpupeak::BackendStatus::NoDevice, "no devices found"};
  return {xpupeak::BackendStatus::Failed, "runtime init failed"};
}

int RocmPeak::runAll()
{
  if (!initRuntime() || devIndices.empty())
  {
    const RocmGap gap = rocmGap(m_initResult);
    return unavailable(gap.status, gap.reason);
  }

  auto backendScope = log->beginBackend("ROCm");

  for (int idx : devIndices)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(idx))
      continue;

    RocmDevice dev;
    if (!dev.init(idx))
    {
      log->note("ROCm: failed to init device " + std::to_string(idx) +
                (dev.initError.empty() ? "" : ": " + dev.initError) + "\n");
      continue;
    }

    // HIP's l2CacheSize excludes the MALL / Infinity Cache, so board memory is
    // passed as the stand-in for it -- see benchmark_config_t::forDevice.
    benchmark_config_t cfg = benchmark_config_t::forDevice(
        DeviceType::Gpu, dev.info.l2CacheSize,
        dev.info.integrated ? 0 : dev.info.totalGlobalMem);
    cfg.targetTimeUs = targetTimeUs;
    if (forceIters)
      cfg.kernelLatencyIters = specifiedIters;

    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, idx) != hipSuccess)
    {
      log->note("ROCm: failed to read device " + std::to_string(idx) + "'s properties\n");
      continue;
    }
    const DeviceDescription desc = rocmDescribe(idx, props);
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;

    // Said once here, since every test of XpuPeak's own kernels below will skip
    // with the same reason.
    if (!dev.archCovered)
      XPUPEAK_LOG(Warning,
                  "ROCm %s: this XpuPeak build has no %s code, so its own kernels "
                  "cannot run on this GPU; the rocBLAS and hipBLASLt tests still can",
                  dev.info.deviceName.c_str(),
                  rocmArchBase(dev.info.archName).c_str());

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
    // One flag, every matrix-core path: native WMMA (RDNA) or MFMA, dense and
    // sparse (CDNA) -- the arch decides which of those two exists, and the
    // other opens no test -- plus the rocWMMA library over the same silicon.
    // One admission for the group, which is finished only once every path has
    // run; each later path still asks isAllowed, which carries the cancel
    // request.
    if (auto run = admit(Benchmark::MatrixCompute))
    {
      runWmma(dev, cfg);
      if (isAllowed(Benchmark::MatrixCompute))
        runRocwmma(dev, cfg);
      if (isAllowed(Benchmark::MatrixCompute))
        runMfma(dev, cfg);
    }
    if (auto run = admit(Benchmark::Gemm))
    {
      runRocblas(dev, cfg);
      if (isAllowed(Benchmark::Gemm))
        runHipblasLt(dev, cfg);
    }


    if (auto run = admit(Benchmark::GlobalBW))
      runGlobalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::LocalBW))
      runLocalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::ImageBW))
      runImageBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::TransferBW))
      runTransferBandwidth(dev, cfg);

    if (auto run = admit(Benchmark::KernelLatency))
      runKernelLatency(dev, cfg);

    currentDeviceScope = nullptr;
  }

  return 0;
}

// The SDK the build used: the ROCm release where rocm-core says it, else
// the HIP version its headers carry (Windows' HIP SDK).
std::string RocmPeak::buildSdk()
{
#if defined(ROCM_VERSION_MAJOR)
  return "ROCm " + std::to_string(ROCM_VERSION_MAJOR) + "." + std::to_string(ROCM_VERSION_MINOR) +
         "." + std::to_string(ROCM_VERSION_PATCH);
#else
  return "HIP " + std::to_string(HIP_VERSION_MAJOR) + "." + std::to_string(HIP_VERSION_MINOR);
#endif
}

// The listing: --list-devices and the app's catalog.
BackendInventory RocmPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  int n = 0;
  const hipError_t r = hipGetDeviceCount(&n);
  if (r != hipSuccess || n == 0)
  {
    const RocmGap gap = rocmGap(r);
    inv.unavailable(gap.status, gap.reason);
    return inv;
  }
  inv.available = true;

  for (int i = 0; i < n; i++)
  {
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, i) != hipSuccess)
      continue;

    // The device as a run's beginDevice() describes it, so a listing reads
    // and links like a run.
    InventoryDevice dev;
    static_cast<DeviceDescription &>(dev) = rocmDescribe(i, props);
    inv.devices.push_back(std::move(dev));
  }

  return inv;
}

BackendEntry rocmBackend()
{
  return backendEntry<RocmPeak>();
}

#endif // ENABLE_ROCM
