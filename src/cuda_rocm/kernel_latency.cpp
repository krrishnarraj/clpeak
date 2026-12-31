#include "gpu_api.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <chrono>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int GpuPeak::runKernelLatency(GpuDevice &dev, benchmark_config_t &cfg)
{
  unsigned int iters = forceIters ? specifiedIters
                                  : (cfg.kernelLatencyIters ? cfg.kernelLatencyIters : 1000);

  auto test = currentDeviceScope->beginTest(
    {"s",
     "Time to launch an empty kernel, the fixed cost every dispatch pays.",
     TestShape::Heterogeneous});

  const char *roundtripNote = "Host submit to completion seen by the host.";
  const Dims dispatchDims  = {{Dim::Op, dim::Op::Dispatch}};
  const Dims roundtripDims = {{Dim::Op, dim::Op::Roundtrip}};
  const std::string dispatchId  = xpupeak::readingId(dispatchDims, {Dim::Op});
  const std::string roundtripId = xpupeak::readingId(roundtripDims, {Dim::Op});

  GpuKernel k = dev.getKernel(gpu_kernels::kernel_latency, "kernel_latency_noop");
  if (!k)
  {
    test.skip(dispatchId, k.status, k.reason, gpu::kDispatchNote, dispatchDims);
    test.skip(roundtripId, k.status, k.reason, roundtripNote, roundtripDims);
    return -1;
  }

  void *args[1] = {nullptr};
  auto launchAndWait = [&] {
    const gpu::Status launched = gpu::launch(k.fn, 1, 1, args, dev.stream);
    const gpu::Status finished = gpu::finish(dev.stream);
    return launched == gpu::kOk && finished == gpu::kOk;
  };

  bool ok = true;
  for (unsigned int w = 0; ok && w < warmupCount; w++)
    ok = launchAndWait();

  double totalUs = 0;
  for (unsigned int i = 0; ok && i < iters; i++)
  {
    auto t0 = std::chrono::high_resolution_clock::now();
    ok = launchAndWait();
    auto t1 = std::chrono::high_resolution_clock::now();
    totalUs += (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / 1000.0;
  }

  // Neither API relates the host's clock to the GPU's, as OpenCL's profiling
  // info and Vulkan's calibrated timestamps do: an event stamps the stream's own
  // time.  The one-way row says so rather than estimate it.
  test.skip(dispatchId, ResultStatus::Unsupported, gpu::kNoDispatch, gpu::kDispatchNote,
            dispatchDims);
  if (ok)
    test.emit(roundtripId, (float)(totalUs / iters * 1e-6), roundtripNote, roundtripDims);
  else
    test.skip(roundtripId, ResultStatus::Error, gpu::kLaunchFailed, roundtripNote, roundtripDims);
  return 0;
}
