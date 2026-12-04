#ifdef ENABLE_CUDA

#include <cuda/cuda_peak.h>
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int CudaPeak::runKernelLatency(CudaDevice &dev, benchmark_config_t &cfg)
{
  unsigned int iters = forceIters ? specifiedIters
                                  : (cfg.kernelLatencyIters ? cfg.kernelLatencyIters : 1000);

  auto test = currentDeviceScope->beginTest(
    {"s",
     "Time to launch an empty kernel, the fixed cost every dispatch pays.",
     TestShape::Heterogeneous});

  const char *dispatchNote = "Host submit to kernel start, one way.  CUDA has no "
                             "host/GPU shared clock to measure it.";
  const char *roundtripNote = "Host submit to completion seen by the host.";
  const Dims dispatchDims  = {{Dim::Op, dim::Op::Dispatch}};
  const Dims roundtripDims = {{Dim::Op, dim::Op::Roundtrip}};
  const std::string dispatchId  = xpupeak::readingId(dispatchDims, {Dim::Op});
  const std::string roundtripId = xpupeak::readingId(roundtripDims, {Dim::Op});

  CudaKernel k = dev.getKernel(cuda_kernels::kernel_latency, "kernel_latency_noop");
  if (!k)
  {
    test.skip(dispatchId, k.status, k.reason, dispatchNote, dispatchDims);
    test.skip(roundtripId, k.status, k.reason, roundtripNote, roundtripDims);
    return -1;
  }
  CUfunction fn = k.fn;

  void *args[1] = {nullptr};

  // CUDA's driver API has no primitive equivalent to OpenCL's QUEUED -> START
  // profiling info or VK_EXT_calibrated_timestamps -- cuEventRecord captures
  // GPU stream-time, with no portable way to project a host timestamp into
  // the same domain.  So we report only the round-trip metric here, leaving
  // dispatch latency as "not measurable" rather than a misleading estimate.

  bool submitFailed = false;

  // Warmup
  for (unsigned int w = 0; w < warmupCount; w++)
  {
    CUresult lr = cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, dev.stream, args, nullptr);
    CUresult sr = cuStreamSynchronize(dev.stream);
    if (lr != CUDA_SUCCESS || sr != CUDA_SUCCESS) { submitFailed = true; break; }
  }

  double totalRoundtripUs = 0;
  if (!submitFailed)
  {
    for (unsigned int i = 0; i < iters; i++)
    {
      auto t0 = std::chrono::high_resolution_clock::now();
      CUresult lr = cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, dev.stream, args, nullptr);
      CUresult sr = cuStreamSynchronize(dev.stream);
      auto t1 = std::chrono::high_resolution_clock::now();
      if (lr != CUDA_SUCCESS || sr != CUDA_SUCCESS) { submitFailed = true; break; }
      totalRoundtripUs += (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / 1000.0;
    }
  }

  test.skip(dispatchId, ResultStatus::Unsupported,
            "Not measurable via CUDA driver API", dispatchNote, dispatchDims);
  if (submitFailed)
  {
    test.skip(roundtripId, ResultStatus::Error,
              "cuLaunchKernel/cuStreamSynchronize failed", roundtripNote, roundtripDims);
  }
  else
  {
    float roundtripUs = (float)(totalRoundtripUs / iters);
    test.emit(roundtripId, (float)(roundtripUs * 1e-6), roundtripNote, roundtripDims);
  }

  return 0;
}

// ---------------------------------------------------------------------------
// Local memory bandwidth (CUDA -- __shared__ memory)
// ---------------------------------------------------------------------------


#endif // ENABLE_CUDA
