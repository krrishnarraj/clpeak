#include "gpu_api.h"

float GpuPeak::timeOnStream(GpuDevice &dev, const char *what,
                            const std::function<gpu::Status()> &submit,
                            unsigned int targetTimeUsLocal, unsigned int forcedIters)
{
  // Every call is checked: work the driver refuses leaves the two events a
  // moment apart, which would read as very fast work.
  auto ok = [](gpu::Status s, const char *call) {
    if (s != gpu::kOk)
      XPUPEAK_VLOG("%s: %s failed: %s\n", gpu::kName, call, gpu::errorText(s));
    return s == gpu::kOk;
  };

  gpu::Event start = nullptr, stop = nullptr;

  // Time `n` submits batched on the stream; returns total us, or -1.
  auto runBatch = [&](unsigned int n) -> float {
    if (!ok(gpu::recordEvent(start, dev.stream), "recording an event"))
      return -1.0f;
    for (unsigned int i = 0; i < n; i++)
      if (!ok(submit(), what))
        return -1.0f;
    float ms = 0;
    if (!ok(gpu::recordEvent(stop, dev.stream), "recording an event") ||
        !ok(gpu::waitForEvent(stop), "waiting for an event") ||
        !ok(gpu::elapsedMs(&ms, start, stop), "reading the time between events"))
      return -1.0f;
    return ms * 1000.0f;
  };

  // Returns us per submit, or -1.
  auto measure = [&]() -> float {
    // Phase 1: untimed warmup. Keep each warmup as its own completed submit so
    // slow kernels do not get batched before calibration.
    for (unsigned int w = 0; w < warmupCount; w++)
      if (!ok(submit(), what) || !ok(gpu::finish(dev.stream), "waiting for the stream"))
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
  if (ok(gpu::createEvent(&start), "creating an event") &&
      ok(gpu::createEvent(&stop), "creating an event"))
    us = measure();

  // What was queued before a refusal still runs, on buffers the caller is
  // about to free.
  if (us < 0.0f)
    (void)gpu::finish(dev.stream);
  if (start)
    gpu::destroyEvent(start);
  if (stop)
    gpu::destroyEvent(stop);
  return us;
}

float GpuPeak::runKernel(GpuDevice &dev, gpu::Function fn,
                         uint32_t blocks, uint32_t blockSize, void **args,
                         unsigned int targetTimeUsLocal, unsigned int forcedIters)
{
  return timeOnStream(
      dev, "a kernel launch",
      [&] { return gpu::launch(fn, blocks, blockSize, args, dev.stream); },
      targetTimeUsLocal, forcedIters);
}
