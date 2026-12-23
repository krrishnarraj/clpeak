#include "gpu_api.h"
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int GpuPeak::runTransferBandwidth(GpuDevice &dev, benchmark_config_t &cfg)
{
  const uint64_t bytes = cfg.transferBWMaxSize ? cfg.transferBWMaxSize : (1ull << 27);

  logger::TestSpec spec{"bps",
                        "Copy bandwidth between host and GPU memory, over PCIe on a discrete "
                        "card.  Both rows use pinned host memory.",
                        TestShape::Heterogeneous, "direction"};
  // Both rows use pinned host memory; each says which way it went.
  spec.dims = {{Dim::Memory, dim::Memory::Pinned}};
  auto test = currentDeviceScope->beginTest(spec);

  struct Way
  {
    dim::Direction direction;
    const char *note;
    Dims dims() const { return {{Dim::Direction, direction}}; }
    // The test holds `memory: pinned`, so each id is its direction.
    std::string id() const { return xpupeak::readingId(dims(), {Dim::Direction}); }
  };
  static const Way ways[] = {
      {dim::Direction::H2d, "Host to GPU."},
      {dim::Direction::D2h, "GPU to host."},
  };
  auto failed = [&](const char *reason) {
    for (const auto &w : ways)
      test.skip(w.id(), ResultStatus::Error, reason, w.note, w.dims());
    return -1;
  };

  gpu::Buffer device(bytes);
  if (!device)
    return failed("Failed to allocate device buffer");
  gpu::PinnedBuffer host(bytes);
  if (!host)
    return failed("Failed to allocate pinned host buffer");

  // Pseudo-random, to defeat hardware memory compression both ways.
  populate((float *)host.ptr, bytes / sizeof(float));

  for (const auto &w : ways)
  {
    const bool h2d = w.direction == dim::Direction::H2d;
    const float us = timeOnStream(
        dev, h2d ? "a copy to the GPU" : "a copy to the host",
        [&] {
          return h2d ? gpu::copyToDevice(device, host, bytes, dev.stream)
                     : gpu::copyToHost(host, device, bytes, dev.stream);
        },
        cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us > 0.0f)
      test.emit(w.id(), (float)bytes / us * 1e6f, w.note, w.dims());
    else
      test.skip(w.id(), ResultStatus::Error, "transfer failed", w.note, w.dims());
  }
  return 0;
}
