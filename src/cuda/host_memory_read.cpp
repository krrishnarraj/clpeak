#ifdef ENABLE_CUDA

#include "cuda_peak.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr size_t inputBytes = 128ull << 20;
constexpr size_t chunkBytes = 8ull << 20;
constexpr unsigned threads = 256;
constexpr unsigned wordsPerBlock = threads * 32;
constexpr unsigned chunkBlocks = chunkBytes / sizeof(uint32_t) / wordsPerBlock;
constexpr unsigned totalBlocks = inputBytes / sizeof(uint32_t) / wordsPerBlock;
constexpr size_t checksumBytes = totalBlocks * sizeof(uint32_t);
static_assert(inputBytes % chunkBytes == 0 && chunkBytes % (wordsPerBlock * sizeof(uint32_t)) == 0);

enum Path { Resident, Mapped, Staged };
struct Reading
{
  const char *id;
  const char *description;
};
constexpr std::array<Reading, 3> readings{{
    {"resident", "Read data already resident in GPU memory."},
    {"mapped", "Read directly from mapped, pinned host memory."},
    {"staged", "Copy each pinned host chunk to GPU memory and read it on the same stream."},
}};
constexpr std::array<std::array<Path, 3>, 6> orders{{
    {{Resident, Mapped, Staged}}, {{Mapped, Staged, Resident}}, {{Staged, Resident, Mapped}},
    {{Staged, Mapped, Resident}}, {{Mapped, Resident, Staged}}, {{Resident, Staged, Mapped}},
}};

void check(CUresult result, const char *operation)
{
  if (result == CUDA_SUCCESS)
    return;
  const char *message = nullptr;
  cuGetErrorString(result, &message);
  throw std::runtime_error(std::string(operation) + ": " + (message ? message : "unknown CUDA error"));
}

struct Buffers
{
  CUstream stream;
  void *input = nullptr;
  void *readback = nullptr;
  CUdeviceptr resident = 0;
  CUdeviceptr mapped = 0;
  CUdeviceptr staging = 0;
  CUdeviceptr checksum = 0;
  std::array<uint32_t, totalBlocks> expected{};

  ~Buffers()
  {
    cuStreamSynchronize(stream);
    if (checksum) cuMemFree(checksum);
    if (staging) cuMemFree(staging);
    if (resident) cuMemFree(resident);
    if (readback) cuMemFreeHost(readback);
    if (input) cuMemFreeHost(input);
  }

  void init()
  {
    check(cuMemHostAlloc(&input, inputBytes, CU_MEMHOSTALLOC_DEVICEMAP), "Allocate mapped input");
    check(cuMemHostGetDevicePointer(&mapped, input, 0), "Map host input");
    check(cuMemAllocHost(&readback, checksumBytes), "Allocate checksum readback");
    check(cuMemAlloc(&resident, inputBytes), "Allocate resident input");
    check(cuMemAlloc(&staging, chunkBytes), "Allocate staging input");
    check(cuMemAlloc(&checksum, checksumBytes), "Allocate device checksums");

    auto *words = static_cast<uint32_t *>(input);
    uint32_t seed = 9371;
    for (size_t i = 0; i < inputBytes / sizeof(uint32_t); ++i)
    {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      words[i] = seed;
      expected[i / wordsPerBlock] += seed;
    }

    check(cuMemcpyHtoDAsync(resident, input, inputBytes, stream), "Upload resident input");
    check(cuStreamSynchronize(stream), "Wait for resident upload");
  }

  double sample(Path path, CUfunction kernel)
  {
    check(cuMemsetD8Async(checksum, 0xa5, checksumBytes, stream), "Reset device checksums");
    check(cuStreamSynchronize(stream), "Wait for checksum reset");

    const auto start = std::chrono::steady_clock::now();
    for (size_t offset = 0; offset < inputBytes; offset += chunkBytes)
    {
      CUdeviceptr source = path == Mapped ? mapped + offset : resident + offset;
      if (path == Staged)
      {
        const auto *host = static_cast<const unsigned char *>(input) + offset;
        check(cuMemcpyHtoDAsync(staging, host, chunkBytes, stream), "Stage input chunk");
        source = staging;
      }
      CUdeviceptr sums = checksum + offset / wordsPerBlock;
      unsigned blockWords = wordsPerBlock;
      void *args[] = {&source, &sums, &blockWords};
      check(cuLaunchKernel(kernel, chunkBlocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr),
            "Launch host-memory read");
    }
    check(cuMemcpyDtoHAsync(readback, checksum, checksumBytes, stream), "Read back checksums");
    check(cuStreamSynchronize(stream), "Wait for host-memory read");
    const auto end = std::chrono::steady_clock::now();

    if (!std::equal(expected.begin(), expected.end(), static_cast<const uint32_t *>(readback)))
      throw std::runtime_error("CPU and GPU block checksums differ");
    const double seconds = std::chrono::duration<double>(end - start).count();
    if (seconds <= 0.0)
      throw std::runtime_error("Host-memory read timer did not advance");
    return seconds;
  }
};

Dims pathDims(const Reading &reading)
{
  return {{"memory_path", DimValue::ofText(reading.id)}};
}

} // namespace

void CudaPeak::runHostMemoryRead(CudaDevice &dev)
{
  logger::TestSpec spec{
      "bps",
      "Reads the same 128 MiB once in 8 MiB chunks and reports throughput from the median of six "
      "host wall times. Includes kernel launches, staged copies, checksum readback and stream completion. "
      "Excludes allocation, page locking, initial resident upload and CPU verification.",
      TestShape::Heterogeneous, "memory path"};
  auto test = currentDeviceScope->beginTest(spec);
  auto skip = [&](ResultStatus status, const std::string &reason) {
    for (const auto &reading : readings)
      test.skip(reading.id, status, reason, reading.description, pathDims(reading));
  };

  try
  {
    int canMap = 0;
    check(cuDeviceGetAttribute(&canMap, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, dev.device),
          "Query mapped host memory support");
    if (!canMap)
    {
      skip(ResultStatus::Unsupported, "CUDA device cannot map host memory");
      return;
    }

    const CudaKernel kernel = dev.getKernel(cuda_kernels::host_memory_read, "host_memory_block_sums");
    if (!kernel)
    {
      skip(kernel.status, kernel.reason);
      return;
    }

    Buffers buffers{dev.stream};
    buffers.init();
    for (unsigned i = 0; i < warmupCount; ++i)
      for (Path path : orders[i % orders.size()])
        buffers.sample(path, kernel.fn);

    std::array<std::array<double, orders.size()>, readings.size()> samples{};
    for (size_t round = 0; round < orders.size(); ++round)
      for (Path path : orders[round])
        samples[path][round] = buffers.sample(path, kernel.fn);

    for (size_t i = 0; i < readings.size(); ++i)
    {
      auto &times = samples[i];
      std::sort(times.begin(), times.end());
      const double median = (times[2] + times[3]) / 2.0;
      test.emit(readings[i].id, static_cast<float>(inputBytes / median), readings[i].description, pathDims(readings[i]));
    }
  }
  catch (const std::runtime_error &error)
  {
    skip(ResultStatus::Error, error.what());
  }
}

#endif // ENABLE_CUDA
