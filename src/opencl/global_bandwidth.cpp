#include <opencl/cl_peak.h>
#include <common/reading_id.h>

using xpupeak::Dim; namespace dim = xpupeak::dim;

int clPeak::runGlobalBandwidthTest(cl::CommandQueue &queue, cl::Program &prog, device_info_t &devInfo, benchmark_config_t &cfg)
{
  float timed_lo, timed_go, timed, bps;
  cl::NDRange globalSize, localSize;
  float *arr = nullptr;

  auto run = admit(Benchmark::GlobalBW);
  if (!run)
    return 0;

  cl::Context ctx = queue.getInfo<CL_QUEUE_CONTEXT>();
  unsigned int forced = forceIters ? specifiedIters : 0;

  uint64_t maxItems = devInfo.maxAllocSize / sizeof(float) / 2;
  uint64_t numItems = roundToMultipleOf(maxItems, (devInfo.maxWGSize * FETCH_PER_WI * 16), cfg.globalBWMaxSize / sizeof(float));

  // Opened before the sizing diagnostic below, so that line lands under
  // this test's header rather than under the previous test's readings.
  logger::TestSpec spec = {"bps",
                           "Read bandwidth from device memory, over a buffer too large "
                           "to cache.",
                           TestShape::Homogeneous, "vector width"};
  // A read, said as the CPU backend's STREAM rows say theirs, so a CPU device
  // (PoCL, Intel's CPU runtime) lines up with that backend's read row.
  spec.dims = {{Dim::Op, dim::Op::Read}};
  // Revision 2: since it first shipped, the working set has been sized past
  // the last-level cache the device reports, where a large cache used to
  // hold the whole buffer (2.1.4).
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  // The one number that decides whether this test measured memory or cache:
  // the timed phase re-reads the same buffer, so a working set that fits behind
  // the last-level cache reports the cache.  benchmark_config_t::forDevice
  // sizes globalBWMaxSize to clear the cache the device reported; print both so
  // an implausible reading can be checked against them without a rebuild.
  XPUPEAK_VLOG("global-memory-bandwidth: working set %llu MB, device cache %llu MB\n",
               (unsigned long long)(numItems * sizeof(float) >> 20),
               (unsigned long long)(devInfo.globalMemCacheSize >> 20));

  const int widths[] = {1, 2, 4, 8, 16};
  // Each width's id is its dims' words (`x4`).
  std::string labels[5];
  for (int i = 0; i < 5; i++)
    labels[i] = xpupeak::readingId({{Dim::Width, widths[i]}}, {Dim::Width});
  // Each width gets exactly one reading.  The sweep records them in order, so
  // `w` is also the first width with no reading yet: a failure outside the
  // sweep (the staging copy, the buffers, the kernels) skips only the widths
  // from there on, never one already measured, whose id would then hold two
  // readings.
  int w = 0;

  try
  {
    // A program that failed to build is a null handle, and an older ICD
    // loader dereferences one rather than returning CL_INVALID_PROGRAM.
    if (!prog())
      throw cl::Error(CL_INVALID_PROGRAM, "clCreateKernel");
    arr = new float[numItems];
    populate(arr, numItems);

    // Every kernel writes one float per work-item, and the widest launch is the
    // float one at numItems / FETCH_PER_WI work-items (the vector kernels launch
    // fewer, and run_kernel's work-group clamp only ever shrinks the range), so
    // the output needs a sixteenth of the input -- worth spelling out now that
    // the input is sized to outrun a 96 MB+ last-level cache.
    cl::Buffer inputBuf = cl::Buffer(ctx, CL_MEM_READ_ONLY, (numItems * sizeof(float)));
    cl::Buffer outputBuf = cl::Buffer(ctx, CL_MEM_WRITE_ONLY, ((numItems / FETCH_PER_WI) * sizeof(float)));
    queue.enqueueWriteBuffer(inputBuf, CL_TRUE, 0, (numItems * sizeof(float)), arr);
    // Blocking write, so the staging copy is dead the moment it returns.  At a
    // working set sized to clear the last-level cache that is half a gigabyte
    // or more of host memory not to be holding through the timed run -- which
    // on a CPU device is the same memory the benchmark is measuring.
    delete[] arr;
    arr = nullptr;

    cl::Kernel kernel_v1_lo(prog, "global_bandwidth_v1_local_offset");
    kernel_v1_lo.setArg(0, inputBuf), kernel_v1_lo.setArg(1, outputBuf);

    cl::Kernel kernel_v2_lo(prog, "global_bandwidth_v2_local_offset");
    kernel_v2_lo.setArg(0, inputBuf), kernel_v2_lo.setArg(1, outputBuf);

    cl::Kernel kernel_v4_lo(prog, "global_bandwidth_v4_local_offset");
    kernel_v4_lo.setArg(0, inputBuf), kernel_v4_lo.setArg(1, outputBuf);

    cl::Kernel kernel_v8_lo(prog, "global_bandwidth_v8_local_offset");
    kernel_v8_lo.setArg(0, inputBuf), kernel_v8_lo.setArg(1, outputBuf);

    cl::Kernel kernel_v16_lo(prog, "global_bandwidth_v16_local_offset");
    kernel_v16_lo.setArg(0, inputBuf), kernel_v16_lo.setArg(1, outputBuf);

    cl::Kernel kernel_v1_go(prog, "global_bandwidth_v1_global_offset");
    kernel_v1_go.setArg(0, inputBuf), kernel_v1_go.setArg(1, outputBuf);

    cl::Kernel kernel_v2_go(prog, "global_bandwidth_v2_global_offset");
    kernel_v2_go.setArg(0, inputBuf), kernel_v2_go.setArg(1, outputBuf);

    cl::Kernel kernel_v4_go(prog, "global_bandwidth_v4_global_offset");
    kernel_v4_go.setArg(0, inputBuf), kernel_v4_go.setArg(1, outputBuf);

    cl::Kernel kernel_v8_go(prog, "global_bandwidth_v8_global_offset");
    kernel_v8_go.setArg(0, inputBuf), kernel_v8_go.setArg(1, outputBuf);

    cl::Kernel kernel_v16_go(prog, "global_bandwidth_v16_global_offset");
    kernel_v16_go.setArg(0, inputBuf), kernel_v16_go.setArg(1, outputBuf);

    cl::Kernel *lo_kernels[] = {&kernel_v1_lo, &kernel_v2_lo, &kernel_v4_lo, &kernel_v8_lo, &kernel_v16_lo};
    cl::Kernel *go_kernels[] = {&kernel_v1_go, &kernel_v2_go, &kernel_v4_go, &kernel_v8_go, &kernel_v16_go};

    // A width that fails records its own error, and the next one still runs.
    for (; w < 5; w++)
    {
      try
      {
        // Reset each iteration: run_kernel may clamp global/local for a kernel
        // whose work-group limit is below the device max.
        globalSize = numItems / widths[w] / FETCH_PER_WI;
        localSize = devInfo.maxWGSize;

        timed_lo = run_kernel(queue, *lo_kernels[w], globalSize, localSize, cfg.targetTimeUs, forced);
        timed_go = run_kernel(queue, *go_kernels[w], globalSize, localSize, cfg.targetTimeUs, forced);
        timed = (timed_lo < timed_go) ? timed_lo : timed_go;

        // Bytes actually moved = effective work-items * per-WI fetch.
        uint64_t movedFloats = ndRangeTotal(globalSize) * widths[w] * FETCH_PER_WI;
        bps = ((float)movedFloats * sizeof(float)) / timed * 1e6f;

        // OpenCL is the only backend carrying both offset shapes -- the other
        // five implement the local-offset one alone -- so this race is the only
        // evidence anywhere of whether the grid-stride shape ever wins.  Print
        // both: if it never does by more than noise, the second family can go and
        // every backend measures the same thing; if it does, the shape has to be
        // ported to the other five instead.
        XPUPEAK_VLOG("global-memory-bandwidth %s: local-offset %.1f, global-offset %.1f B/s\n",
                     labels[w].c_str(),
                     ((float)movedFloats * sizeof(float)) / timed_lo * 1e6f,
                     ((float)movedFloats * sizeof(float)) / timed_go * 1e6f);

        test.emit(labels[w], bps, clWidthNote(widths[w]), {{Dim::Width, widths[w]}});
      }
      catch (cl::Error &error)
      {
        std::string reason = std::string(error.what()) + " (" + std::to_string(error.err()) + ")";
        test.skip(labels[w], ResultStatus::Error, reason, clWidthNote(widths[w]),
                  {{Dim::Width, widths[w]}});
      }
    }
  }
  catch (cl::Error &error)
  {
    std::string reason = std::string(error.what()) + " (" + std::to_string(error.err()) + ")";
    for (; w < 5; w++)
      test.skip(labels[w], ResultStatus::Error, reason, clWidthNote(widths[w]),
                {{Dim::Width, widths[w]}});

    delete[] arr;
    return -1;
  }
  catch (std::bad_alloc &)
  {
    for (; w < 5; w++)
      test.skip(labels[w], ResultStatus::Error, "Out of memory", clWidthNote(widths[w]),
                {{Dim::Width, widths[w]}});
    delete[] arr;
    return -1;
  }

  return 0;
}
