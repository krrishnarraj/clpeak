#ifdef ENABLE_VULKAN

#include "vk_peak.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <cstring>
#include <cstdio>
#include <chrono>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#else
#include <time.h>
#endif

using xpupeak::Dim; namespace dim = xpupeak::dim;

// ---------------------------------------------------------------------------
// Kernel launch latency (Vulkan) -- two metrics:
//
//   dispatch  : one-way host-submit -> GPU-kernel-start.  Requires
//               VK_EXT_calibrated_timestamps to map host time into the GPU
//               clock domain.  Skipped (with note) when the extension is
//               unavailable, or where the two clocks do not line up.
//   roundtrip : std::chrono around vkQueueSubmit + vkQueueWaitIdle.  Always
//               reported, directly comparable to the same metric on
//               OpenCL/CUDA/Metal.
// ---------------------------------------------------------------------------

int vkPeak::runKernelLatency(VulkanDevice &dev, benchmark_config_t &cfg)
{
  unsigned int iters = forceIters ? specifiedIters
                                  : (cfg.kernelLatencyIters ? cfg.kernelLatencyIters : 1000);

  logger::TestSpec testSpec;
  testSpec.unit = "s";
  testSpec.description =
      "Time to launch an empty kernel, the fixed cost every dispatch pays.";
  testSpec.shape = TestShape::Heterogeneous;
  // Revision 2 (4.0.0): dispatch pairs the clocks on both sides of the
  // launches, the tightest of several pairs, and is withheld where they do not
  // line up; one loose pair read 5.3 to 5.7 us where this reads 6.6.
  testSpec.revision = 2;
  auto test = currentDeviceScope->beginTest(testSpec);

  const char *dispatchNote = "Host submit to kernel start, one way.";
  const char *roundtripNote = "Host submit to completion seen by the host.";
  const Dims dispatchDims  = {{Dim::Op, dim::Op::Dispatch}};
  const Dims roundtripDims = {{Dim::Op, dim::Op::Roundtrip}};
  const std::string dispatchId  = xpupeak::readingId(dispatchDims, {Dim::Op});
  const std::string roundtripId = xpupeak::readingId(roundtripDims, {Dim::Op});
  // A setup failure measures neither, and each still gets its row.
  auto skipBoth = [&](const char *reason)
  {
    test.skip(dispatchId, ResultStatus::Error, reason, dispatchNote, dispatchDims);
    test.skip(roundtripId, ResultStatus::Error, reason, roundtripNote, roundtripDims);
  };
  // What setup made until then is freed on the way out, by the ScopeExit
  // beside each object.
  auto fail = [&](const char *reason)
  {
    skipBoth(reason);
    return -1;
  };

  // Pipeline layout with no descriptor sets and no push constants.
  VkPipelineLayoutCreateInfo plCI = {};
  plCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
  if (vkCreatePipelineLayout(dev.device, &plCI, nullptr, &pipeLayout) != VK_SUCCESS)
    return fail("Pipeline layout creation failed");
  ScopeExit freePipeLayout([&] {
    vkDestroyPipelineLayout(dev.device, pipeLayout, nullptr);
  });

  // Shader module from the embedded no-op SPIR-V.
  VkShaderModuleCreateInfo smCI = {};
  smCI.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smCI.codeSize = vk_shaders::kernel_latency_size;
  smCI.pCode    = vk_shaders::kernel_latency;
  VkShaderModule shaderModule = VK_NULL_HANDLE;
  if (vkCreateShaderModule(dev.device, &smCI, nullptr, &shaderModule) != VK_SUCCESS)
    return fail("Shader module creation failed");
  ScopeExit freeShaderModule([&] {
    vkDestroyShaderModule(dev.device, shaderModule, nullptr);
  });

  VkComputePipelineCreateInfo pCI = {};
  pCI.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pCI.layout = pipeLayout;
  pCI.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pCI.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
  pCI.stage.module = shaderModule;
  pCI.stage.pName  = "main";
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (vkCreateComputePipelines(dev.device, VK_NULL_HANDLE, 1, &pCI, nullptr, &pipeline) != VK_SUCCESS)
    return fail("Pipeline creation failed");
  ScopeExit freePipeline([&] { vkDestroyPipeline(dev.device, pipeline, nullptr); });

  // GPU timestamp query pool used by the dispatch-latency path: a single
  // TOP_OF_PIPE timestamp tells us when the GPU started executing.
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(dev.physicalDevice, &props);
  float timestampPeriodNs = props.limits.timestampPeriod;
  bool haveTimestamps = (timestampPeriodNs > 0.0f) && dev.info.calibratedTimestampsSupported;

  // Resolve VK_EXT_calibrated_timestamps function pointers.  These let us
  // capture a (host_t, gpu_t) pair "at the same instant" so we can convert
  // GPU timestamps into the host clock domain and measure exact one-way
  // dispatch latency, the same way OpenCL profiling reports QUEUED -> START.
  PFN_vkGetCalibratedTimestampsEXT pfnGetCalTs = nullptr;
  VkTimeDomainEXT hostDomain = VK_TIME_DOMAIN_DEVICE_EXT; // sentinel: unset
  if (haveTimestamps)
  {
    pfnGetCalTs = (PFN_vkGetCalibratedTimestampsEXT)
        vkGetDeviceProcAddr(dev.device, "vkGetCalibratedTimestampsEXT");
    auto pfnGetDomains = (PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT)
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT");
    if (pfnGetCalTs && pfnGetDomains)
    {
      uint32_t n = 0;
      pfnGetDomains(dev.physicalDevice, &n, nullptr);
      std::vector<VkTimeDomainEXT> domains(n);
      pfnGetDomains(dev.physicalDevice, &n, domains.data());
      // Prefer a host monotonic clock so we can read it cheaply with
      // std::chrono::steady_clock (CLOCK_MONOTONIC on POSIX, QPC on Windows).
      VkTimeDomainEXT preferred[] = {
#if defined(_WIN32)
        VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT,
#else
        VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT,
        VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_EXT,
#endif
      };
      for (auto p : preferred)
      {
        for (auto d : domains) if (d == p) { hostDomain = p; break; }
        if (hostDomain != VK_TIME_DOMAIN_DEVICE_EXT) break;
      }
    }
    if (hostDomain == VK_TIME_DOMAIN_DEVICE_EXT)
      haveTimestamps = false; // can't pin host<->device clocks; skip dispatch
  }

  VkQueryPool queryPool = VK_NULL_HANDLE;
  if (haveTimestamps)
  {
    VkQueryPoolCreateInfo qpCI = {};
    qpCI.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpCI.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpCI.queryCount = 1;
    if (vkCreateQueryPool(dev.device, &qpCI, nullptr, &queryPool) != VK_SUCCESS)
    {
      queryPool = VK_NULL_HANDLE;   // a failed create leaves it undefined
      haveTimestamps = false;
    }
  }
  ScopeExit freeQueryPool([&] {
    if (queryPool != VK_NULL_HANDLE)
      vkDestroyQueryPool(dev.device, queryPool, nullptr);
  });

  // Pre-record a 1x1x1 dispatch.  Reusing one command buffer across iters
  // keeps record overhead out of the timing loop.
  VkCommandBufferAllocateInfo allocInfo = {};
  allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocInfo.commandPool = dev.commandPool;
  allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocInfo.commandBufferCount = 1;
  VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
  if (vkAllocateCommandBuffers(dev.device, &allocInfo, &cmdBuf) != VK_SUCCESS)
    return fail("Command buffer allocation failed");
  ScopeExit freeCmdBuf([&] {
    vkFreeCommandBuffers(dev.device, dev.commandPool, 1, &cmdBuf);
  });

  VkCommandBufferBeginInfo beginInfo = {};
  beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  if (vkBeginCommandBuffer(cmdBuf, &beginInfo) != VK_SUCCESS)
    return fail("Command buffer recording failed");
  if (haveTimestamps)
  {
    vkCmdResetQueryPool(cmdBuf, queryPool, 0, 1);
    vkCmdWriteTimestamp(cmdBuf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
  }
  vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdDispatch(cmdBuf, 1, 1, 1);
  if (vkEndCommandBuffer(cmdBuf) != VK_SUCCESS)
    return fail("Command buffer recording failed");

  // Get a calibrated (host, gpu) pair.  Stored in driver-domain units:
  //   ns since CLOCK_MONOTONIC epoch (POSIX) or QPC ticks (Windows).
  // We re-read the matching host timestamp in the SAME domain inside the
  // hot loop, so the units always match across the subtraction.  The driver
  // bounds how far apart it read the two clocks; an RTX 5060's bound runs from
  // 2.4 to 3.7 us between calls and its pairs 1 us apart, against a dispatch of
  // 6 us, so the tightest of several is kept.
  auto getCalibrated = [&](uint64_t &hostOut, uint64_t &gpuOut) -> bool {
    VkCalibratedTimestampInfoEXT infos[2] = {};
    infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT;
    infos[0].timeDomain = hostDomain;
    infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT;
    infos[1].timeDomain = VK_TIME_DOMAIN_DEVICE_EXT;
    uint64_t best = UINT64_MAX;
    for (int k = 0; k < 16; k++)
    {
      uint64_t ts[2] = {0, 0};
      uint64_t maxDev = 0;
      if (pfnGetCalTs(dev.device, 2, infos, ts, &maxDev) != VK_SUCCESS)
        return false;
      if (k > 0 && maxDev >= best)
        continue;
      best = maxDev;
      hostOut = ts[0];
      gpuOut  = ts[1];
    }
    return true;
  };

  // Read the host clock in the same domain as `hostDomain`.  POSIX:
  // CLOCK_MONOTONIC nanoseconds; Windows: QPC ticks.  Matches what the
  // driver returns for VK_TIME_DOMAIN_CLOCK_MONOTONIC{,_RAW}_EXT and
  // VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT respectively, so the
  // raw uint64 can be subtracted directly from `hostCalib`.
  auto hostNowInDriverDomain = [&]() -> uint64_t {
#if defined(_WIN32)
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (uint64_t)c.QuadPart;
#else
    struct timespec ts;
    clock_gettime((hostDomain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_EXT)
                    ? CLOCK_MONOTONIC_RAW : CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
  };

  // Conversion factor from host driver-domain "ticks" to nanoseconds.
  // POSIX: ticks ARE nanoseconds, factor = 1.  Windows: ticks are QPC,
  // factor = 1e9 / QPC_frequency.
  double hostTickNs = 1.0;
#if defined(_WIN32)
  {
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    hostTickNs = 1e9 / (double)freq.QuadPart;
  }
#endif

  bool submitFailed = false;

  // Warmup
  for (unsigned int w = 0; w < warmupCount; w++)
  {
    if (dev.submitAndWait(cmdBuf) != VK_SUCCESS) { submitFailed = true; break; }
  }

  // The clocks are paired on both sides of the launches and a stamp is placed
  // between the pairs, so a GPU clock that does not run at the rate its driver
  // states is still read right: paired once, before the loop, a Mali-G68 read
  // 2.65 ms to the start of a kernel that was finished after 0.33 ms, as a
  // clock 1% off does.
  struct Launch { uint64_t submit, done, gpuStart; };
  std::vector<Launch> launches;
  if (haveTimestamps)
    launches.reserve(iters);
  uint64_t hostBefore = 0, gpuBefore = 0, hostAfter = 0, gpuAfter = 0;
  if (haveTimestamps && !getCalibrated(hostBefore, gpuBefore))
    haveTimestamps = false;

  double totalRoundtripUs = 0;
  if (!submitFailed)
  {
    for (unsigned int i = 0; i < iters; i++)
    {
      uint64_t hostSubmit = haveTimestamps ? hostNowInDriverDomain() : 0;
      auto chronoStart = std::chrono::high_resolution_clock::now();
      VkResult sr = dev.submitAndWait(cmdBuf);
      auto chronoEnd = std::chrono::high_resolution_clock::now();
      uint64_t hostDone = haveTimestamps ? hostNowInDriverDomain() : 0;
      if (sr != VK_SUCCESS) { submitFailed = true; break; }
      totalRoundtripUs += (double)std::chrono::duration_cast<std::chrono::nanoseconds>(chronoEnd - chronoStart).count() / 1000.0;

      uint64_t gpuStart = 0;
      if (haveTimestamps &&
          vkGetQueryPoolResults(dev.device, queryPool, 0, 1,
                                sizeof(gpuStart), &gpuStart, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
        launches.push_back({hostSubmit, hostDone, gpuStart});
    }
  }

  double totalDispatchUs = 0;
  unsigned int dispatchSamples = 0, dispatchOutside = 0;
  if (!launches.empty() && getCalibrated(hostAfter, gpuAfter) && gpuAfter > gpuBefore)
  {
    const double hostPerGpuTick = (double)(hostAfter - hostBefore) / (double)(gpuAfter - gpuBefore);
    for (const Launch &l : launches)
    {
      const double start = (double)((int64_t)hostBefore - (int64_t)l.submit) +
                           (double)((int64_t)l.gpuStart - (int64_t)gpuBefore) * hostPerGpuTick;
      // A kernel starts between its submit and its completion.
      if (start > 0.0 && start < (double)(l.done - l.submit))
      {
        totalDispatchUs += start * hostTickNs / 1000.0;
        dispatchSamples++;
      }
      else
        dispatchOutside++;
    }
  }

  if (submitFailed)
  {
    test.skip(dispatchId, ResultStatus::Error, "vkQueueSubmit/WaitIdle failed",
              dispatchNote, dispatchDims);
  }
  else if (dispatchOutside * 100 > dispatchSamples)
  {
    // A stray stamp is the clocks' jitter.  More than that, and the mean of
    // the launches that happened to fit would be no better than the rest.
    test.skip(dispatchId, ResultStatus::Unsupported,
              "The GPU's clock does not line up with the host's: " + std::to_string(dispatchOutside) + " of " +
                  std::to_string(dispatchOutside + dispatchSamples) +
                  " kernels appeared to start before their submit or after their completion",
              dispatchNote, dispatchDims);
  }
  else if (dispatchSamples > 0)
  {
    float dispatchUs = (float)(totalDispatchUs / dispatchSamples);
    test.emit(dispatchId, (float)(dispatchUs * 1e-6), dispatchNote, dispatchDims);
  }
  else
  {
    test.skip(dispatchId, ResultStatus::Unsupported,
               "Needs VK_EXT_calibrated_timestamps", dispatchNote, dispatchDims);
  }
  if (submitFailed)
  {
    test.skip(roundtripId, ResultStatus::Error, "vkQueueSubmit/WaitIdle failed",
              roundtripNote, roundtripDims);
  }
  else
  {
    double avgRoundtripUs = totalRoundtripUs / static_cast<double>(iters);
    test.emit(roundtripId, (float)(avgRoundtripUs * 1e-6), roundtripNote, roundtripDims);
  }

  return 0;
}

#endif // ENABLE_VULKAN
