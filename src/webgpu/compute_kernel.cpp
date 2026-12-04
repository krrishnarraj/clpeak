#ifdef ENABLE_WEBGPU

#include "webgpu_runtime.h"
#include <webgpu/webgpu_peak.h>
#include <common/common.h>
#include <common/form_race.h>
#include <common/reading_id.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

// ---------------------------------------------------------------------------
// Shared WebGPU compute-peak driver.
//
// Allocates one output storage buffer (@binding(0)) and one 16-byte uniform
// seed buffer (@binding(1)), builds each variant's pipeline (racing squaring
// and alt chain shapes with the MAX_ALT_CHAIN_RATIO fold guard, in each
// spelling of the multiply-add a float family races), and emits the best
// rate.
// ---------------------------------------------------------------------------

int WebgpuPeak::runComputeKernel(WebgpuDevice &dev, benchmark_config_t &cfg,
                                 const wgpu_compute_desc_t &d)
{
  const WebgpuRuntime &rt = *dev.rt;

  logger::TestSpec testSpec;
  testSpec.unit = d.unit;
  if (d.description)
    testSpec.description = d.description;
  testSpec.shape = d.shape;
  if (d.axis)
    testSpec.axis = d.axis;
  testSpec.dims = d.dims;
  testSpec.revision = d.revision;
  auto test = currentDeviceScope->beginTest(testSpec);

  auto note = [](const char *text) -> const char *
  { return text ? text : ""; };

  // A row's id is its own dims' words (`x4`), and every row, measured or
  // not, carries them.
  auto idOf = [](const wgpu_compute_variant_t &v)
  { return xpupeak::readingId(v.dims, {xpupeak::Dim::Width, xpupeak::Dim::Chains}); };
  auto skipRow = [&](const wgpu_compute_variant_t &v, ResultStatus status,
                     const char *reason)
  { test.skip(idOf(v), status, reason, note(v.description), v.dims); };
  auto skipAll = [&](const char *reason)
  {
    for (const auto &v : d.variants)
      skipRow(v, ResultStatus::Error, reason);
  };

  if (d.skip)
  {
    const char *msg = d.skipMsg ? d.skipMsg : "Skipped";
    for (const auto &v : d.variants)
      skipRow(v, ResultStatus::Unsupported, msg);
    return 0;
  }

  const uint32_t wgSize = d.wgSize ? d.wgSize : 256;
  uint64_t globalWIs = targetWebgpuGlobalThreads(dev.info);
  uint64_t bytesPerWG = static_cast<uint64_t>(wgSize) * d.elemSize;
  uint64_t maxBind = std::min(dev.info.maxStorageBufferBindingSize, dev.info.maxBufferSize);
  uint64_t maxWGs = maxBind / bytesPerWG;
  if (dev.info.maxWGCount)
    maxWGs = std::min(maxWGs, static_cast<uint64_t>(dev.info.maxWGCount));
  uint64_t wantWGs = globalWIs / wgSize;
  uint32_t numGroups = static_cast<uint32_t>(std::max<uint64_t>(1, std::min(wantWGs, maxWGs)));
  globalWIs = static_cast<uint64_t>(numGroups) * wgSize;
  uint64_t bufferBytes = static_cast<uint64_t>(numGroups) * bytesPerWG;

  WGPUBuffer outputBuf = dev.createBuffer(bufferBytes, WGPUBufferUsage_Storage);
  if (!outputBuf)
  {
    log->note("Failed to allocate WebGPU output buffer\n");
    skipAll("Output buffer allocation failed");
    return -1;
  }

  const uint64_t uniformBytes = std::max<uint64_t>(16, d.uniformSize);
  WGPUBuffer uniformBuf = dev.createBuffer(
      uniformBytes, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  if (!uniformBuf)
  {
    rt.api.wgpuBufferDestroy(outputBuf);
    rt.api.wgpuBufferRelease(outputBuf);
    log->note("Failed to allocate WebGPU uniform buffer\n");
    skipAll("Uniform buffer allocation failed");
    return -1;
  }
  if (d.uniformData && d.uniformSize > 0)
    rt.api.wgpuQueueWriteBuffer(dev.queue, uniformBuf, 0, d.uniformData, d.uniformSize);

  // Bind group layout: binding 0 = read/write storage, binding 1 = uniform.
  WGPUBindGroupLayoutEntry bglEntries[2] = {
    WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
    WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
  };
  bglEntries[0].binding = 0;
  bglEntries[0].visibility = WGPUShaderStage_Compute;
  bglEntries[0].buffer.type = WGPUBufferBindingType_Storage;
  bglEntries[1].binding = 1;
  bglEntries[1].visibility = WGPUShaderStage_Compute;
  bglEntries[1].buffer.type = WGPUBufferBindingType_Uniform;

  WGPUBindGroupLayoutDescriptor bglDesc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  bglDesc.entryCount = 2;
  bglDesc.entries = bglEntries;
  WGPUBindGroupLayout bgl = rt.api.wgpuDeviceCreateBindGroupLayout(dev.device, &bglDesc);

  WGPUPipelineLayoutDescriptor plDesc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  plDesc.bindGroupLayoutCount = 1;
  plDesc.bindGroupLayouts = &bgl;
  WGPUPipelineLayout pipeLayout = rt.api.wgpuDeviceCreatePipelineLayout(dev.device, &plDesc);

  WGPUBindGroupEntry bgEntries[2] = {
    WGPU_BIND_GROUP_ENTRY_INIT,
    WGPU_BIND_GROUP_ENTRY_INIT,
  };
  bgEntries[0].binding = 0;
  bgEntries[0].buffer = outputBuf;
  bgEntries[0].offset = 0;
  bgEntries[0].size = bufferBytes;
  bgEntries[1].binding = 1;
  bgEntries[1].buffer = uniformBuf;
  bgEntries[1].offset = 0;
  bgEntries[1].size = uniformBytes;

  WGPUBindGroupDescriptor bgDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  bgDesc.layout = bgl;
  bgDesc.entryCount = 2;
  bgDesc.entries = bgEntries;
  WGPUBindGroup bindGroup = rt.api.wgpuDeviceCreateBindGroup(dev.device, &bgDesc);

  // Builds one shader and times it; `buildUs` is what the build took.
  auto timeShape = [&](const std::string &wgsl, bool *built, double *buildUs) -> float
  {
    const auto t0 = std::chrono::steady_clock::now();
    WGPUComputePipeline pipe = dev.createComputePipeline(wgsl, pipeLayout);
    *buildUs += std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count();
    *built = (pipe != nullptr);
    if (!pipe)
      return -1.0f;
    float timed = runKernel(dev, pipe, bindGroup, numGroups,
                            cfg.targetTimeUs, forceIters ? specifiedIters : 0,
                            /*serialize=*/false);
    rt.api.wgpuComputePipelineRelease(pipe);
    return timed;
  };

  auto toValue = [&](float timed) -> double
  {
    return static_cast<double>(globalWIs) * static_cast<double>(d.workPerWI) * 1e6 / timed;
  };

  // One spelling's reading: its first shape, raced against its alt shape
  // under the fold guard.  `built` and `ran` say how far the first shape got;
  // without it there is no reading, and nothing to guard the alt shape with.
  struct Reading
  {
    double value = 0.0;
    double buildUs = 0.0;
    bool built = false;
    bool ran = false;
  };
  auto readShapes = [&](const char *label, const char *spelling,
                        const std::string &first, const std::string &alt) -> Reading
  {
    Reading r;
    float timed = timeShape(first, &r.built, &r.buildUs);
    r.ran = r.built && timed > 0.0f;
    if (!r.ran)
      return r;
    r.value = toValue(timed);
    if (alt.empty())
      return r;
    bool altBuilt = false;
    float altTimed = timeShape(alt, &altBuilt, &r.buildUs);
    if (!altBuilt || altTimed <= 0.0f)
      return r;
    const double altValue = toValue(altTimed);
    XPUPEAK_VLOG("%s %s: %s%sfirst shape %.1f, alt shape %.1f %s\n",
                 openFamily(), label, spelling ? spelling : "", spelling ? ": " : "",
                 r.value, altValue, d.unit);
    if (altValue > r.value * MAX_ALT_CHAIN_RATIO)
      XPUPEAK_VLOG("%s %s: alt chain %.1fx faster -- rejecting it as a compiler fold\n",
                   openFamily(), label, altValue / r.value);
    else if (altValue > r.value)
      r.value = altValue;
    return r;
  };

  // The spelling race (wgsl_shaders.h): both spellings at each vector width
  // until one trails or the two tie.  Whether a compiler fuses a spelling
  // does not change with the vector width, so a tie closes it too -- unlike
  // the sub-group race Vulkan's and OpenCL's affine chains run.  No fold
  // guard stands between the spellings: each one's quadratic first shape
  // guards its own alt shape, and a slow spelling may trail by any factor
  // (fma() runs 26x slower under Qualcomm's OpenCL compiler).
  xpupeak::FormRace spellingRace;
  if (!d.spelling[1])
    spellingRace.drop(true);

  for (const auto &v : d.variants)
  {
    const std::string id = idOf(v);
    const std::string *first[2] = {&v.wgsl, &v.otherWgsl};
    const std::string *alt[2] = {&v.altWgsl, &v.otherAltWgsl};
    Reading r[2];
    for (int f = 0; f < 2; f++)
      if (spellingRace.runs(f == 1) && !first[f]->empty())
        r[f] = readShapes(id.c_str(), d.spelling[f], *first[f], *alt[f]);

    if (!r[0].ran && !r[1].ran)
    {
      skipRow(v, ResultStatus::Error,
              (r[0].built || r[1].built) ? "WebGPU dispatch failed" : "Pipeline creation failed");
      continue;
    }

    if (spellingRace.runs(false) && spellingRace.runs(true))
    {
      // A spelling the other ran without drops out; a tie or a clear loser
      // settles the race.
      if (!r[0].ran || !r[1].ran)
        spellingRace.drop(!r[1].ran);
      else
      {
        const double rate[2] = {r[0].value, r[1].value};
        const double buildUs[2] = {r[0].buildUs, r[1].buildUs};
        spellingRace.settle(rate, buildUs);
        const bool lead = rate[1] > rate[0];
        const double margin = rate[lead] / rate[!lead];
        if (spellingRace.runs(false) != spellingRace.runs(true))
        {
          const bool kept = spellingRace.runs(true);
          if (margin >= xpupeak::kFormRaceBehind)
            XPUPEAK_VLOG("%s %s: %s trails %s by %.1fx -- dropped from here\n",
                         openFamily(), id.c_str(), d.spelling[!kept], d.spelling[kept], margin);
          else
            XPUPEAK_VLOG("%s %s: %s and %s tie -- %s from here\n",
                         openFamily(), id.c_str(), d.spelling[0], d.spelling[1], d.spelling[kept]);
        }
        else
          XPUPEAK_VLOG("%s %s: %s leads by %.2fx\n",
                       openFamily(), id.c_str(), d.spelling[lead], margin);
      }
    }

    test.emit(id, static_cast<float>(std::max(r[0].value, r[1].value)),
              note(v.description), v.dims);
  }

  rt.api.wgpuBindGroupRelease(bindGroup);
  rt.api.wgpuPipelineLayoutRelease(pipeLayout);
  rt.api.wgpuBindGroupLayoutRelease(bgl);
  rt.api.wgpuBufferDestroy(uniformBuf);
  rt.api.wgpuBufferRelease(uniformBuf);
  rt.api.wgpuBufferDestroy(outputBuf);
  rt.api.wgpuBufferRelease(outputBuf);
  return 0;
}

#endif // ENABLE_WEBGPU
