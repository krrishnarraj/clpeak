#ifdef ENABLE_VULKAN

#include <vulkan/vk_peak.h>
#include <common/common.h>
#include <common/form_race.h>
#include <common/reading_id.h>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Shared compute-peak driver.
//
// Every compute-peak benchmark (runComputeSP / MP / INT8-DP /
// coop-matrix / ...) shares the same Vulkan scaffolding: allocate a single
// device-local output buffer, build a one-binding descriptor set, create a
// pipeline from the shader's SPIR-V, dispatch repeatedly with a push
// constant, and report work-per-WI / elapsed time.  The only differences
// are the shader, the buffer-element size, the push-constant payload, and
// the strings used for display / result output.  All of those are bundled into
// vk_compute_desc_t so each concrete benchmark becomes a few-line wrapper.
// ---------------------------------------------------------------------------

int vkPeak::runComputeKernel(VulkanDevice &dev, benchmark_config_t &cfg,
                             const vk_compute_desc_t &d)
{
  // The spec is built only when this desc opens its own test.  A desc that
  // writes into a caller's scope leaves the header fields null -- assigning
  // one of those to the spec's std::string is undefined, and did crash.
  std::unique_ptr<logger::TestScope> ownTest;
  if (!d.scope)
  {
    logger::TestSpec testSpec;
    testSpec.unit = d.unit;
    if (d.description)
      testSpec.description = d.description;
    testSpec.shape = d.shape;
    if (d.axis)
      testSpec.axis = d.axis;
    testSpec.dims = d.dims;
    // Revision 2: every family this runner opens has moved since it first
    // shipped, for reasons that were not the hardware -- its chains went from
    // ping-pong to one accumulator and then raced in two shapes (2.1.0,
    // 2.1.3), its pipelines were pinned to the device's subgroup width
    // (3.0.1) and the affine chain raced at half of it (3.0.2), and
    // int8_dp's chain stopped issuing an op its budget did not count (2.1.4).
    testSpec.revision = 2;
    ownTest.reset(new logger::TestScope(currentDeviceScope->beginTest(testSpec)));
  }
  logger::TestScope &test = d.scope ? *d.scope : *ownTest;

  // Collect variants.  Multi-variant path (e.g. fp16 v1/v2/v4) shares one
  // buffer + descriptor set and swaps only the pipeline between dispatches;
  // single-variant benchmarks materialize a one-entry list.
  struct Variant
  {
    std::string label;
    const uint32_t *spirv;
    size_t spirvSize;
    const char *description;
    Dims dims;
    const uint32_t *altSpirv;
    size_t altSpirvSize;
  };
  // A row's id is its own dims' words: a vector width or a chain count
  // (`x4`), a coopmat row's data type and unusual accumulator (`fp16
  // acc_fp16`).
  auto idOf = [&](const Dims &dims) {
    return xpupeak::readingId(dims, {xpupeak::Dim::Dtype, xpupeak::Dim::Acc,
                                     xpupeak::Dim::Width, xpupeak::Dim::Chains},
                              openFamily());
  };
  std::vector<Variant> variants;
  if (d.variants && d.numVariants > 0)
  {
    for (uint32_t i = 0; i < d.numVariants; i++)
      variants.push_back({idOf(d.variants[i].dims), d.variants[i].spirv,
                          d.variants[i].spirvSize, d.variants[i].description,
                          d.variants[i].dims,
                          d.variants[i].altSpirv, d.variants[i].altSpirvSize});
  }
  else
  {
    // Single-variant tests: one reading, documented by d.metricDescription.
    // Coopmat uses this path once per data type, all into the same test.
    variants.push_back({idOf(d.metricDims), d.spirv, d.spirvSize,
                        d.metricDescription, d.metricDims,
                        d.altSpirv, d.altSpirvSize});
  }

  auto note = [](const char *text)
  { return text ? std::string(text) : std::string(); };

  // A reading's note and dims, on its row and on any skip standing in for
  // it, and the single-variant path's unit override: an integer member of an
  // otherwise floating-point family carries its own.
  auto emitOpts = [&](const Variant &v)
  {
    logger::EmitOptions o;
    o.description = note(v.description);
    o.dims = v.dims;
    if (d.metricUnit)
      o.unit = d.metricUnit;
    return o;
  };

  // A reading this run could not take: its row's error, or, for a caller
  // racing builds of one reading, a 0 and the reason, which it reports if
  // none of them ran.
  auto failReading = [&](const Variant &v, const char *reason)
  {
    if (d.reading)
    {
      *d.reading = 0.0f;
      if (d.failure)
        *d.failure = reason;
    }
    else
      test.skip(v.label, ResultStatus::Error, reason, emitOpts(v));
  };

  if (d.skip)
  {
    const char *msg = d.skipMsg ? d.skipMsg : "Skipped";
    for (const auto &v : variants)
      test.skip(v.label, ResultStatus::Unsupported, msg, emitOpts(v));
    return 0;
  }

  // Size the dispatch to saturate the device and amortize submit overhead.
  // When Vulkan exposes a CU count, mirror OpenCL's
  // numCUs*2048*maxWGSize formula.  Unknown integrated/mobile GPUs use a
  // smaller floor so the calibration probe does not become a watchdog-sized
  // dispatch.  Cooperative-matrix shaders run 32 threads -- one subgroup,
  // pinned via requiredSubgroupSize where the device allows it; other compute
  // kernels use the classic 256.
  const uint32_t wgSize = d.wgSize ? d.wgSize : 256;
  const uint32_t outPerWG = d.outElemsPerWG ? d.outElemsPerWG : wgSize;
  uint64_t globalWIs = targetVulkanGlobalThreads(dev.info);
  // Buffer footprint = numGroups * outPerWG * elemSize.  Bound by allocation.
  uint64_t bytesPerWG = (uint64_t)outPerWG * d.elemSize;
  uint64_t maxWGs = dev.info.maxAllocSize / bytesPerWG;
  // maxComputeWorkGroupCount is a hard limit, and dispatching past it is
  // invalid usage a driver may fault on rather than report.  Several vendors
  // report 65535 here while the buffer would happily hold far more groups, so
  // this is not slack -- without it the coopmat dispatch (32 threads per group,
  // so 16x the groups of a 256-thread kernel) is the first to go over.
  if (dev.info.maxWGCount)
    maxWGs = std::min(maxWGs, (uint64_t)dev.info.maxWGCount);
  uint64_t wantWGs = globalWIs / wgSize;
  uint32_t numGroups = (uint32_t)std::min(wantWGs, maxWGs);
  // Divided after the limits, not before: a dispatch the limits had already
  // cut short must shrink too, or its longer work-groups make it longer --
  // llvmpipe's coopmat dispatch is held at 65535 groups.
  if (d.globalDivisor > 1)
    numGroups = std::max(1u, numGroups / d.globalDivisor);
  globalWIs = (uint64_t)numGroups * wgSize;
  uint64_t bufferBytes = (uint64_t)numGroups * bytesPerWG;

  // A setup failure measures no variant, and every one takes failReading's
  // path.  What setup made until then is freed on the way out, by the
  // ScopeExit beside each object.
  auto fail = [&](const char *reason)
  {
    for (const auto &v : variants)
      failReading(v, reason);
    return -1;
  };

  VkBuffer outputBuf;
  VkDeviceMemory outputMem;
  if (!dev.createBuffer(bufferBytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        outputBuf, outputMem))
    return fail("Failed to allocate buffer");
  ScopeExit freeOutput([&] {
    vkDestroyBuffer(dev.device, outputBuf, nullptr);
    vkFreeMemory(dev.device, outputMem, nullptr);
  });

  VkDescriptorSetLayoutBinding binding = {};
  binding.binding = 0;
  binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  binding.descriptorCount = 1;
  binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

  VkDescriptorSetLayoutCreateInfo dsLayoutCI = {};
  dsLayoutCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dsLayoutCI.bindingCount = 1;
  dsLayoutCI.pBindings = &binding;

  VkDescriptorSetLayout dsLayout;
  if (vkCreateDescriptorSetLayout(dev.device, &dsLayoutCI, nullptr, &dsLayout) != VK_SUCCESS)
    return fail("Descriptor set layout creation failed");
  ScopeExit freeDsLayout([&] {
    vkDestroyDescriptorSetLayout(dev.device, dsLayout, nullptr);
  });

  VkPushConstantRange pushRange = {};
  pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pushRange.offset = 0;
  pushRange.size = d.pushSize;

  VkPipelineLayoutCreateInfo pipeLayoutCI = {};
  pipeLayoutCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeLayoutCI.setLayoutCount = 1;
  pipeLayoutCI.pSetLayouts = &dsLayout;
  if (d.pushSize > 0)
  {
    pipeLayoutCI.pushConstantRangeCount = 1;
    pipeLayoutCI.pPushConstantRanges = &pushRange;
  }

  VkPipelineLayout pipeLayout;
  if (vkCreatePipelineLayout(dev.device, &pipeLayoutCI, nullptr, &pipeLayout) != VK_SUCCESS)
    return fail("Pipeline layout creation failed");
  ScopeExit freePipeLayout([&] {
    vkDestroyPipelineLayout(dev.device, pipeLayout, nullptr);
  });

  VkDescriptorPoolSize poolSize = {};
  poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  poolSize.descriptorCount = 1;

  VkDescriptorPoolCreateInfo dpCI = {};
  dpCI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpCI.maxSets = 1;
  dpCI.poolSizeCount = 1;
  dpCI.pPoolSizes = &poolSize;

  VkDescriptorPool descPool;
  if (vkCreateDescriptorPool(dev.device, &dpCI, nullptr, &descPool) != VK_SUCCESS)
    return fail("Descriptor pool creation failed");
  ScopeExit freeDescPool([&] {
    vkDestroyDescriptorPool(dev.device, descPool, nullptr);
  });

  VkDescriptorSetAllocateInfo dsAI = {};
  dsAI.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsAI.descriptorPool = descPool;
  dsAI.descriptorSetCount = 1;
  dsAI.pSetLayouts = &dsLayout;

  // Freed with its pool.
  VkDescriptorSet descSet;
  if (vkAllocateDescriptorSets(dev.device, &dsAI, &descSet) != VK_SUCCESS)
    return fail("Descriptor set allocation failed");

  VkDescriptorBufferInfo bufInfo = {};
  bufInfo.buffer = outputBuf;
  bufInfo.offset = 0;
  bufInfo.range = bufferBytes;

  VkWriteDescriptorSet write = {};
  write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write.dstSet = descSet;
  write.dstBinding = 0;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo = &bufInfo;

  vkUpdateDescriptorSets(dev.device, 1, &write, 0, nullptr);

  // Every pipeline here asks for a subgroup width: the desc's when it names
  // one (coopmat names its tile's), else the width the device reports.  Left
  // to choose, Intel's Windows driver compiles compute shaders at SIMD16, and
  // Alchemist runs fp16 at double rate only at SIMD32: an Arc A380's half
  // read 4.93 TFLOPS unpinned and at SIMD16, 2.47 at SIMD8 and 9.50 at SIMD32
  // (half2/half4 9.46) against a 10.04 peak, whatever the chain shape, chain
  // count, work-group size or MAD spelling.  vkpeak reads 9.49 because ncnn
  // pins every pipeline to the reported width.  A no-op on NVIDIA, which
  // offers only 32, and wherever the device has no subgroup-size control.  A
  // group that would need more subgroups than the device allows runs unpinned.
  uint32_t subgroup = d.requiredSubgroupSize ? d.requiredSubgroupSize
                                             : dev.info.subgroupSize;
  if (subgroup && dev.info.maxComputeWorkgroupSubgroups &&
      (uint64_t)wgSize > (uint64_t)subgroup * dev.info.maxComputeWorkgroupSubgroups)
    subgroup = 0;

  // Build + dispatch each variant's pipeline.  Variants failing pipeline
  // creation are skipped but don't abort the group -- some drivers accept
  // the v1 shader but choke on a wider packed variant.
  //
  // Time one shader, returning microseconds per dispatch (<= 0 on failure).
  // *built distinguishes "the driver rejected the stage" from "the dispatch
  // failed", which the caller reports differently.
  auto timeShape = [&](const char *label, const uint32_t *spirv,
                       size_t spirvSize, uint32_t width, bool *built) -> float
  {
    VkPipeline pipeline;
    const uint32_t fullWg = d.requireFullSubgroups ? wgSize : 0;
    *built = dev.createComputePipeline(spirv, spirvSize, dsLayout, pipeLayout,
                                       pipeline, d.specInfo, width, fullWg);
    // A pinned subgroup width is a preference, not a requirement: if the
    // driver won't build the stage pinned, build it unpinned and let it
    // choose rather than drop the row.  Worth knowing about, though -- a
    // coopmat shader that lands on several subgroups per work-group has every
    // one of them recompute the same tile, so the reading comes out divided
    // by that factor (see coopmatRequiredSubgroupSize() in vk_peak.h).  The
    // half-width contender (below) is the exception: unpinned it would only
    // time another case, so a refusal there just drops it.
    //
    // Only where unpinned can differ, though: the pin has to have been
    // applied (createComputePipeline drops one the device cannot take) and
    // the device has to have another width to choose.  An Adreno 840 offers
    // 64 alone, so retrying there built the same pipeline twice.  And a
    // refusal of a pinned build does not say the width was refused -- only
    // what the retry does says anything about that.  Nor for a width a caller
    // is racing (d.pinOnly), which unpinned would only time another case.
    if (!*built && width == subgroup && !d.pinOnly && dev.canPinSubgroupSize(width) &&
        dev.info.minSubgroupSize < dev.info.maxSubgroupSize)
    {
      *built = dev.createComputePipeline(spirv, spirvSize, dsLayout, pipeLayout,
                                         pipeline, d.specInfo, 0, fullWg);
      XPUPEAK_VLOG("%s %s: the driver refused the pipeline pinned to subgroup "
                   "%u and %s\n",
                   openFamily(), label, width,
                   *built ? "built it unpinned" : "unpinned as well");
    }
    if (!*built)
      return -1.0f;

    // No barrier between dispatches: a compute peak reads nothing twice, so
    // overlapping launches cannot flatter it, and forbidding the overlap costs
    // ~2% of the reading.
    float timed = runKernel(dev, pipeline, pipeLayout, descSet, numGroups,
                            cfg.targetTimeUs, forceIters ? specifiedIters : 0,
                            false, d.pushData, d.pushSize);
    vkDestroyPipeline(dev.device, pipeline, nullptr);
    return timed;
  };

  auto toValue = [&](float timed)
  {
    return (float)((double)globalWIs * (double)d.workPerWI * 1e6 / timed);
  };

  // The alt build again at half the pinned width, where the device offers it.
  // At SIMD32 Alchemist's register banks catch the affine chain's operands
  // lined up more often than not -- an Arc A380 read it at 3.44-4.83 TFLOPS
  // there and 4.60-4.88 pinned to 16 -- while this driver keeps fp16's double
  // rate only at SIMD32, so neither width is right for every family and both
  // are timed.  A clear loser drops out (FormRace::dropTrailing); a tie does
  // not settle it, because the allocator lays out every vector width afresh.
  // See shaders/mad_chain.glsl.
  uint32_t halfSubgroup = 0;
  if (d.raceHalfSubgroup && subgroup && dev.info.subgroupSizeControl &&
      dev.info.minSubgroupSize <= subgroup / 2 &&
      subgroup / 2 <= dev.info.maxSubgroupSize &&
      (!dev.info.maxComputeWorkgroupSubgroups ||
       (uint64_t)wgSize <= (uint64_t)(subgroup / 2) * dev.info.maxComputeWorkgroupSubgroups))
    halfSubgroup = subgroup / 2;
  xpupeak::FormRace widthRace;
  if (!halfSubgroup)
    widthRace.drop(true);

  for (const auto &v : variants)
  {
    bool built = false;
    float timed = timeShape(v.label.c_str(), v.spirv, v.spirvSize, subgroup, &built);
    if (!built)
    {
      // A caller with another shape to offer -- coopmat's next tile -- takes
      // the refusal itself; otherwise it is this reading's error.
      if (d.refused)
        *d.refused = true;
      else
        test.skip(v.label, ResultStatus::Error, "Pipeline creation failed", emitOpts(v));
      continue;
    }
    if (timed <= 0.0f)
    {
      failReading(v, "vkQueueSubmit/WaitIdle failed");
      continue;
    }
    float value = toValue(timed);

    // Race the alt build of the same shader -- at both widths, where the
    // family races them -- and keep the fastest.  A shape that fails to build
    // or run here is not an error: the first shape already produced a reading.
    if (v.altSpirv && v.altSpirvSize)
    {
      const uint32_t altWidth[2] = {subgroup, halfSubgroup};
      double altValue[2] = {0.0, 0.0};
      for (int f = 0; f < 2; f++)
      {
        if (!widthRace.runs(f == 1))
          continue;
        bool altBuilt = false;
        float altTimed = timeShape(v.label.c_str(), v.altSpirv, v.altSpirvSize,
                                   altWidth[f], &altBuilt);
        if (altBuilt && altTimed > 0.0f)
          altValue[f] = toValue(altTimed);
        else if (f == 1)
          widthRace.drop(true);
      }
      if (xpupeak::verboseEnabled() && (altValue[0] > 0.0 || altValue[1] > 0.0))
      {
        std::string alts;
        for (int f = 0; f < 2; f++)
        {
          if (altValue[f] <= 0.0)
            continue;
          char reading[64];
          if (halfSubgroup)
            snprintf(reading, sizeof(reading), "%s%.1f (subgroup %u)",
                     alts.empty() ? "" : ", ", altValue[f], altWidth[f]);
          else
            snprintf(reading, sizeof(reading), "%.1f", altValue[f]);
          alts += reading;
        }
        XPUPEAK_VLOG("%s %s: first shape %.1f, alt shape %s %s\n",
                     openFamily(), v.label.c_str(), value, alts.c_str(), d.unit);
      }
      // The fold guard first, so a reading it rejects cannot decide the race.
      const double first = value;
      double raced[2] = {altValue[0], altValue[1]};
      for (int f = 0; f < 2; f++)
      {
        if (altValue[f] > first * MAX_ALT_CHAIN_RATIO)
        {
          XPUPEAK_VLOG("%s %s: alt chain %.1fx faster -- rejecting it as a "
                       "compiler fold\n",
                       openFamily(), v.label.c_str(), altValue[f] / first);
          raced[f] = 0.0;
        }
        else if (altValue[f] > value)
          value = (float)altValue[f];
      }
      if (widthRace.runs(false) && widthRace.runs(true))
      {
        widthRace.dropTrailing(raced);
        if (!widthRace.runs(false) || !widthRace.runs(true))
          XPUPEAK_VLOG("%s %s: alt shape at subgroup %u trails by %.1fx -- "
                       "dropped from here\n", openFamily(), v.label.c_str(),
                       widthRace.runs(true) ? subgroup : halfSubgroup,
                       widthRace.runs(true) ? altValue[1] / altValue[0]
                                            : altValue[0] / altValue[1]);
      }
    }

    if (d.reading)
      *d.reading = value;
    else
      test.emit(v.label, value, emitOpts(v));
  }

  return 0;
}

#endif // ENABLE_VULKAN
