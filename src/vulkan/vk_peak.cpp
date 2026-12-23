#ifdef ENABLE_VULKAN

#include "vk_peak.h"
#include <common/options.h>
#include <common/inventory.h>
#include <common/common.h>
#include <common/hardware_link.h>
#include <common/vocabulary.h>
#include <algorithm>
#include <tuple>
#include <cstdio>
#include <cstring>
#include <utility>
#include <chrono>
#include <cfloat>
#if defined(_WIN32)
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef VK_HAS_ANY_COOPMAT
// Short name for a cooperative-matrix component type, for the --verbose dump
// of what the driver advertised.  Only the types the coopmat shaders can use
// are named; anything else prints its raw enum value.
static const char *coopmatComponentName(VkComponentTypeKHR t)
{
  switch (t)
  {
  case VK_COMPONENT_TYPE_FLOAT16_KHR:     return "fp16";
  case VK_COMPONENT_TYPE_FLOAT32_KHR:     return "fp32";
  case VK_COMPONENT_TYPE_FLOAT64_KHR:     return "fp64";
  case VK_COMPONENT_TYPE_BFLOAT16_KHR:    return "bf16";
  case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "fp8e4m3";
  case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "fp8e5m2";
  case VK_COMPONENT_TYPE_SINT8_KHR:       return "sint8";
  case VK_COMPONENT_TYPE_SINT16_KHR:      return "sint16";
  case VK_COMPONENT_TYPE_SINT32_KHR:      return "sint32";
  case VK_COMPONENT_TYPE_UINT8_KHR:       return "uint8";
  case VK_COMPONENT_TYPE_UINT16_KHR:      return "uint16";
  case VK_COMPONENT_TYPE_UINT32_KHR:      return "uint32";
  default:                                return "other";
  }
}

// One line per dtype for the --verbose dump: the tile rankTiles put first, the
// subgroup width it will actually run at, and the tiles behind it that a
// refusal to build falls back to.  "advertised at N" means the device named
// that width for this tile; "width unknown" means only the width-agnostic KHR
// query was available and the default is a guess.
static void logPickedTiles(const char *label, const coopmat_tiles_t &tiles,
                           const vk_device_info_t &info)
{
  if (tiles.empty())
  {
    XPUPEAK_VLOG("  picked %-8s (none)\n", label);
    return;
  }
  const coopmat_tile_t &t = tiles.front();
  std::string then;
  for (size_t i = 1; i < tiles.size(); i++)
    then += (i == 1 ? "; then " : ", ") + coopmatTileName(tiles[i]);
  XPUPEAK_VLOG("  picked %-8s %ux%ux%u, running subgroup %u (%s)%s\n", label,
               t.M, t.N, t.K,
               coopmatSubgroupWidth(info, t.subgroupSize),
               t.subgroupSize ? "advertised at this width" : "width unknown",
               then.c_str());
}
#endif

// ---------------------------------------------------------------------------
// vkPeak
// ---------------------------------------------------------------------------

vkPeak::vkPeak()
  : instance(VK_NULL_HANDLE)
{
}

vkPeak::~vkPeak()
{
  cleanup();
}

namespace
{

// Whether the loader offers an instance extension.
bool hasInstanceExt(const char *name)
{
  uint32_t extCount = 0;
  if (vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr) != VK_SUCCESS)
    return false;
  std::vector<VkExtensionProperties> props(extCount);
  if (vkEnumerateInstanceExtensionProperties(nullptr, &extCount, props.data()) != VK_SUCCESS)
    return false;
  for (const auto &prop : props)
    if (strcmp(prop.extensionName, name) == 0)
      return true;
  return false;
}

// VK_EXT_debug_utils callback: a driver's or a layer's own diagnostics,
// relayed to the run log at the severity the driver gave them.  With no
// validation layer loaded this is what the driver volunteers -- MoltenVK's
// warnings about a feature it emulates, a device-lost explanation -- which
// is exactly the line a maintainer wants next to a reading that came out
// wrong.  VERBOSE is not subscribed; INFO is debug, so it costs nothing
// unless --verbose asked for it.
VKAPI_ATTR VkBool32 VKAPI_CALL debugMessage(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *)
{
  if (!data || !data->pMessage)
    return VK_FALSE;
  xpupeak::LogLevel level = xpupeak::LogLevel::Debug;
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
    level = xpupeak::LogLevel::Error;
  else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
    level = xpupeak::LogLevel::Warning;
  if (level == xpupeak::LogLevel::Debug && !xpupeak::verboseEnabled())
    return VK_FALSE;
  std::string message;
  if (data->pMessageIdName)
    message = std::string(data->pMessageIdName) + ": ";
  message += data->pMessage;
  xpupeak::logMessage(level, "vulkan", message);
  return VK_FALSE;
}

} // namespace

// The driver's version as its vendor writes it.  VK_VERSION_* reads only the
// drivers that pack it the standard way, which Mesa's do: NVIDIA's packs
// 10.8.8.6 bits, so 616.92 read back as "616.368.0", and Intel's Windows
// driver 18.14, so 101.8993 read back as "0.406.801".  Without a driverID (a
// pre-1.2 driver with no VK_KHR_driver_properties) NVIDIA is told by its PCI
// vendor ID: Mesa's NVK reports a driverID, so a driver without one there is
// NVIDIA's own.
static std::string driverVersionString(uint32_t v, uint32_t vendorID, VkDriverId driverID)
{
  char buf[32];
  const bool nvidia = driverID ? driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY
                               : vendorID == 0x10DE;
  if (nvidia)
  {
    const unsigned secondary = (v >> 6) & 0xff;
    if (secondary)
      snprintf(buf, sizeof(buf), "%u.%02u.%02u", v >> 22, (v >> 14) & 0xff, secondary);
    else
      snprintf(buf, sizeof(buf), "%u.%02u", v >> 22, (v >> 14) & 0xff);
  }
  else if (driverID == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS)
    snprintf(buf, sizeof(buf), "%u.%u", v >> 14, v & 0x3fff);
  else
    snprintf(buf, sizeof(buf), "%u.%u.%u", VK_VERSION_MAJOR(v), VK_VERSION_MINOR(v),
             VK_VERSION_PATCH(v));
  return buf;
}

// The API a driver that is itself a translation runs on: KosmicKrisp and
// MoltenVK on Metal, Dozen on Direct3D 12, and the two that hand a guest's
// calls to the host's Vulkan (Venus over virtio-gpu, gfxstream in the Android
// emulator).  Every other driver runs on its hardware, or on the CPU
// (llvmpipe), and names none.  The newer ids by value: the headers some
// builds take predate them.
static const char *vulkanNativeApi(VkDriverId driverID)
{
  switch (static_cast<uint32_t>(driverID))
  {
  case VK_DRIVER_ID_MOLTENVK:
  case 28:   // VK_DRIVER_ID_MESA_KOSMICKRISP
    return xpupeak::toString(xpupeak::NativeApi::Metal);
  case 23:   // VK_DRIVER_ID_MESA_DOZEN
    return xpupeak::toString(xpupeak::NativeApi::D3d12);
  case 22:   // VK_DRIVER_ID_MESA_VENUS
  case 29:   // VK_DRIVER_ID_MESA_GFXSTREAM
    return xpupeak::toString(xpupeak::NativeApi::Vulkan);
  default:
    return "";
  }
}

// One device, as both the listing and the run describe it (include/common/
// AGENTS.md § What a backend describes at beginDevice()).  It takes only the
// VkPhysicalDevice, so enumerate() calls it with what it holds.
//
// Who the device is, as its driver says -- deviceUUID, the adapter LUID on
// Windows, the PCI address where VK_EXT_pci_bus_info gives it -- and what it
// says of the hardware (include/common/hardware_link.h).  NVIDIA's UUID is
// CUDA's; other vendors' are their own, and the PCI address is what links
// those across APIs.  A CPU device (llvmpipe, lavapipe) is the host CPU.
//
// The software path: the API version the device is used at, and the driver
// by VkPhysicalDeviceDriverProperties -- its name as the implementation, the
// API under it where it is a translation, its version decoded the vendor's
// way.  The memory heaps and compute units are the processor's facts, so
// nothing is left for properties.
static DeviceDescription vulkanDescribe(VkPhysicalDevice pd, int index)
{
  DeviceDescription desc;
  logger::Identity &id = desc.identity;
  HardwareFacts &facts = desc.facts;

  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(pd, &props);
  desc.name  = props.deviceName;
  desc.index = index;
  switch (props.deviceType)
  {
  case VK_PHYSICAL_DEVICE_TYPE_CPU:            desc.type = DeviceType::Cpu; break;
  case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
  case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
  case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    desc.type = DeviceType::Gpu; break;
  default:                                     break;   // _OTHER: the driver won't say
  }
  facts.vendorId = xpupeak::pciIdText(props.vendorID);
  facts.deviceId = xpupeak::pciIdText(props.deviceID);
  xpupeak::makerFromName(facts, desc.name);
  switch (props.deviceType)
  {
  case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: facts.integrated = 1; break;
  case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   facts.integrated = 0; break;
  case VK_PHYSICAL_DEVICE_TYPE_CPU:            id.host = true; break;
  default:                                     break;
  }

  uint32_t extCount = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, nullptr);
  std::vector<VkExtensionProperties> exts(extCount);
  if (extCount)
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, exts.data());
  auto hasExt = [&](const char *name) {
    for (const auto &e : exts)
      if (strcmp(e.extensionName, name) == 0) return true;
    return false;
  };

  desc.software.apiVersion = std::to_string(VK_VERSION_MAJOR(props.apiVersion)) + "." +
                             std::to_string(VK_VERSION_MINOR(props.apiVersion)) + "." +
                             std::to_string(VK_VERSION_PATCH(props.apiVersion));

  // Which driver: core from 1.2 and an extension before it, as
  // queryDriverInfo (vulkan_device.cpp) asks for the run's crash gates.
  VkDriverId driverID = (VkDriverId)0;
  if (props.apiVersion >= VK_API_VERSION_1_2 || hasExt(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME))
  {
    VkPhysicalDeviceDriverProperties drv = {};
    drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 p2 = {};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &drv;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    driverID = drv.driverID;
    desc.software.implementation = drv.driverName;
    desc.software.nativeApi      = vulkanNativeApi(driverID);
  }
  desc.software.driver = driverVersionString(props.driverVersion, props.vendorID, driverID);

  if (props.apiVersion >= VK_API_VERSION_1_1)
  {
    VkPhysicalDeviceIDProperties ids = {};
    ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci = {};
    pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
    const bool hasPci = hasExt(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    if (hasPci)
      ids.pNext = &pci;
    VkPhysicalDeviceProperties2 p2 = {};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &ids;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    id.uuid = xpupeak::uuidText(ids.deviceUUID);
    if (ids.deviceLUIDValid)
      id.luid = xpupeak::luidText(ids.deviceLUID);
    if (hasPci)
      id.pciBus = xpupeak::pciBusText(pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
  }

  // Compute units as the vendor's own extension counts them, and names them.
  VkPhysicalDeviceProperties2 p2 = {};
  p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  if (hasExt("VK_NV_shader_sm_builtins"))
  {
    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sm = {};
    sm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;
    p2.pNext = &sm;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    facts.computeUnits = sm.shaderSMCount;
    facts.computeUnit  = "SM";
  }
  else if (hasExt("VK_AMD_shader_core_properties2"))
  {
    VkPhysicalDeviceShaderCoreProperties2AMD core = {};
    core.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD;
    p2.pNext = &core;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    facts.computeUnits = core.activeComputeUnitCount;
    facts.computeUnit  = "CU";
  }
  else if (hasExt("VK_ARM_shader_core_builtins"))
  {
    VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM core = {};
    core.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_PROPERTIES_ARM;
    p2.pNext = &core;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    facts.computeUnits = core.shaderCoreCount;
    facts.computeUnit  = "core";
  }
  if (!facts.computeUnits)
    facts.computeUnit.clear();

  // A discrete part's own memory: its largest device-local heap.
  if (facts.integrated == 0)
  {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(pd, &mem);
    for (uint32_t i = 0; i < mem.memoryHeapCount; i++)
      if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        facts.memoryBytes = std::max<std::uint64_t>(facts.memoryBytes, mem.memoryHeaps[i].size);
  }
  return desc;
}

bool vkPeak::initInstance()
{
  VkApplicationInfo appInfo = {};
  appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  appInfo.pApplicationName = "xpupeak-vulkan";
  appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
  appInfo.pEngineName = "xpupeak";
  // Vulkan 1.2, the version the shaders are built for: CompileShaders.cmake
  // targets vulkan1.2, and a SPIR-V 1.5 module is valid only on a device used
  // at 1.2 or later.  A device is used at the lower of this and its own
  // version, so a 1.0 or 1.1 driver still runs, at its own: the Khronos and
  // the Android loader both hand a 1.0 driver 1.0, and one of 1.1 or later
  // must accept any version.  1.2 also makes valid the 1.2 structs the
  // device setup uses without their extension -- the memory-model features
  // coopmat enables, and the driver properties of a 1.2 driver that does not
  // list VK_KHR_driver_properties -- while a later version's still takes its
  // extension, as maintenance4 takes VK_KHR_maintenance4.  A device-version
  // check above 1.2 would have to take the lower of the two; vulkanDescribe's
  // and queryDriverInfo's stop at 1.2.
  //
  // No vkEnumerateInstanceVersion first: it only tells a 1.0 loader apart,
  // which must refuse anything above 1.0, and the 1.0 instance it would
  // grant instead is one this backend cannot use -- it calls 1.1 entry
  // points directly.
  appInfo.apiVersion = VK_API_VERSION_1_2;

  VkInstanceCreateInfo instCI = {};
  instCI.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  instCI.pApplicationInfo = &appInfo;

  std::vector<const char *> extensions;
#if defined(__APPLE__) || defined(__MACOSX)
  // MoltenVK portability.  Newer Apple SDK loaders require applications to
  // opt in before non-conformant portability drivers are enumerated.
  if (hasInstanceExt(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME))
  {
    instCI.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
  }
  if (hasInstanceExt(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
    extensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
#endif
  // The driver's own diagnostics onto the run log (debugMessage above).
  const bool wantDebugUtils = hasInstanceExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  if (wantDebugUtils)
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  instCI.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
  instCI.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();

  m_instanceResult = vkCreateInstance(&instCI, nullptr, &instance);
  if (m_instanceResult != VK_SUCCESS)
    return false;

  if (wantDebugUtils)
  {
    auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
    VkDebugUtilsMessengerCreateInfoEXT msgCI = {};
    msgCI.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    msgCI.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    msgCI.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    msgCI.pfnUserCallback = debugMessage;
    if (!create || create(instance, &msgCI, nullptr, &debugMessenger) != VK_SUCCESS)
      debugMessenger = VK_NULL_HANDLE;
  }

  uint32_t devCount = 0;
  vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
  if (devCount > 0)
  {
    physicalDevices.resize(devCount);
    vkEnumeratePhysicalDevices(instance, &devCount, physicalDevices.data());
  }

  return true;
}

void vkPeak::cleanup()
{
  if (instance != VK_NULL_HANDLE)
  {
    if (debugMessenger != VK_NULL_HANDLE)
    {
      auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
          vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
      if (destroy)
        destroy(instance, debugMessenger, nullptr);
      debugMessenger = VK_NULL_HANDLE;
    }
    vkDestroyInstance(instance, nullptr);
    instance = VK_NULL_HANDLE;
  }
}

float vkPeak::runKernel(VulkanDevice &dev, VkPipeline pipeline,
                        VkPipelineLayout pipeLayout,
                        VkDescriptorSet descriptorSet,
                        uint32_t groupCountX,
                        unsigned int targetTimeUsLocal, unsigned int forcedIters,
                        bool serialize,
                        const void *pushData, uint32_t pushSize)
{
  // Allocate command buffer
  VkCommandBufferAllocateInfo allocInfo = {};
  allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocInfo.commandPool = dev.commandPool;
  allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocInfo.commandBufferCount = 1;

  VkCommandBuffer cmdBuf;
  vkAllocateCommandBuffers(dev.device, &allocInfo, &cmdBuf);

  // Record `n` dispatches into cmdBuf, submit once, return total wall-time
  // in us (or -1 on submit failure).
  auto runBatch = [&](unsigned int n) -> float {
    VkCommandBufferBeginInfo beginInfo = {};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmdBuf, &beginInfo);
    vkCmdBindPipeline(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &descriptorSet, 0, nullptr);
    if (pushData && pushSize > 0)
      vkCmdPushConstants(cmdBuf, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, pushData);
    // Vulkan lets consecutive vkCmdDispatch calls with no declared dependency
    // overlap, and NVIDIA does overlap them.  For the bandwidth tests that puts
    // two passes over the same buffer or image in flight at once, walking it in
    // the same order, so the trailing pass reads from cache rather than memory
    // and the "every element is read exactly once" premise the byte count rests
    // on no longer holds.  CUDA and OpenCL cannot hit this -- one stream and an
    // in-order queue both serialise -- which is a large part of why Vulkan is
    // the odd one out on image bandwidth.  Barrier between dispatches where the
    // caller asks for it; see the runKernel comment in vk_peak.h.
    VkMemoryBarrier memBarrier = {};
    memBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    for (unsigned int i = 0; i < n; i++)
    {
      if (serialize && i > 0)
        vkCmdPipelineBarrier(cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &memBarrier, 0, nullptr, 0, nullptr);
      vkCmdDispatch(cmdBuf, groupCountX, 1, 1);
    }
    vkEndCommandBuffer(cmdBuf);

    auto start = std::chrono::high_resolution_clock::now();
    VkResult submitRes = dev.submitAndWait(cmdBuf);
    auto end = std::chrono::high_resolution_clock::now();
    vkResetCommandBuffer(cmdBuf, 0);
    if (submitRes != VK_SUCCESS) return -1.0f;
    return (float)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  };

  // Phase 1: untimed warmup (cache + clock ramp).  One dispatch per submit
  // so the first dispatch's compile/load cost amortizes naturally.
  for (unsigned int w = 0; w < warmupCount; w++)
  {
    if (runBatch(1) < 0.0f)
    {
      vkFreeCommandBuffers(dev.device, dev.commandPool, 1, &cmdBuf);
      return -1.0f;
    }
  }

  // Phase 2: timed calibration probe. Keep this to one dispatch so warmupCount
  // does not force a multi-dispatch submit on slow kernels.
  unsigned int probeIters = 1;
  float probeUs = runBatch(probeIters);
  if (probeUs < 0.0f)
  {
    vkFreeCommandBuffers(dev.device, dev.commandPool, 1, &cmdBuf);
    return -1.0f;
  }
  if (probeUs <= 0.0f) probeUs = 1.0f; // floor for very fast paths
  double per_iter_us = (double)probeUs / (double)probeIters;

  // Phase 3: real timed run with calibrated iter count.
  unsigned int iters = pickIters(per_iter_us, targetTimeUsLocal, forcedIters);
  float timed = runBatch(iters);

  vkFreeCommandBuffers(dev.device, dev.commandPool, 1, &cmdBuf);

  // Driver/device failure (e.g. Adreno+Turnip losing the device on a
  // shader that uses an advertised-but-unsupported feature): vkQueueWaitIdle
  // returns instantly with VK_ERROR_DEVICE_LOST, leaving timed ~= 0 which
  // would otherwise propagate as "inf" GFLOPS/GBPS into the report.
  if (timed < 0.0f)
    return -1.0f;
  if (timed <= 0.0f)
    return -1.0f;
  return timed / static_cast<float>(iters);
}

// What an instance the loader would not make comes to, the same for a run
// and the listing: INCOMPATIBLE_DRIVER is its answer where no driver is
// installed.
struct VulkanGap
{
  xpupeak::BackendStatus status;
  std::string reason;
};

static VulkanGap vulkanGap(VkResult r)
{
  if (r == VK_ERROR_INCOMPATIBLE_DRIVER)
    return {xpupeak::BackendStatus::NoRuntime, "no compatible driver found"};
  return {xpupeak::BackendStatus::Failed,
          "failed to create an instance (VkResult " + std::to_string(r) + ")"};
}

int vkPeak::runAll()
{
  auto backendScope = log->beginBackend("Vulkan");
  if (!initInstance())
  {
    const VulkanGap gap = vulkanGap(m_instanceResult);
    return unavailable(gap.status, gap.reason);
  }
  if (physicalDevices.empty())
    return unavailable(xpupeak::BackendStatus::NoDevice, "no devices found");

  for (size_t d = 0; d < physicalDevices.size(); d++)
  {
    if (xpupeak::cancelRequested())
      break;
    if (!isDeviceSelected(static_cast<int>(d)))
      continue;

    VulkanDevice dev;
    if (!dev.init(instance, physicalDevices[d]))
    {
      log->note("Vulkan: failed to init device " + std::to_string(d) + "\n");
      continue;
    }

#ifdef VK_HAS_ANY_COOPMAT
    // Enumerate cooperative-matrix properties to decide which tile to run for
    // each dtype, and at which subgroup width.  Done here (not in
    // VulkanDevice::init) because the entry points are instance-level extension
    // functions that must be resolved via vkGetInstanceProcAddr against the
    // real VkInstance.
    //
    // Two queries, and the difference matters.  The KHR one is width-agnostic:
    // it returns the union of tiles over every subgroup width the device
    // supports, so a tile it lists is not necessarily valid at the width we
    // pin.  VK_EXT_cooperative_matrix_maintenance1 takes a subgroup size and
    // answers for that width alone, so asking it per width tells us which tile
    // goes with which width.  Prefer it; fall back to KHR when it is absent,
    // where the best we can do is the device's native width.
    if (dev.info.cooperativeMatrixSupported)
    {
      // One advertised (dtype, shape, width) combination.  width == 0 means it
      // came from the width-agnostic KHR query.
      struct CoopCand {
        uint32_t M, N, K, width;
        VkComponentTypeKHR a, b, c, d;
      };
      std::vector<CoopCand> cands;

#ifdef VK_EXT_cooperative_matrix_maintenance1
      if (dev.info.coopmatMaintenance1Supported)
      {
        auto pfn2 = (PFN_vkGetPhysicalDeviceCooperativeMatrixProperties2EXT)
            vkGetInstanceProcAddr(instance,
                "vkGetPhysicalDeviceCooperativeMatrixProperties2EXT");
        const uint32_t lo = dev.info.minSubgroupSize ? dev.info.minSubgroupSize
                                                     : dev.info.subgroupSize;
        const uint32_t hi = dev.info.maxSubgroupSize ? dev.info.maxSubgroupSize
                                                     : dev.info.subgroupSize;
        for (uint32_t sg = lo; pfn2 && sg && sg <= hi; sg *= 2)
        {
          VkPhysicalDeviceCooperativeMatrixInfo2EXT info2 = {};
          info2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_INFO_2_EXT;
          info2.scope = VK_SCOPE_SUBGROUP_KHR;
          info2.subgroupSize = sg;
          uint32_t n2 = 0;
          if (pfn2(physicalDevices[d], &info2, &n2, nullptr) != VK_SUCCESS)
          {
            XPUPEAK_VLOG("  at subgroup %u: query failed\n", sg);
            continue;
          }
          std::vector<VkCooperativeMatrixProperties2EXT> p2(n2);
          for (auto &q : p2) q.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_2_EXT;
          if (n2 && pfn2(physicalDevices[d], &info2, &n2, p2.data()) != VK_SUCCESS)
            continue;
          XPUPEAK_VLOG("  at subgroup %u: %u tile(s)\n", sg, n2);
          for (auto &q : p2)
          {
            XPUPEAK_VLOG("    %ux%ux%u  A=%s B=%s C=%s D=%s\n",
                         q.MGranularity, q.NGranularity, q.KGranularity,
                         coopmatComponentName(q.AType), coopmatComponentName(q.BType),
                         coopmatComponentName(q.CType), coopmatComponentName(q.ResultType));
            cands.push_back({q.MGranularity, q.NGranularity, q.KGranularity, sg,
                             q.AType, q.BType, q.CType, q.ResultType});
          }
        }
      }
#endif

      if (cands.empty())
      {
        XPUPEAK_VLOG("  no per-subgroup-width tile list (%s); falling back to the "
                     "width-agnostic KHR query\n",
                     dev.info.coopmatMaintenance1Supported
                        ? "query returned nothing"
                        : "VK_EXT_cooperative_matrix_maintenance1 not available");
        auto pfn = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t propCount = 0;
        if (pfn && pfn(physicalDevices[d], &propCount, nullptr) == VK_SUCCESS && propCount > 0)
        {
          std::vector<VkCooperativeMatrixPropertiesKHR> props(propCount);
          for (auto &p : props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          if (pfn(physicalDevices[d], &propCount, props.data()) == VK_SUCCESS)
          {
            XPUPEAK_VLOG("Vulkan: device %zu advertises %u cooperative-matrix "
                         "properties\n", d, propCount);
            for (auto &p : props)
            {
              XPUPEAK_VLOG("  %ux%ux%u  A=%s B=%s C=%s D=%s  scope=%s%s\n",
                           p.MSize, p.NSize, p.KSize,
                           coopmatComponentName(p.AType), coopmatComponentName(p.BType),
                           coopmatComponentName(p.CType), coopmatComponentName(p.ResultType),
                           p.scope == VK_SCOPE_SUBGROUP_KHR  ? "subgroup" :
                           p.scope == VK_SCOPE_WORKGROUP_KHR ? "workgroup" : "other",
                           p.saturatingAccumulation ? "  saturating (unusable)" : "");
              if (p.scope != VK_SCOPE_SUBGROUP_KHR) continue;
              // The shaders emit OpCooperativeMatrixMulAddKHR *without* the
              // SaturatingAccumulationKHR operand, and that operand is required
              // if and only if the matched property has saturatingAccumulation
              // set (VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060).  A
              // saturating property describes a shape these shaders may not run.
              if (p.saturatingAccumulation) continue;
              cands.push_back({p.MSize, p.NSize, p.KSize, 0,
                               p.AType, p.BType, p.CType, p.ResultType});
            }
          }
        }
      }

      // Rank every tile advertised for one input/accumulator dtype, best
      // first.  We don't assume a shape -- among the advertised tiles prefer
      // a square 16x16 face (fewer, larger MMAs per output element), then the
      // largest volume (M*N*K) to minimize loop overhead.  Whatever K the
      // hardware wants (16 for fp16/bf16, 32 for 8-bit types, ...) flows
      // through to the shader as a specialization constant, and so does the
      // width.
      //
      // Among widths for the same shape, prefer the device's native subgroup
      // size, then the widest available: native is what every device measured
      // so far wants, and falling to a narrower one is what lets a tile run at
      // all when the driver does not offer it at the native width.
      //
      // The first tile is the one that runs.  The rest are kept because a
      // driver can advertise a tile and then refuse to build it -- an Adreno
      // 840 declines int8's 64x64x32 -- and runCoopMatrix then falls back
      // through them in this order.  Equal ranks keep the order advertised.
      auto rankTiles = [&](VkComponentTypeKHR ab, VkComponentTypeKHR acc) {
        auto rank = [&](const coopmat_tile_t &t) {
          bool square16 = (t.M == 16 && t.N == 16);
          bool native   = (t.subgroupSize == dev.info.subgroupSize);
          return std::make_tuple(square16 ? 0 : 1,
                                 -(int64_t)t.M * (int64_t)t.N * (int64_t)t.K,
                                 native ? 0 : 1,
                                 -(int64_t)t.subgroupSize);
        };
        coopmat_tiles_t tiles;
        for (auto &p : cands)
        {
          if (p.a != ab || p.b != ab) continue;
          if (p.c != acc || p.d != acc) continue;
          coopmat_tile_t t{p.M, p.N, p.K, p.width};
          // The same tile twice is one question asked twice.
          bool seen = std::any_of(tiles.begin(), tiles.end(),
                                  [&](const coopmat_tile_t &u) {
                                    return u.M == t.M && u.N == t.N && u.K == t.K &&
                                           u.subgroupSize == t.subgroupSize;
                                  });
          if (!seen) tiles.push_back(t);
        }
        std::stable_sort(tiles.begin(), tiles.end(),
                         [&](const coopmat_tile_t &x, const coopmat_tile_t &y) {
                           return rank(x) < rank(y);
                         });
        return tiles;
      };

      dev.info.coopmatFP32    = rankTiles(VK_COMPONENT_TYPE_FLOAT32_KHR,     VK_COMPONENT_TYPE_FLOAT32_KHR);
      dev.info.coopmatFP16    = rankTiles(VK_COMPONENT_TYPE_FLOAT16_KHR,     VK_COMPONENT_TYPE_FLOAT32_KHR);
      dev.info.coopmatFP16F16 = rankTiles(VK_COMPONENT_TYPE_FLOAT16_KHR,     VK_COMPONENT_TYPE_FLOAT16_KHR);
      dev.info.coopmatBF16    = rankTiles(VK_COMPONENT_TYPE_BFLOAT16_KHR,    VK_COMPONENT_TYPE_FLOAT32_KHR);
      dev.info.coopmatBF16BF16 = rankTiles(VK_COMPONENT_TYPE_BFLOAT16_KHR,   VK_COMPONENT_TYPE_BFLOAT16_KHR);
      dev.info.coopmatFP8E4M3 = rankTiles(VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR);
      dev.info.coopmatFP8E4M3F16 = rankTiles(VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT, VK_COMPONENT_TYPE_FLOAT16_KHR);
      dev.info.coopmatFP8E5M2 = rankTiles(VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT32_KHR);
      dev.info.coopmatFP8E5M2F16 = rankTiles(VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT, VK_COMPONENT_TYPE_FLOAT16_KHR);
      dev.info.coopmatINT8    = rankTiles(VK_COMPONENT_TYPE_SINT8_KHR,       VK_COMPONENT_TYPE_SINT32_KHR);

      logPickedTiles("fp32",    dev.info.coopmatFP32,    dev.info);
      logPickedTiles("fp16",    dev.info.coopmatFP16,    dev.info);
      logPickedTiles("fp16+f16", dev.info.coopmatFP16F16, dev.info);
      logPickedTiles("bf16",    dev.info.coopmatBF16,    dev.info);
      logPickedTiles("bf16+bf16", dev.info.coopmatBF16BF16, dev.info);
      logPickedTiles("fp8e4m3", dev.info.coopmatFP8E4M3, dev.info);
      logPickedTiles("fp8e4m3+f16", dev.info.coopmatFP8E4M3F16, dev.info);
      logPickedTiles("fp8e5m2", dev.info.coopmatFP8E5M2, dev.info);
      logPickedTiles("fp8e5m2+f16", dev.info.coopmatFP8E5M2F16, dev.info);
      logPickedTiles("int8",    dev.info.coopmatINT8,    dev.info);

      XPUPEAK_VLOG("  subgroup: device reports %u, range %u..%u, size control %s\n",
                   dev.info.subgroupSize, dev.info.minSubgroupSize,
                   dev.info.maxSubgroupSize,
                   dev.info.subgroupSizeControl ? "yes" : "no");
    }
#endif

    // Vulkan has no cache-size query at all, so the device-local heap is the
    // only handle on the cache the working set has to outgrow -- and only on a
    // discrete part, where that heap is really the board's own memory.  See
    // benchmark_config_t::forDevice.
    benchmark_config_t cfg = benchmark_config_t::forDevice(
            (dev.info.vkDeviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ? DeviceType::Cpu : DeviceType::Gpu,
            /*lastLevelCacheBytes=*/0,
            (dev.info.vkDeviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? dev.info.heapSize : 0);
    cfg.targetTimeUs = targetTimeUs;
    if (forceIters)
      cfg.kernelLatencyIters = specifiedIters;

    const DeviceDescription desc = vulkanDescribe(physicalDevices[d], static_cast<int>(d));
    auto deviceScope = backendScope.beginDevice(desc);
    currentDeviceScope = &deviceScope;

    // ---- Compute (GFLOPS/TFLOPS + GOPS/TOPS) ---------------------------
    if (auto run = admit(Benchmark::ComputeSP))       runComputeSP(dev, cfg);
#ifdef VK_HAS_COMPUTE_HP_V1
    if (auto run = admit(Benchmark::ComputeHP))       runComputeHP(dev, cfg);
#endif
#ifdef VK_HAS_COMPUTE_DP_V1
    if (auto run = admit(Benchmark::ComputeDP))       runComputeDP(dev, cfg);
#endif
#ifdef VK_HAS_COMPUTE_MP_V1
    if (auto run = admit(Benchmark::ComputeMP))       runComputeMP(dev, cfg);
#endif
#ifdef VK_HAS_COMPUTE_BF16_V1
    if (auto run = admit(Benchmark::ComputeBF16))     runComputeBF16(dev, cfg);
#endif
#ifdef VK_HAS_COMPUTE_INT32_V1
    if (auto run = admit(Benchmark::ComputeInt))        runComputeInt32(dev, cfg);
#endif
#ifdef VK_HAS_COMPUTE_INT8_DP_V1
    if (auto run = admit(Benchmark::ComputeInt8DP))     runComputeInt8DP(dev, cfg);
#endif
#ifdef VK_HAS_ANY_COOPMAT
    if (auto run = admit(Benchmark::MatrixCompute))
        runCoopMatrix(dev, cfg);
#endif
    // ---- Bandwidth (GBPS) ----------------------------------------------
    if (auto run = admit(Benchmark::GlobalBW))        runGlobalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::LocalBW))         runLocalBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::ImageBW))         runImageBandwidth(dev, cfg);
    if (auto run = admit(Benchmark::TransferBW))      runTransferBandwidth(dev, cfg);

    // ---- Latency (us) --------------------------------------------------
    if (auto run = admit(Benchmark::KernelLatency))   runKernelLatency(dev, cfg);

    currentDeviceScope = nullptr;
    // deviceScope auto-closes here
  }

  // backendScope auto-closes here
  return 0;
}

// The listing: --list-devices and the app's catalog.  Spins up a throwaway
// VkInstance just long enough to read physical-device properties, then
// tears it down.
BackendInventory vkPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  vkPeak vk;
  if (!vk.initInstance())
  {
    const VulkanGap gap = vulkanGap(vk.m_instanceResult);
    inv.unavailable(gap.status, gap.reason);
    return inv;  // available stays false
  }

  inv.available = !vk.physicalDevices.empty();
  if (!inv.available)
    inv.unavailable(xpupeak::BackendStatus::NoDevice, "no devices found");

  for (size_t i = 0; i < vk.physicalDevices.size(); i++)
  {
    // The description a run's beginDevice() gets (vulkanDescribe), so a
    // listing shows and links its devices as a run would.
    InventoryDevice dev;
    static_cast<DeviceDescription &>(dev) =
        vulkanDescribe(vk.physicalDevices[i], static_cast<int>(i));
    inv.devices.push_back(std::move(dev));
  }

  return inv;
}

BackendEntry vulkanBackend()
{
  return backendEntry<vkPeak>();
}

#endif // ENABLE_VULKAN
