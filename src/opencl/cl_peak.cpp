#include <opencl/cl_peak.h>
#include <common/hardware_link.h>
#include <common/inventory.h>
#include <common/options.h>
#include <common/common.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

// Kernel strings live in cl_kernels.cpp — see clGetTestKernels().
// Benchmark methods live in separate files:
//   cl_kernels.cpp        compute_test.cpp
//   global_bandwidth.cpp  local_bandwidth.cpp  image_bandwidth.cpp
//   transfer_bandwidth.cpp kernel_latency.cpp
//   cl_common.cpp         cl_utils.cpp

clPeak::clPeak()
{
}

namespace
{

// The context's error callback.  A driver reports a failing command here
// -- NVIDIA's "CL_OUT_OF_RESOURCES error executing CL_COMMAND_NDRANGE_KERNEL
// on ..." -- with more than the status code the call returned, and the run
// log is where that reaches a file.  May arrive on a driver thread; the log
// route is built for it.
void CL_CALLBACK contextNotify(const char *errinfo, const void *, size_t, void *)
{
  if (errinfo)
    xpupeak::logMessage(xpupeak::LogLevel::Error, "opencl", errinfo);
}

// Whether the device takes intel_reqd_sub_group_size(16): the extension, and
// 16 among CL_DEVICE_SUB_GROUP_SIZES_INTEL.  The query is the extension's own,
// so it goes through the C API.
bool offersSubGroup16(const cl::Device &device)
{
  try
  {
    if (device.getInfo<CL_DEVICE_EXTENSIONS>().find("cl_intel_required_subgroup_size") ==
        std::string::npos)
      return false;
  }
  catch (cl::Error &)
  {
    return false;
  }
  const cl_device_info kSubGroupSizesIntel = 0x4108;
  size_t bytes = 0;
  if (clGetDeviceInfo(device(), kSubGroupSizesIntel, 0, nullptr, &bytes) != CL_SUCCESS ||
      bytes == 0)
    return false;
  std::vector<size_t> sizes(bytes / sizeof(size_t));
  if (clGetDeviceInfo(device(), kSubGroupSizesIntel, bytes, sizes.data(), nullptr) !=
      CL_SUCCESS)
    return false;
  return std::find(sizes.begin(), sizes.end(), (size_t)16) != sizes.end();
}

// The identity queries, by value: Apple's framework headers and older
// Khronos ones do not carry every extension's names.
const cl_device_info kDeviceUuidKhr        = 0x106A;   // cl_khr_device_uuid
const cl_device_info kDeviceLuidValidKhr   = 0x106C;
const cl_device_info kDeviceLuidKhr        = 0x106D;
const cl_device_info kDevicePciBusInfoKhr  = 0x410F;   // cl_khr_pci_bus_info
const cl_device_info kComputeCapMajorNv    = 0x4000;   // cl_nv_device_attribute_query
const cl_device_info kComputeCapMinorNv    = 0x4001;
const cl_device_info kPciBusIdNv           = 0x4008;
const cl_device_info kPciSlotIdNv          = 0x4009;   // device << 3 | function
const cl_device_info kPciDomainIdNv        = 0x400A;
const cl_device_info kTopologyAmd          = 0x4037;   // cl_amd_device_attribute_query
#if defined(__APPLE__)
const cl_device_info kRegistryIdApple      = 0x10000030;   // the IOKit registryID
#endif

// Who the device is, as the driver says -- cl_khr_device_uuid's UUID and
// LUID, a PCI address by whichever of the three extensions the driver has,
// on macOS the registry ID Metal reports for the same GPU -- and what it
// says of the hardware (include/common/hardware_link.h).  A CPU device
// (PoCL, Intel's CPU runtime) is the host CPU.
void openclIdentify(const cl::Device &device, const device_info_t &info, logger::Identity &id,
                    HardwareFacts &facts)
{
  const cl_device_id d = device();
  std::string ext;
  try
  {
    ext = device.getInfo<CL_DEVICE_EXTENSIONS>();
  }
  catch (cl::Error &)
  {
  }
  auto has = [&](const char *e) { return ext.find(e) != std::string::npos; };
  id.host = info.deviceType == DeviceType::Cpu;

  cl_uint vendor = 0;
  if (clGetDeviceInfo(d, CL_DEVICE_VENDOR_ID, sizeof(vendor), &vendor, nullptr) == CL_SUCCESS)
    facts.vendorId = xpupeak::pciIdText(vendor);
  try
  {
    facts.vendorName = device.getInfo<CL_DEVICE_VENDOR>();
    trimString(facts.vendorName);
  }
  catch (cl::Error &)
  {
  }

  if (has("cl_khr_device_uuid"))
  {
    cl_uchar uuid[16] = {0};
    if (clGetDeviceInfo(d, kDeviceUuidKhr, sizeof(uuid), uuid, nullptr) == CL_SUCCESS)
      id.uuid = xpupeak::uuidText(uuid);
    cl_bool luidValid = CL_FALSE;
    cl_uchar luid[8] = {0};
    if (clGetDeviceInfo(d, kDeviceLuidValidKhr, sizeof(luidValid), &luidValid, nullptr) == CL_SUCCESS &&
        luidValid && clGetDeviceInfo(d, kDeviceLuidKhr, sizeof(luid), luid, nullptr) == CL_SUCCESS)
      id.luid = xpupeak::luidText(luid);
  }
  if (has("cl_khr_pci_bus_info"))
  {
    struct { cl_uint domain, bus, device, function; } pci = {};
    if (clGetDeviceInfo(d, kDevicePciBusInfoKhr, sizeof(pci), &pci, nullptr) == CL_SUCCESS)
      id.pciBus = xpupeak::pciBusText(pci.domain, pci.bus, pci.device, pci.function);
  }
  if (id.pciBus.empty() && has("cl_nv_device_attribute_query"))
  {
    cl_uint bus = 0, slot = 0, domain = 0;
    if (clGetDeviceInfo(d, kPciBusIdNv, sizeof(bus), &bus, nullptr) == CL_SUCCESS &&
        clGetDeviceInfo(d, kPciSlotIdNv, sizeof(slot), &slot, nullptr) == CL_SUCCESS)
    {
      // An older driver has no domain query: domain 0, where nearly every GPU is.
      if (clGetDeviceInfo(d, kPciDomainIdNv, sizeof(domain), &domain, nullptr) != CL_SUCCESS)
        domain = 0;
      id.pciBus = xpupeak::pciBusText(domain, bus, slot >> 3, slot & 7);
    }
  }
  if (id.pciBus.empty() && has("cl_amd_device_attribute_query"))
  {
    union { struct { cl_uint type; cl_uint data[5]; } raw;
            struct { cl_uint type; cl_char unused[17]; cl_char bus, device, function; } pcie; } topo = {};
    if (clGetDeviceInfo(d, kTopologyAmd, sizeof(topo), &topo, nullptr) == CL_SUCCESS &&
        topo.raw.type == 1)   // CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD
      id.pciBus = xpupeak::pciBusText(0, (unsigned char)topo.pcie.bus,
                                      (unsigned char)topo.pcie.device,
                                      (unsigned char)topo.pcie.function);
  }
#if defined(__APPLE__)
  {
    cl_ulong reg = 0;
    if (clGetDeviceInfo(d, kRegistryIdApple, sizeof(reg), &reg, nullptr) == CL_SUCCESS)
      id.registryId = xpupeak::registryText(reg);
  }
#endif

  if (has("cl_nv_device_attribute_query"))
  {
    cl_uint major = 0, minor = 0;
    if (clGetDeviceInfo(d, kComputeCapMajorNv, sizeof(major), &major, nullptr) == CL_SUCCESS &&
        clGetDeviceInfo(d, kComputeCapMinorNv, sizeof(minor), &minor, nullptr) == CL_SUCCESS && major)
      facts.arch = "sm_" + std::to_string(major) + std::to_string(minor);
  }
  if (info.deviceType == DeviceType::Gpu)
  {
    cl_bool unified = CL_FALSE;
    if (clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr) ==
        CL_SUCCESS)
      facts.integrated = unified ? 1 : 0;
  }
  if (info.numCUs)
  {
    facts.computeUnits = info.numCUs;
    facts.computeUnit  = xpupeak::computeUnitName(facts, info.deviceType);
  }
  facts.clockMhz = info.maxClockFreq;
#if defined(__APPLE__)
  // Apple's OpenCL answers 1000 MHz for its own GPU, a placeholder: the M1
  // Pro's runs at about 1.3 GHz.  No clock rather than a wrong one, which
  // would otherwise become the processor's, since no other backend gives one.
  if (info.deviceType == DeviceType::Gpu && facts.vendorName == "Apple")
    facts.clockMhz = 0;
#endif
  if (facts.integrated == 0)
    facts.memoryBytes = info.maxGlobalSize;   // a discrete part's own
}

// The OpenCL version the device supports, from CL_DEVICE_VERSION, which the
// spec fixes as "OpenCL <major>.<minor> <vendor-specific information>":
// "3.0" of "OpenCL 3.0 CUDA".  Empty for a string that is not in that form.
std::string openclApiVersion(const cl::Device &device)
{
  std::string v;
  try
  {
    v = device.getInfo<CL_DEVICE_VERSION>();
  }
  catch (cl::Error &)
  {
    return {};
  }
  const std::string prefix = "OpenCL ";
  if (v.compare(0, prefix.size(), prefix) != 0)
    return {};
  const size_t end = prefix.size();
  auto digits = [&](size_t from) {
    size_t i = from;
    while (i < v.size() && v[i] >= '0' && v[i] <= '9')
      i++;
    return i;
  };
  const size_t major = digits(end);
  if (major == end || major >= v.size() || v[major] != '.')
    return {};
  const size_t minor = digits(major + 1);
  if (minor == major + 1)
    return {};
  return v.substr(end, minor - end);
}

// One device, as both the listing and the run describe it (include/common/
// AGENTS.md § What a backend describes at beginDevice()): who it is and its
// facts (openclIdentify), its platform as identity of its own, the OpenCL
// version and the driver's as its software, and the largest allocation --
// what bounds the bandwidth tests' buffers -- as its one extra.  The compute
// units and clock are the processor's facts.
DeviceDescription openclDescribe(const cl::Device &device, const device_info_t &info,
                                 const std::string &platformName, int platformIndex, int index)
{
  DeviceDescription desc;
  desc.name                = info.deviceName;
  desc.platform            = platformName;
  desc.platformIndex       = platformIndex;
  desc.index               = index;
  desc.type                = info.deviceType;
  desc.software.apiVersion = openclApiVersion(device);
  desc.software.driver     = info.driverVersion;
  if (info.maxAllocSize)
    desc.properties.push_back(
        {"Largest allocation", std::to_string(info.maxAllocSize / (1024 * 1024)) + " MB"});
  openclIdentify(device, info, desc.identity, desc.facts);
  return desc;
}

} // namespace

int clPeak::runAll()
{
  auto backendScope = log->beginBackend("OpenCL");
  try
  {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);

    // Devices are numbered consecutively across platforms -- the index
    // --devices takes, --list-devices prints and the document records -- so
    // OpenCL selects like every other backend.  The platform is still part
    // of the device's identity in the output; it is just not a selector.
    int deviceIndex = 0;

    for (size_t p = 0; p < platforms.size(); p++)
    {
      if (xpupeak::cancelRequested())
        break;

      std::string platformName = platforms[p].getInfo<CL_PLATFORM_NAME>();
      trimString(platformName);

      cl_context_properties cps[3] = {
          CL_CONTEXT_PLATFORM,
          (cl_context_properties)(platforms[p])(),
          0};

      cl::Context ctx;
      std::vector<cl::Device> devices;
      try
      {
        ctx = cl::Context(CL_DEVICE_TYPE_ALL, cps, contextNotify);
        devices = ctx.getInfo<CL_CONTEXT_DEVICES>();
      }
      catch (cl::Error &error)
      {
        log->note("  Platform \"" + platformName + "\": " + error.what() + " (" + std::to_string(error.err()) + ") — no devices, skipping\n");
        continue;
      }

      for (size_t d = 0; d < devices.size(); d++, deviceIndex++)
      {
        if (xpupeak::cancelRequested())
          break;
        if (!isDeviceSelected(deviceIndex))
          continue;

        device_info_t devInfo = getDeviceInfo(devices[d]);
        benchmark_config_t cfg = benchmark_config_t::forDevice(devInfo.deviceType, devInfo.globalMemCacheSize);
        cfg.targetTimeUs = targetTimeUs;
        if (forceIters)
          cfg.kernelLatencyIters = specifiedIters;

        const DeviceDescription desc = openclDescribe(devices[d], devInfo, platformName,
                                                      static_cast<int>(p), deviceIndex);
        auto deviceScope = backendScope.beginDevice(desc);
        currentDeviceScope = &deviceScope;

        // Every program the selected tests run, one per test (clGetTestKernels)
        // and built side by side.  On a cold driver cache the compile is most
        // of a device's setup -- an Arc A380 spent ~45 s on the compute
        // families as one program -- and a compiler works through one program
        // at a time, so separate programs on separate threads put the CPU's
        // cores on it.  Separate programs are also what NVIDIA's OpenCL needs:
        // the local-bandwidth kernels' __local arguments and the image kernels'
        // image2d_t reserve module-level resources that compress the register
        // budget of every other kernel in the same program, triggering
        // CL_OUT_OF_RESOURCES on the v16 kernels.
        struct ProgramBuild
        {
          Benchmark which;
          const char *label;
          std::string options;
          bool quiet;          // a failure is the test's "did not build", not an error
          cl::Program program;
          std::string error;   // what failed, and the compiler's log; empty: built
        };
        std::vector<ProgramBuild> builds;
        auto want = [&](Benchmark which, const char *label, bool wanted,
                        const std::string &options, bool quiet = false)
        {
          if (wanted)
            builds.push_back({which, label, options, quiet, cl::Program(), std::string()});
        };
        // On a device that offers sub-group 16, the float families' affine
        // chain a second time pinned to it (kernels/mad_chain.cl).
        const std::string floatOptions =
            std::string(BUILD_OPTIONS) +
            (offersSubGroup16(devices[d]) ? " -DXPUPEAK_ALT_SG16 " : "");
        // The int8 dot builtins hang off OpenCL C 3.0 feature macros, which a
        // compiler left at its default 1.2 never defines.  Its four-accumulator
        // cycle races pinned to sub-group 16 too, like the float families'
        // affine chain (kernels/compute_int8_dp_kernels.cl).
        const std::string int8Options =
            std::string(BUILD_OPTIONS) +
            (devInfo.int8DotProductPackedSupported ? " -DUSE_PACKED_DOT " : "") +
            (devInfo.openclC30 ? " -cl-std=CL3.0 " : "") +
            (offersSubGroup16(devices[d]) ? " -DXPUPEAK_ALT_SG16 " : "");
        want(Benchmark::ComputeSP, "Single-precision compute",
             isAllowed(Benchmark::ComputeSP), floatOptions);
        want(Benchmark::ComputeHP, "Half-precision compute",
             devInfo.halfSupported && isAllowed(Benchmark::ComputeHP), floatOptions);
        want(Benchmark::ComputeDP, "Double-precision compute",
             devInfo.doubleSupported && isAllowed(Benchmark::ComputeDP), floatOptions);
        want(Benchmark::ComputeMP, "Mixed-precision compute",
             devInfo.halfSupported && isAllowed(Benchmark::ComputeMP), floatOptions);
        want(Benchmark::ComputeInt, "Integer compute",
             isAllowed(Benchmark::ComputeInt), BUILD_OPTIONS);
        want(Benchmark::ComputeIntFast, "Integer compute Fast 24bit",
             isAllowed(Benchmark::ComputeIntFast), BUILD_OPTIONS);
        want(Benchmark::ComputeChar, "Integer char (8bit) compute",
             isAllowed(Benchmark::ComputeChar), BUILD_OPTIONS);
        want(Benchmark::ComputeShort, "Integer short (16bit) compute",
             isAllowed(Benchmark::ComputeShort), BUILD_OPTIONS);
        want(Benchmark::ComputeInt8DP, "INT8 dot-product compute",
             (devInfo.int8DotProductSupported || devInfo.int8DotProductPackedSupported) &&
                 isAllowed(Benchmark::ComputeInt8DP),
             int8Options, true);
        want(Benchmark::GlobalBW, "Global memory bandwidth",
             isAllowed(Benchmark::GlobalBW), BUILD_OPTIONS);
        want(Benchmark::LocalBW, "Local memory bandwidth",
             isAllowed(Benchmark::LocalBW), BUILD_OPTIONS, true);
        want(Benchmark::ImageBW, "Image memory bandwidth",
             devInfo.imageSupported && isAllowed(Benchmark::ImageBW), BUILD_OPTIONS, true);
        want(Benchmark::KernelLatency, "Kernel launch latency",
             isAllowed(Benchmark::KernelLatency), BUILD_OPTIONS);

        {
          std::atomic<size_t> next(0);
          auto work = [&]()
          {
            for (size_t i = next++; i < builds.size(); i = next++)
            {
              ProgramBuild &b = builds[i];
              try
              {
                cl::Program::Sources source(1, clGetTestKernels(b.which));
                b.program = cl::Program(ctx, source);
                std::vector<cl::Device> dev = {devices[d]};
                b.program.build(dev, b.options.c_str());
              }
              catch (cl::Error &error)
              {
                b.error = std::string(error.what()) + " " + std::to_string(error.err());
                try
                {
                  b.error += ":\n" + b.program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(devices[d]);
                }
                catch (cl::Error &)
                {
                }
                b.program = cl::Program();
              }
              catch (std::exception &e)
              {
                b.error = e.what();
                b.program = cl::Program();
              }
            }
          };
          // Up to eight compiles at once: past that the gain is small and a
          // compiler's working set is not.
          size_t threads = std::min<size_t>(builds.size(), 8);
          threads = std::min<size_t>(threads, std::max(1u, std::thread::hardware_concurrency()));
          std::vector<std::thread> pool;
          for (size_t t = 1; t < threads; t++)
            pool.emplace_back(work);
          work();
          for (std::thread &t : pool)
            t.join();
        }

        auto programFor = [&](Benchmark which) -> ProgramBuild *
        {
          for (ProgramBuild &b : builds)
            if (b.which == which)
              return &b;
          return nullptr;
        };
        for (const ProgramBuild &b : builds)
        {
          if (b.error.empty())
            continue;
          // A compute family or the bandwidth kernels failing is the compiler
          // refusing what the device claims to run, and only its log says why
          // -- so that is an error on the run log, not a --verbose extra, and
          // a file from a machine nobody can reach still explains the rows.
          if (b.quiet)
            XPUPEAK_VLOG("  %s kernel build failed, test skipped: %s\n", b.label,
                         b.error.c_str());
          else
            XPUPEAK_LOG(Error, "OpenCL: %s program build failed on %s (%s)", b.label,
                        devInfo.deviceName.c_str(), b.error.c_str());
        }
        cl::Program none;
        auto prog = [&](Benchmark which) -> cl::Program &
        {
          ProgramBuild *b = programFor(which);
          return b ? b->program : none;
        };
        auto buildError = [&](Benchmark which) -> std::string
        {
          ProgramBuild *b = programFor(which);
          return b && !b->quiet && !b->error.empty()
                     ? "the OpenCL compiler did not build this test's program -- "
                       "its log is on the run log"
                     : std::string();
        };

        cl_command_queue_properties supportedQueueProps = devices[d].getInfo<CL_DEVICE_QUEUE_PROPERTIES>();
        bool supportsProfilingQueue = (supportedQueueProps & CL_QUEUE_PROFILING_ENABLE) != 0;

        cl_command_queue_properties queueCreateProps = supportsProfilingQueue ? CL_QUEUE_PROFILING_ENABLE : 0;
        cl::CommandQueue queue = cl::CommandQueue(ctx, devices[d], queueCreateProps);

        // ---- Compute (GFLOPS/TFLOPS + GOPS/TOPS) ---------------------------
        // Each family's data type rides on its test; its accumulator is the
        // family's own (vocabulary.h), so none says one.  Note "int8" below
        // is an 8-wide int32 vector -- the dims, not the labels, say which.
        using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;
        runComputeTest(queue, prog(Benchmark::ComputeSP),
                       buildError(Benchmark::ComputeSP),
                       devInfo, cfg, Benchmark::ComputeSP,
                       "Single-precision compute", "single_precision_compute",
                       "compute_sp", "float", "flops",
                       "Peak fp32 arithmetic rate of the device's ALUs, with no memory "
                       "traffic.", {{Dim::Dtype, DType::Fp32}},
                       COMPUTE_FP_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_float));

        runComputeTest(queue, prog(Benchmark::ComputeHP),
                       buildError(Benchmark::ComputeHP),
                       devInfo, cfg, Benchmark::ComputeHP,
                       "Half-precision compute", "half_precision_compute",
                       "compute_hp", "half", "flops",
                       "Peak fp16 arithmetic rate, with fp16 inputs and accumulator.",
                       {{Dim::Dtype, DType::Fp16}},
                       COMPUTE_FP_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_half));

        runComputeTest(queue, prog(Benchmark::ComputeDP),
                       buildError(Benchmark::ComputeDP),
                       devInfo, cfg, Benchmark::ComputeDP,
                       "Double-precision compute", "double_precision_compute",
                       "compute_dp", "double", "flops",
                       "Peak fp64 arithmetic rate.", {{Dim::Dtype, DType::Fp64}},
                       COMPUTE_FP_WORK_PER_WI, cfg.computeDPWgsPerCU, sizeof(cl_double));

        // fp16 inputs into fp32: the family's own accumulator.
        runComputeTest(queue, prog(Benchmark::ComputeMP),
                       buildError(Benchmark::ComputeMP),
                       devInfo, cfg, Benchmark::ComputeMP,
                       "Mixed-precision compute fp16xfp16+fp32", "mixed_precision_compute",
                       "compute_mp", "mp", "flops",
                       "Peak rate of fp16 multiplies accumulated in fp32, "
                       "without the matrix engine.", {{Dim::Dtype, DType::Fp16}},
                       COMPUTE_FP_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_float));

        runComputeTest(queue, prog(Benchmark::ComputeInt),
                       buildError(Benchmark::ComputeInt),
                       devInfo, cfg, Benchmark::ComputeInt,
                       "Integer compute", "integer_compute",
                       "compute_integer", "int", "ops",
                       "Peak 32-bit integer arithmetic rate.", {{Dim::Dtype, DType::Int32}},
                       COMPUTE_INT_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_int));

        // mad24 multiplies the low 24 bits of 32-bit operands.
        runComputeTest(queue, prog(Benchmark::ComputeIntFast),
                       buildError(Benchmark::ComputeIntFast),
                       devInfo, cfg, Benchmark::ComputeIntFast,
                       "Integer compute Fast 24bit", "integer_compute_fast",
                       "compute_intfast", "int", "ops",
                       "Peak rate of mad24, the integer multiply-add on 24-bit "
                       "operands.", {{Dim::Dtype, DType::Int24}},
                       COMPUTE_INT_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_int));

        runComputeTest(queue, prog(Benchmark::ComputeChar),
                       buildError(Benchmark::ComputeChar),
                       devInfo, cfg, Benchmark::ComputeChar,
                       "Integer char (8bit) compute", "integer_compute_char",
                       "compute_char", "char", "ops",
                       "Peak 8-bit integer arithmetic rate.", {{Dim::Dtype, DType::Int8}},
                       COMPUTE_INT_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_char));

        runComputeTest(queue, prog(Benchmark::ComputeShort),
                       buildError(Benchmark::ComputeShort),
                       devInfo, cfg, Benchmark::ComputeShort,
                       "Integer short (16bit) compute", "integer_compute_short",
                       "compute_short", "short", "ops",
                       "Peak 16-bit integer arithmetic rate.", {{Dim::Dtype, DType::Int16}},
                       COMPUTE_INT_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_short));

        // int8 inputs into an int32 accumulator: the family's usual.
        runComputeTest(queue, prog(Benchmark::ComputeInt8DP),
                       buildError(Benchmark::ComputeInt8DP),
                       devInfo, cfg, Benchmark::ComputeInt8DP,
                       "INT8 dot-product compute", "integer_compute_int8_dp",
                       "compute_int8_dp", "int8_dp", "ops",
                       "Peak rate of the 4-way int8 dot-product instruction, "
                       "without the matrix engine.", {{Dim::Dtype, DType::Int8}},
                       COMPUTE_INT8_DP_WORK_PER_WI, cfg.computeWgsPerCU, sizeof(cl_int));

        // ---- Phase 3: bandwidth ----------------------------------------
        runGlobalBandwidthTest(queue, prog(Benchmark::GlobalBW), devInfo, cfg);
        runLocalBandwidthTest(queue, prog(Benchmark::LocalBW), devInfo, cfg);
        runImageBandwidthTest(queue, prog(Benchmark::ImageBW), devInfo, cfg);
        runTransferBandwidthTest(queue, none, devInfo, cfg);

        // ---- Phase 4: latency ------------------------------------------
        if (supportsProfilingQueue)
          runKernelLatency(queue, prog(Benchmark::KernelLatency), devInfo, cfg);
        else if (auto run = admit(Benchmark::KernelLatency))
        {
          logger::TestSpec spec = {
            "kernel_launch_latency", "Kernel launch latency", "s", Category::Unknown,
            "Time to launch an empty kernel, the fixed cost every dispatch pays."};
          spec.revision = 2; // runKernelLatency's (kernel_latency.cpp says why)
          auto test = deviceScope.beginTest(spec);
          // One skip each, not skipAll: `op` is what tells the two apart,
          // and a skipped reading still says which measurement is missing.
          test.skip("dispatch", ResultStatus::Unsupported, "No profiling queue support",
                    "Host submit to kernel start, one way.",
                    {{Dim::Op, dim::Op::Dispatch}});
          test.skip("roundtrip", ResultStatus::Unsupported, "No profiling queue support",
                    "Host submit to completion seen by the host.",
                    {{Dim::Op, dim::Op::Roundtrip}});
        }

        currentDeviceScope = nullptr;
      }
    }
  }
  catch (cl::Error &error)
  {
    std::stringstream ss;
    ss << error.what() << " (" << error.err() << ")";
    log->note(ss.str() + "\n");

    // skip error for no platform
    if (error.err() == CL_INVALID_VALUE || error.err() == CL_PLATFORM_NOT_FOUND_KHR)
    {
      log->note("no platforms found\n");
    }
    else
    {
      return -1;
    }
  }

  return 0;
}

void clPeak::clampToKernelWG(const cl::Device &dev, cl::Kernel &kernel,
                             cl::NDRange &globalSize, cl::NDRange &localSize)
{
  // Driver picks the local size -- nothing to clamp.
  if (localSize.dimensions() == 0)
    return;

  size_t kernelWG = kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(dev);
  if (kernelWG == 0)
    return;

  const size_t *l = static_cast<const size_t *>(localSize);
  if (l[0] <= kernelWG)
    return; // requested local size already fits this kernel

  const size_t *g = static_cast<const size_t *>(globalSize);
  size_t local = kernelWG;
  size_t global = (g[0] / local) * local;
  if (global == 0)
    global = local;

  globalSize = cl::NDRange(global);
  localSize  = cl::NDRange(local);
}

uint64_t clPeak::ndRangeTotal(const cl::NDRange &range)
{
  const size_t *s = static_cast<const size_t *>(range);
  cl_uint dims = range.dimensions();
  uint64_t total = dims ? 1 : 0;
  for (cl_uint i = 0; i < dims; i++)
    total *= (uint64_t)s[i];
  return total;
}

float clPeak::run_kernel(cl::CommandQueue &queue, cl::Kernel &kernel,
                         cl::NDRange &globalSize, cl::NDRange &localSize,
                         unsigned int targetTimeUsLocal, unsigned int forcedIters)
{
  // Keep every launch within the kernel's own work-group limit.
  cl::Device dev = queue.getInfo<CL_QUEUE_DEVICE>();
  clampToKernelWG(dev, kernel, globalSize, localSize);

  // Time `n` dispatches batched into one submit; returns total time in us.
  // Used for both the calibration probe and the real timed run so the timing
  // methodology matches in both phases.
  auto runBatch = [&](unsigned int n) -> float {
    auto t1 = std::chrono::high_resolution_clock::now();
    for (unsigned int i = 0; i < n; i++)
      queue.enqueueNDRangeKernel(kernel, cl::NullRange, globalSize, localSize);
    queue.finish();
    auto t2 = std::chrono::high_resolution_clock::now();
    return (float)std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
  };

  // Phase 1: untimed warmup (cache + clock ramp). Keep each warmup as its own
  // completed submission so slow kernels do not get batched before calibration.
  for (unsigned int w = 0; w < warmupCount; w++)
  {
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, globalSize, localSize);
    queue.finish();
  }

  // Phase 2: timed calibration probe. Keep this to one dispatch so warmupCount
  // does not force a multi-dispatch submit on slow kernels.
  unsigned int probeIters = 1;
  float probeUs = runBatch(probeIters);
  double per_iter_us = (double)probeUs / (double)probeIters;

  // Phase 3: real timed run with calibrated iter count.
  unsigned int iters = pickIters(per_iter_us, targetTimeUsLocal, forcedIters);
  float timed = runBatch(iters);
  return (timed / static_cast<float>(iters));
}

BackendInventory clPeak::enumerate()
{
  BackendInventory inv;
  inv.id = kBackend;

  try
  {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    inv.available = !platforms.empty();
    if (!inv.available)
      inv.unavailableReason = "no platforms found";

    int deviceIndex = 0;  // consecutive across platforms, as runAll numbers them
    for (size_t p = 0; p < platforms.size(); p++)
    {
      std::string platName = platforms[p].getInfo<CL_PLATFORM_NAME>();
      trimString(platName);

      try
      {
        cl_context_properties cps[3] = {
            CL_CONTEXT_PLATFORM,
            (cl_context_properties)(platforms[p])(),
            0};
        cl::Context ctx(CL_DEVICE_TYPE_ALL, cps);
        std::vector<cl::Device> devices = ctx.getInfo<CL_CONTEXT_DEVICES>();

        for (size_t d = 0; d < devices.size(); d++)
        {
          device_info_t info = getDeviceInfo(devices[d]);
          // The description a run's beginDevice() gets (openclDescribe), so a
          // listing shows and links its devices as a run would.
          InventoryDevice dev;
          static_cast<DeviceDescription &>(dev) =
              openclDescribe(devices[d], info, platName, static_cast<int>(p), deviceIndex++);
          inv.devices.push_back(std::move(dev));
        }
      }
      catch (cl::Error &)
      {
        // No usable devices on this platform: it lists none.
      }
    }
  }
  catch (cl::Error &error)
  {
    inv.available = false;
    inv.unavailableReason = std::string("no platforms found (") + error.what() +
                            " " + std::to_string(error.err()) + ")";
    inv.devices.clear();
  }

  return inv;
}
