#ifdef ENABLE_METAL

#include "mtl_internal.h"

#include <common/hardware_link.h>

// The newest Metal the device supports, by its MTLGPUFamilyMetal<N> family:
// "4", "3", or "" on an OS that knows neither.  The families go by their
// raw values (MTLGPUFamilyMetal3 = 5001, MTLGPUFamilyMetal4 = 5002) rather
// than their names, so the build needs no SDK that declares them: no SDK
// version macro says it does (iOS 26.x SDKs define __IPHONE_26_0 yet leave
// MTLGPUFamilyMetal4 out), and the @available check is what keeps an older OS
// from being asked.
static std::string metalApiVersion(id<MTLDevice> device)
{
    if (@available(macOS 26.0, iOS 26.0, *))
        if ([device supportsFamily:(MTLGPUFamily)5002])
            return "4";
    if (@available(macOS 13.0, iOS 16.0, *))
        if ([device supportsFamily:(MTLGPUFamily)5001])
            return "3";
    return "";
}

// GB (of 2^30 bytes) to one decimal, MB below one GB, as the presenter
// writes a memory (docs/format-v4.md, Showing a device).
static std::string memoryText(uint64_t bytes)
{
    const uint64_t gb = 1ull << 30, mb = 1ull << 20;
    if (bytes >= gb)
    {
        const uint64_t tenths = (bytes * 10 + gb / 2) / gb;
        return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GB";
    }
    return std::to_string((bytes + mb / 2) / mb) + " MB";
}

// The device, described once for the listing and the run
// (include/common/AGENTS.md, What a backend describes at beginDevice()), from
// what its init read (`info`).
static DeviceDescription metalDescribe(int index, id<MTLDevice> device,
                                       const mtl_device_info_t &info)
{
    DeviceDescription desc;
    desc.name  = info.deviceName;
    desc.index = index;
    desc.type  = info.deviceType;

    // Who it is -- its registry ID, which Core ML's GPU device and Apple's
    // OpenCL report for the same GPU -- and what Metal says of it
    // (include/common/hardware_link.h).
    desc.identity.registryId = xpupeak::registryText(device.registryID);
    if (info.appleFamily > 0)
    {
        // Apple's own GPU, under Apple's PCI vendor id: MoltenVK reports the
        // same GPU with it.
        desc.facts.vendorId = xpupeak::pciIdText(0x106b);
        desc.facts.arch     = "Apple" + std::to_string(info.appleFamily);
    }
    if (info.gpuCoreCount > 0)
    {
        desc.facts.computeUnits = info.gpuCoreCount;
        desc.facts.computeUnit  = "core";
    }
    desc.facts.integrated = device.hasUnifiedMemory ? 1 : 0;

    // The Metal it is reached at.  No driver: the OS is Metal's, and
    // `system.os` holds its release.
    desc.software.apiVersion = metalApiVersion(device);

    // What only Metal has, and what caps the GEMM sizes (mtl_blas.mm).
    if (info.recommendedMaxWorkingSetSize)
        desc.properties.push_back({"Working set", memoryText(info.recommendedMaxWorkingSetSize)});
    return desc;
}

// ---------------------------------------------------------------------------
// MetalPeak
// ---------------------------------------------------------------------------

MetalPeak::MetalPeak()
  : impl(nullptr)
{
}

MetalPeak::~MetalPeak() { delete impl; impl = nullptr; }

// ---------------------------------------------------------------------------
// Benchmark methods live in separate files:
//   mtl_device.mm          compute_kernel.mm     mtl_utils.mm
//   compute_float.mm       compute_int.mm        simdgroup.mm
//   mtl_blas.mm            global_bandwidth.mm   local_bandwidth.mm
//   image_bandwidth.mm     kernel_latency.mm
// ---------------------------------------------------------------------------

int MetalPeak::runAll()
{
    impl = new MetalPeakImpl();
    impl->allDevices = copyXpuPeakMetalDevices();
    if (impl->allDevices.count == 0)
    {
        log->note("Metal: no devices found\n");
        return 0;
    }

    auto backendScope = log->beginBackend("Metal");

    for (NSUInteger d = 0; d < impl->allDevices.count; d++)
    {
        if (xpupeak::cancelRequested())
            break;
        if (!isDeviceSelected(static_cast<int>(d)))
            continue;

        MetalDevice dev;
        if (!dev.init((int)d))
        {
            log->note("Metal: failed to init device " + std::to_string(d) + "\n");
            continue;
        }
#if !TARGET_OS_IPHONE
        if (!dev.info.isAppleSilicon)
        {
            log->note("Metal: skipping " + dev.info.deviceName +
                      " -- requires Apple silicon (M1 or newer)\n");
            continue;
        }
#endif

        benchmark_config_t cfg = benchmark_config_t::forDevice(DeviceType::Gpu);
        cfg.targetTimeUs = targetTimeUs;
        if (forceIters)
            cfg.kernelLatencyIters = specifiedIters;

        const DeviceDescription desc =
            metalDescribe(static_cast<int>(d), impl->allDevices[d], dev.info);
        auto deviceScope = backendScope.beginDevice(desc);
        currentDeviceScope = &deviceScope;

        // ---- Compute (GFLOPS/TFLOPS + GOPS/TOPS) ---------------------------
        if (auto run = admit(Benchmark::ComputeSP))         runComputeSP(dev, cfg);
        if (auto run = admit(Benchmark::ComputeHP))         runComputeHP(dev, cfg);
        if (auto run = admit(Benchmark::ComputeMP))         runComputeMP(dev, cfg);
        if (auto run = admit(Benchmark::MatrixCompute))     runSimdgroupMatrix(dev, cfg);
        if (auto run = admit(Benchmark::Gemm))              runMpsGemm(dev, cfg);
        if (auto run = admit(Benchmark::Attention))         runMpsAttention(dev, cfg);

        // ---- Phase 2: bandwidth (GBPS) -----------------------------------
        if (auto run = admit(Benchmark::GlobalBW))          runGlobalBandwidth(dev, cfg);
        if (auto run = admit(Benchmark::LocalBW))           runLocalBandwidth(dev, cfg);
        if (auto run = admit(Benchmark::ImageBW))           runImageBandwidth(dev, cfg);
        if (auto run = admit(Benchmark::TextureSample))     runTextureSampleRate(dev, cfg);

        // ---- Phase 4: latency (us) ---------------------------------------
        if (auto run = admit(Benchmark::KernelLatency))     runKernelLatency(dev, cfg);

        currentDeviceScope = nullptr;
    }

    return 0;
}

// The listing: --list-devices and the app's catalog.  Finds the devices as
// runAll() does and describes each as its run would.
BackendInventory MetalPeak::enumerate()
{
    BackendInventory inv;
    inv.id = kBackend;

    NSArray<id<MTLDevice>> *devs = copyXpuPeakMetalDevices();
    if (devs.count == 0)
    {
        inv.unavailableReason = "no devices found";
        return inv;
    }

    inv.available = true;
    for (NSUInteger i = 0; i < devs.count; i++)
    {
        // The device as a run's beginDevice() describes it (metalDescribe),
        // from the same init, so a listing reads and links like a run.
        InventoryDevice dev;
        MetalDevice probe;
        if (probe.init(static_cast<int>(i)))
        {
            static_cast<DeviceDescription &>(dev) =
                metalDescribe(static_cast<int>(i), devs[i], probe.info);
        }
        else
        {
            dev.index = static_cast<int>(i);
            dev.name  = [devs[i].name UTF8String];
        }
        inv.devices.push_back(std::move(dev));
    }

    return inv;
}

#endif // ENABLE_METAL
