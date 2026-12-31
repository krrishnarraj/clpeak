#include <common/hardware_link.h>
#include <common/host_info.h>
#include <common/host_cpu.h>
#include <common/host_gpus.h>
#include <common/path_scrub.h>
#include <common/host_memory.h>
#include <common/run_compare.h>
#include <iostream>
#include <utility>

using namespace xpupeak;

#define CHECK(expr) do { if (!(expr)) { std::cerr << #expr << " failed\n"; return 1; } } while (false)

// One backend's device, and the families it measured.
using Measured = std::pair<std::string, std::vector<std::string>>;

// A phone's run with its GPU listed as `gpus` processors, each holding the
// devices named for it.
static RunDocument phoneRun(const std::vector<std::vector<Measured>> &gpus)
{
    RunDocument doc;
    doc.meta.system.socModel = "SM8650";
    PackageInfo pkg;
    pkg.id = "pkg0";
    pkg.kind = "soc";
    pkg.vendor = "qualcomm";
    doc.packages.push_back(pkg);
    for (const auto &devices : gpus)
    {
        ProcessorInfo gpu;
        gpu.id = "gpu" + std::to_string(doc.processors.size());
        gpu.kind = "gpu";
        gpu.package = "pkg0";
        doc.processors.push_back(gpu);
        for (const auto &[backend, families] : devices)
        {
            DeviceResult d;
            d.backend = backend;
            d.deviceIndex = static_cast<int>(doc.processors.size()) - 1;
            d.type = DeviceType::Gpu;
            d.processor = gpu.id;
            for (const std::string &family : families)
            {
                TestResult t;
                t.id = t.benchmark = family;
                t.quantity = Quantity::Flops;
                MetricResult m;
                m.id = "value";
                m.value = 1e9f;
                m.status = ResultStatus::Ok;
                t.metrics.push_back(m);
                d.tests.push_back(t);
            }
            doc.devices.push_back(d);
        }
    }
    return doc;
}

static std::string pairsOf(const RunDocument &a, const RunDocument &b)
{
    const CompareRun runA(a), runB(b);
    std::string out;
    for (const ProcessorPair &p : pairProcessors(runA, runB)) out += p.a->id + "-" + p.b->id + " ";
    return out;
}

// An SMBIOS table of one system array and the modules in it, as SMBIOS 3.3
// writes them: sizes in GiB, the two parts in bytes with all ones for unknown.
struct Dimm {
    unsigned      type, gib;
    std::uint64_t nonVolatile, isVolatile;
};

static std::vector<unsigned char> tableOf(const std::vector<Dimm> &dimms)
{
    std::vector<unsigned char> table = {16, 15, 1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
                                        static_cast<unsigned char>(dimms.size()), 0, 0, 0};
    for (const Dimm &d : dimms)
    {
        std::vector<unsigned char> s(0x54 + 2);
        auto put = [&s](size_t at, std::uint64_t value, int bytes) {
            for (int i = 0; i < bytes; i++) s[at + i] = static_cast<unsigned char>(value >> (8 * i));
        };
        s[0] = 17;
        s[1] = 0x54;
        put(2, table.size(), 2);
        put(4, 1, 2);
        put(0x0a, 64, 2);
        put(0x0c, 0x7fff, 2);
        s[0x12] = static_cast<unsigned char>(d.type);
        put(0x1c, d.gib * 1024u, 4);
        put(0x34, d.nonVolatile, 8);
        put(0x3c, d.isVolatile, 8);
        table.insert(table.end(), s.begin(), s.end());
    }
    return table;
}

// The same modules as udev has them: a part of 0 or unknown is left out.
static std::string recordOf(const std::vector<Dimm> &dimms)
{
    std::string out = "E:MEMORY_ARRAY_NUM_DEVICES=" + std::to_string(dimms.size()) + "\n";
    for (size_t i = 0; i < dimms.size(); i++)
    {
        const Dimm &d = dimms[i];
        const std::string slot = "E:MEMORY_DEVICE_" + std::to_string(i) + "_";
        const char *type = d.type == 0x1a ? "DDR4" : d.type == 0x09 ? "Flash" : "Logical non-volatile device";
        out += slot + "SIZE=" + std::to_string(std::uint64_t(d.gib) << 30) + "\n";
        out += slot + "TYPE=" + type + "\n" + slot + "DATA_WIDTH=64\n";
        if (d.nonVolatile && d.nonVolatile != ~0ull)
            out += slot + "NON_VOLATILE_SIZE=" + std::to_string(d.nonVolatile) + "\n";
        if (d.isVolatile && d.isVolatile != ~0ull)
            out += slot + "VOLATILE_SIZE=" + std::to_string(d.isVolatile) + "\n";
    }
    return out;
}

// What both readings of one list of modules give: the RAM in GiB, the type and
// the count of modules, or "differ".
static std::string ramOf(const std::vector<Dimm> &dimms)
{
    auto say = [](const MemoryInfo &m) {
        return std::to_string(m.installedBytes >> 30) + " " + m.type + " " + std::to_string(m.modules);
    };
    const auto table = tableOf(dimms);
    const std::string smbios = say(memoryOf(memoryInTable(table.data(), table.size())));
    return smbios == say(memoryOf(memoryInUdev(recordOf(dimms)))) ? smbios : "differ";
}

int main()
{
    const std::vector<std::string> gemm = {"gemm"}, both = {"gemm", "single-precision-compute"};
    const Measured litert = {"LiteRT", gemm}, vulkan = {"Vulkan", both}, opencl = {"OpenCL", both};
    const RunDocument split = phoneRun({{litert}, {vulkan}, {opencl}});
    const RunDocument whole = phoneRun({{litert, vulkan, opencl}});
    CHECK(pairsOf(split, whole) == "gpu1-gpu0 ");
    CHECK(pairsOf(whole, split) == "gpu0-gpu1 ");
    CHECK(pairsOf(split, split) == "gpu0-gpu0 gpu1-gpu1 gpu2-gpu2 ");
    CHECK(pairsOf(split, phoneRun({{opencl}, {litert}, {vulkan}})) ==
          "gpu0-gpu1 gpu1-gpu2 gpu2-gpu0 ");
    // Two measures by one backend are more than one measure by three.
    const RunDocument repeated = phoneRun({{litert, {"Vulkan", gemm}, {"OpenCL", gemm}}, {vulkan}});
    CHECK(pairsOf(repeated, whole) == "gpu1-gpu0 ");
    CHECK(pairsOf(whole, repeated) == "gpu0-gpu1 ");
    // Of the same measures, those more backends made on both.
    const RunDocument more = phoneRun({{vulkan}, {vulkan, opencl}});
    CHECK(pairsOf(more, whole) == "gpu1-gpu0 ");
    CHECK(pairsOf(whole, more) == "gpu0-gpu1 ");
    // With no backend in common, the measures both have by any.
    CHECK(pairsOf(phoneRun({{{"OpenCL", gemm}}, {opencl}}), phoneRun({{vulkan}})) == "gpu1-gpu0 ");

    CHECK(appleChipOfGpu("Apple A17 Pro GPU") == "Apple A17 Pro");
    CHECK(appleChipOfGpu("Apple M1 Pro") == "Apple M1 Pro");
    CHECK(appleChipOfGpu("Apple iOS simulator GPU").empty());
    CHECK(appleChipOfGpu("Apple Paravirtual device").empty());

    CpuFacts cpu;
    readSocketTopology(cpu, {{0, 0}, {0, 0}, {0, 1}});
    CHECK(cpu.sockets == 1 && cpu.coresPerSocket == 2);
    readSocketTopology(cpu, {{1, 0}, {1, 1}, {3, 0}, {3, 1}});
    CHECK(cpu.sockets == 2 && cpu.coresPerSocket == 2);
    readSocketTopology(cpu, {{1, 0}, {1, 1}, {3, 0}});
    CHECK(cpu.sockets == 2 && !cpu.coresPerSocket);
    readSocketTopology(cpu, {{1, 0}, {1, -1}});
    CHECK(cpu.sockets == 1 && !cpu.coresPerSocket);
    readSocketTopology(cpu, {{1, 0}, {-1, 0}});
    CHECK(!cpu.sockets && !cpu.coresPerSocket);
    readSocketTopology(cpu, {});
    CHECK(!cpu.sockets && !cpu.coresPerSocket);

    HardwareFacts pci;
    pci.vendorId = "8086";
    pci.deviceId = "1234";
    pci.idScheme = "acpi";
    readPciSubsystem(pci, 0x56781028);
    CHECK(pci.subsystemVendorId.empty());
    CHECK(!qualifyPciPair(pci) && pci.idScheme == "acpi");
    pci.idScheme.clear();
    pci.vendorId = "10005";
    CHECK(!qualifyPciPair(pci) && pci.idScheme.empty());
    pci.vendorId = "8086";
    for (const auto *id : {"", "0", "ffff", "10000"})
    {
        pci.deviceId = id;
        CHECK(!qualifyPciPair(pci) && pci.idScheme.empty());
    }
    pci.deviceId = "1234";
    CHECK(qualifyPciPair(pci) && pci.idScheme == "pci");
    for (auto invalid : {0x00001028u, 0x56780000u, 0xffff1028u, 0x5678ffffu})
    {
        readPciSubsystem(pci, invalid);
        CHECK(pci.subsystemVendorId.empty() && pci.subsystemDeviceId.empty());
    }
    readPciSubsystem(pci, 0x56781028);
    CHECK(pci.subsystemVendorId == "1028" && pci.subsystemDeviceId == "5678");

    CHECK(scrubPaths("file:///private/var/folders/ab/example_private_123/T/ in folder 'example_private_123'")
          == "file:///private/var/folders/<user>/T/ in folder '<user>'");
    CHECK(scrubPaths("/Users/example/bench") == "/Users/<user>/bench" ||
          scrubPaths("/Users/example/bench") == "~/bench");
    CHECK(scrubPaths("/data/app/~~secret==/example-secret==/lib") == "/data/app/<install>/lib");
    CHECK(scrubPaths("/Application/00000000-0000-4000-8000-000000000000/foo")
          == "/Application/<install>/foo");
    CHECK(scrubPaths("Apple M1 Pro") == "Apple M1 Pro");

    SystemInfo android;
    readSocProperties(android, " QTI ", "unknown");
    CHECK(android.soc.empty() && android.socManufacturer == "QTI");
    readSocProperties(android, "unknown", " SM8650 ");
    CHECK(android.soc == "SM8650" && android.socFrom == "property");
    readSocProperties(android, "QTI", "SM8650");
    CHECK(android.soc == "QTI SM8650");
    readSocProperties(android, "QTI", "unknown");
    CHECK(android.soc.empty() && android.socFrom.empty() && android.socModel.empty());

    LinkHost host;
    host.name = "Example CPU";
    LinkGpu adapter;
    adapter.name = "OS adapter";
    adapter.facts.integrated = 1;
    adapter.facts.vendorId = "8086";
    adapter.facts.deviceId = "1234";
    adapter.facts.idScheme = "pci";
    adapter.facts.revisionId = "0";
    adapter.facts.memoryKind = "shared";
    adapter.facts.memoryType = "lpddr5";
    adapter.facts.subsystemVendorId = "1028";
    adapter.facts.subsystemDeviceId = "5678";
    adapter.evidence.tokens["luid"] = "a1";
    host.gpus.push_back(adapter);
    LinkDevice api;
    api.type = DeviceType::Gpu;
    api.backend = "Vulkan";
    api.name = "Example GPU";
    api.evidence = adapter.evidence;
    api.facts.vendorId = "8086";
    api.facts.deviceId = "1234";
    LinkDevice delegate;
    delegate.type = DeviceType::Gpu;
    delegate.backend = "LiteRT";
    delegate.name = "GPU";
    delegate.evidence.soc = "gpu";
    auto one = linkDevices({api, delegate}, host, "");
    CHECK(one.processors.size() == 2);
    CHECK(one.processorOf[0] == one.processorOf[1]);
    CHECK(one.packages.front().kindFrom == "integrated");
    CHECK(one.processors.back().nameBackend == "Vulkan");
    CHECK(one.processors.back().facts.idScheme == "pci");
    CHECK(one.processors.back().facts.memoryKind == "shared");
    CHECK(one.processors.back().facts.memoryType == "lpddr5");
    CHECK(!one.processors.back().facts.dedicatedMemoryBytes);
    CHECK(one.processors.back().facts.revisionId == "0");
    CHECK(one.processors.back().facts.subsystemDeviceId == "5678");
    adapter.evidence.tokens["luid"] = "b2";
    host.gpus.push_back(adapter);
    host.soc = true;
    auto two = linkDevices({api, delegate}, host, "Chip");
    CHECK(two.processors.size() == 3);
    CHECK(two.processorOf[1].empty());
    CHECK(two.packages.front().kindFrom == "platform");
    CHECK(two.processors.back().nameFrom == "os");
    LinkDevice npu;
    npu.type = DeviceType::Npu;
    npu.backend = "ONNX";
    npu.name = "NPU";
    npu.evidence.soc = "npu";
    LinkDevice second = npu;
    second.deviceIndex = 1;
    const auto separate = linkDevices({npu, second}, LinkHost{}, "Chip");
    CHECK(separate.processorOf[0] != separate.processorOf[1]);
    LinkDevice generic = npu;
    generic.backend = "CoreML";
    auto multiple = linkDevices({npu, second, generic}, LinkHost{}, "Chip");
    CHECK(multiple.processors.size() == 3 && multiple.processorOf[2].empty());
    CHECK(multiple.linkOf[2].empty());
    LinkDevice firstGpu = delegate, secondGpu = delegate;
    secondGpu.deviceIndex = 1;
    LinkDevice other = delegate;
    other.backend = "ONNX";
    for (const auto &machine : {LinkHost{}, host})
    {
        const auto result = linkDevices({other, firstGpu, secondGpu}, machine, "Chip");
        CHECK(result.processorOf[0].empty());
        if (machine.gpus.empty())
        {
            CHECK(!result.processorOf[1].empty() && !result.processorOf[2].empty());
            CHECK(result.processorOf[1] != result.processorOf[2]);
        }
    }
    host.gpus.pop_back();
    const auto competing = linkDevices({secondGpu, firstGpu}, host, "Chip");
    CHECK(competing.processors.size() == 2);
    CHECK(competing.processorOf[0].empty() && competing.processorOf[1].empty());
    // Two providers of one runtime reach one unit; one provider lists two.
    npu.software.provider = second.software.provider = "OpenVINOExecutionProvider";
    const auto listed = linkDevices({npu, second}, LinkHost{}, "Chip");
    CHECK(listed.processorOf[0] != listed.processorOf[1]);
    second.software.provider = "QNNExecutionProvider";
    const auto providers = linkDevices({npu, second}, LinkHost{}, "Chip");
    CHECK(providers.processorOf[0] == providers.processorOf[1]);
    LinkDevice dml = api, qnn = delegate;
    dml.backend = qnn.backend = "ONNX";
    dml.facts.integrated = 1;
    dml.software.provider = "DmlExecutionProvider";
    qnn.deviceIndex = 1;
    qnn.software.provider = "QNNExecutionProvider";
    const auto oneGpu = linkDevices({dml, qnn}, LinkHost{}, "Chip");
    CHECK(!oneGpu.processorOf[0].empty() && oneGpu.processorOf[0] == oneGpu.processorOf[1]);
    second.backend = "CoreML";
    const auto joined = linkDevices({npu, second}, LinkHost{}, "Chip");
    CHECK(joined.processorOf[0] == joined.processorOf[1]);

    const std::string record =
        "E:MEMORY_ARRAY_NUM_DEVICES=2\nE:MEMORY_DEVICE_0_TYPE=DDR5\n"
        "E:MEMORY_DEVICE_0_SIZE=17179869184\n";
    CHECK(!memoryOf(memoryInUdev(record)).installedBytes);
    CHECK(memoryOf(memoryInUdev(record + "E:MEMORY_DEVICE_1_PRESENT=0\n")).installedBytes == (16ull << 30));
    CHECK(!memoryOf(memoryInUdev(record + "E:MEMORY_DEVICE_1_SIZE=bad\n")).installedBytes);
    CHECK(!memoryOf(memoryInUdev(record + "E:MEMORY_DEVICE_0_SIZE=1\n")).installedBytes);

    const auto unknown = memoryOf(memoryInUdev(record + "E:MEMORY_DEVICE_1_SIZE=17179869184\n"));
    CHECK(unknown.installedBytes == (32ull << 30) && unknown.type.empty() && !unknown.modules);
    CHECK(!memoryOf(memoryInUdev(record + "E:MEMORY_DEVICE_1_PRESENT=1\n"
                                          "E:MEMORY_DEVICE_1_PRESENT=0\n")).installedBytes);
    CHECK(!memoryOf(memoryInUdev("E:MEMORY_ARRAY_NUM_DEVICES=0\n" + record +
                                 "E:MEMORY_DEVICE_1_PRESENT=0\n")).installedBytes);

    // A board's BIOS chip, listed beside its RAM, is none of it.
    for (const char *type : {"Flash", "ROM", "Logical non-volatile device"})
    {
        const auto board = memoryOf(memoryInUdev(
            record + "E:MEMORY_DEVICE_0_CONFIGURED_SPEED_MTS=4800\nE:MEMORY_DEVICE_0_DATA_WIDTH=64\n"
                     "E:MEMORY_DEVICE_1_SIZE=16777216\nE:MEMORY_DEVICE_1_TYPE=" + type + "\n"));
        CHECK(board.type == "ddr5" && board.speedMts == 4800 && board.modules == 1);
        CHECK(board.widthBits == 64 && board.installedBytes == (16ull << 30));
    }

    // Only what a module says is volatile is RAM.  0x1a is DDR4, 0x1f an Optane
    // module, 0x09 flash.
    const std::uint64_t gib = 1ull << 30, unsaid = ~0ull;
    const Dimm dram = {0x1a, 16, 0, 16 * gib};
    CHECK(ramOf({dram, dram}) == "32 ddr4 2");
    CHECK(ramOf({dram, {0x1a, 16, unsaid, unsaid}}) == "32 ddr4 2");   // says neither
    CHECK(ramOf({dram, {0x1a, 16, 0, 0}}) == "32 ddr4 2");
    CHECK(ramOf({dram, {0x1a, 64, 64 * gib, 0}}) == "16 ddr4 1");      // an NVDIMM
    CHECK(ramOf({dram, {0x1a, 64, 64 * gib, unsaid}}) == "16 ddr4 1");
    CHECK(ramOf({dram, {0x1a, 64, 48 * gib, 16 * gib}}) == "32 ddr4 2");
    CHECK(ramOf({dram, {0x1a, 64, 48 * gib, unsaid}}) == "0  0");      // the rest is not said
    CHECK(ramOf({dram, {0x1a, 16, 0, 32 * gib}}) == "0 ddr4 2");       // more than it holds
    CHECK(ramOf({dram, {0x1f, 128, 128 * gib, 0}}) == "16 ddr4 1");    // storage
    CHECK(ramOf({dram, {0x1f, 128, unsaid, unsaid}}) == "16 ddr4 1");
    CHECK(ramOf({dram, {0x1f, 128, 0, 128 * gib}}) == "144  0");       // main memory
    CHECK(ramOf({dram, {0x1f, 128, 96 * gib, 32 * gib}}) == "48  0");  // some of each
    CHECK(ramOf({dram, {0x09, 1, 0, gib}}) == "16 ddr4 1");
    CHECK(!memoryOf(memoryInUdev(recordOf({dram}) + "E:MEMORY_DEVICE_0_VOLATILE_SIZE=1\n")).installedBytes);
    CHECK(!memoryOf(memoryInUdev(recordOf({dram}) + "E:MEMORY_DEVICE_0_NON_VOLATILE_SIZE=bad\n")).installedBytes);

    // System array with two slots, a 64 GiB extended module and an empty slot.
    std::vector<unsigned char> table(17 + 34 + 34);
    table[0] = 16;
    table[1] = 15;
    table[5] = 3;
    table[13] = 2;
    for (unsigned offset : {17, 51})
    {
        table[offset] = 17;
        table[offset + 1] = 32;
        table[offset + 2] = offset;
        table[offset + 18] = 0x22;
    }
    table[17 + 12] = 0xff;
    table[17 + 13] = 0x7f;
    table[17 + 30] = 1;
    auto read = [&] { return memoryOf(memoryInTable(table.data(), table.size())); };
    CHECK(read().installedBytes == (64ull << 30));
    // A truncated second array must invalidate even a complete first array.
    table.insert(table.end(), {16, 15, 9});
    CHECK(!read().installedBytes);
    table.resize(85);
    table[51 + 18] = 0x1a;
    table[51 + 13] = 0x20;
    CHECK(read().installedBytes == (72ull << 30) && read().type.empty());
    table[51 + 18] = 0x09;   // flash
    CHECK(read().installedBytes == (64ull << 30) && read().type == "ddr5" && read().modules == 1);
    table[51 + 18] = 0x1a;
    table[51 + 13] = 0x84;
    CHECK(read().installedBytes == (64ull << 30) + (1ull << 20));
    table[51 + 13] = table[51 + 12] = 0xff;
    CHECK(!read().installedBytes);
    table[51 + 13] = 1;
    table[51 + 2] = 17;
    CHECK(!read().installedBytes);
    table.resize(55);
    CHECK(!read().installedBytes);
    return 0;
}
