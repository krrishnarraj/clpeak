#include <common/hardware_link.h>
#include <common/host_info.h>
#include <common/host_cpu.h>
#include <common/host_gpus.h>
#include <common/path_scrub.h>
#include <common/host_memory.h>
#include <iostream>

using namespace xpupeak;

#define CHECK(expr) do { if (!(expr)) { std::cerr << #expr << " failed\n"; return 1; } } while (false)

int main()
{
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
