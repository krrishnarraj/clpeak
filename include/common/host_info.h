#ifndef XPUPEAK_HOST_INFO_H
#define XPUPEAK_HOST_INFO_H

#include <cstdint>
#include <string>

// ── The machine the run happened on ────────────────────────────────────────
//
// Recorded once per run into the result document, so that a file can be
// compared with another without being told where it came from.
//
// Deliberately NOT here: hostname, username, machine serial, MAC address,
// DMI product_uuid, IORegistry product-id, and any name the user gave the
// device (Android's device_name, iOS's UIDevice.name, a simulator's device
// name).  Result files get shared, and nothing in one may identify the unit
// or the person who ran it: every field is a property of the hardware model
// or the OS build.  The probes never read the others; they are absent from
// the code, not filtered out of its output.  The firmware's SMBIOS table comes
// whole, serial numbers and all. Only the chassis and memory configuration
// are used. Slot names help count channels and stay out of the run and log.
//
// Fields the platform cannot answer are left empty / zero; the writer omits
// them rather than emitting a placeholder.

// The binary's architecture: "arm64", "x86_64", "x86", "arm", "riscv64".
const char *hostArch();

// ── `system` ───────────────────────────────────────────────────────────────
//
// The run's machine as the document records it (docs/format-v4.md, System).
// Vocabulary-valued fields hold their strings (include/common/vocabulary.h),
// so a newer file's values survive a read.

struct OsInfo {
    std::string name;           // "macOS", "iOS", "Android", "Linux", "Windows"
    std::string version;        // the user-visible release: "27.2", "16", "24.04", "11 24H2"
    std::string build;          // the OS build: "26B123", "BP2A.250605.031", "26100.2314"
    std::string kernel;         // the kernel release, where it is not the version
    std::string distribution;   // Linux: /etc/os-release's PRETTY_NAME
    std::string distributionId; // Linux: its ID, the same in every release: "ubuntu"
};

// How the system's memory is set up, which decides its bandwidth as much as
// the chip does.  Of the modules that are in: a soldered package is one.
struct MemoryInfo {
    std::string type;           // MemoryType: "ddr5", "lpddr5"
    std::uint64_t installedBytes = 0;
    std::string installedFrom;
    unsigned    speedMts  = 0;  // the transfer rate it runs at, not the modules' rating
    unsigned    channels  = 0;  // the channels they are on, where the firmware names them
    unsigned    modules   = 0;
    unsigned    widthBits = 0;  // one module's data width

    bool empty() const
    {
        return !installedBytes && type.empty() && !speedMts && !channels && !modules && !widthBits;
    }
};

struct SystemInfo {
    // FormFactor, FormFactorDetail and FormFactorEvidence strings.
    std::string formFactor;
    std::string formFactorDetail;
    std::string formFactorFrom;
    int         chassisType = 0;    // the firmware's SMBIOS chassis type, 0 unknown
    bool        isVirtual  = false;   // a VM, an emulator or a simulator ran it
    bool        translated = false;   // an x86 binary under Rosetta or Prism

    std::string manufacturer;   // "Apple" (a Mac's under any OS), "samsung", DMI sys_vendor
    std::string brand;          // Android's ro.product.brand: "Redmi" under "Xiaomi"
    std::string model;          // the model id: "MacBookPro18,3", "SM-S921B"
    std::string codename;       // Android's ro.product.device: "e1s"
    std::string name;           // the OS's marketing name, never a table's
    std::string family;         // DMI product_family, SMBIOS SystemFamily
    std::string board;          // the board, wherever the firmware names it: "B550M Pro4"
    std::string soc;            // "Apple M1 Pro"; the CPU brand where there is no SoC name
    std::string socManufacturer;
    std::string socFrom;
    std::string socModel;       // apart from its maker: Android's "SM8650", a device tree's "rk3588"

    OsInfo        os;
    std::string   arch;         // the binary's: "arm64", "x86_64"
    std::uint64_t memoryBytes = 0;
    MemoryInfo    memory;

    std::string ext;            // experimental fields, raw JSON (docs/format-v4.md)
};

// Android supplies chip maker and model independently.
void readSocProperties(SystemInfo &s, const std::string &maker, const std::string &model);

// The system as the OS describes it, per docs/format-v4.md's System section:
// its identity, form factor, OS, and whether it is virtual or translated.
SystemInfo probeSystem();

// Whether the machine is built on an SoC, as the system itself says: Apple
// silicon, iOS, Android and Windows on Arm, by what a file holds of it.
bool systemIsSoc(const SystemInfo &s);
// The same for a Linux machine, which a file's `system` does not tell: one
// its device tree describes (a Raspberry Pi, a Jetson, an ARM laptop), where
// an ARM server has ACPI and a VM's board is virtual.
bool deviceTreeSoc();
// The chip of a Mac that runs Linux, in macOS's words for it: "Apple M1 Pro",
// from the product name its device tree has.  "" anywhere else, and where
// that names no chip.
std::string deviceTreeAppleChip();

// ── `conditions` ───────────────────────────────────────────────────────────
//
// What the machine was doing that changes every number: on battery or not,
// a low-power mode or power profile, the Linux CPU governor, how hot it was
// at the start and at the end.
struct RunConditions {
    std::string powerSource;    // PowerSource: "ac" | "battery"
    int         lowPowerMode = -1;   // -1 unknown, 0 off, 1 on
    std::string powerProfile;   // the OS's own name: "balanced", "performance", "low-power"
    std::string cpuGovernor;    // Linux: "schedutil", "performance"
    std::string thermalStart;   // the OS's thermal state at the start: "nominal", "fair", …
    std::string thermalEnd;     // and at the end
    std::string ext;            // experimental fields, raw JSON

    bool empty() const
    {
        return powerSource.empty() && lowPowerMode < 0 && powerProfile.empty() &&
               cpuGovernor.empty() && thermalStart.empty() && thermalEnd.empty() &&
               ext.empty();
    }
};

// What the machine is doing as a run starts: everything above but
// `thermalEnd`.  Called once, beside probeSystem(); a resumed run keeps the
// first part's.
RunConditions probeConditions();

// The run's end: its thermal state, as `thermalEnd`.  Called once the last
// backend is done, in every part of a run (the last part's is the run's).
void finishConditions(RunConditions &c);

// Facts only the app can read (xpupeak_set_host_facts, src/ffi/xpupeak_ffi.h):
// a JSON object holding `power_source` and `low_power_mode`, in the
// document's words, for every run probeConditions() starts after it.  Each
// key it holds replaces the native probe's reading; one it leaves out keeps
// it.  Empty or malformed text clears them.
void setHostFacts(const std::string &json);

#endif  // XPUPEAK_HOST_INFO_H
