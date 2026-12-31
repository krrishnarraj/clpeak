#ifndef XPUPEAK_SYSTEM_READ_H
#define XPUPEAK_SYSTEM_READ_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

// How the probes ask the machine: a file, sysctl, the registry, CPUID.  What
// they make of the answer is theirs (host_cpu.h, host_info.h, host_gpus.h,
// cpu_features.h).

namespace xpupeak {

// A whole file, byte for byte.  False for one that cannot be opened, which
// the other form answers as it does an empty one.
bool        readFile(const std::string &path, std::string &text);
std::string readFile(const std::string &path);
// A file of one value, trimmed.
std::string readLine(const std::string &path);

// Seconds since the system started, its sleep included; 0 where it does not
// say.
double systemUptimeS();

#if defined(__linux__)
// One of sysfs' hex numbers ("0x10de"), 0 where there is none.  The kernel
// keeps a PCI device's from when it found it: reading one does not reach the
// hardware.
std::uint32_t readHexNumber(const std::string &path);
#endif

// One structure of the firmware's SMBIOS table (DMTF DSP0134), as a view of
// it.  The table has the machine's serial numbers and asset tags among its
// strings, so there is no way to all of them: text() gives the one string a
// caller names, and a probe names no other than those it says it reads.
struct SmbiosStructure {
    unsigned             type    = 0;
    const unsigned char *data    = nullptr;   // the formatted part, header and all
    std::size_t          length  = 0;
    const unsigned char *strings = nullptr;
    std::size_t          stringsLength = 0;

    // A field by the standard's offset, 0 past the end of a structure an
    // older firmware wrote shorter.
    unsigned      byte(std::size_t at) const;
    unsigned      word(std::size_t at) const;
    std::uint32_t dword(std::size_t at) const;
    // The string the byte at `at` numbers, trimmed; "" for none.
    std::string   text(std::size_t at) const;
};

#if defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__))
// The table's structures in its order, until `visit` returns false.  Windows
// gives the table to anyone and Linux to root alone: false where there is
// none to read.
bool eachSmbiosStructure(const std::function<bool(const SmbiosStructure &)> &visit);
#endif
// False on a malformed or truncated record, including a partial trailing header.
bool eachSmbiosStructure(const unsigned char *table, std::size_t size,
                         const std::function<bool(const SmbiosStructure &)> &visit);

#if defined(__APPLE__)
// 0 and "" for a name this system does not have.
std::uint64_t sysctlU64(const char *name);
std::string   sysctlStr(const char *name);
#endif

#if defined(_WIN32)
// A string under HKEY_LOCAL_MACHINE, trimmed; "" where there is none.
std::string regString(const char *subkey, const char *value);
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
// EAX, EBX, ECX and EDX of one CPUID leaf.
void cpuid(std::uint32_t leaf, std::uint32_t sub, std::uint32_t regs[4]);
#endif

} // namespace xpupeak

#endif  // XPUPEAK_SYSTEM_READ_H
