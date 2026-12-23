#ifndef XPUPEAK_SYSTEM_READ_H
#define XPUPEAK_SYSTEM_READ_H

#include <cstdint>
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

#if defined(__linux__)
// One of sysfs' hex numbers ("0x10de"), 0 where there is none.  The kernel
// keeps a PCI device's from when it found it: reading one does not reach the
// hardware.
std::uint32_t readHexNumber(const std::string &path);
#endif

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
