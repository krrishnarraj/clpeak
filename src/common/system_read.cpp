#include <common/system_read.h>
#include <common/text.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <ctime>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/types.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__linux__)
#include <ctime>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define XPUPEAK_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace xpupeak {

bool readFile(const std::string &path, std::string &text)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    text = ss.str();
    return true;
}

double systemUptimeS()
{
#if defined(_WIN32)
    return static_cast<double>(GetTickCount64()) / 1000.0;
#elif defined(__APPLE__) && !TARGET_OS_IPHONE
    timeval boot{};
    size_t size = sizeof(boot);
    if (sysctlbyname("kern.boottime", &boot, &size, nullptr, 0) != 0 || !boot.tv_sec) return 0.0;
    return std::max(0.0, std::difftime(std::time(nullptr), boot.tv_sec));
#elif defined(__linux__)
    timespec t{};
    if (clock_gettime(CLOCK_BOOTTIME, &t) != 0) return 0.0;
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) / 1e9;
#else
    return 0.0;
#endif
}

std::string readFile(const std::string &path)
{
    std::string text;
    readFile(path, text);
    return text;
}

std::string readLine(const std::string &path)
{
    return trimmed(readFile(path));
}

#if defined(__linux__)
std::uint32_t readHexNumber(const std::string &path)
{
    return static_cast<std::uint32_t>(std::strtoul(readFile(path).c_str(), nullptr, 16));
}
#endif

unsigned SmbiosStructure::byte(std::size_t at) const
{
    return at < length ? data[at] : 0u;
}

unsigned SmbiosStructure::word(std::size_t at) const
{
    return at + 2 <= length ? data[at] | unsigned(data[at + 1]) << 8 : 0u;
}

std::uint32_t SmbiosStructure::dword(std::size_t at) const
{
    return at + 4 <= length ? word(at) | std::uint32_t(word(at + 2)) << 16 : 0u;
}

std::string SmbiosStructure::text(std::size_t at) const
{
    unsigned number = byte(at);   // from 1; 0 is no string
    const unsigned char *s = strings, *const end = strings + stringsLength;
    while (number && s < end)
    {
        const unsigned char *const stop = std::find(s, end, '\0');
        if (--number == 0) return trimmed(std::string(s, stop));
        s = stop == end ? end : stop + 1;
    }
    return "";
}

// A structure is its formatted part, as long as its second byte says, then
// its strings, ended by two NULs, which a structure with no string has too.
bool eachSmbiosStructure(const unsigned char *table, std::size_t size,
                         const std::function<bool(const SmbiosStructure &)> &visit)
{
    std::size_t at = 0;
    while (at + 4 <= size)
    {
        SmbiosStructure s;
        s.type   = table[at];
        s.data   = table + at;
        s.length = table[at + 1];
        if (s.length < 4 || s.length > size - at) return false;
        at += s.length;
        s.strings = table + at;
        std::size_t end = at;
        while (end + 1 < size && (table[end] || table[end + 1])) end++;
        if (end + 1 >= size) return false;
        s.stringsLength = end - at;
        if (s.type == 127 || !visit(s)) return true;
        at = end + 2;
    }
    return at == size;
}

#if defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__))
bool eachSmbiosStructure(const std::function<bool(const SmbiosStructure &)> &visit)
{
#if defined(_WIN32)
    const DWORD provider = 0x52534D42;   // 'RSMB'
    const UINT  size     = GetSystemFirmwareTable(provider, 0, nullptr, 0);
    if (size <= 8) return false;
    std::vector<unsigned char> raw(size);
    if (GetSystemFirmwareTable(provider, 0, raw.data(), size) != size) return false;
    // RawSMBIOSData: four bytes of version, the table's length, the table.
    DWORD length = 0;
    std::memcpy(&length, raw.data() + 4, sizeof(length));
    return length <= size - 8 && eachSmbiosStructure(raw.data() + 8, length, visit);
#else
    std::string raw;
    if (!readFile("/sys/firmware/dmi/tables/DMI", raw) || raw.empty()) return false;
    return eachSmbiosStructure(reinterpret_cast<const unsigned char *>(raw.data()), raw.size(), visit);
#endif
}
#endif

#if defined(__APPLE__)
std::uint64_t sysctlU64(const char *name)
{
    std::uint64_t v = 0;
    size_t len = sizeof(v);
    return sysctlbyname(name, &v, &len, nullptr, 0) == 0 ? v : 0;
}

std::string sysctlStr(const char *name)
{
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "";
    std::string out(len, '\0');
    if (sysctlbyname(name, &out[0], &len, nullptr, 0) != 0) return "";
    // The length counts the terminator.
    while (!out.empty() && out.back() == '\0') out.pop_back();
    return out;
}
#endif

#if defined(_WIN32)
std::string regString(const char *subkey, const char *value)
{
    char  buf[512];
    DWORD size = sizeof(buf);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, subkey, value, RRF_RT_REG_SZ,
                     nullptr, buf, &size) != ERROR_SUCCESS)
        return "";
    return trimmed(buf);
}
#endif

#if defined(XPUPEAK_X86)
void cpuid(std::uint32_t leaf, std::uint32_t sub, std::uint32_t regs[4])
{
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; i++) regs[i] = static_cast<std::uint32_t>(r[i]);
#else
    __cpuid_count(leaf, sub, regs[0], regs[1], regs[2], regs[3]);
#endif
}
#endif

} // namespace xpupeak
