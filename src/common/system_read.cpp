#include <common/system_read.h>
#include <common/text.h>

#include <cstdlib>
#include <fstream>
#include <sstream>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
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
