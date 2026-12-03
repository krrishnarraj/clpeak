#include <common/host_resources.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <dirent.h>
#include <sys/resource.h>
#else
#include <unistd.h>
#include <dirent.h>
#include <sys/resource.h>
#endif

namespace xpupeak {

uint64_t systemMemoryBytes()
{
#if defined(_WIN32)
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms))
    return (uint64_t)ms.ullTotalPhys;
  return 0;
#elif defined(__APPLE__)
  uint64_t v = 0;
  size_t len = sizeof(v);
  if (sysctlbyname("hw.memsize", &v, &len, nullptr, 0) == 0)
    return v;
  return 0;
#else
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long psz   = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && psz > 0)
    return (uint64_t)pages * (uint64_t)psz;
  return 0;
#endif
}

uint64_t memoryBudget(uint64_t ceiling, unsigned fraction)
{
  if (fraction == 0)
    fraction = 1;
  const uint64_t total = systemMemoryBytes();
  if (!total)
    return ceiling;
  const uint64_t share = total / fraction;
  return share < ceiling ? share : ceiling;
}

bool openFileDescriptors(unsigned long &used, unsigned long &limit)
{
  used = 0;
  limit = 0;
#if defined(_WIN32)
  return false;
#else
  // The kernel's own list of this process's descriptors, one entry each:
  // /proc/self/fd on Linux, /dev/fd on the BSDs and macOS.  Counting them
  // costs one directory read, where probing every descriptor below the
  // limit would cost a syscall per number (a million on macOS).
  const char *dirs[] = {"/proc/self/fd", "/dev/fd"};
  bool counted = false;
  for (const char *d : dirs)
  {
    DIR *dir = opendir(d);
    if (!dir)
      continue;
    unsigned long n = 0;
    while (struct dirent *e = readdir(dir))
      if (e->d_name[0] != '.')
        n++;
    closedir(dir);
    // opendir held one descriptor of its own while we counted.
    used = n > 0 ? n - 1 : 0;
    counted = true;
    break;
  }
  struct rlimit rl;
  if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY)
    limit = (unsigned long)rl.rlim_cur;
  return counted;
#endif
}

} // namespace xpupeak
