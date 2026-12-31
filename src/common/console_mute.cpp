#include <common/console_mute.h>
#include <common/diagnostics.h>

#include <cerrno>
#include <cstdio>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define XPUPEAK_DUP    _dup
#define XPUPEAK_DUP2   _dup2
#define XPUPEAK_CLOSE  _close
#define XPUPEAK_FILENO _fileno
#define XPUPEAK_READ   _read
#define XPUPEAK_DEVNULL "NUL"
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#define XPUPEAK_DUP    dup
#define XPUPEAK_DUP2   dup2
#define XPUPEAK_CLOSE  close
#define XPUPEAK_FILENO fileno
#define XPUPEAK_READ   read
#define XPUPEAK_DEVNULL "/dev/null"
#endif

namespace xpupeak {

namespace {

// A pipe whose write end will stand in for fds 1 and 2.  Returns false and
// leaves the fds untouched when the platform refuses one.
bool makePipe(int fds[2])
{
#ifdef _WIN32
  return _pipe(fds, 1 << 16, _O_BINARY | _O_NOINHERIT) == 0;
#else
  if (pipe(fds) != 0) return false;
  // Only the copies placed on stdout and stderr should survive exec.
  (void)fcntl(fds[0], F_SETFD, FD_CLOEXEC);
  (void)fcntl(fds[1], F_SETFD, FD_CLOEXEC);
  return true;
#endif
}

#ifdef _WIN32
HANDLE nativeHandle(int fd)
{
  return reinterpret_cast<HANDLE>(_get_osfhandle(fd));
}

// In a GUI-subsystem worker _dup2 can leave GetStdHandle pointing at
// the handle it just closed. A distinct Win32 handle belongs to the host.
std::optional<HANDLE> separateHandle(DWORD which, int fd)
{
  HANDLE h = GetStdHandle(which);
  if (h == nativeHandle(fd))
    return std::nullopt;
  return h;
}
#endif

} // namespace

ScopedConsoleMute::ScopedConsoleMute(Capture mode)
    : ScopedConsoleMute(mode, {}, false)
{
}

ScopedConsoleMute::ScopedConsoleMute(Capture mode, std::vector<std::string> watchFor,
                                     bool stderrOnlyMode)
    : stderrOnly(stderrOnlyMode), watch(std::move(watchFor))
{
  if (!stderrOnly) (void)fflush(stdout);
  (void)fflush(stderr);
  if (!stderrOnly && XPUPEAK_FILENO(stdout) >= 0)
    savedOut = XPUPEAK_DUP(XPUPEAK_FILENO(stdout));
  if (XPUPEAK_FILENO(stderr) >= 0)
    savedErr = XPUPEAK_DUP(XPUPEAK_FILENO(stderr));
#ifdef _WIN32
  if (savedOut >= 0 && !stderrOnly)
    nativeOut = separateHandle(STD_OUTPUT_HANDLE, _fileno(stdout));
  if (savedErr >= 0)
    nativeErr = separateHandle(STD_ERROR_HANDLE, _fileno(stderr));
#endif
  keepText = (mode == Capture::Always);
  // Inside another scope, fd 2 is that scope's pipe and savedErr a copy of
  // it: a line rendered there would be recorded again as library output,
  // and echoed back into the pipe, up to kMaxLines times.  The terminal is
  // the enclosing scope's bypass.
  outerRealErr = realStderrFd();
  if ((!stderrOnly && savedOut < 0) || savedErr < 0) return;
  const int realErr = outerRealErr >= 0 ? outerRealErr : savedErr;

  // Watching needs the stream in hand line by line, which only the capture
  // path gives; a non-verbose scope that merely wants to know whether a
  // phrase appeared still takes it.
  if (verboseEnabled() || keepText || !watch.empty())
  {
    int fds[2];
    if (!makePipe(fds))
      return;
    readFd = fds[0];
#ifdef _WIN32
    stopEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    const bool ready = stopEvent != nullptr;
#else
    const bool ready = makePipe(stopPipe);
#endif
    if (ready)
    {
      // Start draining before publishing either pipe handle. If thread
      // creation fails no other thread can be blocked writing to the pipe.
      try
      {
        reader = std::thread([this] { drain(); });
      }
      catch (...)
      {
        // Leave the console alone if no reader is available.
      }
    }
    // Install the bypass before the first captured byte can reach the reader.
    setRealStderrFd(realErr);
    const bool active = reader.joinable() && redirect(fds[1]);
    (void)XPUPEAK_CLOSE(fds[1]);
    if (!active) finish();
    return;
  }

#ifdef _MSC_VER
  FILE *nul = nullptr;
  (void)fopen_s(&nul, XPUPEAK_DEVNULL, "w");
#else
  FILE *nul = fopen(XPUPEAK_DEVNULL, "w");
#endif
  if (nul)
  {
    setRealStderrFd(realErr);
    const bool ready = redirect(XPUPEAK_FILENO(nul));
    (void)fclose(nul);
    if (!ready) finish();
  }
}

bool ScopedConsoleMute::redirect(int fd)
{
  if (!stderrOnly)
  {
    if (XPUPEAK_DUP2(fd, XPUPEAK_FILENO(stdout)) < 0) return false;
    changedOut = true;
#ifdef _WIN32
    if (!SetStdHandle(STD_OUTPUT_HANDLE, nativeHandle(_fileno(stdout)))) return false;
#endif
  }
  if (XPUPEAK_DUP2(fd, XPUPEAK_FILENO(stderr)) < 0) return false;
  changedErr = true;
#ifdef _WIN32
  if (!SetStdHandle(STD_ERROR_HANDLE, nativeHandle(_fileno(stderr)))) return false;
#endif
  return true;
}

void ScopedConsoleMute::restore()
{
  if (changedOut)
  {
    (void)XPUPEAK_DUP2(savedOut, XPUPEAK_FILENO(stdout));
#ifdef _WIN32
    SetStdHandle(STD_OUTPUT_HANDLE, nativeOut.value_or(nativeHandle(_fileno(stdout))));
#endif
  }
  if (changedErr)
  {
    (void)XPUPEAK_DUP2(savedErr, XPUPEAK_FILENO(stderr));
#ifdef _WIN32
    SetStdHandle(STD_ERROR_HANDLE, nativeErr.value_or(nativeHandle(_fileno(stderr))));
#endif
  }
}

ScopedConsoleMute::~ScopedConsoleMute() { finish(); }

void ScopedConsoleMute::finish()
{
  if (finished)
    return;
  finished = true;
  if (!stderrOnly) (void)fflush(stdout);
  (void)fflush(stderr);
  restore();
#ifdef _WIN32
  if (stopEvent) SetEvent(stopEvent);
#else
  if (stopPipe[1] >= 0)
  {
    // One byte into an otherwise empty pipe. Even a forked child that
    // still holds a copy of the write end cannot delay this signal.
    while (write(stopPipe[1], "x", 1) < 0 && errno == EINTR) {}
    (void)close(stopPipe[1]);
  }
#endif
  if (reader.joinable())
    reader.join();
#ifdef _WIN32
  if (stopEvent) CloseHandle(stopEvent);
#else
  if (stopPipe[0] >= 0) (void)close(stopPipe[0]);
#endif
  if (readFd >= 0) (void)XPUPEAK_CLOSE(readFd);
  // A reader still rendering a line must never write to a closed or reused fd.
  setRealStderrFd(outerRealErr);
  if (savedOut >= 0) (void)XPUPEAK_CLOSE(savedOut);
  if (savedErr >= 0) (void)XPUPEAK_CLOSE(savedErr);

  if (!pending.empty())
  {
    record(pending);
    pending.clear();
  }
  if (lines > kMaxLines && verboseEnabled())
    logMessage(LogLevel::Debug, "console",
               std::to_string(lines - kMaxLines) +
                   " more lines from the library not recorded");
}

// One captured line: onto the run log under --verbose (the first kMaxLines
// of a scope), and into text() when the scope keeps it.
void ScopedConsoleMute::record(const std::string &line)
{
  if (!watch.empty() && !watchHit.load(std::memory_order_relaxed))
  {
    for (const std::string &needle : watch)
      if (!needle.empty() && line.find(needle) != std::string::npos)
      {
        watchHit.store(true, std::memory_order_relaxed);
        break;
      }
  }
  if (keepText)
  {
    captured += line;
    captured += '\n';
  }
  if (lines++ < kMaxLines && verboseEnabled())
    logMessage(LogLevel::Debug, "console", line);
}

void ScopedConsoleMute::drain()
{
  // Drain a finite snapshot on stop. A helper may keep a writer open or
  // continue to print after the scope has restored stdout and stderr.
  char buf[4096];
  bool stopping = false;
  unsigned remaining = 0;
#ifdef _WIN32
  const HANDLE pipe = nativeHandle(readFd);
#else
  pollfd inputs[] = {{readFd, POLLIN, 0}, {stopPipe[0], POLLIN, 0}};
#endif
  for (;;)
  {
    if (!stopping)
    {
#ifdef _WIN32
      // Only this thread reads the anonymous pipe. Limit each synchronous
      // read to the bytes already available so the stop event can wake us.
      stopping = WaitForSingleObject(stopEvent, 0) != WAIT_TIMEOUT;
      DWORD available = 0;
      if (!PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr)) break;
      remaining = available;
      if (!remaining && !stopping)
      {
        WaitForSingleObject(stopEvent, 10);
        continue;
      }
#else
      int rc;
      do { rc = poll(inputs, 2, -1); } while (rc < 0 && errno == EINTR);
      if (rc < 0) break;
      stopping = inputs[1].revents != 0;
      remaining = sizeof buf;
      if (stopping)
      {
        int available = 0;
        do { rc = ioctl(readFd, FIONREAD, &available); } while (rc < 0 && errno == EINTR);
        if (rc < 0 || available <= 0) break;
        remaining = static_cast<unsigned>(available);
      }
#endif
    }
    if (!remaining) break;
    const unsigned count = remaining < sizeof buf ? remaining : static_cast<unsigned>(sizeof buf);
    const auto n = XPUPEAK_READ(readFd, buf, count);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    remaining -= static_cast<unsigned>(n);
    const size_t previous = pending.size();
    pending.append(buf, static_cast<size_t>(n));
    // Emit whole lines as they complete, each as it happened: recorded (and
    // on the sidecar) before the library's next line, which is the point
    // when the next line is the one that crashes it.
    size_t start = 0;
    size_t search = previous;
    for (;;)
    {
      const size_t nl = pending.find('\n', search);
      if (nl == std::string::npos)
        break;
      const std::string line = pending.substr(start, nl - start);
      start = search = nl + 1;
      if (line.empty())
        continue;
      record(line);
    }
    pending.erase(0, start);
  }
}

} // namespace xpupeak
