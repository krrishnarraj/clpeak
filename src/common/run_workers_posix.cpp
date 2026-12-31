// A worker's process on Linux and macOS: started, read, written to and waited
// for.  Windows' is run_workers_win.cpp, and run_workers_internal.h declares
// what both define.

#include <cerrno>
#include <csignal>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <pthread.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#else
#include <sys/syscall.h>
extern char **environ;
#endif

#include "run_workers_internal.h"

namespace xpupeak {

// ── File descriptors, on both sides ────────────────────────────────────────

bool fdOpen(int fd)
{
    return fcntl(fd, F_GETFD) != -1;
}

bool writeAll(int fd, const char *p, size_t n)
{
    while (n > 0)
    {
        const ssize_t wrote = write(fd, p, n);
        if (wrote < 0)
        {
            if (errno == EINTR)
                continue;
            return false;
        }
        p += wrote;
        n -= static_cast<size_t>(wrote);
    }
    return true;
}

namespace {

// ── How a worker ended ─────────────────────────────────────────────────────

const char *signalName(int sig)
{
    switch (sig)
    {
    case SIGABRT: return "SIGABRT";
    case SIGSEGV: return "SIGSEGV";
    case SIGBUS:  return "SIGBUS";
    case SIGILL:  return "SIGILL";
    case SIGFPE:  return "SIGFPE";
    case SIGTRAP: return "SIGTRAP";
    case SIGSYS:  return "SIGSYS";
    case SIGKILL: return "SIGKILL";
    case SIGTERM: return "SIGTERM";
    case SIGINT:  return "SIGINT";
    case SIGQUIT: return "SIGQUIT";
    case SIGHUP:  return "SIGHUP";
    case SIGPIPE: return "SIGPIPE";
    default:      return nullptr;
    }
}

std::string describeExit(int status)
{
    if (WIFSIGNALED(status))
    {
        const int sig = WTERMSIG(status);
        const char *name = signalName(sig);
        return "crashed (signal " + std::to_string(sig) + (name ? std::string(", ") + name : "") + ")";
    }
    if (WIFEXITED(status))
        return "exited with code " + std::to_string(WEXITSTATUS(status));
    return "ended unexpectedly";
}

// ── Spawning, the supervisor's side ────────────────────────────────────────

// Both ends close-on-exec from the start: no other child of this process --
// the app's, a runtime's -- may hold a worker's pipe open past its end.
bool cloexecPipe(int fds[2])
{
#if defined(__APPLE__)
    if (pipe(fds) != 0)
        return false;
    fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    return true;
#else
    return pipe2(fds, O_CLOEXEC) == 0;
#endif
}

// posix_spawn can close every fd the worker is not given: macOS by a flag,
// glibc 2.34 and later by an action.  Elsewhere the worker is forked.
#if defined(__APPLE__) || \
    (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34)))
#define XPUPEAK_SPAWN_CLOSES 1
#else
#define XPUPEAK_SPAWN_CLOSES 0
#endif

#if !defined(__APPLE__)
// Linux has no per-pipe flag against SIGPIPE, and the supervisor may be an
// app whose own signal dispositions are not this code's to change: the
// signal is held off this thread for the one write, and one it raised is
// taken back before the mask is.
bool writeAllNoSigpipe(int fd, const char *p, size_t n)
{
    sigset_t pipeSet, old, pending;
    sigemptyset(&pipeSet);
    sigaddset(&pipeSet, SIGPIPE);
    sigpending(&pending);
    const bool wasPending = sigismember(&pending, SIGPIPE) == 1;
    pthread_sigmask(SIG_BLOCK, &pipeSet, &old);
    const bool ok = writeAll(fd, p, n);
    const int error = errno;
    if (!ok && error == EPIPE && !wasPending)
    {
        const struct timespec zero = {0, 0};
        while (sigtimedwait(&pipeSet, nullptr, &zero) < 0 && errno == EINTR)
        {
        }
    }
    pthread_sigmask(SIG_SETMASK, &old, nullptr);
    errno = error;
    return ok;
}

#endif

#if !XPUPEAK_SPAWN_CLOSES
// Every fd from `first` up closed, in a forked child: close_range where the
// kernel has it, one by one where not.
void closeFrom(int first, long maxFd)
{
#if defined(SYS_close_range)
    if (syscall(SYS_close_range, static_cast<unsigned>(first), ~0u, 0u) == 0)
        return;
#endif
    for (long fd = first; fd < maxFd; fd++)
        close(static_cast<int>(fd));
}
#endif

// The worker's process: `childCtl` its stdin, `childChan` its fd 3, stdout
// and stderr this process's, and no other fd of this one.  The app's process
// holds X11, Wayland and GL fds, which a worker holding open would keep
// alive past the app.  -1 with `error` set when it cannot start.
pid_t spawnProcess(const std::string &path, char *const argv[], int childCtl, int childChan,
                   std::string &error)
{
    sigset_t none;
    sigemptyset(&none);
#if XPUPEAK_SPAWN_CLOSES
    posix_spawnattr_t attr;
    posix_spawn_file_actions_t actions;
    posix_spawnattr_init(&attr);
    posix_spawn_file_actions_init(&actions);
    short flags = POSIX_SPAWN_SETSIGMASK;
#if defined(__APPLE__)
    // Every fd closed but those the actions below name.
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    posix_spawnattr_setflags(&attr, flags);
    // A thread that blocked signals for itself does not block them for the
    // worker it starts.
    posix_spawnattr_setsigmask(&attr, &none);
    posix_spawn_file_actions_adddup2(&actions, childCtl, 0);
    for (int fd = 1; fd <= 2; fd++)
    {
#if defined(__APPLE__)
        if (fdOpen(fd))
            posix_spawn_file_actions_addinherit_np(&actions, fd);
        else
#else
        if (!fdOpen(fd))
#endif
            // A closed stdout would be the first file the worker opens.
            posix_spawn_file_actions_addopen(&actions, fd, "/dev/null", O_WRONLY, 0);
    }
    posix_spawn_file_actions_adddup2(&actions, childChan, 3);
#if !defined(__APPLE__)
    posix_spawn_file_actions_addclosefrom_np(&actions, 4);
#endif
#if defined(__APPLE__)
    char **env = *_NSGetEnviron();
#else
    char **env = environ;
#endif
    pid_t pid = -1;
    const int rc = posix_spawn(&pid, path.c_str(), &actions, &attr, argv, env);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    if (rc != 0)
    {
        error = std::strerror(rc);
        return -1;
    }
    return pid;
#else
    // No closefrom action in this libc: fork, and in the child only what is
    // async-signal-safe -- dup2, open, close, the syscall -- before exec.
    const long maxFd = sysconf(_SC_OPEN_MAX);
    const bool outOpen = fdOpen(1), errOpen = fdOpen(2);
    const pid_t pid = fork();
    if (pid < 0)
    {
        error = std::strerror(errno);
        return -1;
    }
    if (pid == 0)
    {
        sigprocmask(SIG_SETMASK, &none, nullptr);
        dup2(childCtl, 0);
        if (!outOpen || !errOpen)
        {
            const int null = open("/dev/null", O_WRONLY);
            if (!outOpen) dup2(null, 1);
            if (!errOpen) dup2(null, 2);
        }
        dup2(childChan, 3);
        closeFrom(4, maxFd > 0 ? maxFd : 1024);
        execv(path.c_str(), argv);
        _exit(127);
    }
    return pid;
#endif
}

} // namespace

bool WorkerProcess::start(const WorkerLauncher &launcher, const std::vector<std::string> &words,
                          const std::vector<std::string> &args, std::string &error)
{
    std::vector<std::string> all = argvFor(launcher, words, "3", args);
    std::vector<char *> argv;
    for (std::string &a : all)
        argv.push_back(&a[0]);
    argv.push_back(nullptr);

    int chan[2], ctl[2];
    if (!cloexecPipe(chan))
    {
        error = std::strerror(errno);
        return false;
    }
    if (!cloexecPipe(ctl))
    {
        error = std::strerror(errno);
        close(chan[0]);
        close(chan[1]);
        return false;
    }
    // The worker's ends above fd 3, so that putting them at 0 and 3 cannot
    // overwrite one with the other, whatever numbers the pipes got.
    const int childCtl  = fcntl(ctl[0], F_DUPFD_CLOEXEC, 4);
    const int childChan = childCtl < 0 ? -1 : fcntl(chan[1], F_DUPFD_CLOEXEC, 4);
    const int dupError  = errno;
    close(ctl[0]);
    close(chan[1]);
    pid_t pid = -1;
    if (childChan < 0)
        error = std::strerror(dupError);
    else
        pid = spawnProcess(launcher.path, argv.data(), childCtl, childChan, error);
    if (childCtl >= 0) close(childCtl);
    if (childChan >= 0) close(childChan);
    if (pid < 0)
    {
        close(chan[0]);
        close(ctl[1]);
        return false;
    }
#if defined(__APPLE__)
    // A worker that has gone makes a control line fail, not end this
    // process with SIGPIPE.
    fcntl(ctl[1], F_SETNOSIGPIPE, 1);
#endif
    pid_     = pid;
    channel_ = chan[0];
    control_ = ctl[1];
    return true;
}

void WorkerProcess::readFrames(const std::function<void(char, std::string &)> &onFrame)
{
    FrameReader reader;
    bool reading = true;
    char buffer[1 << 16];
    for (;;)
    {
        const ssize_t n = read(channel_, buffer, sizeof buffer);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            break;
        if (reading)
            reading = reader.feed(buffer, static_cast<size_t>(n), onFrame);
    }
    closeChannel();
}

bool WorkerProcess::send(const std::string &bytes)
{
    if (control_ < 0)
        return false;
#if defined(__APPLE__)
    return writeAll(control_, bytes.data(), bytes.size());
#else
    return writeAllNoSigpipe(control_, bytes.data(), bytes.size());
#endif
}

std::string WorkerProcess::finish()
{
    if (control_ >= 0)
        close(control_);
    control_ = -1;
    int status = 0;
    pid_t reaped;
    do
        reaped = waitpid(pid_, &status, 0);
    while (reaped < 0 && errno == EINTR);
    pid_ = -1;
    // ECHILD: something else in this process -- an app's own child
    // handling -- took the exit status first.
    if (reaped < 0)
        return "ended unexpectedly";
    return describeExit(status);
}

} // namespace xpupeak
