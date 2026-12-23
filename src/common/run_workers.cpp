// Worker processes: each backend's device scan in a process of its own, and
// the supervisor's side of them (include/common/run_workers.h).

#include <common/run_workers.h>

#include <common/backend_registry.h>
#include <common/coreml_cache.h>
#include <common/diagnostics.h>
#include <common/json.h>
#include <common/json_writer.h>
#include <common/logger.h>
#include <common/options.h>
#include <common/run_cancel.h>
#include <common/run_checkpoint.h>
#include <common/run_document.h>
#include <common/run_host.h>
#include <common/run_log.h>
#include <common/run_resume.h>
#include <common/screen_hold.h>
#include <common/text.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

// Desktop only, decided here at compile time: an Android or iOS app is one
// process, which the OS manages, and runs every backend in it.
#if defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__)) || \
    (defined(__APPLE__) && TARGET_OS_OSX)
#define XPUPEAK_WORKERS 1
#else
#define XPUPEAK_WORKERS 0
#endif

#if XPUPEAK_WORKERS
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <cerrno>
#include <csignal>
#include <climits>
#include <ctime>
#include <fcntl.h>
#include <pthread.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#else
#include <sys/syscall.h>
extern char **environ;
#endif
#endif
#endif

namespace xpupeak {

namespace {

WorkerLauncher g_launcher;
bool           g_haveLauncher = false;

std::mutex                     g_statusMutex;
std::map<Backend, std::string> g_runtimeStatus;

} // namespace

void setWorkerLauncher(WorkerLauncher launcher)
{
#if XPUPEAK_WORKERS
    g_launcher     = std::move(launcher);
    g_haveLauncher = true;
#else
    (void)launcher;
#endif
}

const WorkerLauncher *workerLauncher()
{
    return g_haveLauncher ? &g_launcher : nullptr;
}

bool workersInThisBuild()
{
    return XPUPEAK_WORKERS != 0;
}

std::string workerRuntimeStatus(Backend b)
{
    std::lock_guard<std::mutex> lock(g_statusMutex);
    const auto it = g_runtimeStatus.find(b);
    return it == g_runtimeStatus.end() ? std::string() : it->second;
}

#if XPUPEAK_WORKERS

namespace {

const char kWorkerFlag[] = "--worker";

// ── Frames ─────────────────────────────────────────────────────────────────

// `<kind> <length>\n`, then the payload.  Built whole and written under the
// channel's lock, so no other thread's frame lands inside it.
std::string frameOf(char kind, const std::string &payload)
{
    std::string f;
    f.reserve(payload.size() + 24);
    f += kind;
    f += ' ';
    f += std::to_string(payload.size());
    f += '\n';
    f += payload;
    return f;
}

// The supervisor's side: bytes in as the pipe gives them, frames out whole.
class FrameReader
{
public:
    // False once the stream stops reading as frames; nothing after that is
    // trusted, and what came before has been handed on.
    bool feed(const char *data, size_t n, const std::function<void(char, std::string &)> &onFrame)
    {
        buffer_.append(data, n);
        size_t at = 0;
        for (;;)
        {
            const size_t eol = buffer_.find('\n', at);
            if (eol == std::string::npos)
            {
                if (buffer_.size() - at > kMaxHeader)
                    return false;
                break;
            }
            if (eol - at < 3 || buffer_[at + 1] != ' ')
                return false;
            size_t length = 0;
            for (size_t i = at + 2; i < eol; i++)
            {
                const char c = buffer_[i];
                if (c < '0' || c > '9' || length > kMaxPayload / 10)
                    return false;
                length = length * 10 + static_cast<size_t>(c - '0');
            }
            if (length > kMaxPayload)
                return false;
            if (buffer_.size() - (eol + 1) < length)
                break;
            const char kind = buffer_[at];
            std::string payload = buffer_.substr(eol + 1, length);
            at = eol + 1 + length;
            onFrame(kind, payload);
        }
        buffer_.erase(0, at);
        return true;
    }

private:
    static constexpr size_t kMaxHeader  = 32;
    static constexpr size_t kMaxPayload = size_t(1) << 30;
    std::string buffer_;
};

// ── The inventory on the wire ──────────────────────────────────────────────
//
// Every field of a backend's listing, the raw identity included: linking
// needs it, and it goes no further than the supervisor, which makes its
// tokens under its own key.  Never written to a file, so nothing is scrubbed
// and nothing is left out; the device is not yet linked, so it has no
// processor.

std::string inventoryToWire(const BackendInventory &inv)
{
    std::ostringstream os;
    JsonWriter w(os, /*compact=*/true);
    w.beginObject();
    w.boolean("available", inv.available);
    if (inv.status != BackendStatus::COUNT) w.str("status", toString(inv.status));
    w.str("reason", inv.unavailableReason);
    w.beginArray("warnings");
    for (const std::string &s : inv.warnings) w.rawString(s);
    w.endArray();
    w.beginArray("notes");
    for (const std::string &s : inv.notes) w.rawString(s);
    w.endArray();
    w.beginArray("devices");
    for (const InventoryDevice &d : inv.devices)
    {
        w.beginObject();
        w.str("name", d.name);
        w.str("platform", d.platform);
        w.integer("platform_index", d.platformIndex);
        w.integer("index", d.index);
        w.str("type", deviceTypeString(d.type));
        w.raw("facts", factsToJson(d.facts));
        w.raw("software", softwareToJson(d.software));
        w.beginArray("properties");
        for (const DeviceProp &p : d.properties)
        {
            w.beginObject();
            w.str("key", p.key);
            w.str("value", p.value);
            w.endObject();
        }
        w.endArray();
        const DeviceIdentity &id = d.identity;
        w.beginObject("identity");
        w.str("uuid", id.uuid);
        w.str("luid", id.luid);
        w.str("pci_bus", id.pciBus);
        w.str("registry", id.registryId);
        w.boolean("host", id.host);
        w.boolean("soc_npu", id.socNpu);
        w.boolean("soc_gpu", id.socGpu);
        w.boolean("default_gpu", id.defaultGpu);
        w.boolean("soc_accelerator", id.socAccelerator);
        w.endObject();
        w.str("ext", d.ext);
        w.endObject();
    }
    w.endArray();
    w.endObject();
    return os.str();
}

bool inventoryFromWire(const std::string &payload, BackendInventory &inv)
{
    const JsonValue v = jsonParse(payload);
    if (!v.isObject())
        return false;
    inv.available         = v.flag("available");
    inv.unavailableReason = v.str("reason");
    BackendStatus status;
    if (fromString(v.str("status"), status)) inv.status = status;
    if (const JsonValue *a = v.find("warnings"))
        for (const JsonValue &x : a->items()) inv.warnings.push_back(x.asString());
    if (const JsonValue *a = v.find("notes"))
        for (const JsonValue &x : a->items()) inv.notes.push_back(x.asString());
    if (const JsonValue *a = v.find("devices"))
        for (const JsonValue &x : a->items())
        {
            InventoryDevice d;
            d.name          = x.str("name");
            d.platform      = x.str("platform");
            d.platformIndex = static_cast<int>(x.num("platform_index", -1));
            d.index         = static_cast<int>(x.num("index", -1));
            d.type          = deviceTypeFromString(x.str("type"));
            if (const JsonValue *f = x.find("facts"))
                factsFromJson(*f, d.facts);
            if (const JsonValue *s = x.find("software"))
                softwareFromJson(*s, d.software);
            if (const JsonValue *ps = x.find("properties"))
                for (const JsonValue &p : ps->items())
                    d.properties.push_back({p.str("key"), p.str("value")});
            if (const JsonValue *id = x.find("identity"))
            {
                d.identity.uuid           = id->str("uuid");
                d.identity.luid           = id->str("luid");
                d.identity.pciBus         = id->str("pci_bus");
                d.identity.registryId     = id->str("registry");
                d.identity.host           = id->flag("host");
                d.identity.socNpu         = id->flag("soc_npu");
                d.identity.socGpu         = id->flag("soc_gpu");
                d.identity.defaultGpu     = id->flag("default_gpu");
                d.identity.socAccelerator = id->flag("soc_accelerator");
            }
            d.ext = x.str("ext");
            inv.devices.push_back(std::move(d));
        }
    return true;
}

// ── How a worker ended ─────────────────────────────────────────────────────

#ifdef _WIN32

// An exit code with the top bit set is an NTSTATUS an unhandled exception
// ended the process with: 0xc0000005 is an access violation.
std::string describeExit(DWORD code)
{
    if (code & 0x80000000u)
    {
        char hex[16];
        std::snprintf(hex, sizeof hex, "0x%08lx", static_cast<unsigned long>(code));
        return std::string("crashed (exception ") + hex + ")";
    }
    return "exited with code " + std::to_string(code);
}

#else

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

#endif

// ── Spawning, the supervisor's side ────────────────────────────────────────

#ifdef _WIN32

std::wstring widen(const std::string &s, UINT codePage)
{
    if (s.empty())
        return std::wstring();
    const int n = MultiByteToWideChar(codePage, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0)
        MultiByteToWideChar(codePage, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

// One argv word as CommandLineToArgvW and the C runtime read it back:
// quoted when it holds a space, a tab or a quote, backslashes doubled only
// where they precede a quote.
std::wstring quotedArg(const std::wstring &a)
{
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos)
        return a;
    std::wstring out = L"\"";
    for (size_t i = 0;; i++)
    {
        size_t backslashes = 0;
        while (i < a.size() && a[i] == L'\\')
        {
            backslashes++;
            i++;
        }
        if (i == a.size())
        {
            out.append(backslashes * 2, L'\\');
            break;
        }
        if (a[i] == L'"')
            out.append(backslashes * 2 + 1, L'\\');
        else
            out.append(backslashes, L'\\');
        out.push_back(a[i]);
    }
    out.push_back(L'"');
    return out;
}

// Every worker is in one job that ends with this process: closing its
// handle, which the OS does however this process ends, ends them all.
HANDLE workerJob()
{
    static HANDLE job = [] {
        HANDLE j = CreateJobObjectW(nullptr, nullptr);
        if (!j)
            return j;
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = {};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(j, JobObjectExtendedLimitInformation, &info, sizeof info))
        {
            CloseHandle(j);
            j = nullptr;
        }
        return j;
    }();
    return job;
}

// An output handle the worker may inherit: this process's own may not be
// inheritable, and a handle list takes only inheritable ones.  The app opened
// from the Start menu has none, and its workers get the null device: the C
// runtime opens no fd 1 and 2 over an absent handle, and with no fd 2 to put
// its pipe in place of, ScopedConsoleMute captures nothing a vendor library
// prints -- not why LiteRT refused a graph, which GPU it took, nor that the
// GPU was lost.
HANDLE workerOutputHandle(DWORD which)
{
    HANDLE h = GetStdHandle(which), dup = nullptr;
    if (h != nullptr && h != INVALID_HANDLE_VALUE &&
        DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup, 0, TRUE,
                        DUPLICATE_SAME_ACCESS))
        return dup;
    SECURITY_ATTRIBUTES sa = {sizeof sa, nullptr, TRUE};
    h = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                    OPEN_EXISTING, 0, nullptr);
    return h == INVALID_HANDLE_VALUE ? nullptr : h;
}

#else

bool fdOpen(int fd)
{
    return fcntl(fd, F_GETFD) != -1;
}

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

#endif // _WIN32

// One worker, from start to how it ended.
class WorkerProcess
{
public:
    WorkerProcess() = default;
    WorkerProcess(const WorkerProcess &) = delete;
    WorkerProcess &operator=(const WorkerProcess &) = delete;
    ~WorkerProcess()
    {
        closeChannel();
        if (running())
            finish();
    }

    // `words`: the phase and what it is for ("list", "vulkan").  False, with
    // `error` saying why, when it could not be started.
    bool start(const WorkerLauncher &launcher, const std::vector<std::string> &words,
               const std::vector<std::string> &args, std::string &error);

    // Every frame the worker sends, to `onFrame`, until the channel closes:
    // the worker has ended, or closed it on its way out.
    void readFrames(const std::function<void(char kind, std::string &payload)> &onFrame);

    // A control line to the worker: "cancel", "pause", "resume".  False once
    // it has gone.
    bool control(const char *line) { return send(std::string(line) + "\n"); }

    // Bytes on the worker's stdin, whole: its seed, a control line.  Blocks
    // while the pipe is full, until the worker reads or has gone (false).
    bool send(const std::string &bytes);

    // Its stdin closed, which a worker that is still going takes for a
    // cancel, then its end: "crashed (signal 6, SIGABRT)", "exited with
    // code 3", "crashed (exception 0xc0000005)".
    std::string finish();

private:
    static std::vector<std::string> argvFor(const WorkerLauncher &launcher,
                                            const std::vector<std::string> &words,
                                            const std::string &channel,
                                            const std::vector<std::string> &args)
    {
        std::vector<std::string> all = launcher.head;
        if (all.empty())
            all.push_back(launcher.path);
        all.push_back(kWorkerFlag);
        all.insert(all.end(), words.begin(), words.end());
        all.push_back("--channel");
        all.push_back(channel);
        all.push_back("--");
        all.insert(all.end(), args.begin(), args.end());
        return all;
    }

#ifdef _WIN32
    bool running() const { return process_ != nullptr; }
    void closeChannel()
    {
        if (channel_) CloseHandle(channel_);
        channel_ = nullptr;
    }
    HANDLE process_ = nullptr;
    HANDLE channel_ = nullptr;   // read end
    HANDLE control_ = nullptr;   // write end: the worker's stdin
#else
    bool running() const { return pid_ > 0; }
    void closeChannel()
    {
        if (channel_ >= 0) close(channel_);
        channel_ = -1;
    }
    pid_t pid_     = -1;
    int   channel_ = -1;
    int   control_ = -1;
#endif
};

#ifdef _WIN32

bool WorkerProcess::start(const WorkerLauncher &launcher, const std::vector<std::string> &words,
                          const std::vector<std::string> &args, std::string &error)
{
    // Not inheritable as made: only the ends the worker gets are made so,
    // and only the handle list below passes them on.
    SECURITY_ATTRIBUTES sa = {sizeof sa, nullptr, FALSE};
    HANDLE chanRead = nullptr, chanWrite = nullptr, ctlRead = nullptr, ctlWrite = nullptr;
    if (!CreatePipe(&chanRead, &chanWrite, &sa, 0))
    {
        error = "Windows error " + std::to_string(GetLastError());
        return false;
    }
    if (!CreatePipe(&ctlRead, &ctlWrite, &sa, 0))
    {
        error = "Windows error " + std::to_string(GetLastError());
        CloseHandle(chanRead);
        CloseHandle(chanWrite);
        return false;
    }
    SetHandleInformation(chanWrite, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    SetHandleInformation(ctlRead, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    HANDLE out = workerOutputHandle(STD_OUTPUT_HANDLE);
    HANDLE err = workerOutputHandle(STD_ERROR_HANDLE);

    std::vector<HANDLE> handles = {ctlRead, chanWrite};
    if (out) handles.push_back(out);
    if (err) handles.push_back(err);
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<char> attrBuffer(size);
    auto attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrBuffer.data());
    const bool listed = InitializeProcThreadAttributeList(attrs, 1, 0, &size) != 0;
    bool ok = listed &&
              UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(),
                                        handles.size() * sizeof(HANDLE), nullptr, nullptr) != 0;

    STARTUPINFOEXW si = {};
    si.StartupInfo.cb         = sizeof si;
    si.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput  = ctlRead;
    si.StartupInfo.hStdOutput = out;
    si.StartupInfo.hStdError  = err;
    si.lpAttributeList        = attrs;

    // An inherited handle keeps its value, which the worker is told.
    const std::string channel = std::to_string(reinterpret_cast<uintptr_t>(chanWrite));
    std::wstring commandLine;
    const UINT argvCodePage = launcher.utf8Argv ? CP_UTF8 : CP_ACP;
    for (const std::string &a : argvFor(launcher, words, channel, args))
    {
        if (!commandLine.empty())
            commandLine += L' ';
        commandLine += quotedArg(widen(a, argvCodePage));
    }
    const std::wstring exe = widen(launcher.path, CP_UTF8);
    PROCESS_INFORMATION pi = {};
    // Suspended until it is in the job, so nothing it starts escapes it.
    ok = ok && CreateProcessW(exe.c_str(), &commandLine[0], nullptr, nullptr, TRUE,
                              EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED, nullptr, nullptr,
                              &si.StartupInfo, &pi) != 0;
    const DWORD spawnError = ok ? 0 : GetLastError();
    if (listed)
        DeleteProcThreadAttributeList(attrs);
    CloseHandle(ctlRead);
    CloseHandle(chanWrite);
    if (out) CloseHandle(out);
    if (err) CloseHandle(err);
    if (!ok)
    {
        CloseHandle(chanRead);
        CloseHandle(ctlWrite);
        error = "Windows error " + std::to_string(spawnError);
        return false;
    }
    if (HANDLE job = workerJob())
        AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    process_ = pi.hProcess;
    channel_ = chanRead;
    control_ = ctlWrite;
    return true;
}

void WorkerProcess::readFrames(const std::function<void(char, std::string &)> &onFrame)
{
    FrameReader reader;
    bool reading = true;
    char buffer[1 << 16];
    for (;;)
    {
        DWORD n = 0;
        // ERROR_BROKEN_PIPE: the worker's end is closed.
        if (!ReadFile(channel_, buffer, static_cast<DWORD>(sizeof buffer), &n, nullptr))
            break;
        if (n > 0 && reading)
            reading = reader.feed(buffer, n, onFrame);
    }
    closeChannel();
}

bool WorkerProcess::send(const std::string &bytes)
{
    if (!control_)
        return false;
    const char *p = bytes.data();
    size_t n = bytes.size();
    while (n > 0)
    {
        DWORD wrote = 0;
        const DWORD chunk = n > 0x40000000u ? 0x40000000u : static_cast<DWORD>(n);
        if (!WriteFile(control_, p, chunk, &wrote, nullptr))
            return false;
        p += wrote;
        n -= wrote;
    }
    return true;
}

std::string WorkerProcess::finish()
{
    if (control_)
        CloseHandle(control_);
    control_ = nullptr;
    WaitForSingleObject(process_, INFINITE);
    DWORD code = 0;
    const bool known = GetExitCodeProcess(process_, &code) != 0;
    CloseHandle(process_);
    process_ = nullptr;
    return known ? describeExit(code) : "ended unexpectedly";
}

#else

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

#endif // _WIN32

// ── The worker's side ──────────────────────────────────────────────────────

// Where the worker writes its frames, the one place it writes them from:
// vendor log callbacks arrive on their own threads, hence the lock.
class Channel
{
public:
    // `name` as --channel gives it.  False when it names nothing open: a
    // worker started by hand.
    bool open(const char *name)
    {
        char *end = nullptr;
        const unsigned long long value = std::strtoull(name, &end, 10);
        if (end == name || *end)
            return false;
#ifdef _WIN32
        handle_ = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(value));
        if (GetFileType(handle_) != FILE_TYPE_PIPE)
            return false;
        // Not inherited further: a process a runtime starts must not hold
        // the channel open past this one's end, which is how the supervisor
        // learns of it.
        SetHandleInformation(handle_, HANDLE_FLAG_INHERIT, 0);
#else
        fd_ = static_cast<int>(value);
        if (value > INT_MAX || !fdOpen(fd_))
            return false;
        // The same, for a process a runtime execs.
        fcntl(fd_, F_SETFD, FD_CLOEXEC);
#endif
        return true;
    }

    bool send(char kind, const std::string &payload)
    {
        const std::string f = frameOf(kind, payload);
        std::lock_guard<std::mutex> lock(mutex_);
        if (broken_)
            return false;
#ifdef _WIN32
        const char *p = f.data();
        size_t n = f.size();
        while (n > 0)
        {
            DWORD wrote = 0;
            const DWORD chunk = n > 0x40000000u ? 0x40000000u : static_cast<DWORD>(n);
            if (!WriteFile(handle_, p, chunk, &wrote, nullptr))
            {
                broken_ = true;
                return false;
            }
            p += wrote;
            n -= wrote;
        }
#else
        if (!writeAll(fd_, f.data(), f.size()))
        {
            broken_ = true;
            return false;
        }
#endif
        return true;
    }

private:
    std::mutex mutex_;
    bool broken_ = false;
#ifdef _WIN32
    HANDLE handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// This worker's channel, once open, for sendWorkerEvent(): runWorker()'s
// own, which lives as long as the process does.
Channel *g_channel = nullptr;

// The worker's diagnostics, every one as an `L` frame: the supervisor hands
// each to whatever sink it has -- the listing's, a run's RunLog -- which
// scrubs, records and shows it as one recorded in its own process.  Debug
// only under --verbose, as every sink keeps it.
class ChannelLog : public LogSink
{
public:
    explicit ChannelLog(Channel &channel) : channel_(channel) {}
    void onLog(LogLevel level, const std::string &source, const std::string &message) override
    {
        if (level == LogLevel::Debug && !verboseEnabled())
            return;
        LogEntry e;
        e.level   = level;
        e.source  = source;
        e.message = message;
        channel_.send('L', logEntryToJson(e));
    }

private:
    Channel &channel_;
};

// Everything the worker was for is down the channel by now, so it ends
// without static destructors or library finalizers: tearing runtimes down is
// where ONNX Runtime and LiteRT crash, and a crash then would read as the
// scan's.  What a library printed is flushed first, as an exit would.
[[noreturn]] void endWorker(int code)
{
    std::cout.flush();
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
    _exit(code);
}

// The supervisor's control lines.  End of file is the supervisor gone, or
// done with this worker.  A listing has nothing worth finishing for one that
// cancels, so it ends there; a run (requestCancel) stops at its next test
// boundary.
void watchControl(bool listing)
{
    char line[256];
    while (std::fgets(line, sizeof line, stdin))
    {
        if (std::strncmp(line, "cancel", 6) == 0)
        {
            requestCancel();
            if (listing)
                endWorker(1);
        }
        else if (std::strncmp(line, "pause", 5) == 0)
            setRunPaused(true);
        else if (std::strncmp(line, "resume", 6) == 0)
            setRunPaused(false);
    }
    requestCancel();
    if (listing)
        endWorker(1);
}

int workerUsage(const std::string &why)
{
    std::fprintf(stderr, "%s: --worker: %s\n", programName(), why.c_str());
    return 64;  // EX_USAGE
}

// ── A `run` worker ─────────────────────────────────────────────────────────

// The supervisor's seed, the first thing on stdin -- `S <length>\n` and a
// checkpoint document -- ahead of the control lines, which the same FILE
// goes on reading.  On stdin rather than in a file: a supervisor that dies
// leaves nothing behind, and no temporary path has to cross argv in a
// Windows code page that may not hold it.
bool readSeed(std::string &out)
{
#ifdef _WIN32
    // The bytes as sent: a text-mode stdin would read \r\n and ^Z its way.
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    char header[48];
    if (!std::fgets(header, sizeof header, stdin) || header[0] != 'S' || header[1] != ' ')
        return false;
    char *end = nullptr;
    const unsigned long long n = std::strtoull(header + 2, &end, 10);
    if (end == header + 2 || *end != '\n' || n > (1ull << 30))
        return false;
    out.assign(static_cast<size_t>(n), '\0');
    return n == 0 || std::fread(&out[0], 1, out.size(), stdin) == out.size();
}

// `--devices-resolved`, `backend:index` items as the supervisor wrote them
// (inventoryDeviceToken()).  Never empty: an empty allow-list would be every
// device.
bool parseResolvedDevices(const std::string &list, std::vector<DeviceSelector> &out)
{
    std::stringstream ss(list);
    std::string tok;
    while (std::getline(ss, tok, ','))
    {
        const size_t colon = tok.find(':');
        if (colon == std::string::npos)
            return false;
        const std::string flag = tok.substr(0, colon);
        DeviceSelector sel;
        bool known = false;
        for (size_t b = 0; b < static_cast<size_t>(Backend::COUNT); b++)
            if (flag == backendInfo(static_cast<Backend>(b)).flag)
            {
                sel.backend = static_cast<Backend>(b);
                known = true;
            }
        const char *index = tok.c_str() + colon + 1;
        char *end = nullptr;
        const long n = std::strtol(index, &end, 10);
        if (!known || end == index || *end || n < 0 || n > INT_MAX)
            return false;
        sel.index = static_cast<int>(n);
        out.push_back(sel);
    }
    return !out.empty();
}

// A `P` frame: the backend's document so far and the progress, as a
// checkpoint holds them -- and once this worker has recorded an armed crash's
// row, where, as a checkpoint's part record says it (`resumed[].skipped`),
// for the supervisor's own record.
std::string partPayload(const RunDocument &live, const RunProgress &progress,
                        const RunPlace &crashRecorded)
{
    if (crashRecorded.empty())
        return partialRunToJson(live, progress);
    RunDocument withPlace = live;
    ResumeRecord part;
    part.skipped = crashRecorded;
    withPlace.meta.resumed.push_back(part);
    return partialRunToJson(withPlace, progress);
}

std::string admissionPayload(const std::string &backend, int deviceIndex, Benchmark b)
{
    std::ostringstream os;
    JsonWriter w(os, /*compact=*/true);
    w.beginObject();
    w.str("backend", backend);
    w.integer("device_index", deviceIndex);
    w.str("benchmark", benchmarkFlag(b));
    w.endObject();
    return os.str();
}

std::string stepPayload(const std::string &backend, int deviceIndex, const std::string &step,
                        const std::string &skipped)
{
    std::ostringstream os;
    JsonWriter w(os, /*compact=*/true);
    w.beginObject();
    w.str("backend", backend);
    w.integer("device_index", deviceIndex);
    w.str("step", step);
    w.str("skipped", skipped);
    w.endObject();
    return os.str();
}

// A `run` worker past its argv and its seed: the run's options as the
// supervisor settled them, then this one backend run as runBenchmarks() runs
// each in one process -- under a RunLog and a checkpoint of its own that
// relay to the supervisor instead of keeping files.
[[noreturn]] void runOne(const BackendEntry &entry, Channel &channel, CliOptions &opts, bool mirror,
                         const std::vector<DeviceSelector> &resolved, const WorkerHostFor &hostFor,
                         const RunDocument &seed, const RunProgress &progress,
                         const CrashSite &armed, std::vector<ArmedStep> armedSteps)
{
    // The file, its save, --resume and the reports are the run's.
    opts.enableOutput = false;
    opts.outputFile.clear();
    opts.resumeFile.clear();
    opts.skipCrashed  = false;
    opts.listDevices  = false;
    opts.summary      = false;
    // The devices `--devices gpu0` stood for, as the supervisor's listing
    // linked them: a worker sees one backend, and cannot.
    if (!resolved.empty())
    {
        opts.devices = resolved;
        opts.deviceProcessors.clear();
    }
    // What the run finished on this backend, skipped as a resumed run skips it.
    opts.resume = resumeSkipFrom(progress);
    // The supervisor said so, once, of the run's --compare baseline, which
    // this backend's logger loads again.
    silenceNewerFormatNotes();
    const RunHost host = hostFor(opts);

    // Where the run's document stands in one process: the run's evidence
    // key, so this backend's devices are tokened as the run's
    // (currentEvidenceKey()), and the devices the run already has of this
    // backend, against which the checkpoint holds and finishes tests as the
    // run's would.  Nothing else of it leaves this process.
    RunDocument doc;
    doc.meta.evidenceKey = seed.meta.evidenceKey;
    doc.devices          = seed.devices;
    RunLog runLog(doc);
    // On the run's clock, from where it stood as this worker started (the
    // seed's `duration_s`): the supervisor stamps what it records as it
    // arrives, and this keeps the entries an app's events show live on the
    // same clock.
    runLog.seedPrior({}, seed.meta.durationS);
    runLog.setFallbackRenderer(host.renderLog);
    runLog.relayTo([&channel](const LogEntry &e) { channel.send('L', logEntryToJson(e)); });
    RunCheckpoint checkpoint(doc);
    RunCheckpoint::Relay relay;
    relay.write = [&channel, &checkpoint](const RunDocument &live, const RunProgress &prog) {
        channel.send('P', partPayload(live, prog, checkpoint.crashRecorded()));
    };
    relay.admitted = [&channel](const std::string &backend, int device, Benchmark b) {
        channel.send('A', admissionPayload(backend, device, b));
    };
    relay.stepBegun = [&channel](const std::string &backend, int device, const std::string &step,
                                 const std::string &skipped) {
        channel.send('B', stepPayload(backend, device, step, skipped));
    };
    relay.stepEnded = [&channel] { channel.send('C', "{}"); };
    checkpoint.relayTo(std::move(relay));
    checkpoint.seed(progress, 0.0);
    // The tests the run measured before are not this worker's to hold, as
    // they are not a resumed run's.
    checkpoint.beginPart(ResumeRecord(), seed);
    // Every crash carries its row's reason.
    if (!armed.reason.empty())
        checkpoint.armCrashSkip(armed);
    checkpoint.armSteps(std::move(armedSteps));

    std::thread(watchControl, /*listing=*/false).detach();
    const int status = runBackendHere(host, entry.id, opts, mirror, [&](const RunDocument &live) {
        // All of it, the tests a cancel cut short among them: what the
        // supervisor folds into the run, as one process folds the logger's.
        channel.send('P', partPayload(live, checkpoint.progress(), checkpoint.crashRecorded()));
    });
    std::ostringstream os;
    JsonWriter w(os, /*compact=*/true);
    w.beginObject();
    w.integer("status", status);
    w.boolean("finished", !cancelRequested());
    w.endObject();
    channel.send('D', os.str());
    endWorker(0);
}

// ── The supervisor's side of a `run` worker ─────────────────────────────────

// The run's cancel and pause, which an app sets from a thread of its own
// while the run's thread reads a worker's frames, passed on to the worker as
// control lines for as long as it runs.
class ControlForwarder
{
public:
    explicit ControlForwarder(WorkerProcess &worker) : worker_(worker), thread_([this] { loop(); }) {}
    ~ControlForwarder()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }
    ControlForwarder(const ControlForwarder &) = delete;
    ControlForwarder &operator=(const ControlForwarder &) = delete;

private:
    void loop()
    {
        bool cancelled = false, paused = false;
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_)
        {
            lock.unlock();
            if (!cancelled && cancelRequested())
            {
                cancelled = true;
                worker_.control("cancel");
            }
            else if (!cancelled && runPaused() != paused)
            {
                paused = !paused;
                worker_.control(paused ? "pause" : "resume");
            }
            lock.lock();
            wake_.wait_for(lock, std::chrono::milliseconds(50), [this] { return stop_; });
        }
    }

    WorkerProcess          &worker_;
    std::mutex              mutex_;
    std::condition_variable wake_;
    bool                    stop_ = false;
    std::thread             thread_;   // last: it starts once the rest is there
};

// Whether `progress` has `benchmark` finished on that device: the Benchmark
// a worker was last admitted to is where it died only while it is not.
bool finishedIn(const RunProgress &progress, const std::string &backend, int deviceIndex,
                const std::string &benchmark)
{
    if (progress.backendDone(backend))
        return true;
    for (const RunProgress::Device &d : progress.devices)
        if (d.backend == backend && d.deviceIndex == deviceIndex)
            return d.done || std::find(d.benchmarks.begin(), d.benchmarks.end(), benchmark) !=
                                 d.benchmarks.end();
    return false;
}

} // namespace

bool selfWorkerLauncher(const char *argv0, WorkerLauncher &out)
{
    std::string path;
#if defined(_WIN32)
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;)
    {
        const DWORD n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (n == 0)
            return false;
        if (n < buffer.size())
            break;
        if (buffer.size() >= 32768)
            return false;
        buffer.resize(buffer.size() * 2);
    }
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, buffer.data(), -1, nullptr, 0, nullptr, nullptr);
    if (bytes <= 1)
        return false;
    path.assign(static_cast<size_t>(bytes - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, buffer.data(), -1, &path[0], bytes, nullptr, nullptr);
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size + 1, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0)
        return false;
    char real[PATH_MAX];
    if (!realpath(buffer.data(), real))
        return false;
    path = real;
#else
    // The running image itself, by the link the kernel keeps to it: still
    // this build after an upgrade has replaced its file.
    if (access("/proc/self/exe", X_OK) != 0)
        return false;
    path = "/proc/self/exe";
#endif
    out.path = path;
    out.head = {argv0 && *argv0 ? std::string(argv0) : path};
    return true;
}

bool isWorkerArgv(int argc, char **argv)
{
    return argc > 1 && argv[1] && std::strcmp(argv[1], kWorkerFlag) == 0;
}

bool sendWorkerEvent(const std::string &json)
{
    return g_channel && g_channel->send('E', json);
}

int runWorker(int argc, char **argv, const WorkerHostFor &hostFor)
{
    // --worker <phase> <backend> [the run phase's own] --channel <n> -- <the run's options>
    if (argc < 4)
        return workerUsage("expected a phase and a backend");
    const std::string phase = argv[2];
    if (phase != "list" && phase != "run")
        return workerUsage("unknown phase '" + phase + "'");
    const bool running = phase == "run";
    const BackendEntry *entry = nullptr;
    for (const BackendEntry &be : backendRegistry())
        if (std::strcmp(backendInfo(be.id).flag, argv[3]) == 0)
            entry = &be;
    if (!entry)
        return workerUsage(std::string("no backend '") + argv[3] + "' in this build");
    const char *channelName = nullptr, *program = nullptr, *resolvedList = nullptr;
    bool mirror = false;
    int i = 4;
    for (; i < argc; i++)
    {
        if (std::strcmp(argv[i], "--") == 0)
        {
            i++;
            break;
        }
        if (std::strcmp(argv[i], "--channel") == 0 && i + 1 < argc)
            channelName = argv[++i];
        else if (running && std::strcmp(argv[i], "--program") == 0 && i + 1 < argc)
            program = argv[++i];
        else if (running && std::strcmp(argv[i], "--mirror") == 0)
            mirror = true;
        else if (running && std::strcmp(argv[i], "--devices-resolved") == 0 && i + 1 < argc)
            resolvedList = argv[++i];
        else
            return workerUsage(std::string("unknown option '") + argv[i] + "'");
    }
    // The supervisor's name for the program, which its messages give: the
    // CLI's argv[0] already is, but a host may start another executable.
    if (program)
        setProgramName(program);
    std::vector<DeviceSelector> resolved;
    if (resolvedList && !parseResolvedDevices(resolvedList, resolved))
        return workerUsage(std::string("cannot read --devices-resolved '") + resolvedList + "'");
    Channel channel;
    if (!channelName || !channel.open(channelName))
        return workerUsage("no channel to write to");
#ifndef _WIN32
    // A supervisor that has gone makes a write fail, not end this process.
    std::signal(SIGPIPE, SIG_IGN);
#endif

    // A run's seed, before anything can send a frame: the supervisor writes
    // all of it before it reads one.
    RunDocument seed;
    RunProgress progress;
    CrashSite   armed;
    std::vector<ArmedStep> armedSteps;
    if (running)
    {
        std::string text, why;
        if (!readSeed(text))
            return workerUsage("no seed on stdin");
        if (!parsePartialJson(text, "the seed", seed, progress, why, &armed, &armedSteps))
            return workerUsage(why);
    }

    // The run's options, parsed as the run parsed them: the runtimes' own
    // and --verbose are what a scan reads, and a run reads them all.
    std::vector<char *> runArgv = {argv[0]};
    for (; i < argc; i++)
        runArgv.push_back(argv[i]);
    CliOptions opts;
    std::string error;
    if (!parseCliOptionsNoExit(static_cast<int>(runArgv.size()), runArgv.data(), opts, error))
    {
        std::fputs(error.c_str(), stderr);
        return 64;
    }
    setVerbose(opts.verbose);
    configureBackends(opts);
    // From here on this process ends by endWorker(), never by returning.
    g_channel = &channel;
    if (running)
        runOne(*entry, channel, opts, mirror, resolved, hostFor, seed, progress, armed,
               std::move(armedSteps));

    std::thread(watchControl, /*listing=*/true).detach();
    ChannelLog log(channel);
    setLogSink(&log);

    // Today's scan, of this one backend: no launcher is set in a worker, so
    // it runs here.
    const Backend b = entry->id;
    const std::vector<BackendInventory> invs =
        enumerateBackends([b](Backend x) { return x == b; }, {});
    if (!invs.empty())
        channel.send('I', inventoryToWire(invs.front()));
    if (entry->runtimeStatus)
    {
        std::ostringstream os;
        JsonWriter w(os, /*compact=*/true);
        w.beginObject();
        entry->runtimeStatus(w);
        w.endObject();
        channel.send('R', os.str());
    }
    channel.send('D', "{\"status\":0,\"finished\":true}");
    endWorker(0);
}

BackendInventory listInWorker(Backend b, const std::vector<std::string> &args)
{
    BackendInventory inv;
    inv.id = b;
    // What this process has printed so far goes out ahead of anything the
    // worker prints.
    std::cout.flush();
    std::fflush(stdout);
    std::fflush(stderr);

    // A scan that ends without its runtime's status leaves it saying why, not
    // what the scan before it loaded.
    bool reported = false;
    const auto unreported = [&](const std::string &why) {
        bool loadsRuntime = false;
        for (const BackendEntry &be : backendRegistry())
            loadsRuntime |= be.id == b && be.runtimeStatus != nullptr;
        if (reported || !loadsRuntime)
            return;
        std::ostringstream os;
        JsonWriter w(os, /*compact=*/true);
        w.beginObject();
        w.boolean("available", false);
        w.str("version", "");
        w.str("path", "");
        w.str("error", why);
        w.endObject();
        std::lock_guard<std::mutex> lock(g_statusMutex);
        g_runtimeStatus[b] = os.str();
    };

    WorkerProcess worker;
    std::string error;
    const WorkerLauncher *launcher = workerLauncher();
    if (!launcher || !worker.start(*launcher, {"list", backendInfo(b).flag}, args, error))
    {
        inv.unavailable(BackendStatus::Failed, "the device scan could not start (" + error + ")");
        unreported(inv.unavailableReason);
        return inv;
    }
    BackendInventory listed;
    bool haveListing = false, done = false;
    worker.readFrames([&](char kind, std::string &payload) {
        switch (kind)
        {
        case 'L':
        {
            LogEntry e;
            if (logEntryFromJson(payload, e))
                logMessage(e.level, e.source, std::move(e.message));
            break;
        }
        case 'I':
            haveListing = inventoryFromWire(payload, listed);
            break;
        case 'R':
        {
            std::lock_guard<std::mutex> lock(g_statusMutex);
            g_runtimeStatus[b] = payload;
            reported = true;
            break;
        }
        case 'D':
            done = true;
            break;
        default:
            break;
        }
    });
    const std::string ended = worker.finish();
    if (!done)
    {
        inv.unavailable(BackendStatus::Failed, "the device scan " + ended);
        unreported(inv.unavailableReason);
        return inv;
    }
    if (!haveListing)
    {
        inv.unavailable(BackendStatus::Failed, "the device scan sent no listing");
        unreported(inv.unavailableReason);
        return inv;
    }
    listed.id = b;
    return listed;
}

namespace {

// One `run` worker of a backend, from its start to how it ended.
struct Attempt
{
    bool        started = false;
    std::string error;                 // why it did not start
    bool        done = false;          // it sent `D`
    bool        finished = false;
    int         status = 0;
    bool        crashTaken = false;       // it recorded the crashed row it was armed with
    bool        userCrashTaken = false;   // ... and that was the --skip-crashed row
    std::string ended;                 // how its process ended: "crashed (signal 6, SIGABRT)"
    // The Benchmark it was last admitted to and had not finished, and the
    // last test its log scoped to there: where it died, if it did.
    bool        inBenchmark = false;
    int         deviceIndex = -1;
    std::string benchmark;
    std::string test;
    // The risky step it last began and had not ended (Peak::riskyStep), the
    // backend's words for it and for passing over it: where it died, if it
    // did outside a Benchmark.
    bool        inStep = false;
    int         stepDevice = -1;
    std::string step;
    std::string stepSkipped;
};

// Start a worker for backend `b` seeded with the run as `doc` and the
// checkpoint have it and armed with `armed` -- `userArm` when that is the
// crash --resume --skip-crashed armed -- and with `steps`, the risky steps
// the workers before it died at, and take its frames into the run until it
// ends.  `part` is what its last `P` held.
Attempt runAttempt(const RunHost &host, Backend b, const std::vector<std::string> &args,
                   const CliOptions &opts, const RunDocument &doc, const CrashSite *armed,
                   bool userArm, const std::vector<ArmedStep> &steps, RunDocument &part)
{
    Attempt a;
    const std::string name = backendInfo(b).name;
    RunLog        *runLog     = RunLog::current();
    RunCheckpoint *checkpoint = RunCheckpoint::current();
    const bool     mirror     = opts.verbose && opts.enableOutput;
    // What this process has printed so far goes out ahead of anything the
    // worker prints.
    std::cout.flush();
    std::fflush(stdout);
    std::fflush(stderr);

    // The seed: the run's key, and what the run has of this backend --
    // devices measured and progress, from a part before or this backend's
    // worker before, whose crash `armed` then is.
    RunDocument seed;
    seed.meta.evidenceKey = doc.meta.evidenceKey;
    // And where the run's clock stands, which the worker's log goes on from.
    if (runLog)
        seed.meta.durationS = runLog->elapsedS();
    for (const DeviceResult &d : doc.devices)
        if (d.backend == name)
            seed.devices.push_back(d);
    RunProgress progress;
    if (checkpoint)
        for (const RunProgress::Device &d : checkpoint->progress().devices)
            if (d.backend == name)
                progress.devices.push_back(d);

    std::vector<std::string> words = {"run", backendInfo(b).flag, "--program", programName()};
    if (mirror)
        words.push_back("--mirror");
    if (!opts.deviceProcessors.empty())
    {
        std::string list;
        for (const DeviceSelector &sel : opts.devices)
            list += (list.empty() ? "" : ",") + inventoryDeviceToken(sel.backend, sel.index);
        words.push_back("--devices-resolved");
        words.push_back(list);
    }

    WorkerProcess worker;
    const WorkerLauncher *launcher = workerLauncher();
    if (!launcher || !worker.start(*launcher, words, args, a.error))
        return a;
    a.started = true;
    // A worker that dies first fails the write; its end says how.
    worker.send(frameOf('S', partialRunToJson(seed, progress, armed, &steps)));

    ControlForwarder forward(worker);
    worker.readFrames([&](char kind, std::string &payload) {
        switch (kind)
        {
        case 'L':
        {
            // A reading line stays off the document of a run without
            // --verbose, as the logger keeps it there (mirrorToRunLog).
            LogEntry e;
            if (!logEntryFromJson(payload, e))
                break;
            // The test the open Benchmark was in, by the log, as crashSite()
            // reads a sidecar: its variant and facet place a crashed row.
            if (a.inBenchmark && e.source.empty() && !e.test.empty() && e.backend == name &&
                e.deviceIndex == a.deviceIndex)
                a.test = e.test;
            if (runLog)
                runLog->relayed(e, mirror || !logger::isReadingLine(e));
            break;
        }
        case 'A':
        {
            const JsonValue v = jsonParse(payload);
            if (!v.isObject())
                break;
            a.inBenchmark = true;
            a.deviceIndex = static_cast<int>(v.num("device_index", -1));
            a.benchmark   = v.str("benchmark");
            a.test.clear();
            // Past any step it was in: the Benchmark is where it is now.
            a.inStep = false;
            break;
        }
        case 'B':
        {
            const JsonValue v = jsonParse(payload);
            if (!v.isObject())
                break;
            a.inStep      = true;
            a.stepDevice  = static_cast<int>(v.num("device_index", -1));
            a.step        = v.str("step");
            a.stepSkipped = v.str("skipped");
            break;
        }
        case 'C':
            a.inStep = false;
            break;
        case 'P':
        {
            RunDocument p;
            RunProgress prog;
            std::string why;
            if (!parsePartialJson(payload, "the " + name + " backend's part", p, prog, why))
                break;
            // Where --skip-crashed's row went, for this part's `resumed`
            // record; a respawned worker's crashed row is not that.
            if (!p.meta.resumed.empty() && !p.meta.resumed.back().skipped.empty())
            {
                a.crashTaken = true;
                if (userArm)
                {
                    a.userCrashTaken = true;
                    if (checkpoint)
                        checkpoint->noteCrashRecorded(p.meta.resumed.back().skipped);
                }
            }
            if (a.inBenchmark && finishedIn(prog, name, a.deviceIndex, a.benchmark))
                a.inBenchmark = false;
            // One process writes nothing once a cancel is asked (Peak::
            // admit's guard, the logger's scopes): a cancelled run's
            // checkpoint is what the cancel found, and so it is here.
            if (checkpoint && !cancelRequested())
                checkpoint->relayed(name, prog, p);
            part = std::move(p);
            break;
        }
        case 'D':
        {
            const JsonValue v = jsonParse(payload);
            a.status   = static_cast<int>(v.num("status", 0));
            a.finished = v.flag("finished");
            a.done     = true;
            break;
        }
        case 'E':
            if (host.relayEvent)
                host.relayEvent(payload);
            break;
        default:
            break;
        }
    });
    a.ended = worker.finish();
    return a;
}

// "crashed (signal 6, SIGABRT)" as a crashed row says it: "crashed here
// (signal 6, SIGABRT)".
std::string endedHere(const std::string &ended)
{
    const size_t detail = ended.find(" (");
    if (detail == std::string::npos)
        return ended + " here";
    return ended.substr(0, detail) + " here" + ended.substr(detail);
}

// "crashed (signal 6, SIGABRT)" as the worker after it gives it in a reason
// of its own: "signal 6, SIGABRT"; "exited with code 1" as "exit code 1".
std::string endedBriefly(const std::string &ended)
{
    const std::string exited = "exited with code ";
    if (startsWith(ended, exited))
        return "exit code " + ended.substr(exited.size());
    const size_t open = ended.find(" ("), close = ended.rfind(')');
    if (open != std::string::npos && close != std::string::npos && close > open + 2)
        return ended.substr(open + 2, close - open - 2);
    return ended;
}

// How many times one backend's worker is started again after crashing in a
// Benchmark or a risky step.  Each crash costs a runtime brought up again, and on macOS the
// crash reporter's second or two; a runtime that has crashed in this many
// Benchmarks is broken through and through, and the rest of the run is
// worth more than its remaining rows.  A few independent faults -- one bad
// kernel each -- still get a row each.
constexpr int kMaxRespawns = 8;

} // namespace

int runInWorker(const RunHost &host, Backend b, const std::vector<std::string> &args,
                const CliOptions &opts, RunDocument &doc)
{
    const std::string name = backendInfo(b).name;
    RunCheckpoint *checkpoint = RunCheckpoint::current();
    // --resume --skip-crashed: the crash armed for the first Benchmark the
    // run admits, which may be this backend's.
    std::optional<CrashSite> userArm;
    if (checkpoint && checkpoint->takeCrashSkip())
        userArm = checkpoint->crash();
    // A crash of this backend's own worker, which the next one records in
    // its place (Peak::admit) and goes on past.
    std::optional<CrashSite> respawnArm;
    std::string armedAt;
    // The risky steps outside every Benchmark its workers died at, every one
    // passed over by each worker after (Peak::riskyStep): an fp8_e4m3 probe
    // and then an fp8_e5m2 one may each end a worker.
    std::vector<ArmedStep> armedSteps;
    int status = 0, respawns = 0;
    // The backend stops here: what its devices measured stays, and the file
    // says it did not run to its end.
    const auto stopped = [&](const std::string &how) {
        doc.backendOutcome(name, BackendStatus::Failed, "its process " + how);
    };
    for (;;)
    {
        const bool       armIsUser = !respawnArm && userArm;
        const CrashSite *arm = respawnArm ? &*respawnArm : userArm ? &*userArm : nullptr;
        RunDocument part;
        const Attempt a = runAttempt(host, b, args, opts, doc, arm, armIsUser, armedSteps, part);
        if (a.userCrashTaken)
            userArm.reset();
        if (!a.started)
        {
            XPUPEAK_LOG(Error, "the %s backend's process could not start (%s)", name.c_str(),
                        a.error.c_str());
            stopped("could not start (" + a.error + ")");
            status |= 1;
            break;
        }
        // Its readings, as one process folds a backend's logger's in -- of a
        // worker that died, what its last part held: every Benchmark it
        // finished.  A worker started after it measures only what it had not,
        // and its devices fold into the same ones.
        doc.append(part);
        if (a.done)
        {
            status |= a.status;
            // Ran to its end: a resumed run does not start it again, whether
            // or not it opened a backend scope to say so.
            if (a.finished && checkpoint && !checkpoint->progress().backendDone(name) &&
                !cancelRequested())
                checkpoint->backendFinished(name, RunDocument());
            break;
        }

        // It died.  One process would have died with it, so the run's status
        // says so whatever the backend measured after.
        status |= 1;
        // Its Core ML compile cache, which it had no chance to clear: filed
        // under the process name, which a worker shares with this one.
        purgeCoreMLCompileCache();
        const char *kept = "its results up to the last finished test are kept";
        // Outside a Benchmark and every risky step -- bringing a runtime or a
        // device up -- a worker started again would die there again, with
        // nothing to skip.
        if (!a.inBenchmark && !a.inStep)
        {
            XPUPEAK_LOG(Error, "the %s backend's process %s; %s", name.c_str(), a.ended.c_str(),
                        kept);
            stopped(a.ended);
            break;
        }
        // In a risky step and no Benchmark: a probe as a device opens, which
        // the next worker passes over instead.
        const bool atStep = !a.inBenchmark;
        const std::string where =
            atStep ? a.step + " on device " + std::to_string(a.stepDevice)
                   : "in " + a.benchmark + " on device " + std::to_string(a.deviceIndex);
        const std::string site = std::to_string(a.deviceIndex) + "/" + a.benchmark;
        if (cancelRequested())
        {
            XPUPEAK_LOG(Error, "the %s backend's process %s %s; the run was cancelled, so %s",
                        name.c_str(), a.ended.c_str(), where.c_str(), kept);
            stopped(a.ended);
            break;
        }
        // A worker passes over every step it was armed with, so dying at one
        // again is a worker that did not, and starting another would loop.
        bool stepArmed = false;
        if (atStep)
            for (const ArmedStep &st : armedSteps)
                stepArmed |= st.deviceIndex == a.stepDevice && st.step == a.step;
        if (stepArmed)
        {
            XPUPEAK_LOG(Error, "the %s backend's process %s %s again, where the one before it "
                        "ended, so the backend stops there; %s",
                        name.c_str(), a.ended.c_str(), where.c_str(), kept);
            stopped(a.ended);
            break;
        }
        // The next worker records the Benchmark it was armed with in place of
        // running it, so it is never admitted there again: dying there again
        // is a worker that did not take its arm, and starting a third would
        // only loop.
        if (!atStep && respawnArm && site == armedAt)
        {
            XPUPEAK_LOG(Error, "the %s backend's process %s %s again, where the one before it "
                        "crashed, so the backend stops there; %s",
                        name.c_str(), a.ended.c_str(), where.c_str(), kept);
            stopped(a.ended);
            break;
        }
        if (respawns >= kMaxRespawns)
        {
            XPUPEAK_LOG(Error, "the %s backend's process %s %s, its %d%s crash in this run, so "
                        "the backend stops there; %s",
                        name.c_str(), a.ended.c_str(), where.c_str(), respawns + 1,
                        respawns + 1 == 2 ? "nd" : respawns + 1 == 3 ? "rd" : "th", kept);
            stopped(a.ended);
            break;
        }
        if (atStep)
        {
            XPUPEAK_LOG(Error, "the %s backend's process %s %s; the backend goes on in a new "
                        "process, with %s",
                        name.c_str(), a.ended.c_str(), where.c_str(),
                        a.stepSkipped.empty() ? "that step passed over" : a.stepSkipped.c_str());
            ArmedStep st;
            st.backend     = name;
            st.deviceIndex = a.stepDevice;
            st.step        = a.step;
            st.ended       = endedBriefly(a.ended);
            armedSteps.push_back(std::move(st));
            // A crashed row it was armed with and recorded is in the part it
            // sent, finished there: armed again, the next worker would record
            // it at the first Benchmark it is admitted to instead.
            if (a.crashTaken)
                respawnArm.reset();
            respawns++;
            continue;
        }
        XPUPEAK_LOG(Error, "the %s backend's process %s %s; the backend goes on in a new "
                    "process, with that test recorded as crashed",
                    name.c_str(), a.ended.c_str(), where.c_str());
        CrashSite crash;
        crash.backend     = name;
        crash.deviceIndex = a.deviceIndex;
        const std::string test = a.test.empty() ? a.benchmark : a.test;
        const size_t at = test.find('@');
        crash.testId  = test.substr(0, at);
        crash.variant = at == std::string::npos ? "" : test.substr(at + 1);
        crash.reason  = "the " + name + " backend's process " + endedHere(a.ended) +
                        ", so this was not run again";
        respawnArm = crash;
        armedAt    = site;
        respawns++;
    }
    // Armed for the first Benchmark admitted, and this backend admitted
    // none: the next backend's first is where, as in one process.
    if (userArm && checkpoint)
        checkpoint->armCrashSkip(*userArm);
    return status;
}

#else // !XPUPEAK_WORKERS

bool selfWorkerLauncher(const char *, WorkerLauncher &)
{
    return false;
}

bool isWorkerArgv(int, char **)
{
    return false;
}

int runWorker(int, char **, const WorkerHostFor &)
{
    return 64;
}

BackendInventory listInWorker(Backend b, const std::vector<std::string> &)
{
    BackendInventory inv;
    inv.id = b;
    return inv;
}

bool sendWorkerEvent(const std::string &)
{
    return false;
}

int runInWorker(const RunHost &, Backend, const std::vector<std::string> &, const CliOptions &,
                RunDocument &)
{
    return 1;
}

#endif // XPUPEAK_WORKERS

} // namespace xpupeak
