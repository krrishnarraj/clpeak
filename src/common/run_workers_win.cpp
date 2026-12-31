// A worker's process on Windows: started, read, written to and waited for.
// Linux's and macOS's is run_workers_posix.cpp, and run_workers_internal.h
// declares what both define.

#include <cstdint>
#include <cstdio>

#include "run_workers_internal.h"

namespace xpupeak {

namespace {

// ── How a worker ended ─────────────────────────────────────────────────────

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

// ── Spawning, the supervisor's side ────────────────────────────────────────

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

} // namespace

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

} // namespace xpupeak
