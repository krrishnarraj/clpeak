// The desktop app's workers: finding the worker host, `xpupeak-engine`, and
// xpupeak_engine_main, the entry it calls in each worker (xpupeak_ffi.h).
//
// The app calls this library in its own process, which then only
// supervises: every backend's device scan and every backend's run happen in
// a worker of their own (include/common/run_workers.h).  Two reasons, each
// enough.  The app's process holds a GUI toolkit, a GL driver and whatever
// those load, and a vendor runtime loaded beside them can break on it: on a
// Radeon 890M with a user-local ROCm, HIP's first stream compiles its blit
// kernels with LLVM, and inside the GUI that compile failed LLVM's own
// verifier ("Attribute list does not match Module context!") while the CLI
// was fine -- Mesa's radeonsi, drawing the app's window, had already loaded
// the system LLVM.  And two runtimes can break each other the same way
// (Debian's ROCm comgr and Mesa Rusticl share one libLLVM), so each backend
// is alone with its own, and a native crash costs that backend, not the app.

#include "xpupeak_ffi.h"
#include "launch.h"

#include <common/diagnostics.h>
#include <common/options.h>
#include <common/run_workers.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <climits>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace
{

// This process is a worker (xpupeak_engine_main ran): it starts none.
std::atomic<bool> g_isWorker{false};

#ifdef _WIN32

const char kHostName[] = "xpupeak-engine.exe";
const char kSeparators[] = "\\/";   // the first is the one joined with

std::string utf8(const wchar_t *w)
{
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1)
        return std::string();
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
    return s;
}

std::wstring wide(const std::string &s)
{
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1)
        return std::wstring();
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}

// A module's file, UTF-8: nullptr is the executable.
std::string moduleFile(HMODULE module)
{
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;)
    {
        const DWORD n = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (n == 0)
            return std::string();
        if (n < buffer.size())
            return utf8(buffer.data());
        if (buffer.size() >= 32768)
            return std::string();
        buffer.resize(buffer.size() * 2);
    }
}

std::string thisLibrary()
{
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&thisLibrary), &self))
        return std::string();
    return moduleFile(self);
}

std::string thisExecutable()
{
    return moduleFile(nullptr);
}

bool isFile(const std::string &path)
{
    const DWORD attrs = GetFileAttributesW(wide(path).c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

#else

const char kHostName[] = "xpupeak-engine";
const char kSeparators[] = "/";   // the first is the one joined with

std::string realPath(const char *path)
{
    char real[PATH_MAX];
    return path && realpath(path, real) ? std::string(real) : std::string(path ? path : "");
}

// The file the dynamic loader mapped this library from, resolved: dladdr
// gives it as it was opened, which may be relative or a framework's link.
std::string thisLibrary()
{
    Dl_info info;
    if (!dladdr(reinterpret_cast<const void *>(&thisLibrary), &info) || !info.dli_fname)
        return std::string();
    return realPath(info.dli_fname);
}

std::string thisExecutable()
{
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size + 1, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0)
        return std::string();
    return realPath(buffer.data());
#else
    return realPath("/proc/self/exe");
#endif
}

bool isFile(const std::string &path)
{
    return access(path.c_str(), X_OK) == 0;
}

#endif

std::string dirOf(const std::string &path)
{
    const size_t sep = path.find_last_of(kSeparators);
    return sep == std::string::npos ? std::string() : path.substr(0, sep);
}

// Where the worker host is, by the layouts that put it beside this library:
// the library's directory (a flat Windows bundle, a build tree), its parent
// (a Linux bundle: lib/libxpupeak_ffi.so under the bundle's root), an Apple
// framework's directory (the build tree) and the app's Contents/MacOS beside
// its Contents/Frameworks, then the executable's own directory.  Empty when
// none holds it.
std::string findHost(const std::string &library)
{
    std::vector<std::string> dirs;
    if (!library.empty())
    {
        const std::string dir = dirOf(library);
        dirs.push_back(dir);
        dirs.push_back(dirOf(dir));
        // .../xpupeak_ffi.framework/Versions/A/xpupeak_ffi
        const size_t framework = library.rfind(".framework/");
        if (framework != std::string::npos)
        {
            const std::string holder = dirOf(library.substr(0, framework));
            dirs.push_back(holder);
            dirs.push_back(dirOf(holder) + "/MacOS");
        }
    }
    dirs.push_back(dirOf(thisExecutable()));
    for (const std::string &d : dirs)
    {
        if (d.empty())
            continue;
        const std::string candidate = d + kSeparators[0] + kHostName;
        if (isFile(candidate))
            return candidate;
    }
    return std::string();
}

struct HostFound
{
    std::string host;
    std::string library;
};

// Looked for once: what a bundle holds does not change while it runs.
const HostFound &hostFound()
{
    static const HostFound found = [] {
        HostFound f;
        f.library = thisLibrary();
        f.host    = f.library.empty() ? std::string() : findHost(f.library);
        if (f.host.empty())
            XPUPEAK_LOG(Warning,
                        "no %s beside %s or the app: every backend's scan and run happen in the "
                        "app's own process, where a runtime that crashes ends the app",
                        kHostName, f.library.empty() ? "this library" : f.library.c_str());
        return f;
    }();
    return found;
}

std::mutex g_launcherMutex;

// What a worker's events go out on: the supervisor's channel, as `E` frames.
void sendToSupervisor(void *, char *json)
{
    if (!json)
        return;
    xpupeak::sendWorkerEvent(json);
    xpupeak_free_string(json);
}

RunHost workerHost(const CliOptions &)
{
    return eventHost(&sendToSupervisor, nullptr);
}

int usage(const std::string &why)
{
    std::fprintf(stderr,
                 "xpupeak-engine: %s\n"
                 "usage: xpupeak-engine <xpupeak_ffi library> [--set-onnx-library PATH] "
                 "[--set-onnx-ep [!]NAME=PATH]... [--set-onnx-winml PATH] "
                 "[--set-litert-library PATH] [--set-litert-npu-dir DIR] "
                 "[--set-webgpu-library PATH] --worker ...\n",
                 why.c_str());
    return 64;  // EX_USAGE
}

} // namespace

bool appWorkersOn()
{
    if (!xpupeak::workersInThisBuild() || g_isWorker.load())
        return false;
    const HostFound &found = hostFound();
    if (found.host.empty())
        return false;
    xpupeak::WorkerLauncher launcher;
    launcher.path     = found.host;
    launcher.head     = {found.host, found.library};
    launcher.utf8Argv = true;
    for (std::string &a : runtimeSetupArgs())
        launcher.head.push_back(std::move(a));
    // Set only when it changes: a worker reads the launcher as it starts, and
    // the setup changes only between runs.
    std::lock_guard<std::mutex> lock(g_launcherMutex);
    const xpupeak::WorkerLauncher *current = xpupeak::workerLauncher();
    if (!current || current->head != launcher.head)
        xpupeak::setWorkerLauncher(std::move(launcher));
    return true;
}

int xpupeak_engine_main(int argc, const char **argv)
{
    g_isWorker.store(true);
    // The runtime setup first, through the setters the app's process calls,
    // so it stays out of the run's options -- which a run records.
    std::string epSpec;
    int i = 0;
    for (; i < argc && std::strcmp(argv[i], "--worker") != 0; i++)
    {
        const char *a = argv[i];
        if (i + 1 >= argc)
            return usage(std::string("missing value for ") + a);
        const char *v = argv[++i];
        if (!std::strcmp(a, "--set-onnx-library"))
            xpupeak_set_onnx_library(v);
        else if (!std::strcmp(a, "--set-onnx-ep"))
            epSpec += (epSpec.empty() ? "" : "\n") + std::string(v);
        else if (!std::strcmp(a, "--set-onnx-winml"))
            xpupeak_set_onnx_winml(1, v);
        else if (!std::strcmp(a, "--set-litert-library"))
            xpupeak_set_litert_library(v);
        else if (!std::strcmp(a, "--set-litert-npu-dir"))
            xpupeak_set_litert_npu_dir(v);
        else if (!std::strcmp(a, "--set-webgpu-library"))
            xpupeak_set_webgpu_library(v);
        else
            return usage(std::string("unknown option ") + a);
    }
    if (i >= argc)
        return usage("no --worker");
    if (!epSpec.empty())
        xpupeak_set_onnx_ep_libraries(epSpec.c_str());

    // The worker itself, named as the app names its runs' program.  Its
    // backend's events go to the supervisor, which hands them to the app's
    // callback; everything else it sends is the run's (run_workers.h).
    std::vector<char *> workerArgv = {const_cast<char *>("xpupeak")};
    for (; i < argc; i++)
        workerArgv.push_back(const_cast<char *>(argv[i]));
    return xpupeak::runWorker(static_cast<int>(workerArgv.size()), workerArgv.data(),
                              &workerHost);
}
