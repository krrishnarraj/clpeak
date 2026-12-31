// Exercise the Windows GUI subsystem as well as the normal console build.
#include <common/console_mute.h>
#include <common/diagnostics.h>

#include <cstdio>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

using Mute = xpupeak::ScopedConsoleMute;

// Take the same stderr bypass as verbose terminal rendering. A writer can
// hold the stream lock across the whole fwrite while the pipe fills.
struct Sink : xpupeak::LogSink
{
    void onLog(xpupeak::LogLevel, const std::string &, const std::string &) override
    {
        xpupeak::stderrWrite("");
    }
};

#ifdef _WIN32
bool aligned(DWORD which, FILE *stream)
{
    return GetStdHandle(which) == reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stream)));
}
#endif

bool capture()
{
    Mute outer(Mute::Capture::Always, {}, true);
    std::fputs("before\n", stderr);
    Mute inner(Mute::Capture::Always, {"last"});
#ifdef _WIN32
    if (!aligned(STD_OUTPUT_HANDLE, stdout) || !aligned(STD_ERROR_HANDLE, stderr)) return false;
    DWORD written = 0;
    if (!WriteFile(GetStdHandle(STD_ERROR_HANDLE), "raw\n", 4, &written, nullptr) || written != 4)
        return false;
    const int held = _dup(_fileno(stderr));
#else
    const int held = dup(fileno(stderr));
#endif
    if (held < 0) return false;
    // Console data may contain NULs and even the old end marker. Stopping
    // there would strand the writer once the rest of the output fills the pipe.
    const char binary[] = "prefix\0\x01xpupeak-console-end\x01\0suffix\n";
    std::string lines(binary, sizeof binary - 1);
    for (int i = 0; i < 8192; ++i)
        lines += "large output across pipe and reader boundaries\n";
    std::fwrite(lines.data(), 1, lines.size(), stderr);
    std::fputs("last", stderr);
    inner.finish();
    inner.finish();
#ifdef _WIN32
    _close(held);
    if (!aligned(STD_ERROR_HANDLE, stderr)) return false;
    lines.insert(0, "raw\n");
#else
    close(held);
#endif
    std::fputs("after\n", stderr);
    outer.finish();
    return inner.sawWatched() && inner.text() == lines + "last\n" &&
           outer.text() == "before\nafter\n" && xpupeak::realStderrFd() == -1;
}

int check()
{
    Sink sink;
    xpupeak::setLogSink(&sink);
    xpupeak::setVerbose(true);
    if (!capture()) return 1;
    xpupeak::setVerbose(false);
    if (!capture()) return 2;
#ifdef _WIN32
    // A host may own a separate Win32 handle. Restore it even when a
    // non-verbose scope redirects the CRT to NUL instead of a pipe.
    HANDLE host = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              nullptr, OPEN_EXISTING, 0, nullptr);
    if (host == INVALID_HANDLE_VALUE || !SetStdHandle(STD_ERROR_HANDLE, host)) return 3;
    {
        Mute quiet;
        if (!aligned(STD_ERROR_HANDLE, stderr)) return 4;
    }
    if (GetStdHandle(STD_ERROR_HANDLE) != host) return 5;
    SetStdHandle(STD_ERROR_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(stderr))));
    CloseHandle(host);
#endif
    xpupeak::setLogSink(nullptr);
    return 0;
}

} // namespace

#ifdef XPUPEAK_TEST_GUI
int WINAPI WinMain(HINSTANCE, HINSTANCE, LPSTR, int) { return check(); }
#else
int main() { return check(); }
#endif
