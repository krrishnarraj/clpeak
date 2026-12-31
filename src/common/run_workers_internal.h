#ifndef XPUPEAK_RUN_WORKERS_INTERNAL_H
#define XPUPEAK_RUN_WORKERS_INTERNAL_H

// What the files behind include/common/run_workers.h share.  run_workers.cpp
// is the supervisor and run_workers_worker.cpp the worker's side,
// run_workers_wire.cpp what the two send each other, and
// run_workers_posix.cpp and run_workers_win.cpp a worker's process as each
// system starts and ends it.

#include <common/inventory.h>
#include <common/run_workers.h>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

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
#else
#include <sys/types.h>
#include <unistd.h>
#endif

namespace xpupeak {

inline const char kWorkerFlag[] = "--worker";

// ── Frames ─────────────────────────────────────────────────────────────────

std::string frameOf(char kind, const std::string &payload);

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

std::string inventoryToWire(const BackendInventory &inv);
bool inventoryFromWire(const std::string &payload, BackendInventory &inv);

#ifndef _WIN32
// ── File descriptors, on both sides ────────────────────────────────────────

bool fdOpen(int fd);
bool writeAll(int fd, const char *p, size_t n);
#endif

// ── A worker's process, the supervisor's side ──────────────────────────────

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

} // namespace xpupeak

#endif // XPUPEAK_WORKERS

#endif // XPUPEAK_RUN_WORKERS_INTERNAL_H
