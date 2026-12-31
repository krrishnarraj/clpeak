// The worker's side of a backend's process (include/common/run_workers.h):
// its channel, its control lines, and runWorker(), its whole life.  The
// supervisor is run_workers.cpp, and run_workers_internal.h names the other
// files.

#include <common/run_workers.h>

#include <common/backend_registry.h>
#include <common/diagnostics.h>
#include <common/json_writer.h>
#include <common/options.h>
#include <common/run_cancel.h>
#include <common/run_checkpoint.h>
#include <common/run_document.h>
#include <common/run_host.h>
#include <common/run_log.h>
#include <common/run_resume.h>
#include <common/screen_hold.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

#include "run_workers_internal.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace xpupeak {

namespace {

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

} // namespace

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

} // namespace xpupeak
