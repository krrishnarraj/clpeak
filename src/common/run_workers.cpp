// The supervisor's side of the worker processes (include/common/run_workers.h):
// a backend's device scan and its run, each in a process of its own.  The
// worker's side is run_workers_worker.cpp, and run_workers_internal.h names
// the other files.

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
#include <common/screen_hold.h>
#include <common/text.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>

#include "run_workers_internal.h"

#if defined(__APPLE__) && XPUPEAK_WORKERS
#include <mach-o/dyld.h>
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
    if (host.initializing) host.initializing(name);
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
