#include <common/run_checkpoint.h>
#include <common/diagnostics.h>
#include <common/benchmark_enums.h>   // benchmarkFlag

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>

namespace {
RunCheckpoint *g_current = nullptr;

double secondsSince(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
}

RunCheckpoint::RunCheckpoint(RunDocument &doc)
    : doc(doc), start(std::chrono::steady_clock::now())
{
    g_current = this;
}

RunCheckpoint::~RunCheckpoint()
{
    if (g_current == this) g_current = nullptr;
}

RunCheckpoint *RunCheckpoint::current()
{
    return g_current;
}

std::string RunCheckpoint::pathFor(const std::string &outputFile)
{
    const std::string ext = ".json";
    if (outputFile.size() > ext.size() &&
        outputFile.compare(outputFile.size() - ext.size(), ext.size(), ext) == 0)
        return outputFile.substr(0, outputFile.size() - ext.size()) + ".partial.json";
    return outputFile + ".partial.json";
}

void RunCheckpoint::open(const std::string &outputFile)
{
    path = pathFor(outputFile);
    // At once, before anything has finished: a run that dies in its first
    // Benchmark can still be continued -- from the start, with its own
    // options, under its own name.
    write(RunDocument());
}

void RunCheckpoint::close(bool remove)
{
    if (path.empty()) return;
    if (remove)
    {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    path.clear();
}

void RunCheckpoint::seed(const RunProgress &progress, double priorRunningS)
{
    prog   = progress;
    priorS = priorRunningS;
}

void RunCheckpoint::beginPart(const ResumeRecord &part, const RunDocument &before)
{
    inPart    = true;
    partStart = part;
    priorTests.clear();
    finished.clear();
    // A test the part before was held in is not one it finished: this part
    // measures it again, and starts from it.
    auto heldBefore = [&](const DeviceResult &d, const TestResult &t) {
        for (const RunProgress::Device &p : prog.devices)
            if (p.backend == d.backend && p.deviceIndex == d.deviceIndex)
                return std::find(p.held.begin(), p.held.end(), t.key()) != p.held.end();
        return false;
    };
    for (const DeviceResult &d : before.devices)
        for (const TestResult &t : d.tests)
            if (!heldBefore(d, t))
            {
                priorTests.insert(d.key() + '\n' + t.key());
                finished.insert(d.key() + '\n' + t.key());
            }
}

ResumeRecord RunCheckpoint::partRecord(const RunDocument &d) const
{
    ResumeRecord r = partStart;
    r.skipped      = crashPlace;
    for (const DeviceResult &dev : d.devices)
        for (const TestResult &t : dev.tests)
        {
            if (priorTests.count(dev.key() + '\n' + t.key())) continue;
            if (!r.skipped.empty() && r.skipped.backend == dev.backend &&
                r.skipped.deviceIndex == dev.deviceIndex && r.skipped.test == t.key())
                continue;
            r.from.backend     = dev.backend;
            r.from.device      = dev.name;
            r.from.deviceIndex = dev.deviceIndex;
            r.from.test        = t.key();
            return r;
        }
    return r;
}

double RunCheckpoint::runningS() const
{
    return priorS + secondsSince(start);
}

void RunCheckpoint::beginBackend(const std::string &backend)
{
    backendOpen  = backend;
    backendStart = std::chrono::steady_clock::now();
}

void RunCheckpoint::endBackend()
{
    doc.addBackendTime(backendOpen, secondsSince(backendStart));
    backendOpen.clear();
}

void RunCheckpoint::benchmarkFinished(const std::string &backend, int deviceIndex,
                                      Benchmark b, const RunDocument &live)
{
    RunProgress::Device &d = prog.device(backend, deviceIndex);
    const std::string flag = benchmarkFlag(b);
    if (std::find(d.benchmarks.begin(), d.benchmarks.end(), flag) == d.benchmarks.end())
        d.benchmarks.push_back(flag);
    finishTests(backend, deviceIndex, live);
    d.held.clear();
    write(live);
}

void RunCheckpoint::deviceFinished(const std::string &backend, int deviceIndex,
                                   const RunDocument &live)
{
    RunProgress::Device &d = prog.device(backend, deviceIndex);
    d.done = true;
    d.benchmarks.clear();
    finishTests(backend, deviceIndex, live);
    d.held.clear();
    write(live);
}

void RunCheckpoint::held(const std::string &backend, int deviceIndex, const RunDocument &live)
{
    if (path.empty() && !relay.write) return;
    RunProgress::Device &d = prog.device(backend, deviceIndex);
    if (d.done) return;
    // Whatever this device has that no finished Benchmark accounts for: the
    // test open now, and those the Benchmark in flight finished before it.
    d.held.clear();
    auto collect = [&](const RunDocument &src) {
        for (const DeviceResult &dev : src.devices)
        {
            if (dev.backend != backend || dev.deviceIndex != deviceIndex) continue;
            for (const TestResult &t : dev.tests)
                if (!finished.count(dev.key() + '\n' + t.key()) &&
                    std::find(d.held.begin(), d.held.end(), t.key()) == d.held.end())
                    d.held.push_back(t.key());
        }
    };
    collect(doc);
    collect(live);
    write(live);
}

void RunCheckpoint::finishTests(const std::string &backend, int deviceIndex,
                                const RunDocument &live)
{
    const RunDocument *sources[] = {&doc, &live};
    for (const RunDocument *src : sources)
        for (const DeviceResult &dev : src->devices)
            if (dev.backend == backend && dev.deviceIndex == deviceIndex)
                for (const TestResult &t : dev.tests)
                    finished.insert(dev.key() + '\n' + t.key());
}

void RunCheckpoint::backendFinished(const std::string &backend, const RunDocument &live)
{
    if (!prog.backendDone(backend)) prog.backendsDone.push_back(backend);
    // Its devices go with it: a resumed run does not construct the backend.
    prog.devices.erase(std::remove_if(prog.devices.begin(), prog.devices.end(),
                                      [&](const RunProgress::Device &d) {
                                          return d.backend == backend;
                                      }),
                       prog.devices.end());
    write(live);
}

void RunCheckpoint::relayTo(Relay r)
{
    relay = std::move(r);
}

void RunCheckpoint::benchmarkAdmitted(const std::string &backend, int deviceIndex, Benchmark b)
{
    if (relay.admitted) relay.admitted(backend, deviceIndex, b);
}

void RunCheckpoint::stepBegun(const std::string &backend, int deviceIndex, const std::string &step,
                              const std::string &skipped)
{
    if (relay.stepBegun) relay.stepBegun(backend, deviceIndex, step, skipped);
}

void RunCheckpoint::stepEnded()
{
    if (relay.stepEnded) relay.stepEnded();
}

const ArmedStep *RunCheckpoint::armedStep(const std::string &backend, int deviceIndex,
                                          const std::string &step) const
{
    for (const ArmedStep &st : armedSteps)
        if (st.backend == backend && st.deviceIndex == deviceIndex && st.step == step)
            return &st;
    return nullptr;
}

void RunCheckpoint::relayed(const std::string &backend, const RunProgress &part,
                            const RunDocument &live)
{
    // The worker was seeded with this run's progress on its backend, so what
    // it says of that backend is the whole of it.
    prog.devices.erase(std::remove_if(prog.devices.begin(), prog.devices.end(),
                                      [&](const RunProgress::Device &d) {
                                          return d.backend == backend;
                                      }),
                       prog.devices.end());
    for (const RunProgress::Device &d : part.devices)
        if (d.backend == backend) prog.devices.push_back(d);
    if (part.backendDone(backend) && !prog.backendDone(backend))
        prog.backendsDone.push_back(backend);
    write(live);
}

void RunCheckpoint::armCrashSkip(Crash crash)
{
    crashInfo = std::move(crash);
    armed     = true;
}

bool RunCheckpoint::takeCrashSkip()
{
    if (!armed) return false;
    armed = false;
    return true;
}

void RunCheckpoint::write(const RunDocument &live)
{
    // A worker's: the supervisor writes the file, from this.
    if (relay.write)
    {
        relay.write(live, prog);
        return;
    }
    if (path.empty()) return;

    // The host's document has the backends already folded in; the one in
    // flight is still its logger's.
    RunDocument snapshot;
    snapshot.meta           = doc.meta;
    snapshot.meta.durationS = runningS();
    snapshot.packages       = doc.packages;
    snapshot.processors     = doc.processors;
    snapshot.devices        = doc.devices;
    snapshot.backends       = doc.backends;
    snapshot.append(live);
    if (!backendOpen.empty())
        snapshot.addBackendTime(backendOpen, secondsSince(backendStart));
    if (inPart) snapshot.meta.resumed.push_back(partRecord(snapshot));

    // Written beside and renamed over: a death mid-write leaves the
    // checkpoint before it rather than half of this one.
    const std::string tmp = path + ".tmp";
    bool ok = false;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (f.is_open())
        {
            f << partialRunToJson(snapshot, prog);
            f.flush();
            ok = f.good();
        }
    }
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (ok && !ec) return;

    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
    if (warned) return;
    warned = true;
    const std::string why = ec ? " (" + ec.message() + ")" : std::string();
    XPUPEAK_LOG(Warning,
                "cannot write the run's checkpoint %s%s; if the run is ended part-way, it "
                "cannot be continued",
                path.c_str(), why.c_str());
}
