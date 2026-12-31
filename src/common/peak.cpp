#include <common/peak.h>
#include <common/diagnostics.h>
#include <common/run_cancel.h>
#include <common/options.h>
#include <common/run_checkpoint.h>
#include <common/vocabulary.h>

#include <exception>

void Peak::applyOptions(const CliOptions &opts)
{
    xpupeak::setVerbose(opts.verbose);
    forceIters     = opts.forceIters;
    specifiedIters = opts.iters;
    warmupCount    = opts.warmupCount;
    targetTimeUs   = opts.targetTimeUs;
    enabledTests      = opts.enabledTests;
    enabledCategories = opts.enabledCategories;

    // Only the items that name this backend.  The run loop already skips a
    // backend with none when --devices was given (CliOptions::backendEnabled),
    // so an empty list here means "every device".
    selectedDevices.clear();
    for (const DeviceSelector &sel : opts.devices)
        if (sel.backend == backend())
            selectedDevices.push_back(sel.index);

    resumeDevicesDone.clear();
    resumeBenchmarksDone.clear();
    for (const DeviceSelector &sel : opts.resume.devicesDone)
        if (sel.backend == backend())
            resumeDevicesDone.push_back(sel.index);
    for (const auto &done : opts.resume.benchmarksDone)
        if (done.first.backend == backend())
            resumeBenchmarksDone[done.first.index] |= done.second;
}

int Peak::unavailable(xpupeak::BackendStatus why, const std::string &reason)
{
    const std::string name = backendInfo(backend()).name;
    log->note(name + ": " + reason + "\n");
    log->doc.backendOutcome(name, why, reason);
    return why == xpupeak::BackendStatus::Failed ? -1 : 0;
}

void Peak::recordOutcome(int status)
{
    using xpupeak::BackendStatus;
    RunDocument &doc = log->doc;
    const std::string name = backendInfo(backend()).name;
    const std::string said = doc.backends.empty() ? std::string() : doc.backends.front().status;
    if (status != 0)
    {
        if (said != toString(BackendStatus::Failed))
            doc.backendOutcome(name, BackendStatus::Failed, "it ended in an error");
    }
    else if (!said.empty())
        return;   // by unavailable(), or by opening a device
    else if (xpupeak::cancelRequested())
        return;   // cut short before it opened one: the run never reached it
    else if (devicesTaken > 0)
        doc.backendOutcome(name, BackendStatus::Failed, "no device could be opened");
    else if (devicesFound > 0)
        doc.backendOutcome(name, BackendStatus::NotSelected, "--devices names none of its devices");
    else
        doc.backendOutcome(name, BackendStatus::NoDevice, "no devices found");
}

bool Peak::resumedPast(Benchmark b) const
{
    if (resumeBenchmarksDone.empty() || !log) return false;
    auto it = resumeBenchmarksDone.find(log->openDeviceIndex());
    return it != resumeBenchmarksDone.end() && it->second.test(static_cast<size_t>(b));
}

Peak::Admission Peak::admit(Benchmark b)
{
    bool admitted = isAllowed(b);
    if (admitted)
        if (RunCheckpoint *checkpoint = RunCheckpoint::current())
            if (checkpoint->takeCrashSkip())
            {
                // Where the part of the run before this one died: say so in
                // its place, under its own family, and finish it, so that a
                // later resume does not come back to it either.
                const Benchmark outer = log ? log->openBenchmark() : Benchmark::COUNT;
                if (log) log->setOpenBenchmark(b);
                recordCrashed(b);
                if (log) log->setOpenBenchmark(outer);
                benchmarkFinished(b);
                admitted = false;
            }
    // In a worker, the supervisor learns where it is: if the process dies
    // now, this Benchmark is where (include/common/run_workers.h).
    if (admitted && log && log->openDeviceIndex() >= 0)
        if (RunCheckpoint *checkpoint = RunCheckpoint::current())
            checkpoint->benchmarkAdmitted(backendInfo(backend()).name, log->openDeviceIndex(), b);
    return Admission(this, b, admitted);
}

void Peak::benchmarkFinished(Benchmark b)
{
    RunCheckpoint *checkpoint = RunCheckpoint::current();
    if (!checkpoint || !log) return;
    const int device = log->openDeviceIndex();
    if (device < 0) return;
    checkpoint->benchmarkFinished(backendInfo(backend()).name, device, b, log->doc);
}

void Peak::recordCrashed(Benchmark b)
{
    RunCheckpoint *checkpoint = RunCheckpoint::current();
    if (!checkpoint || !log || log->openDeviceIndex() < 0) return;
    const RunCheckpoint::Crash &crash = checkpoint->crash();

    // The test the part before was last in, by its log, when that is on this
    // device and of this family -- it nearly always is: the first Benchmark
    // not finished on the device it was on is the one it died in.  Its
    // variant and facet then name the place; otherwise the family alone
    // does.  The id and title are the family's either way (beginTest()).
    logger::TestSpec spec;
    const std::string name = backendInfo(backend()).name;
    const std::string family = benchmarkFlag(b);
    if (crash.backend == name && crash.deviceIndex == log->openDeviceIndex() &&
        !crash.testId.empty())
    {
        const std::size_t dot = crash.testId.find('.');
        xpupeak::TestFacet facet = xpupeak::TestFacet::None;
        if (crash.testId.substr(0, dot) == family &&
            (dot == std::string::npos ||
             xpupeak::fromString(crash.testId.substr(dot + 1), facet)))
        {
            spec.variant = crash.variant;
            spec.facet   = facet;
        }
    }
    if (!log->recordUnmeasured(spec, "crashed", ResultStatus::Error, crash.reason))
        return;
    std::string id = family;
    if (spec.facet != xpupeak::TestFacet::None)
        id += std::string(".") + xpupeak::toString(spec.facet);
    RunPlace where;
    where.backend     = name;
    where.device      = log->openDeviceName();
    where.deviceIndex = log->openDeviceIndex();
    where.test        = spec.variant.empty() ? id : id + "@" + spec.variant;
    checkpoint->noteCrashRecorded(where);
}

// ── RiskyStep ──────────────────────────────────────────────────────────────

Peak::RiskyStep Peak::riskyStep(const std::string &step, const std::string &skipped)
{
    RiskyStep guard;
    RunCheckpoint *checkpoint = RunCheckpoint::current();
    if (!checkpoint || !log || log->openDeviceIndex() < 0) return guard;
    const std::string name = backendInfo(backend()).name;
    const int device = log->openDeviceIndex();
    if (const ArmedStep *armed = checkpoint->armedStep(name, device, step))
    {
        // Never "": a guard that reads true would build it again.
        guard.armedEnded = armed->ended.empty() ? std::string("ended") : armed->ended;
        return guard;
    }
    checkpoint->stepBegun(name, device, step, skipped);
    guard.open = true;
    return guard;
}

Peak::RiskyStep::RiskyStep(RiskyStep &&other) noexcept
    : open(other.open), armedEnded(std::move(other.armedEnded))
{
    other.open = false;
}

Peak::RiskyStep::~RiskyStep()
{
    if (!open) return;
    if (RunCheckpoint *checkpoint = RunCheckpoint::current())
        checkpoint->stepEnded();
}

// ── Admission ──────────────────────────────────────────────────────────────

Peak::Admission::Admission(Peak *peak, Benchmark b, bool admitted)
    : peak(peak), bench(b), admitted(admitted),
      exceptionsAtEntry(std::uncaught_exceptions())
{
    // The family every test the runner opens belongs to.
    if (admitted && peak && peak->log)
    {
        outer = peak->log->openBenchmark();
        peak->log->setOpenBenchmark(b);
    }
}

Peak::Admission::Admission(Admission &&other) noexcept
    : peak(other.peak), bench(other.bench), admitted(other.admitted),
      exceptionsAtEntry(other.exceptionsAtEntry), outer(other.outer)
{
    other.peak     = nullptr;
    other.admitted = false;
}

Peak::Admission::~Admission()
{
    if (!admitted || !peak) return;
    if (peak->log) peak->log->setOpenBenchmark(outer);
    // Cut short: a cancel stops a runner at its next test boundary, and an
    // exception unwinding through here never let it finish.
    if (xpupeak::cancelRequested() || std::uncaught_exceptions() > exceptionsAtEntry)
        return;
    peak->benchmarkFinished(bench);
}
