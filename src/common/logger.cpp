#include <common/logger.h>
#include <common/hardware_link.h>   // evidenceFrom
#include <common/path_scrub.h>      // scrubPaths
#include <common/ml/ml_build.h>        // a test's `sessions`, from its device's history
#include <common/vocabulary.h>   // the family a test's id, title and category come from
#include <common/run_cancel.h>
#include <common/run_checkpoint.h>
#include <common/run_compare.h>  // the --compare baseline
#include <common/run_log.h>
#include <common/thermal.h>
#include <common/screen_hold.h>
#include <common/text.h>
#include <cassert>
#include <cmath>
#include <exception>
#include <iomanip>
#include <sstream>

namespace {

// Descriptions are prose, and they end up in a JSON document and in aligned
// terminal output, neither of which wants an embedded newline.  Authors write
// them as C++ string literals wrapped across source lines, which is exactly
// where stray newlines and tabs creep in, so collapse every whitespace run to
// one space once, here, instead of trusting every call site to do it.
std::string oneLine(const std::string &s)
{
    std::string out;
    out.reserve(s.size());
    bool pendingSpace = false;
    for (char c : s)
    {
        const bool ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                         c == '\f' || c == '\v');
        if (ws)
        {
            pendingSpace = !out.empty();
            continue;
        }
        if (pendingSpace) out += ' ';
        pendingSpace = false;
        out += c;
    }
    return out;
}

// A device's identity as a document may hold it: whether it runs on the
// host, is the SoC's NPU or GPU, is the default GPU, as they are, and its
// identifiers only as tokens -- HMACs under the run's evidence key, which
// the run's checkpoint carries, so a resumed run's tokens match the part
// before's.  Made here, as the device opens, so that a checkpoint written
// part-way through a backend already has them.  A device opened with no run
// takes this process's key instead: its tokens still never are the values.
DeviceEvidence evidenceOf(const logger::Identity &id)
{
    return xpupeak::evidenceFrom(id, xpupeak::currentEvidenceKey());
}

} // namespace

// ── Constructor ────────────────────────────────────────────────────────────

logger::logger(std::string compareFileName, bool mirrorToRunLog)
    : compareEnabled(!compareFileName.empty()),
      mirrorToRunLog(mirrorToRunLog)
{
    // While this logger lives, it is the scope every diagnostic in the
    // process is stamped with, and the channel that shows it.
    if (RunLog *run = RunLog::current()) run->attach(this);
    if (!compareEnabled) return;
    baseline = xpupeak::loadCompareBaseline(compareFileName);
}

int logger::openDeviceOccurrence() const
{
    if (curDeviceIdx == kNoIndex || curDeviceIdx >= doc.devices.size()) return 0;
    const std::string me = xpupeak::describedAs(doc.devices[curDeviceIdx]);
    int n = 0;
    for (std::size_t i = 0; i < curDeviceIdx; i++)
        if (xpupeak::describedAs(doc.devices[i]) == me) n++;
    return n;
}

std::string logger::baselineNote(const LogEvent &e) const
{
    if (!baseline || !baseline->readings || e.kind != LogEvent::Kind::Metric ||
        e.metric.status != ResultStatus::Ok || curDeviceIdx >= doc.devices.size())
        return "";
    UnitInfo unit;
    unit.symbol   = e.metric.hasUnit ? e.metric.unit : e.unit;
    unit.quantity = e.metric.hasUnit ? e.metric.quantity : e.quantity;
    const Direction direction =
        e.metric.direction == Direction::FromUnit ? e.direction : e.metric.direction;
    return baseline->readings->note(doc.devices[curDeviceIdx], openDeviceOccurrence(), e.testKey(),
                                    e.testRevision, e.metric.id, e.metric.value, direction, unit);
}

logger::~logger()
{
    if (RunLog *run = RunLog::current()) run->detach(this);
}

// ── Event construction ─────────────────────────────────────────────────────

TestResult *logger::openTest()
{
    if (curDeviceIdx == kNoIndex || curTestIdx == kNoIndex) return nullptr;
    return &doc.devices[curDeviceIdx].tests[curTestIdx];
}

const TestResult *logger::openTest() const
{
    return const_cast<logger *>(this)->openTest();
}

LogEvent logger::makeEvent(LogEvent::Kind kind) const
{
    LogEvent e;
    e.kind     = kind;
    e.backend  = curBackend;
    e.platform = curPlatform;
    e.device      = curDevice;
    e.deviceIndex = curDeviceIndex;

    if (const TestResult *t = openTest())
    {
        e.testId          = t->id;
        e.testTitle       = t->title;
        e.testVariant     = t->variant;
        e.testAxis        = t->axis;
        e.testDescription = t->description;
        e.category        = t->category;
        e.shape           = t->shape;
        e.direction       = t->direction;
        e.unit            = t->unit;
        e.quantity        = t->quantity;
        e.testBenchmark   = t->benchmark;
        e.testDims        = t->dims;
        e.testRevision    = t->revision;
    }
    return e;
}

// A reason may quote a library, whose words name a file by its path or a
// device by its identifiers: neither may reach a result (docs/format-v4.md
// § Never recorded), a checkpoint, the terminal or the app.
static std::string cleanReason(const std::string &reason)
{
    return xpupeak::scrubIdentifiers(xpupeak::scrubPaths(reason));
}

MetricResult &logger::record(MetricResult m)
{
    m.reason = cleanReason(m.reason);
    TestResult *t = openTest();
    assert(t && "record() outside an open test");
    t->metrics.push_back(std::move(m));
    return t->metrics.back();
}

// A boundary between readings: a device too hot to measure cools first, and
// a paused run, or one whose app is off screen, waits.  Before either waits,
// the run's checkpoint takes what this backend has measured, the test it
// waits in included: a phone may end an app it holds off screen, and a test
// otherwise reaches the checkpoint only once its Benchmark is over
// (Peak::admit).  A Galaxy S24 Ultra was held right after the last reading of
// its QNN matmul test, ended 95 minutes later, and the test -- 38.3 TOPS, the
// best that NPU read -- was measured again in a later part, warm, at 30.3.
void logger::boundary()
{
    auto save = [this] {
        if (RunCheckpoint *checkpoint = RunCheckpoint::current())
            if (contextDepth >= 2)
            {
                timeOpenTest();
                timeOpenDevice();
                checkpoint->held(curBackend, curDeviceIndex, doc);
            }
    };
    xpupeak::thermalGate(save);
    xpupeak::holdGate(save);
}

// ── Top-level entry ────────────────────────────────────────────────────────

logger::BackendScope logger::beginBackend(const std::string &name)
{
    return BackendScope(this, name);
}

void logger::note(const std::string &msg)
{
    log(xpupeak::LogLevel::Warning, msg);
}

void logger::log(xpupeak::LogLevel level, std::string message, std::string source)
{
    // Trailing line endings are the renderer's to add; call sites still
    // write "...\n" from the days notes were printed raw.  Embedded newlines
    // stay -- a build log's line structure is the message.
    while (!message.empty() &&
           (message.back() == '\n' || message.back() == '\r' ||
            message.back() == ' '  || message.back() == '\t'))
        message.pop_back();
    if (message.empty()) return;
    // A library's own words may name a device by its identifiers, which the
    // log never holds (xpupeak::scrubIdentifiers).
    if (!source.empty()) message = xpupeak::scrubIdentifiers(message);

    LogEvent e = makeEvent(LogEvent::Kind::Log);
    e.log.level       = level;
    e.log.source      = std::move(source);
    e.log.backend     = curBackend;
    e.log.device      = curDevice;
    e.log.deviceIndex = curDeviceIndex;
    e.log.test        = e.testKey();
    e.log.message     = std::move(message);
    // Recorded before it is shown, so what the sidecar holds when a render
    // crashes the process is the line that was being rendered.
    if (RunLog *run = RunLog::current()) run->record(e.log);
    dispatchEvent(e);
}

bool logger::recordUnmeasured(const TestSpec &spec, const std::string &metric,
                              ResultStatus status, const std::string &reason)
{
    if (contextDepth < 2 || curDeviceIdx == kNoIndex) return false;
    if (contextDepth == 3) closeOpenTest();
    TestScope test(this, spec);
    test.skip(metric, status, reason);
    test.end();
    return true;
}

// The prefix mirrorEvent() puts on a reading and on a whole-test skip, which
// nothing else on the log starts with.
static const char kReadingIndent[] = "      ";

bool logger::isReadingLine(const LogEntry &e)
{
    return e.level == xpupeak::LogLevel::Info && e.source.empty() && !e.test.empty() &&
           xpupeak::startsWith(e.message, kReadingIndent);
}

void logger::recordTranscriptLine(const LogEvent &e, const std::string &message,
                                  bool toDocument)
{
    if (message.empty()) return;
    RunLog *run = RunLog::current();
    if (!run) return;
    LogEntry entry;
    entry.level       = xpupeak::LogLevel::Info;
    entry.backend     = e.backend;
    entry.device      = e.device;
    entry.deviceIndex = e.deviceIndex;
    entry.test        = e.testKey();
    entry.message     = message;
    if (toDocument)
        run->record(entry);
    else
        run->recordToSidecar(entry);
}

void logger::dispatchEvent(const LogEvent &e)
{
    // Recorded before it is shown, like log(): what the sidecar holds when
    // the next call crashes the process is where the run had got to.
    mirrorEvent(e);
    onEvent(e);
}

void logger::mirrorEvent(const LogEvent &e)
{
    // Where the run is -- each backend, device and test as it starts -- goes
    // on the log of every run.  It is what a sidecar left behind by a crash
    // is read for, and a run without --verbose used to leave one that ended
    // at the last warning, minutes before the device that took it down.  The
    // readings join it on the sidecar of every run, since a run that dies
    // leaves no device tree to hold them, and on the document's log under
    // --verbose (mirrorToRunLog), which then reads as the terminal did.
    const bool transcript = mirrorToRunLog;
    switch (e.kind)
    {
    case LogEvent::Kind::BackendBegin:
        recordTranscriptLine(e, "Backend: " + e.backend);
        break;

    case LogEvent::Kind::DeviceBegin:
    {
        if (e.showPlatformLine)
        {
            std::string pline = e.platformIndex >= 0
                ? "Platform " + std::to_string(e.platformIndex) + ": " + e.platform
                : "Platform: " + e.platform;
            recordTranscriptLine(e, "  " + pline);
        }
        std::string dline = e.deviceIndex >= 0
            ? "Device " + std::to_string(e.deviceIndex) + ": " + e.device
            : "Device: " + e.device;
        recordTranscriptLine(e, "  " + dline);
        break;
    }

    case LogEvent::Kind::TestBegin:
    {
        std::string header = e.testTitle;
        if (!e.testVariant.empty()) header += " [" + e.testVariant + "]";
        recordTranscriptLine(e, "    " + header);
        break;
    }

    case LogEvent::Kind::Metric:
    {
        UnitInfo unit;
        if (e.metric.hasUnit)
        {
            unit.symbol   = e.metric.unit;
            unit.quantity = e.metric.quantity;
        }
        else
        {
            unit.symbol   = e.unit;
            unit.quantity = e.quantity;
        }
        std::ostringstream line;
        line << kReadingIndent << e.metric.displayLabel() << " : ";
        if (e.metric.status == ResultStatus::Ok)
        {
            const ScaledValue sv = formatScaledValue(e.metric.value, unit);
            line << sv.text;
            if (!sv.unit.empty())
                line << " " << sv.unit;

            // Optional baseline delta, using the same scaling as the row.
            line << baselineNote(e);
        }
        else
        {
            line << "[" << statusString(e.metric.status) << "] " << e.metric.reason;
        }
        recordTranscriptLine(e, line.str(), transcript);
        break;
    }

    case LogEvent::Kind::TestSkippedAll:
        recordTranscriptLine(e, std::string(kReadingIndent) + "[" + statusString(e.status) +
                                  "] " + e.reason,
                             transcript);
        break;

    default:
        break;  // TestEnd/DeviceEnd/BackendEnd/Log: nothing to mirror here.
    }
}

// ── BackendScope ───────────────────────────────────────────────────────────

logger::BackendScope::BackendScope(logger *log, const std::string &name)
    : log(log)
{
    assert(log->contextDepth == 0);
    log->curBackend   = name;
    log->curPlatform.clear();
    log->curDevice.clear();
    log->contextDepth = 1;
    log->dispatchEvent(log->makeEvent(LogEvent::Kind::BackendBegin));
}

logger::BackendScope::~BackendScope()
{
    if (!closed)
        end();
}

logger::BackendScope::BackendScope(BackendScope &&other) noexcept
    : log(other.log), closed(other.closed)
{
    other.log    = nullptr;
    other.closed = true;
}

void logger::BackendScope::end()
{
    if (closed) return;
    closed = true;
    assert(log->contextDepth == 1);
    log->dispatchEvent(log->makeEvent(LogEvent::Kind::BackendEnd));
    // Every device it was going to run is behind it: a resumed run does not
    // construct it again.  Not when a cancel or an exception cut it short.
    if (RunCheckpoint *checkpoint = RunCheckpoint::current())
        if (!xpupeak::cancelRequested() && std::uncaught_exceptions() == 0)
            checkpoint->backendFinished(log->curBackend, log->doc);
    log->curBackend.clear();
    log->contextDepth = 0;
}

logger::DeviceScope logger::BackendScope::beginDevice(const DeviceSpec &spec)
{
    assert(!closed);
    assert(log->contextDepth == 1);
    return DeviceScope(log, spec);
}

// ── DeviceScope ────────────────────────────────────────────────────────────

logger::DeviceScope::DeviceScope(logger *log, const DeviceSpec &spec)
    : log(log)
{
    assert(log->contextDepth == 1);

    DeviceResult fresh  = deviceFromDescription(log->curBackend, spec);
    fresh.evidence      = evidenceOf(spec.identity);
    log->curPlatform    = fresh.platform;
    log->curDevice      = fresh.name;
    log->curDeviceIndex = spec.index;
    log->contextDepth = 2;
    log->curTestIdx   = logger::kNoIndex;

    // Re-opening the same device (a backend that enumerates it twice) must
    // append to the block already recorded, not start a second one.
    if (DeviceResult *known = log->doc.findDevice(fresh.key()))
    {
        known->properties = fresh.properties;
        if (known->type == DeviceType::Unknown) known->type = fresh.type;
        if (!fresh.facts.empty())    known->facts    = fresh.facts;
        if (!fresh.evidence.empty()) known->evidence = fresh.evidence;
        if (!fresh.software.empty()) known->software = fresh.software;
        if (!fresh.ext.empty())      known->ext      = fresh.ext;
        log->curDeviceIdx = static_cast<std::size_t>(known - &log->doc.devices[0]);
    }
    else
    {
        log->doc.devices.push_back(fresh);
        log->curDeviceIdx = log->doc.devices.size() - 1;
    }
    log->doc.backendOutcome(log->curBackend, xpupeak::BackendStatus::Ran);
    log->deviceOpenedAt = std::chrono::steady_clock::now();

    LogEvent e = log->makeEvent(LogEvent::Kind::DeviceBegin);
    e.props            = fresh.properties;
    e.facts            = fresh.facts;
    e.software         = fresh.software;
    e.type             = fresh.type;
    e.platformIndex    = fresh.platformIndex;
    e.deviceIndex      = fresh.deviceIndex;
    e.showPlatformLine = (log->curPlatform != log->curBackend);
    log->dispatchEvent(e);
}

logger::DeviceScope::~DeviceScope()
{
    if (!closed)
        end();
}

logger::DeviceScope::DeviceScope(DeviceScope &&other) noexcept
    : log(other.log), closed(other.closed)
{
    other.log    = nullptr;
    other.closed = true;
}

void logger::DeviceScope::end()
{
    if (closed) return;
    closed = true;
    assert(log->contextDepth == 2);
    log->timeOpenDevice();
    log->dispatchEvent(log->makeEvent(LogEvent::Kind::DeviceEnd));
    // Likewise its device, which a resumed run then does not open.
    if (RunCheckpoint *checkpoint = RunCheckpoint::current())
        if (!xpupeak::cancelRequested() && std::uncaught_exceptions() == 0)
            checkpoint->deviceFinished(log->curBackend, log->curDeviceIndex, log->doc);
    log->curDevice.clear();
    log->curPlatform.clear();
    log->curDeviceIndex = -1;
    log->curDeviceIdx = logger::kNoIndex;
    log->contextDepth = 1;
}

// What the builds `h` recorded from `mark` on cost: the ML runtimes' session
// builds while one test was open (include/common/ml/ml_build.h).
static TestResult::Sessions buildsSince(const xpupeak::MlBuildHistory &h, std::size_t mark)
{
    TestResult::Sessions b;
    const std::vector<xpupeak::MlBuildRecord> &records = h.records();
    for (std::size_t i = mark; i < records.size(); i++)
    {
        const xpupeak::MlBuildRecord &r = records[i];
        if (r.refused)
        {
            b.refused++;
            continue;
        }
        b.buildS += r.buildUs * 1.0e-6;
        if (r.ok) b.built++;
        else      b.failed++;
        if (r.overran) b.overran++;
    }
    return b;
}

void logger::timeOpenDevice()
{
    if (contextDepth < 2 || curDeviceIdx == kNoIndex) return;
    const auto now = std::chrono::steady_clock::now();
    doc.devices[curDeviceIdx].durationS +=
        std::chrono::duration<double>(now - deviceOpenedAt).count();
    deviceOpenedAt = now;
}

void logger::timeOpenTest()
{
    if (contextDepth != 3) return;
    TestResult *t = openTest();
    if (!t) return;
    const auto now = std::chrono::steady_clock::now();
    t->durationS += std::chrono::duration<double>(now - testOpenedAt).count();
    testOpenedAt = now;
    // The same history the test opened under, still live: the device's
    // run holds it around every test.
    if (testBuildHistory && testBuildHistory == xpupeak::mlBuildHistory())
    {
        t->sessions += buildsSince(*testBuildHistory, testBuildMark);
        testBuildMark = testBuildHistory->records().size();
    }
}

void logger::closeOpenTest()
{
    if (contextDepth != 3) return;
    timeOpenTest();
    testBuildHistory = nullptr;
    dispatchEvent(makeEvent(LogEvent::Kind::TestEnd));
    curTestIdx   = kNoIndex;
    contextDepth = 2;
    curTestSeq   = 0;          // any live TestScope for it is now stale
}

logger::TestScope logger::DeviceScope::beginTest(const TestSpec &spec)
{
    assert(!closed);
    assert(log->contextDepth == 2);
    // Overlapping TestScopes are a caller bug: the previous test's readings
    // may still be pending (LoggerText streams per metric).  Rather than let
    // them be dropped -- which is silent, because the document keeps them and
    // only the text output loses rows -- close the open test first so its
    // output is complete and correctly attributed, and say so.  The assert
    // above catches this in debug builds; the note and the implicit close are
    // what make release builds behave sanely.
    if (log->contextDepth == 3)
    {
        std::string prev = log->openTest() ? log->openTest()->id : std::string();
        log->closeOpenTest();
        log->note("logger: a test of '" + std::string(benchmarkFlag(log->curBenchmark)) +
                  "' opened while '" + prev +
                  "' was still open; closed it first (call end() on the "
                  "previous TestScope before starting a sibling test)");
    }
    log->boundary();
    return TestScope(log, spec);
}

// ── TestScope ──────────────────────────────────────────────────────────────

logger::TestScope::TestScope(logger *log, const TestSpec &spec)
    : log(log)
{
    assert(log->contextDepth == 2);
    assert(log->curDeviceIdx != logger::kNoIndex);

    // The family names the test: its id is the family's flag, its title the
    // family's, its category the family's heading, and a facet follows the
    // family in both.  A test opened under no admission has no family -- a
    // backend that skipped admit() -- which a debug build stops at; a
    // release build records it under an id that says so.
    assert(log->curBenchmark != Benchmark::COUNT &&
           "a test opens under its family's admit() (Peak::admit)");
    TestResult fresh;
    if (log->curBenchmark != Benchmark::COUNT)
    {
        const xpupeak::FamilyInfo &family = xpupeak::familyInfo(log->curBenchmark);
        fresh.id        = family.flag;
        fresh.title     = family.title;
        fresh.category  = family.category;
        fresh.benchmark = family.flag;
    }
    else
    {
        fresh.id    = "unadmitted";
        fresh.title = "Test opened outside admit()";
        log->note("logger: a test opened with no Benchmark admitted; it is "
                  "recorded as '" + fresh.id + "' (the backend should open it "
                  "under admit())");
    }
    if (spec.facet != xpupeak::TestFacet::None)
    {
        const std::string word = xpupeak::toString(spec.facet);
        fresh.id    += "." + word;
        fresh.title += ", " + word;
    }
    fresh.variant     = spec.variant;
    fresh.axis        = spec.axis;
    fresh.description = oneLine(spec.description);
    fresh.shape       = spec.shape;
    fresh.dims        = spec.dims;
    fresh.revision    = spec.revision > 1 ? spec.revision : 1;
    fresh.ext         = extFromJson(spec.ext);

    // Resolve the authored unit token exactly once.  Everything downstream --
    // the CLI header, the GUI's SI scaling, the direction of a compare delta
    // -- reads the resolved fields, so no consumer repeats this lookup.
    const UnitInfo u = unitInfo(spec.unit);
    fresh.unit      = u.symbol;
    fresh.quantity  = u.quantity;
    fresh.direction = (spec.direction != Direction::FromUnit) ? spec.direction
                                                              : u.direction;

    DeviceResult &dev  = log->doc.devices[log->curDeviceIdx];
    bool          reopened = false;
    if (TestResult *known = dev.findTest(fresh.key()))
    {
        // Reopen: the first open defined this test, so only readings are
        // added.  A reading measured in another unit carries its own on
        // EmitOptions::unit.
        reopened        = true;
        log->curTestIdx = static_cast<std::size_t>(known - &dev.tests[0]);
    }
    else
    {
        dev.tests.push_back(fresh);
        log->curTestIdx = dev.tests.size() - 1;
    }

    log->contextDepth = 3;
    log->testOpenedAt = std::chrono::steady_clock::now();
    log->testBuildHistory = xpupeak::mlBuildHistory();
    log->testBuildMark    = log->testBuildHistory ? log->testBuildHistory->records().size() : 0;
    seq = ++log->testSeqCounter;
    log->curTestSeq = seq;

    LogEvent e = log->makeEvent(LogEvent::Kind::TestBegin);
    e.reopened   = reopened;
    log->dispatchEvent(e);
}

logger::TestScope::~TestScope()
{
    if (!closed)
        end();
}

logger::TestScope::TestScope(TestScope &&other) noexcept
    : log(other.log), closed(other.closed), seq(other.seq)
{
    other.log    = nullptr;
    other.closed = true;
}

void logger::TestScope::emit(std::string metric, float value, EmitOptions opts)
{
    assert(!closed);
    assert(log->contextDepth == 3);

    MetricResult m;
    m.id          = std::move(metric);
    m.label       = opts.label;
    m.status      = ResultStatus::Ok;
    m.value       = value;
    m.description = oneLine(opts.description);
    m.direction   = opts.direction;
    m.dims        = std::move(opts.dims);
    m.ext         = extFromJson(opts.ext);
    if (!opts.unit.empty())
    {
        const UnitInfo u = unitInfo(opts.unit);
        m.hasUnit  = true;
        m.unit     = u.symbol;
        m.quantity = u.quantity;
        // A unit override with no explicit direction takes that unit's, not
        // the test's: a `s` reading inside a throughput test is still
        // lower-is-better.
        if (m.direction == Direction::FromUnit) m.direction = u.direction;
    }
    // A measurement that came out NaN or infinite (a zero elapsed time, an
    // overflowed count) is an error, never a value: JSON has no such number,
    // and a reader ranking the best of a key would take an infinity as the
    // peak.  The dims and unit stay, so the file still says what failed.
    if (!std::isfinite(value))
    {
        m.status = ResultStatus::Error;
        m.reason = std::isnan(value) ? "the measurement came out as NaN"
                                     : "the measurement came out infinite";
        m.value  = 0.0f;
    }

    LogEvent e = log->makeEvent(LogEvent::Kind::Metric);
    e.metric   = log->record(std::move(m));
    log->dispatchEvent(e);
    log->boundary();
}

void logger::TestScope::emit(std::string metric, float value,
                             const char *description)
{
    EmitOptions opts;
    if (description) opts.description = description;
    emit(std::move(metric), value, std::move(opts));
}

void logger::TestScope::emit(std::string metric, float value,
                             const char *description, Dims dims)
{
    EmitOptions opts;
    if (description) opts.description = description;
    opts.dims = std::move(dims);
    emit(std::move(metric), value, std::move(opts));
}

void logger::TestScope::skip(std::string metric, ResultStatus status,
                             std::string reason, std::string description)
{
    assert(!closed);
    assert(log->contextDepth == 3);

    MetricResult m;
    m.id          = std::move(metric);
    m.status      = status;
    m.reason      = std::move(reason);
    m.description = oneLine(description);

    LogEvent e = log->makeEvent(LogEvent::Kind::Metric);
    e.metric   = log->record(std::move(m));
    log->dispatchEvent(e);
}

void logger::TestScope::skip(std::string metric, ResultStatus status,
                             std::string reason, EmitOptions opts)
{
    assert(!closed);
    assert(log->contextDepth == 3);

    MetricResult m;
    m.id          = std::move(metric);
    m.status      = status;
    m.reason      = std::move(reason);
    m.description = oneLine(opts.description);
    m.label       = opts.label;
    m.direction   = opts.direction;
    m.dims        = std::move(opts.dims);
    m.ext         = extFromJson(opts.ext);
    // A reading that never ran still records the unit it would have been in:
    // that is what tells a reader an unsupported int8 row was never going to
    // be flops, and what keeps the row honest when the test it sits in
    // reports something else.
    if (!opts.unit.empty())
    {
        const UnitInfo u = unitInfo(opts.unit);
        m.hasUnit  = true;
        m.unit     = u.symbol;
        m.quantity = u.quantity;
        if (m.direction == Direction::FromUnit) m.direction = u.direction;
    }

    LogEvent e = log->makeEvent(LogEvent::Kind::Metric);
    e.metric   = log->record(std::move(m));
    log->dispatchEvent(e);
}

void logger::TestScope::skip(std::string metric, ResultStatus status,
                             std::string reason, std::string description, Dims dims)
{
    EmitOptions opts;
    opts.description = std::move(description);
    opts.dims        = std::move(dims);
    skip(std::move(metric), status, std::move(reason), std::move(opts));
}

void logger::TestScope::skipAll(std::initializer_list<std::string> metrics,
                                ResultStatus status, std::string reason)
{
    assert(!closed);
    assert(log->contextDepth == 3);

    reason = cleanReason(reason);
    LogEvent e = log->makeEvent(LogEvent::Kind::TestSkippedAll);
    e.status   = status;
    e.reason   = reason;

    for (const auto &metric : metrics)
    {
        MetricResult m;
        m.id     = metric;
        m.status = status;
        m.reason = reason;
        log->record(std::move(m));
        e.metricNames.push_back(metric);
    }

    log->dispatchEvent(e);
}

void logger::TestScope::end()
{
    if (closed) return;
    closed = true;
    // Already implicitly closed by a sibling beginTest (see closeOpenTest):
    // its TestEnd has been emitted, so emitting another here would leave the
    // stream with two TestEnds for one TestBegin.
    if (log->curTestSeq != seq) return;
    assert(log->contextDepth == 3);
    log->closeOpenTest();
}
