#include <common/run_document.h>
#include <common/diagnostics.h>
#include <common/json.h>
#include <common/json_writer.h>
#include <common/options.h>
#include <common/path_scrub.h>
#include <version.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <locale>
#include <mutex>
#include <random>
#include <set>
#include <sstream>

// ── Enum <-> string ────────────────────────────────────────────────────────

const char *categoryString(Category c)
{
    switch (c)
    {
    case Category::Compute:  return "compute";
    case Category::Bandwidth:  return "bandwidth";
    case Category::Latency:    return "latency";
    case Category::Ai:         return "ai";
    // Spelled out rather than left empty: the GUI's own sentinel has always
    // been "unknown", and an empty tag meant the two vocabularies disagreed
    // on the one value that most needed to round-trip.
    case Category::Unknown:    return "unknown";
    }
    return "unknown";
}

Category categoryFromString(const std::string &s)
{
    if (s == "compute")     return Category::Compute;
    if (s == "bandwidth")   return Category::Bandwidth;
    if (s == "latency")     return Category::Latency;
    if (s == "ai")          return Category::Ai;
    return Category::Unknown;
}

const char *statusString(ResultStatus s)
{
    switch (s)
    {
    case ResultStatus::Ok:          return "ok";
    case ResultStatus::Unsupported: return "unsupported";
    case ResultStatus::Skipped:     return "skipped";
    case ResultStatus::Error:       return "error";
    }
    return "ok";
}

ResultStatus statusFromString(const std::string &s)
{
    if (s == "unsupported") return ResultStatus::Unsupported;
    if (s == "skipped")     return ResultStatus::Skipped;
    if (s == "error")       return ResultStatus::Error;
    return ResultStatus::Ok;
}

const char *shapeString(TestShape s)
{
    return (s == TestShape::Homogeneous) ? "homogeneous" : "heterogeneous";
}

TestShape shapeFromString(const std::string &s)
{
    return (s == "homogeneous") ? TestShape::Homogeneous
                                : TestShape::Heterogeneous;
}

const char *deviceTypeString(DeviceType t)
{
    switch (t)
    {
    case DeviceType::Cpu:         return "cpu";
    case DeviceType::Gpu:         return "gpu";
    case DeviceType::Accelerator: return "accelerator";
    case DeviceType::Npu:         return "npu";
    case DeviceType::Unknown:     break;
    }
    return "unknown";
}

DeviceType deviceTypeFromString(const std::string &s)
{
    if (s == "cpu")         return DeviceType::Cpu;
    if (s == "gpu")         return DeviceType::Gpu;
    if (s == "accelerator") return DeviceType::Accelerator;
    if (s == "npu")         return DeviceType::Npu;
    return DeviceType::Unknown;
}

// ── Dims ───────────────────────────────────────────────────────────────────

DimValue DimValue::ofText(std::string s)
{
    DimValue v;
    v.text = std::move(s);
    return v;
}

DimValue DimValue::ofNumber(double n)
{
    DimValue v;
    v.isNumber = true;
    v.number   = n;
    return v;
}

namespace {

bool isWholeNumber(double n)
{
    return std::isfinite(n) && std::floor(n) == n && std::fabs(n) < 9.007199254740992e15;
}

std::string numberText(double n)
{
    if (isWholeNumber(n)) return std::to_string(static_cast<long long>(n));
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss.precision(17);
    ss << n;
    return ss.str();
}

// A quantity as a file spells it: the word this build knows, else the one
// a read file had (TestResult::quantityWord), else "unknown".
std::string quantityText(Quantity q, const std::string &word)
{
    return q == Quantity::Unknown && !word.empty() ? word : std::string(quantityString(q));
}

// What a reader keeps of a quantity word it did not resolve: the word, when
// it is one this build does not know.
std::string unknownQuantityWord(Quantity q, const std::string &word)
{
    return q == Quantity::Unknown && word != quantityString(Quantity::Unknown) ? word : "";
}

// A producer's value of the wrong kind for its key: a data type for
// `level`, a word of another key's list.  Debug builds stop there, since
// every such pairing is a slip at a call site that no reader could repair.
void checkDim(bool ok, const char *what)
{
    (void)what;
    assert(ok && what);
}

} // namespace

std::string DimValue::str() const
{
    return isNumber ? numberText(number) : text;
}

bool DimValue::operator==(const DimValue &o) const
{
    if (isNumber != o.isNumber) return false;
    return isNumber ? number == o.number : text == o.text;
}

DimEntry::DimEntry(xpupeak::Dim k, xpupeak::DType v)
    : key(xpupeak::toString(k)), value(DimValue::ofText(xpupeak::toString(v)))
{
    checkDim(xpupeak::dimInfo(k).kind == xpupeak::DimKind::DataType,
             "a data type for a key that takes none");
}

DimEntry::DimEntry(xpupeak::Dim k, const char *text)
    : key(xpupeak::toString(k)), value(DimValue::ofText(text ? text : ""))
{
    // Text keys take any string; a Word key one of its words, and a data
    // type key a data type's name, for code that walks a table of strings.
    switch (xpupeak::dimInfo(k).kind)
    {
    case xpupeak::DimKind::Text:
        break;
    case xpupeak::DimKind::Word:
    {
        bool known = false;
        for (unsigned i = 0; i < xpupeak::dimWordCount(k); i++)
            if (value.text == xpupeak::dimWord(k, i)) known = true;
        checkDim(known, "a word that is not in the key's list");
        break;
    }
    case xpupeak::DimKind::DataType:
    {
        xpupeak::DType t;
        checkDim(xpupeak::fromString(value.text, t), "a data type the vocabulary does not have");
        break;
    }
    case xpupeak::DimKind::Integer:
        checkDim(false, "text for a key that takes a number");
        break;
    }
}

DimEntry::DimEntry(xpupeak::Dim k, const std::string &text) : DimEntry(k, text.c_str()) {}

DimEntry DimEntry::integer(xpupeak::Dim k, double v)
{
    checkDim(xpupeak::dimInfo(k).kind == xpupeak::DimKind::Integer,
             "a number for a key that takes none");
    return DimEntry(xpupeak::toString(k), DimValue::ofNumber(v));
}

DimEntry DimEntry::word(xpupeak::Dim k, xpupeak::Dim owner, unsigned index)
{
    checkDim(k == owner, "a word of another key's list");
    const char *w = xpupeak::dimWord(owner, index);
    return DimEntry(xpupeak::toString(k), DimValue::ofText(w ? w : ""));
}

Dims::Dims(std::initializer_list<DimEntry> list)
{
    for (const DimEntry &e : list) set(e);
}

void Dims::set(DimEntry e)
{
    for (DimEntry &have : entries)
        if (have.key == e.key)
        {
            have.value = std::move(e.value);
            return;
        }
    entries.push_back(std::move(e));
}

const DimValue *Dims::find(const std::string &key) const
{
    for (const DimEntry &e : entries)
        if (e.key == key) return &e.value;
    return nullptr;
}

bool Dims::operator==(const Dims &o) const
{
    if (entries.size() != o.entries.size()) return false;
    for (const DimEntry &e : entries)
    {
        const DimValue *v = o.find(e.key);
        if (!v || *v != e.value) return false;
    }
    return true;
}

Dims effectiveDims(const Dims &test, const Dims &reading)
{
    Dims out = test;
    for (const DimEntry &e : reading) out.set(e);
    return out;
}

// ── Hardware facts ─────────────────────────────────────────────────────────

bool CpuFacts::empty() const
{
    return isa.empty() && !cores && !threads && !sockets && clusters.empty() &&
           caches.empty() && cpuidVendor.empty() && cpuidFamily < 0 && cpuidModel < 0 &&
           cpuidStepping < 0 && engines.empty() && features.empty();
}

bool HardwareFacts::empty() const
{
    return vendorId.empty() && deviceId.empty() && revisionId.empty() && vendorName.empty() &&
           arch.empty() &&
           !computeUnits && computeUnit.empty() && !clockMhz && !memoryBytes && integrated < 0 &&
           cpu.empty();
}

BuildBackend buildBackendFor(Backend b)
{
    BuildBackend out;
    out.name     = backendInfo(b).name;
    out.kind     = xpupeak::toString(xpupeak::backendKind(b));
    out.portable = xpupeak::backendPortable(b);
    return out;
}

std::string extFromJson(const std::string &json)
{
    if (json.empty()) return "";
    const JsonValue v = jsonParse(json);
    return v.isObject() ? jsonSerialize(v) : std::string();
}

// ── Lookup / merge ─────────────────────────────────────────────────────────

TestResult *DeviceResult::findTest(const std::string &testKey)
{
    for (TestResult &t : tests)
        if (t.key() == testKey) return &t;
    return nullptr;
}

DeviceResult *RunDocument::findDevice(const std::string &deviceKey)
{
    for (DeviceResult &d : devices)
        if (d.key() == deviceKey) return &d;
    return nullptr;
}

void RunDocument::append(const RunDocument &other)
{
    for (const DeviceResult &d : other.devices)
    {
        DeviceResult *existing = findDevice(d.key());
        if (!existing)
        {
            devices.push_back(d);
            continue;
        }
        // Same device seen twice (two loggers, or a backend that enumerates
        // it more than once): fold the tests in rather than emitting a second
        // device block the GUI would show as a separate run.  A reading this
        // document already has stays: a resumed run measures again a test the
        // part before was held in, and that part's readings are the ones kept
        // (RunCheckpoint::held).
        for (const TestResult &t : d.tests)
        {
            TestResult *known = existing->findTest(t.key());
            if (!known) { existing->tests.push_back(t); continue; }
            known->durationS += t.durationS;
            known->sessions  += t.sessions;
            for (const MetricResult &m : t.metrics)
            {
                const bool had = std::any_of(known->metrics.begin(), known->metrics.end(),
                                             [&](const MetricResult &k) { return k.id == m.id; });
                if (!had) known->metrics.push_back(m);
            }
        }
        existing->durationS += d.durationS;
        if (existing->properties.empty()) existing->properties = d.properties;
        if (existing->facts.empty())      existing->facts      = d.facts;
        if (existing->evidence.empty())   existing->evidence   = d.evidence;
        if (existing->software.empty())   existing->software   = d.software;
        if (existing->ext.empty())        existing->ext        = d.ext;
    }
    for (const BackendOutcome &b : other.backends)
    {
        xpupeak::BackendStatus status;
        if (fromString(b.status, status)) backendOutcome(b.name, status, b.reason);
    }
}

void RunDocument::backendOutcome(const std::string &backend, xpupeak::BackendStatus status,
                                 const std::string &reason)
{
    using xpupeak::BackendStatus;
    if (std::any_of(devices.begin(), devices.end(),
                    [&](const DeviceResult &d) { return d.backend == backend; }))
    {
        if (status == BackendStatus::NotSelected || status == BackendStatus::NotReached)
            status = BackendStatus::Ran;
        else if (status != BackendStatus::Ran)
            status = BackendStatus::Failed;
    }
    BackendOutcome now;
    now.name   = backend;
    now.status = toString(status);
    if (status != BackendStatus::Ran) now.reason = reason;
    for (BackendOutcome &b : backends)
        if (b.name == backend)
        {
            now.durationS = b.durationS;
            b = now;
            return;
        }
    backends.push_back(now);
}

void RunDocument::addBackendTime(const std::string &backend, double seconds)
{
    for (BackendOutcome &b : backends)
        if (b.name == backend) b.durationS += seconds;
}

RunProgress::Device &RunProgress::device(const std::string &backend, int deviceIndex)
{
    for (Device &d : devices)
        if (d.backend == backend && d.deviceIndex == deviceIndex) return d;
    devices.push_back(Device{backend, deviceIndex, false, {}, {}});
    return devices.back();
}

bool RunProgress::backendDone(const std::string &backend) const
{
    for (const std::string &b : backendsDone)
        if (b == backend) return true;
    return false;
}

// ── Baselines ──────────────────────────────────────────────────────────────

std::string deviceKey(const std::string &name, int deviceIndex)
{
    if (deviceIndex < 0) return name;
    return name + "#" + std::to_string(deviceIndex);
}

// ── Time ───────────────────────────────────────────────────────────────────

std::string isoTimestampUtc()
{
    const std::time_t now = std::time(nullptr);
    std::tm           tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(buf);
}

namespace {

// Bytes for an id or a key.  random_device is mixed with the clock through a
// generator, so a runtime whose random_device is deterministic (some MinGW
// builds) still gives each run its own.  Nothing here is a secret that has to
// withstand an attacker: the run id identifies a run, and the evidence key
// only keeps one file's tokens from matching another's.
std::vector<unsigned char> randomBytes(size_t n)
{
    std::random_device rd;
    const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::seed_seq seed{rd(), rd(), rd(), rd(), static_cast<unsigned>(now),
                       static_cast<unsigned>(static_cast<unsigned long long>(now) >> 32)};
    std::mt19937_64 gen(seed);
    std::vector<unsigned char> out(n);
    for (unsigned char &b : out)
        b = static_cast<unsigned char>((gen() >> 56) ^ (rd() & 0xffu));
    return out;
}

std::string hexOf(const std::vector<unsigned char> &bytes, size_t from, size_t count)
{
    static const char digits[] = "0123456789abcdef";
    std::string out;
    for (size_t i = from; i < from + count && i < bytes.size(); i++)
    {
        out += digits[bytes[i] >> 4];
        out += digits[bytes[i] & 0xf];
    }
    return out;
}

} // namespace

std::string newRunId()
{
    std::vector<unsigned char> b = randomBytes(16);
    b[6] = static_cast<unsigned char>((b[6] & 0x0f) | 0x40);   // version 4
    b[8] = static_cast<unsigned char>((b[8] & 0x3f) | 0x80);   // RFC 4122 variant
    return hexOf(b, 0, 4) + "-" + hexOf(b, 4, 2) + "-" + hexOf(b, 6, 2) + "-" +
           hexOf(b, 8, 2) + "-" + hexOf(b, 10, 6);
}

std::string newEvidenceKey()
{
    const std::vector<unsigned char> b = randomBytes(32);
    return hexOf(b, 0, b.size());
}

bool parseIsoTimestampUtc(const std::string &iso, long long &secondsSinceEpoch)
{
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
    char z = 0;
    if (std::sscanf(iso.c_str(), "%4d-%2d-%2dT%2d:%2d:%2d%c", &y, &mo, &d, &h, &mi, &s, &z) != 7 ||
        z != 'Z' || mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || s > 60)
        return false;
    // Days since 1970-01-01 in the proleptic Gregorian calendar, without
    // timegm (not on Windows) or mktime (local time).
    const int       yy  = y - (mo <= 2 ? 1 : 0);
    const long long era = (yy >= 0 ? yy : yy - 399) / 400;
    const long long yoe = yy - era * 400;
    const long long doy = (153 * (mo + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const long long days = era * 146097 + doe - 719468;
    secondsSinceEpoch = days * 86400 + h * 3600 + mi * 60 + s;
    return true;
}

// ── JSON writer ────────────────────────────────────────────────────────────

namespace {

void writeExt(JsonWriter &w, const std::string &ext)
{
    if (!ext.empty()) w.raw("ext", ext);
}

// The machine.  Every field is optional; what the platform cannot answer is
// absent rather than empty.
void writeSystem(JsonWriter &w, const SystemInfo &s)
{
    w.beginObject("system");
    w.strIf("form_factor",        s.formFactor);
    w.strIf("form_factor_detail", s.formFactorDetail);
    w.strIf("form_factor_from",   s.formFactorFrom);
    if (s.chassisType > 0) w.uint("chassis_type", static_cast<unsigned>(s.chassisType));
    if (s.isVirtual)  w.boolean("virtual", true);
    if (s.translated) w.boolean("translated", true);
    w.strIf("manufacturer", s.manufacturer);
    w.strIf("brand",        s.brand);
    w.strIf("model",        s.model);
    w.strIf("codename",     s.codename);
    w.strIf("name",         s.name);
    w.strIf("family",       s.family);
    w.strIf("board",        s.board);
    w.strIf("soc",          s.soc);
    w.strIf("soc_model",    s.socModel);
    const OsInfo &os = s.os;
    if (!os.name.empty() || !os.version.empty() || !os.build.empty() || !os.kernel.empty() ||
        !os.distribution.empty() || !os.distributionId.empty())
    {
        w.beginObject("os");
        w.strIf("name",         os.name);
        w.strIf("version",      os.version);
        w.strIf("build",        os.build);
        w.strIf("kernel",       os.kernel);
        w.strIf("distribution", os.distribution);
        w.strIf("distribution_id", os.distributionId);
        w.endObject();
    }
    w.strIf("arch", s.arch);
    if (s.memoryBytes) w.uint("memory_bytes", s.memoryBytes);
    writeExt(w, s.ext);
    w.endObject();
}

void writeConditions(JsonWriter &w, const RunConditions &c)
{
    if (c.empty()) return;
    w.beginObject("conditions");
    w.strIf("power_source", c.powerSource);
    if (c.lowPowerMode >= 0) w.boolean("low_power_mode", c.lowPowerMode != 0);
    w.strIf("power_profile", c.powerProfile);
    w.strIf("cpu_governor",  c.cpuGovernor);
    w.strIf("thermal_start", c.thermalStart);
    w.strIf("thermal_end",   c.thermalEnd);
    writeExt(w, c.ext);
    w.endObject();
}

void writeAnnotations(JsonWriter &w, const std::map<std::string, std::string> &a)
{
    if (a.empty()) return;
    w.beginObject("annotations");
    for (const auto &kv : a) w.str(kv.first.c_str(), kv.second);
    w.endObject();
}

// `shared` for what may leave the machine, a result and its sidecar: argv
// without the paths that name the user (xpupeak::scrubArgv).  A checkpoint
// keeps argv as given, for --resume to parse again.
void writeInvocation(JsonWriter &w, const Invocation &inv, bool shared)
{
    w.beginObject("invocation");
    if (!inv.argv.empty())
    {
        w.beginArray("argv");
        for (const std::string &a : shared ? xpupeak::scrubArgv(inv.argv) : inv.argv)
            w.rawString(a);
        w.endArray();
    }
    if (inv.targetTimeUs)      w.uint("target_time_us",        inv.targetTimeUs);
    if (inv.targetTimeUsCpu)   w.uint("target_time_us_cpu",    inv.targetTimeUsCpu);
    if (inv.targetTimeUsMlGpu) w.uint("target_time_us_ml_gpu", inv.targetTimeUsMlGpu);
    if (inv.warmup)            w.uint("warmup",                inv.warmup);
    // Absent means "calibrated per test", which is the normal mode; a number
    // means the run was pinned to it with -i and is not comparable to one that
    // was not.
    if (inv.iters)             w.uint("iters",                 inv.iters);
    if (!inv.categories.empty())
    {
        w.beginArray("categories");
        for (const std::string &c : inv.categories) w.rawString(c);
        w.endArray();
    }
    if (!inv.tests.empty())
    {
        w.beginArray("tests");
        for (const std::string &t : inv.tests) w.rawString(t);
        w.endArray();
    }
    if (inv.verbose) w.boolean("verbose", true);
    if (inv.standard) w.boolean("standard", true);
    w.endObject();
}

void writeBuild(JsonWriter &w, const BuildInfo &b)
{
    if (b.backends.empty()) return;
    w.beginObject("build");
    w.beginArray("backends");
    for (const BuildBackend &be : b.backends)
    {
        w.beginObjectInline();
        w.str("name", be.name);
        w.strIf("kind", be.kind);
        if (be.portable) w.boolean("portable", true);
        w.strIf("sdk", be.sdk);
        w.endObject();
    }
    w.endArray();
    w.strIf("config", b.config);
    w.endObject();
}

// One backend per line, as `build.backends` lists them.  A reason is a field
// sites publish, so a library it names goes by its file name.
void writeBackends(JsonWriter &w, const std::vector<BackendOutcome> &backends)
{
    if (backends.empty()) return;
    w.beginArray("backends");
    for (const BackendOutcome &b : backends)
    {
        w.beginObjectInline();
        w.str("name", b.name);
        w.str("status", b.status);
        w.strIf("reason", xpupeak::fileNamesOnly(b.reason));
        if (b.durationS > 0.0) w.num("duration_s", b.durationS);
        w.endObject();
    }
    w.endArray();
}

// One entry per line: the log reads as a transcript and greps like one,
// while the rest of the document keeps its one-key-per-line layout.
void writeLogEntry(JsonWriter &w, const LogEntry &e)
{
    w.beginObjectInline();
    w.num("elapsed_s", e.elapsedS);
    w.str("level", xpupeak::logLevelString(e.level));
    w.strIf("source",  e.source);
    w.strIf("backend", e.backend);
    w.strIf("device",  e.device);
    if (e.deviceIndex >= 0) w.integer("device_index", e.deviceIndex);
    w.strIf("test", e.test);
    w.str("message", e.message);
    w.endObject();
}

// A dims object's entries.  A number is a whole number by the format's rule,
// and written as one.
void writeDimEntries(JsonWriter &w, const Dims &dims)
{
    for (const DimEntry &e : dims)
    {
        if (!e.value.isNumber)
            w.str(e.key.c_str(), e.value.text);
        else if (isWholeNumber(e.value.number))
            w.integer(e.key.c_str(), static_cast<long long>(e.value.number));
        else
            w.raw(e.key.c_str(), numberText(e.value.number));
    }
}

// Dims on one line: a reading's coordinates read as one record.
void writeDimsKey(JsonWriter &w, const Dims &dims)
{
    if (dims.empty()) return;
    w.beginObjectInline("dims");
    writeDimEntries(w, dims);
    w.endObject();
}

// ── Dims as a result holds them ──────────────────────────────────────────────
//
// A reading's coordinates are its effective dims: its test's, then its own.
// A result writes them in one form, so that a reader builds a measure key
// from the file alone (docs/format-v4.md, `dims`): no dim at its default,
// keys in order, and a test holding the dims every one of its readings has,
// each reading the rest.  A checkpoint keeps them as the backend authored
// them, which is what a resumed test's held readings are merged against.
struct CanonicalDims {
    Dims              test;
    std::vector<Dims> readings;   // one per metric, in order
};

// `dims` without the entries at their default, for a reading of `family`.
Dims withoutDefaults(const Dims &dims, const std::string &family)
{
    const DimValue *dtype = dims.find("dtype");
    const std::string type = dtype ? dtype->str() : "";
    Dims out;
    for (const DimEntry &e : dims)
        if (e.value.str() != xpupeak::dimDefaultFor(e.key, family, type))
            out.entries.push_back(e);
    return out;
}

// Keys in code-unit order, as a measure key lists them: the form a re-save
// writes byte for byte again, whatever order the dims were authored in.
void sortByKey(Dims &dims)
{
    std::stable_sort(dims.entries.begin(), dims.entries.end(),
                     [](const DimEntry &a, const DimEntry &b) { return a.key < b.key; });
}

CanonicalDims canonicalDims(const TestResult &t)
{
    CanonicalDims c;
    std::vector<Dims> all;
    for (const MetricResult &m : t.metrics)
    {
        all.push_back(withoutDefaults(effectiveDims(t.dims, m.dims), t.benchmark));
        sortByKey(all.back());
    }
    if (all.empty())
    {
        c.test = withoutDefaults(t.dims, t.benchmark);
        sortByKey(c.test);
        return c;
    }
    // The test's: what every reading has, in the first one's order.
    for (const DimEntry &e : all.front())
    {
        bool everyOne = true;
        for (const Dims &d : all)
        {
            const DimValue *v = d.find(e.key);
            if (!v || *v != e.value)
            {
                everyOne = false;
                break;
            }
        }
        if (everyOne) c.test.entries.push_back(e);
    }
    for (const Dims &d : all)
    {
        Dims own;
        for (const DimEntry &e : d)
            if (!c.test.find(e.key)) own.entries.push_back(e);
        c.readings.push_back(std::move(own));
    }
    return c;
}

// `dims`: the reading's own, or in a result the canonical ones.
void writeMetric(JsonWriter &w, const MetricResult &m, const Dims &dims)
{
    w.beginObject();
    w.str("id", m.id);
    w.strIf("label", m.label);
    writeDimsKey(w, dims);
    if (m.status == ResultStatus::Ok)
    {
        // An omitted "status" means ok.  Every reading in a healthy file is
        // ok, so spelling it out on each would be noise.
        w.num("value", m.value);
    }
    else
    {
        w.str("status", statusString(m.status));
        w.strIf("reason", m.reason);
    }
    if (m.hasUnit)
    {
        w.str("unit", m.unit);
        w.str("quantity", quantityText(m.quantity, m.quantityWord));
    }
    if (m.direction != Direction::FromUnit)
        w.str("direction", directionString(m.direction));
    w.strIf("description", m.description);
    writeExt(w, m.ext);
    w.endObject();
}

// `shared`: a result, whose dims are written canonical (canonicalDims).
void writeTest(JsonWriter &w, const TestResult &t, bool shared)
{
    const CanonicalDims canonical = shared ? canonicalDims(t) : CanonicalDims{};
    w.beginObject();
    w.str("id", t.id);
    w.str("title", t.title);
    w.strIf("variant", t.variant);
    w.strIf("benchmark", t.benchmark);
    // Absent means 1, the first.
    if (t.revision > 1) w.integer("revision", t.revision);
    writeDimsKey(w, shared ? canonical.test : t.dims);
    w.str("category", categoryString(t.category));
    w.str("shape", shapeString(t.shape));
    w.strIf("axis", t.axis);
    w.str("direction", directionString(t.direction));
    w.str("quantity", quantityText(t.quantity, t.quantityWord));
    w.str("unit", t.unit);
    w.strIf("description", t.description);
    if (t.durationS > 0.0) w.num("duration_s", t.durationS);
    if (t.sessions.any())
    {
        // Counts at 0 are left out; `build_s` and `built` never are.
        w.beginObjectInline("sessions");
        w.num("build_s", t.sessions.buildS);
        w.integer("built", t.sessions.built);
        if (t.sessions.failed > 0)  w.integer("failed", t.sessions.failed);
        if (t.sessions.refused > 0) w.integer("refused", t.sessions.refused);
        if (t.sessions.overran > 0) w.integer("overran", t.sessions.overran);
        w.endObject();
    }
    writeExt(w, t.ext);
    w.beginArray("metrics");
    for (size_t i = 0; i < t.metrics.size(); i++)
        writeMetric(w, t.metrics[i], shared ? canonical.readings[i] : t.metrics[i].dims);
    w.endArray();
    w.endObject();
}

void writeCaches(JsonWriter &w, const std::vector<CacheInfo> &caches)
{
    if (caches.empty()) return;
    w.beginArray("caches");
    for (const CacheInfo &c : caches)
    {
        w.beginObjectInline();
        w.str("level", c.level);
        if (c.sizeBytes) w.uint("size_bytes", c.sizeBytes);
        if (c.instances) w.uint("instances", c.instances);
        if (c.lineBytes) w.uint("line_bytes", c.lineBytes);
        w.endObject();
    }
    w.endArray();
}

// A CPU's facts, as keys of the object open: the processor's, or a device's
// `facts`.
void writeCpuFacts(JsonWriter &w, const CpuFacts &c)
{
    w.strIf("isa", c.isa);
    if (c.cores)   w.uint("cores", c.cores);
    if (c.threads) w.uint("threads", c.threads);
    if (c.sockets) w.uint("sockets", c.sockets);
    if (!c.cpuidVendor.empty() || c.cpuidFamily >= 0 || c.cpuidModel >= 0 || c.cpuidStepping >= 0)
    {
        w.beginObjectInline("cpuid");
        w.strIf("vendor", c.cpuidVendor);
        if (c.cpuidFamily >= 0)   w.integer("family", c.cpuidFamily);
        if (c.cpuidModel >= 0)    w.integer("model", c.cpuidModel);
        if (c.cpuidStepping >= 0) w.integer("stepping", c.cpuidStepping);
        w.endObject();
    }
    if (!c.clusters.empty())
    {
        w.beginArray("clusters");
        for (const CpuCluster &k : c.clusters)
        {
            w.beginObject();
            w.strIf("kind", k.kind);
            if (k.cores)          w.uint("cores", k.cores);
            if (k.threadsPerCore) w.uint("threads_per_core", k.threadsPerCore);
            if (k.maxMhz)         w.uint("max_mhz", k.maxMhz);
            w.strIf("microarch", k.microarch);
            w.strIf("midr", k.midr);
            writeCaches(w, k.caches);
            w.endObject();
        }
        w.endArray();
    }
    writeCaches(w, c.caches);
    if (!c.engines.empty())
    {
        w.beginArray("engines");
        for (const CpuEngine &e : c.engines)
        {
            w.beginObjectInline();
            w.strIf("kind", e.kind);
            w.strIf("name", e.name);
            w.strIf("scope", e.scope);
            w.strIf("reached_by", e.reachedBy);
            w.endObject();
        }
        w.endArray();
    }
    if (!c.features.empty())
    {
        w.beginArray("features");
        for (const std::string &f : c.features) w.rawString(f);
        w.endArray();
    }
}

// Typed facts, as keys of the object open.
void writeFacts(JsonWriter &w, const HardwareFacts &f)
{
    w.strIf("vendor_id", f.vendorId);
    w.strIf("device_id", f.deviceId);
    w.strIf("revision_id", f.revisionId);
    w.strIf("vendor_name", f.vendorName);
    w.strIf("arch", f.arch);
    if (f.integrated >= 0) w.boolean("integrated", f.integrated != 0);
    if (f.computeUnits) w.uint("compute_units", f.computeUnits);
    w.strIf("compute_unit", f.computeUnit);
    if (f.clockMhz) w.uint("clock_mhz", f.clockMhz);
    if (f.memoryBytes) w.uint("memory_bytes", f.memoryBytes);
    writeCpuFacts(w, f.cpu);
}

void writeEvidence(JsonWriter &w, const DeviceEvidence &e)
{
    if (e.empty()) return;
    w.beginObjectInline("evidence");
    for (const auto &kv : e.tokens) w.str(kv.first.c_str(), kv.second);
    if (e.host) w.boolean("host", true);
    w.strIf("soc", e.soc);
    if (e.defaultGpu) w.boolean("default_gpu", true);
    w.endObject();
}

// The software path as keys of the object open, in the order a device line
// reads it (docs/format-v4.md, Showing a device).
void writeSoftwareKeys(JsonWriter &w, const SoftwareInfo &s)
{
    w.strIf("api_version", s.apiVersion);
    w.strIf("implementation", s.implementation);
    w.strIf("version", s.version);
    w.strIf("native_api", s.nativeApi);
    w.strIf("provider", s.provider);
    w.strIf("accelerator", s.accelerator);
    w.strIf("driver", s.driver);
}

void writeSoftware(JsonWriter &w, const SoftwareInfo &s)
{
    if (s.empty()) return;
    w.beginObjectInline("software");
    writeSoftwareKeys(w, s);
    w.endObject();
}

void writePackages(JsonWriter &w, const std::vector<PackageInfo> &packages)
{
    if (packages.empty()) return;
    w.beginArray("packages");
    for (const PackageInfo &p : packages)
    {
        w.beginObject();
        w.str("id", p.id);
        w.strIf("kind", p.kind);
        w.strIf("vendor", p.vendor);
        w.strIf("name", p.name);
        writeExt(w, p.ext);
        w.endObject();
    }
    w.endArray();
}

void writeProcessors(JsonWriter &w, const std::vector<ProcessorInfo> &processors)
{
    if (processors.empty()) return;
    w.beginArray("processors");
    for (const ProcessorInfo &p : processors)
    {
        w.beginObject();
        w.str("id", p.id);
        w.strIf("kind", p.kind);
        w.strIf("package", p.package);
        w.strIf("vendor", p.vendor);
        w.strIf("vendor_name", p.vendorName);
        w.strIf("name", p.name);
        writeFacts(w, p.facts);
        writeEvidence(w, p.evidence);
        writeExt(w, p.ext);
        w.endObject();
    }
    w.endArray();
}

void writeDevice(JsonWriter &w, const DeviceResult &d, DeviceJson how)
{
    w.beginObject();
    w.str("backend", d.backend);
    // Absent means the backend's name: written only for a backend with
    // platforms (OpenCL), where it is identity of its own.
    if (d.hasPlatform()) w.str("platform", d.platform);
    w.str("name", d.name);
    w.str("type", deviceTypeString(d.type));
    if (d.platformIndex >= 0) w.integer("platform_index", d.platformIndex);
    if (d.deviceIndex   >= 0) w.integer("device_index",   d.deviceIndex);
    w.strIf("processor", d.processor);
    w.strIf("link", d.link);
    writeSoftware(w, d.software);
    if (!d.facts.empty())
    {
        w.beginObject("facts");
        writeFacts(w, d.facts);
        w.endObject();
    }
    // A listing's tokens are made under a key of its process's and mean
    // nothing outside it: the linker's answer is written, never its evidence.
    if (how != DeviceJson::Listing) writeEvidence(w, d.evidence);
    writeExt(w, d.ext);
    if (!d.properties.empty())
    {
        w.beginArray("properties");
        for (const DeviceProp &p : d.properties)
        {
            w.beginObject();
            w.str("key", p.key);
            w.str("value", p.value);
            w.endObject();
        }
        w.endArray();
    }
    if (how != DeviceJson::Listing)
    {
        if (d.durationS > 0.0) w.num("duration_s", d.durationS);
        w.beginArray("tests");
        for (const TestResult &t : d.tests) writeTest(w, t, how == DeviceJson::Result);
        w.endArray();
    }
    w.endObject();
}

// Every dim key the devices' tests and readings use, with its class: what
// a reader takes for a key its own vocabulary does not have.  A key this
// build does not know keeps the class its file declared, else identity.
// `shared`: a result, whose keys are those of the dims it writes -- the
// canonical ones (canonicalDims), where a dim at its default is not
// written, so a key every use of which is a default is not one the file
// uses.  A checkpoint keeps the dims as authored, and declares those.
void writeDimKeyClasses(JsonWriter &w, const RunDocument &doc, bool shared)
{
    std::map<std::string, std::string> classes;
    auto note = [&](const Dims &dims) {
        for (const DimEntry &e : dims)
        {
            if (classes.count(e.key)) continue;
            xpupeak::Dim d;
            std::string cls = "identity";
            if (xpupeak::fromString(e.key, d))
                cls = xpupeak::dimInfo(d).cls == xpupeak::DimClass::Variant ? "variant"
                                                                            : "identity";
            else if (auto it = doc.meta.dimKeyClasses.find(e.key);
                     it != doc.meta.dimKeyClasses.end())
                cls = it->second;
            classes[e.key] = cls;
        }
    };
    for (const DeviceResult &d : doc.devices)
        for (const TestResult &t : d.tests)
        {
            if (shared)
            {
                const CanonicalDims c = canonicalDims(t);
                note(c.test);
                for (const Dims &r : c.readings) note(r);
                continue;
            }
            note(t.dims);
            for (const MetricResult &m : t.metrics) note(m.dims);
        }
    if (classes.empty()) return;
    w.beginObjectInline("dim_keys");
    for (const auto &[key, cls] : classes) w.str(key.c_str(), cls);
    w.endObject();
}

void writePlace(JsonWriter &w, const char *key, const RunPlace &p)
{
    if (p.empty()) return;
    w.beginObject(key);
    w.str("backend", p.backend);
    w.strIf("device", p.device);
    if (p.deviceIndex >= 0) w.integer("device_index", p.deviceIndex);
    w.strIf("test", p.test);
    w.endObject();
}

void writeResumed(JsonWriter &w, const std::vector<ResumeRecord> &parts)
{
    if (parts.empty()) return;
    w.beginArray("resumed");
    for (const ResumeRecord &r : parts)
    {
        w.beginObject();
        w.str("at", r.at);
        w.num("elapsed_s", r.elapsedS);
        w.strIf("after", r.after);
        writePlace(w, "from", r.from);
        writePlace(w, "skipped", r.skipped);
        w.endObject();
    }
    w.endArray();
}

void writeProgress(JsonWriter &w, const RunProgress &p)
{
    w.beginObject("progress");
    w.beginArray("backends_done");
    for (const std::string &b : p.backendsDone) w.rawString(b);
    w.endArray();
    w.beginArray("devices");
    for (const RunProgress::Device &d : p.devices)
    {
        w.beginObject();
        w.str("backend", d.backend);
        w.integer("device_index", d.deviceIndex);
        if (d.done)
        {
            w.boolean("done", true);
        }
        else
        {
            w.beginArray("benchmarks_done");
            for (const std::string &b : d.benchmarks) w.rawString(b);
            w.endArray();
            if (!d.held.empty())
            {
                w.beginArray("held_tests");
                for (const std::string &t : d.held) w.rawString(t);
                w.endArray();
            }
        }
        w.endObject();
    }
    w.endArray();
    w.endObject();
}

const char kRunSchema[]     = "xpupeak/run";
const char kRunLogSchema[]  = "xpupeak/run-log";
const char kPartialSchema[] = "xpupeak/run-partial";

// Every document says what wrote it; one with no generator of its own is
// this build's.
void writeGenerator(JsonWriter &w, const GeneratorInfo &g)
{
    w.beginObject("generator");
    w.str("name", g.name.empty() ? std::string(RESULT_GENERATOR_NAME) : g.name);
    w.str("version", g.version.empty() ? std::string(XPUPEAK_VERSION_STR) : g.version);
    w.endObject();
}

// The result document, or with `progress` a run's checkpoint: the same meta
// and devices on one line, and no log or inventory -- the sidecar holds the
// log, and the checkpoint is rewritten whole at every boundary that adds to
// it, so it carries nothing it does not need to.
void writeDocument(const RunDocument &doc, std::ostream &out,
                   const RunProgress *progress = nullptr, const CrashSite *armed = nullptr,
                   const std::vector<ArmedStep> *steps = nullptr)
{
    JsonWriter w(out, /*compact=*/progress != nullptr);
    w.beginObject();
    const RunMeta &meta = doc.meta;
    w.str("schema", progress ? kPartialSchema : kRunSchema);
    w.integer("format_version", RESULT_FORMAT_VERSION);
    w.integer("format_minor", RESULT_FORMAT_MINOR);
    w.strIf("run_id", meta.runId);
    writeGenerator(w, meta.generator);
    w.strIf("generated_at", meta.generatedAt);
    if (meta.durationS > 0.0) w.num("duration_s", meta.durationS);
    if (meta.cancelled)       w.boolean("cancelled", true);

    writeBuild(w, meta.build);
    writeInvocation(w, meta.invocation, /*shared=*/progress == nullptr);
    writeSystem(w, meta.system);
    writeConditions(w, meta.conditions);
    writeAnnotations(w, meta.annotations);
    writeResumed(w, meta.resumed);
    writeExt(w, meta.ext);
    if (progress)
    {
        writeProgress(w, *progress);
        // The checkpoint's alone: a resumed run's tokens must match the part
        // before's, and the result must never carry what made them.
        w.strIf("evidence_key", meta.evidenceKey);
        // A worker's seed alone: the Benchmark its backend's worker before
        // it died in, which it records as crashed instead of running.
        if (armed)
        {
            w.beginObject("armed_crash");
            w.str("backend", armed->backend);
            w.integer("device_index", armed->deviceIndex);
            w.str("test", armed->testId);
            w.strIf("variant", armed->variant);
            w.str("reason", armed->reason);
            w.endObject();
        }
        // And the steps outside every Benchmark that ended the workers
        // before it, which it passes over instead of starting again.
        if (steps && !steps->empty())
        {
            w.beginArray("armed_steps");
            for (const ArmedStep &st : *steps)
            {
                w.beginObject();
                w.str("backend", st.backend);
                w.integer("device_index", st.deviceIndex);
                w.str("step", st.step);
                w.str("ended", st.ended);
                w.endObject();
            }
            w.endArray();
        }
    }

    writePackages(w, doc.packages);
    writeProcessors(w, doc.processors);
    writeDimKeyClasses(w, doc, /*shared=*/progress == nullptr);

    writeBackends(w, doc.backends);
    w.beginArray("devices");
    for (const DeviceResult &d : doc.devices)
        writeDevice(w, d, progress ? DeviceJson::Checkpoint : DeviceJson::Result);
    w.endArray();

    // Results first; the two blocks a reader consults when they look wrong
    // come after, and the log is the one that can run long.
    if (!progress && !doc.inventory.empty())
    {
        w.beginArray("inventory");
        writeInventoryBackends(w, doc.inventory);
        w.endArray();
    }
    if (!progress && !doc.log.empty())
    {
        w.beginArray("log");
        for (const LogEntry &e : doc.log) writeLogEntry(w, e);
        w.endArray();
    }

    w.endObject();
    out << "\n";
}

} // namespace

void writeHardwareJson(JsonWriter &w, const SystemInfo *system,
                       const std::vector<PackageInfo> &packages,
                       const std::vector<ProcessorInfo> &processors)
{
    if (system) writeSystem(w, *system);
    writePackages(w, packages);
    writeProcessors(w, processors);
}

void writeDeviceJson(JsonWriter &w, const DeviceResult &d, DeviceJson how)
{
    writeDevice(w, d, how);
}

namespace {

// Driver-reported names come as the driver spells them, padding included:
// Intel's OpenCL runtime returns "AMD Ryzen Threadripper PRO 3955WX 16-Cores"
// with five trailing spaces.  That padding reached the document, the device's
// identity key and the GUI, where it is at best untidy and at worst two names
// for one device if a driver ever changes how much of it there is.  Trimmed
// once here rather than in every backend.
std::string trimmed(const std::string &s)
{
    const char *ws = " \t\n\r";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

} // namespace

DeviceResult deviceFromDescription(const std::string &backend, const DeviceDescription &desc)
{
    DeviceResult d;
    d.backend         = backend;
    d.platform        = trimmed(desc.platform);
    if (d.platform.empty()) d.platform = backend;
    d.name            = trimmed(desc.name);
    d.type            = desc.type;
    d.platformIndex   = desc.platformIndex;
    d.deviceIndex     = desc.index;
    d.properties      = desc.properties;
    d.facts           = desc.facts;
    d.software        = desc.software;
    d.software.driver = trimmed(desc.software.driver);
    d.ext             = extFromJson(desc.ext);
    return d;
}

std::string dimsToJson(const Dims &dims)
{
    std::ostringstream ss;
    JsonWriter w(ss, /*compact=*/true);
    w.beginObject();
    writeDimEntries(w, dims);
    w.endObject();
    return ss.str();
}

std::string softwareToJson(const SoftwareInfo &software)
{
    std::ostringstream ss;
    JsonWriter w(ss, /*compact=*/true);
    w.beginObject();
    writeSoftwareKeys(w, software);
    w.endObject();
    return ss.str();
}

std::string factsToJson(const HardwareFacts &facts)
{
    std::ostringstream ss;
    JsonWriter w(ss, /*compact=*/true);
    w.beginObject();
    writeFacts(w, facts);
    w.endObject();
    return ss.str();
}

std::string logEntryToJson(const LogEntry &entry)
{
    std::ostringstream ss;
    JsonWriter w(ss);
    writeLogEntry(w, entry);
    return ss.str();
}

std::string runLogHeaderJson(const RunMeta &meta)
{
    std::ostringstream ss;
    JsonWriter w(ss);
    w.beginObjectInline();
    w.str("schema", kRunLogSchema);
    w.integer("format_version", RESULT_FORMAT_VERSION);
    w.integer("format_minor", RESULT_FORMAT_MINOR);
    w.strIf("run_id", meta.runId);
    writeGenerator(w, meta.generator);
    w.strIf("generated_at", meta.generatedAt);
    writeBuild(w, meta.build);
    writeInvocation(w, meta.invocation, /*shared=*/true);
    writeSystem(w, meta.system);
    w.endObject();
    return ss.str();
}

bool saveRunJson(const RunDocument &doc, const std::string &filename)
{
    std::ofstream f(filename);
    if (!f.is_open())
    {
        std::cerr << programName() << ": cannot open output file: " << filename << "\n";
        return false;
    }
    writeDocument(doc, f);
    return f.good();
}

std::string runDocumentToJson(const RunDocument &doc)
{
    std::ostringstream ss;
    writeDocument(doc, ss);
    return ss.str();
}

std::string partialRunToJson(const RunDocument &doc, const RunProgress &progress,
                             const CrashSite *armed, const std::vector<ArmedStep> *steps)
{
    std::ostringstream ss;
    writeDocument(doc, ss, &progress, armed, steps);
    return ss.str();
}

// ── JSON loader ────────────────────────────────────────────────────────────

namespace {

// Everything below reads what it knows and passes over the rest: a key,
// a value or a dim a newer build wrote is never an error (docs/format-v4.md,
// Compatibility).  Vocabulary values are kept as written.

std::string readExt(const JsonValue &v)
{
    const JsonValue *e = v.find("ext");
    return (e && e->isObject()) ? jsonSerialize(*e) : std::string();
}

unsigned readUint(const JsonValue &v, const char *key)
{
    const double n = v.num(key);
    return n > 0.0 ? static_cast<unsigned>(n) : 0u;
}

std::uint64_t readBytes(const JsonValue &v, const char *key)
{
    const double n = v.num(key);
    return n > 0.0 ? static_cast<std::uint64_t>(n) : 0u;
}

int readTri(const JsonValue &v, const char *key)
{
    const JsonValue *b = v.find(key);
    return (b && b->type() == JsonValue::Type::Bool) ? (b->asBool() ? 1 : 0) : -1;
}

// Strings and whole numbers; a value of another type is not a dim.
Dims readDims(const JsonValue &v)
{
    Dims out;
    const JsonValue *d = v.find("dims");
    if (!d || !d->isObject()) return out;
    for (const auto &kv : d->obj)
    {
        if (kv.second.type() == JsonValue::Type::String)
            out.entries.emplace_back(kv.first, DimValue::ofText(kv.second.asString()));
        else if (kv.second.type() == JsonValue::Type::Number)
            out.entries.emplace_back(kv.first, DimValue::ofNumber(kv.second.asNumber()));
    }
    return out;
}

void readSystem(const JsonValue &v, SystemInfo &s)
{
    if (!v.isObject()) return;
    s.formFactor       = v.str("form_factor");
    s.formFactorDetail = v.str("form_factor_detail");
    s.formFactorFrom   = v.str("form_factor_from");
    s.chassisType      = static_cast<int>(readUint(v, "chassis_type"));
    s.isVirtual        = v.flag("virtual");
    s.translated       = v.flag("translated");
    s.manufacturer     = v.str("manufacturer");
    s.brand            = v.str("brand");
    s.model            = v.str("model");
    s.codename         = v.str("codename");
    s.name             = v.str("name");
    s.family           = v.str("family");
    s.board            = v.str("board");
    s.soc              = v.str("soc");
    s.socModel         = v.str("soc_model");
    if (const JsonValue *os = v.find("os"); os && os->isObject())
    {
        s.os.name         = os->str("name");
        s.os.version      = os->str("version");
        s.os.build        = os->str("build");
        s.os.kernel       = os->str("kernel");
        s.os.distribution = os->str("distribution");
        s.os.distributionId = os->str("distribution_id");
    }
    s.arch        = v.str("arch");
    s.memoryBytes = readBytes(v, "memory_bytes");
    s.ext         = readExt(v);
}

void readConditions(const JsonValue &v, RunConditions &c)
{
    if (!v.isObject()) return;
    c.powerSource  = v.str("power_source");
    c.lowPowerMode = readTri(v, "low_power_mode");
    c.powerProfile = v.str("power_profile");
    c.cpuGovernor  = v.str("cpu_governor");
    c.thermalStart = v.str("thermal_start");
    c.thermalEnd   = v.str("thermal_end");
    c.ext          = readExt(v);
}

std::vector<CacheInfo> readCaches(const JsonValue &v)
{
    std::vector<CacheInfo> out;
    if (const JsonValue *cs = v.find("caches"))
        for (const JsonValue &c : cs->items())
        {
            CacheInfo info;
            info.level     = c.str("level");
            info.sizeBytes = readBytes(c, "size_bytes");
            info.instances = readUint(c, "instances");
            info.lineBytes = readUint(c, "line_bytes");
            out.push_back(std::move(info));
        }
    return out;
}

// Facts from the keys of `v`: a processor's own, or a device's `facts`.
void readFacts(const JsonValue &v, HardwareFacts &f)
{
    if (!v.isObject()) return;
    f.vendorId     = v.str("vendor_id");
    f.deviceId     = v.str("device_id");
    f.revisionId   = v.str("revision_id");
    f.vendorName   = v.str("vendor_name");
    f.arch         = v.str("arch");
    f.integrated   = readTri(v, "integrated");
    f.computeUnits = readUint(v, "compute_units");
    f.computeUnit  = v.str("compute_unit");
    f.clockMhz     = readUint(v, "clock_mhz");
    f.memoryBytes  = readBytes(v, "memory_bytes");

    CpuFacts &c = f.cpu;
    c.isa     = v.str("isa");
    c.cores   = readUint(v, "cores");
    c.threads = readUint(v, "threads");
    c.sockets = readUint(v, "sockets");
    if (const JsonValue *id = v.find("cpuid"); id && id->isObject())
    {
        c.cpuidVendor   = id->str("vendor");
        c.cpuidFamily   = static_cast<int>(id->num("family", -1));
        c.cpuidModel    = static_cast<int>(id->num("model", -1));
        c.cpuidStepping = static_cast<int>(id->num("stepping", -1));
    }
    if (const JsonValue *ks = v.find("clusters"))
        for (const JsonValue &k : ks->items())
        {
            CpuCluster cl;
            cl.kind           = k.str("kind");
            cl.cores          = readUint(k, "cores");
            cl.threadsPerCore = readUint(k, "threads_per_core");
            cl.maxMhz         = readUint(k, "max_mhz");
            cl.microarch      = k.str("microarch");
            cl.midr           = k.str("midr");
            cl.caches         = readCaches(k);
            c.clusters.push_back(std::move(cl));
        }
    c.caches = readCaches(v);
    if (const JsonValue *es = v.find("engines"))
        for (const JsonValue &e : es->items())
            c.engines.push_back({e.str("kind"), e.str("name"), e.str("scope"), e.str("reached_by")});
    if (const JsonValue *fs = v.find("features"))
        for (const JsonValue &x : fs->items())
            if (x.type() == JsonValue::Type::String) c.features.push_back(x.asString());
}

// The weak evidence by name; every other string is a token, a kind a newer
// build added included.
void readEvidence(const JsonValue &v, DeviceEvidence &e)
{
    if (!v.isObject()) return;
    for (const auto &kv : v.obj)
    {
        if (kv.first == "host")
            e.host = kv.second.asBool();
        else if (kv.first == "default_gpu")
            e.defaultGpu = kv.second.asBool();
        else if (kv.first == "soc")
            e.soc = kv.second.asString();
        else if (kv.second.type() == JsonValue::Type::String)
            e.tokens[kv.first] = kv.second.asString();
    }
}

void readSoftware(const JsonValue &v, SoftwareInfo &s)
{
    if (!v.isObject()) return;
    s.apiVersion     = v.str("api_version");
    s.implementation = v.str("implementation");
    s.version        = v.str("version");
    s.nativeApi      = v.str("native_api");
    s.provider       = v.str("provider");
    s.accelerator    = v.str("accelerator");
    s.driver         = v.str("driver");
}

void readBuild(const JsonValue &v, BuildInfo &b)
{
    if (!v.isObject()) return;
    if (const JsonValue *names = v.find("backends"))
        for (const JsonValue &x : names->items())
        {
            BuildBackend be;
            if (x.type() == JsonValue::Type::String)
            {
                be.name = x.asString();
            }
            else
            {
                be.name     = x.str("name");
                be.kind     = x.str("kind");
                be.portable = x.flag("portable");
                be.sdk      = x.str("sdk");
            }
            if (!be.name.empty()) b.backends.push_back(std::move(be));
        }
    b.config = v.str("config");
}

void readInvocation(const JsonValue &v, Invocation &inv)
{
    if (!v.isObject()) return;
    if (const JsonValue *a = v.find("argv"))
        for (const JsonValue &x : a->items()) inv.argv.push_back(x.asString());
    inv.targetTimeUs      = static_cast<unsigned>(v.num("target_time_us"));
    inv.targetTimeUsCpu   = static_cast<unsigned>(v.num("target_time_us_cpu"));
    inv.targetTimeUsMlGpu = static_cast<unsigned>(v.num("target_time_us_ml_gpu"));
    inv.warmup            = static_cast<unsigned>(v.num("warmup"));
    inv.iters             = static_cast<unsigned>(v.num("iters"));
    if (const JsonValue *c = v.find("categories"))
        for (const JsonValue &x : c->items()) inv.categories.push_back(x.asString());
    if (const JsonValue *t = v.find("tests"))
        for (const JsonValue &x : t->items()) inv.tests.push_back(x.asString());
    inv.verbose  = v.flag("verbose");
    inv.standard = v.flag("standard");
}

LogEntry readLogEntry(const JsonValue &v)
{
    LogEntry e;
    e.elapsedS    = v.num("elapsed_s");
    e.level       = xpupeak::logLevelFromString(v.str("level"));
    e.source      = v.str("source");
    e.backend     = v.str("backend");
    e.device      = v.str("device");
    e.deviceIndex = static_cast<int>(v.num("device_index", -1));
    e.test        = v.str("test");
    e.message     = v.str("message");
    return e;
}

MetricResult readMetric(const JsonValue &v)
{
    MetricResult m;
    m.id          = v.str("id");
    m.label       = v.str("label");
    m.description = v.str("description");
    m.reason      = v.str("reason");
    // A reading with a "value" is ok; one without carries its status.  Reading
    // it this way keeps the writer's omit-the-obvious convention honest.
    if (v.has("value"))
    {
        m.status = ResultStatus::Ok;
        m.value  = v.num("value");
    }
    else
    {
        // No value is no measurement, whatever the status says: a status
        // this build does not know -- a newer one's -- or none at all is an
        // error here, as every reader takes it (docs/format-v4.md, Metric),
        // never an ok reading of 0.
        const std::string status = v.str("status");
        m.status = status == "ok" ? ResultStatus::Ok : statusFromString(status);
        if (m.status == ResultStatus::Ok && status != "ok") m.status = ResultStatus::Error;
    }
    if (v.has("unit"))
    {
        m.hasUnit      = true;
        m.unit         = v.str("unit");
        m.quantity     = quantityFromString(v.str("quantity"));
        m.quantityWord = unknownQuantityWord(m.quantity, v.str("quantity"));
    }
    if (v.has("direction"))
        m.direction = directionFromString(v.str("direction"));
    m.dims      = readDims(v);
    m.ext       = readExt(v);
    return m;
}

TestResult readTest(const JsonValue &v)
{
    TestResult t;
    t.id          = v.str("id");
    t.title       = v.str("title", t.id);
    t.variant     = v.str("variant");
    t.axis        = v.str("axis");
    t.description = v.str("description");
    t.category    = categoryFromString(v.str("category"));
    t.shape       = shapeFromString(v.str("shape"));
    t.direction   = directionFromString(v.str("direction"));
    t.quantity    = quantityFromString(v.str("quantity"));
    t.quantityWord = unknownQuantityWord(t.quantity, v.str("quantity"));
    t.unit        = v.str("unit");
    t.durationS   = v.num("duration_s");
    if (const JsonValue *s = v.find("sessions"); s && s->isObject())
    {
        t.sessions.buildS  = s->num("build_s");
        t.sessions.built   = static_cast<int>(s->num("built"));
        t.sessions.failed  = static_cast<int>(s->num("failed"));
        t.sessions.refused = static_cast<int>(s->num("refused"));
        t.sessions.overran = static_cast<int>(s->num("overran"));
    }
    t.benchmark   = v.str("benchmark");
    t.dims        = readDims(v);
    t.revision    = std::max(1, static_cast<int>(v.num("revision", 1)));
    t.ext         = readExt(v);
    if (const JsonValue *ms = v.find("metrics"))
        for (const JsonValue &m : ms->items()) t.metrics.push_back(readMetric(m));
    return t;
}

DeviceResult readDevice(const JsonValue &v)
{
    DeviceResult d;
    d.backend       = v.str("backend");
    d.platform      = v.str("platform", d.backend);
    d.name          = v.str("name");
    d.type          = deviceTypeFromString(v.str("type"));
    d.platformIndex = static_cast<int>(v.num("platform_index", -1));
    d.deviceIndex   = static_cast<int>(v.num("device_index", -1));
    if (const JsonValue *ps = v.find("properties"))
        for (const JsonValue &p : ps->items())
            d.properties.push_back({p.str("key"), p.str("value")});
    d.processor = v.str("processor");
    d.link      = v.str("link");
    if (const JsonValue *f = v.find("facts"))    readFacts(*f, d.facts);
    if (const JsonValue *e = v.find("evidence")) readEvidence(*e, d.evidence);
    if (const JsonValue *s = v.find("software")) readSoftware(*s, d.software);
    d.ext = readExt(v);
    d.durationS = v.num("duration_s");
    if (const JsonValue *ts = v.find("tests"))
        for (const JsonValue &t : ts->items()) d.tests.push_back(readTest(t));
    return d;
}

RunPlace readPlace(const JsonValue *v)
{
    RunPlace p;
    if (!v || !v->isObject()) return p;
    p.backend     = v->str("backend");
    p.device      = v->str("device");
    p.deviceIndex = static_cast<int>(v->num("device_index", -1));
    p.test        = v->str("test");
    return p;
}

void readProgress(const JsonValue &v, RunProgress &p)
{
    if (const JsonValue *bs = v.find("backends_done"))
        for (const JsonValue &b : bs->items()) p.backendsDone.push_back(b.asString());
    if (const JsonValue *ds = v.find("devices"))
        for (const JsonValue &d : ds->items())
        {
            RunProgress::Device dev;
            dev.backend     = d.str("backend");
            dev.deviceIndex = static_cast<int>(d.num("device_index", -1));
            dev.done        = d.flag("done");
            if (const JsonValue *bs = d.find("benchmarks_done"))
                for (const JsonValue &b : bs->items()) dev.benchmarks.push_back(b.asString());
            if (const JsonValue *hs = d.find("held_tests"))
                for (const JsonValue &h : hs->items()) dev.held.push_back(h.asString());
            p.devices.push_back(std::move(dev));
        }
}

// Everything but the schema check, shared by the result loader and the
// checkpoint's.
void readDocument(const JsonValue &root, RunDocument &out)
{
    out = RunDocument();
    if (const JsonValue *g = root.find("generator"); g && g->isObject())
    {
        out.meta.generator.name    = g->str("name");
        out.meta.generator.version = g->str("version");
    }
    out.meta.generatedAt   = root.str("generated_at");
    out.meta.durationS     = root.num("duration_s");
    out.meta.cancelled     = root.flag("cancelled");
    out.meta.runId         = root.str("run_id");
    out.meta.formatMinor   = std::max(0, static_cast<int>(root.num("format_minor", 0)));
    if (const JsonValue *b = root.find("build"))      readBuild(*b, out.meta.build);
    if (const JsonValue *s = root.find("system"))     readSystem(*s, out.meta.system);
    if (const JsonValue *c = root.find("conditions")) readConditions(*c, out.meta.conditions);
    if (const JsonValue *i = root.find("invocation")) readInvocation(*i, out.meta.invocation);
    if (const JsonValue *a = root.find("annotations"); a && a->isObject())
        for (const auto &kv : a->obj)
            if (kv.second.type() == JsonValue::Type::String)
                out.meta.annotations[kv.first] = kv.second.asString();
    if (const JsonValue *k = root.find("dim_keys"); k && k->isObject())
        for (const auto &kv : k->obj)
            if (kv.second.type() == JsonValue::Type::String)
                out.meta.dimKeyClasses[kv.first] = kv.second.asString();
    out.meta.ext = readExt(root);
    if (const JsonValue *rs = root.find("resumed"))
        for (const JsonValue &r : rs->items())
        {
            ResumeRecord rec;
            rec.at       = r.str("at");
            rec.elapsedS = r.num("elapsed_s");
            rec.after    = r.str("after");
            rec.from     = readPlace(r.find("from"));
            rec.skipped  = readPlace(r.find("skipped"));
            out.meta.resumed.push_back(std::move(rec));
        }
    if (const JsonValue *ps = root.find("packages"))
        for (const JsonValue &p : ps->items())
        {
            PackageInfo pkg;
            pkg.id     = p.str("id");
            pkg.kind   = p.str("kind");
            pkg.vendor = p.str("vendor");
            pkg.name   = p.str("name");
            pkg.ext    = readExt(p);
            out.packages.push_back(std::move(pkg));
        }
    if (const JsonValue *ps = root.find("processors"))
        for (const JsonValue &p : ps->items())
        {
            ProcessorInfo proc;
            proc.id         = p.str("id");
            proc.kind       = p.str("kind");
            proc.package    = p.str("package");
            proc.vendor     = p.str("vendor");
            proc.vendorName = p.str("vendor_name");
            proc.name       = p.str("name");
            readFacts(p, proc.facts);
            proc.facts.vendorName.clear();   // the processor's own, read above
            if (const JsonValue *e = p.find("evidence")) readEvidence(*e, proc.evidence);
            proc.ext        = readExt(p);
            out.processors.push_back(std::move(proc));
        }
    if (const JsonValue *bs = root.find("backends"))
        for (const JsonValue &b : bs->items())
            if (!b.str("name").empty())
                out.backends.push_back({b.str("name"), b.str("status"), b.str("reason"),
                                        b.num("duration_s")});
    if (const JsonValue *ds = root.find("devices"))
        for (const JsonValue &d : ds->items()) out.devices.push_back(readDevice(d));
    // `inventory` is not read back: this loader serves --compare, which needs
    // readings, and the GUI reads the file with its own parser.
    if (const JsonValue *l = root.find("log"))
        for (const JsonValue &x : l->items()) out.log.push_back(readLogEntry(x));
}

// Every schema clpeak 3.x wrote starts clpeak/run.  4.0 reads none of
// them -- no import, no converter -- and says which program wrote the file
// rather than only that its version is not this one's.
bool writtenBy3x(const JsonValue &root)
{
    return root.str("schema").rfind("clpeak/run", 0) == 0;
}

std::string refusal3x(const std::string &filename)
{
    return filename + " was written by clpeak 3.x, which this version does not read";
}

bool readFile(const std::string &filename, std::string &text)
{
    std::ifstream f(filename, std::ios::binary);
    if (!f.is_open()) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    text = ss.str();
    return true;
}

} // namespace

bool parseRunJson(const std::string &text, const std::string &name, RunDocument &out,
                  std::string &error, bool &newerMinor)
{
    newerMinor = false;
    std::string why;
    JsonValue   root = jsonParse(text, &why);
    if (!root.isObject())
    {
        error = name + " is not an XpuPeak result file" + (why.empty() ? "" : " (" + why + ")");
        return false;
    }
    if (writtenBy3x(root))
    {
        error = refusal3x(name);
        return false;
    }
    if (root.str("schema") == kPartialSchema)
    {
        error = name + " is the checkpoint of a run that did not finish, not a result; "
                "continue the run with --resume";
        return false;
    }

    // The major is the promise: every minor of it is read, and what a newer
    // one added is passed over.
    const int version = static_cast<int>(root.num("format_version", 0));
    if (version != RESULT_FORMAT_VERSION)
    {
        error = name + " is format_version=" + std::to_string(version) + "; this build expects v" +
                std::to_string(RESULT_FORMAT_VERSION) +
                ". Regenerate the file with this version of XpuPeak.";
        return false;
    }

    readDocument(root, out);
    newerMinor = out.meta.formatMinor > RESULT_FORMAT_MINOR;
    return true;
}

namespace {
std::mutex            g_newerNoteLock;
std::set<std::string> g_newerNoteSaid;
bool                  g_newerNotesSilenced = false;
} // namespace

void silenceNewerFormatNotes()
{
    std::lock_guard<std::mutex> lock(g_newerNoteLock);
    g_newerNotesSilenced = true;
}

bool loadRunJson(const std::string &filename, RunDocument &out)
{
    std::string text;
    if (!readFile(filename, text))
    {
        std::cerr << programName() << ": cannot open result file: " << filename << "\n";
        return false;
    }
    std::string error;
    bool        newer = false;
    if (!parseRunJson(text, filename, out, error, newer))
    {
        std::cerr << programName() << ": " << error << "\n";
        return false;
    }
    // Said once per file: each backend's logger reads a --compare baseline.
    std::lock_guard<std::mutex> lock(g_newerNoteLock);
    if (newer && !g_newerNotesSilenced)
    {
        if (g_newerNoteSaid.insert(filename).second)
            std::cerr << programName() << ": " << filename << " was written by a newer XpuPeak "
                      << "(format " << RESULT_FORMAT_VERSION << "." << out.meta.formatMinor
                      << "); some details aren't shown\n";
    }
    return true;
}

bool logEntryFromJson(const std::string &line, LogEntry &out)
{
    JsonValue v = jsonParse(line);
    if (!v.isObject() || !v.has("message") || !v.has("level")) return false;
    out = readLogEntry(v);
    return true;
}

void softwareFromJson(const JsonValue &v, SoftwareInfo &software)
{
    readSoftware(v, software);
}

void factsFromJson(const JsonValue &v, HardwareFacts &facts)
{
    readFacts(v, facts);
}

bool loadPartialJson(const std::string &filename, RunDocument &out,
                     RunProgress &progress, std::string &error)
{
    std::string text;
    if (!readFile(filename, text))
    {
        error = "cannot open " + filename;
        return false;
    }
    return parsePartialJson(text, filename, out, progress, error);
}

bool parsePartialJson(const std::string &text, const std::string &filename, RunDocument &out,
                      RunProgress &progress, std::string &error, CrashSite *armed,
                      std::vector<ArmedStep> *steps)
{
    std::string why;
    JsonValue   root = jsonParse(text, &why);
    if (root.isObject() && writtenBy3x(root))
    {
        error = refusal3x(filename);
        return false;
    }
    if (!root.isObject() || root.str("schema") != kPartialSchema)
    {
        error = filename + " is not an XpuPeak run checkpoint" +
                (why.empty() ? "" : " (" + why + ")");
        return false;
    }
    const int version = static_cast<int>(root.num("format_version", 0));
    if (version != RESULT_FORMAT_VERSION)
    {
        error = filename + " is format_version=" + std::to_string(version) +
                "; this build reads v" + std::to_string(RESULT_FORMAT_VERSION);
        return false;
    }
    readDocument(root, out);
    out.meta.evidenceKey = root.str("evidence_key");
    progress = RunProgress();
    if (const JsonValue *p = root.find("progress")) readProgress(*p, progress);
    if (const JsonValue *c = root.find("armed_crash"); armed && c && c->isObject())
    {
        armed->backend     = c->str("backend");
        armed->deviceIndex = static_cast<int>(c->num("device_index", -1));
        armed->testId      = c->str("test");
        armed->variant     = c->str("variant");
        armed->reason      = c->str("reason");
    }
    if (const JsonValue *a = root.find("armed_steps"); steps && a)
        for (const JsonValue &x : a->items())
        {
            ArmedStep st;
            st.backend     = x.str("backend");
            st.deviceIndex = static_cast<int>(x.num("device_index", -1));
            st.step        = x.str("step");
            st.ended       = x.str("ended");
            steps->push_back(std::move(st));
        }
    return true;
}
