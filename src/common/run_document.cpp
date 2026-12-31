// The result model's own code (include/common/run_document.h): its words,
// dims, facts, keys, ids and times, and one run folded into another.  Its JSON
// is written in run_document_writer.cpp and read in run_document_reader.cpp.

#include <common/run_document.h>
#include <common/json.h>
#include <common/options.h>
#include <common/text.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <locale>
#include <random>
#include <sstream>

#include "run_document_internal.h"

// ── Enum <-> string ────────────────────────────────────────────────────────

const char *categoryString(Category c)
{
    switch (c)
    {
    case Category::Compute:  return "compute";
    case Category::Bandwidth:  return "bandwidth";
    case Category::Latency:    return "latency";
    case Category::Ai:         return "ai";
    // Spelled out rather than left empty: the GUI's own sentinel is
    // "unknown", and with an empty tag the two vocabularies would disagree on
    // the one value that most needs to round-trip.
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

namespace {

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

Dims effectiveDims(const Dims &test, const Dims &reading)
{
    Dims out = test;
    for (const DimEntry &e : reading) out.set(e);
    return out;
}

// ── Hardware facts ─────────────────────────────────────────────────────────

bool CpuFacts::empty() const
{
    return isa.empty() && !cores && !threads && !sockets && !coresPerSocket && !threadsAvailable &&
           clusters.empty() &&
           caches.empty() && cpuidVendor.empty() && cpuidFamily < 0 && cpuidModel < 0 &&
           cpuidStepping < 0 && engines.empty() && features.empty();
}

bool HardwareFacts::empty() const
{
    return vendorId.empty() && deviceId.empty() && idScheme.empty() && subsystemVendorId.empty() &&
           subsystemDeviceId.empty() && revisionId.empty() && vendorName.empty() &&
           arch.empty() &&
           memoryKind.empty() && memoryBytesFrom.empty() && !dedicatedMemoryBytes &&
           memoryType.empty() && !memoryBusWidthBits &&
           !computeUnits && computeUnit.empty() && !clockMhz && !memoryBytes && !powerLimitW &&
           integrated < 0 &&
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

} // namespace

std::string quantityText(Quantity q, const std::string &word)
{
    return q == Quantity::Unknown && !word.empty() ? word : std::string(quantityString(q));
}

std::string newRunId()
{
    std::vector<unsigned char> b = randomBytes(16);
    b[6] = static_cast<unsigned char>((b[6] & 0x0f) | 0x40);   // version 4
    b[8] = static_cast<unsigned char>((b[8] & 0x3f) | 0x80);   // RFC 4122 variant
    const std::string h = xpupeak::hexOf(b.data(), b.size());
    return h.substr(0, 8) + "-" + h.substr(8, 4) + "-" + h.substr(12, 4) + "-" + h.substr(16, 4) +
           "-" + h.substr(20);
}

std::string newEvidenceKey()
{
    const std::vector<unsigned char> b = randomBytes(32);
    return xpupeak::hexOf(b.data(), b.size());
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

// ── A device from its description ──────────────────────────────────────────

DeviceResult deviceFromDescription(const std::string &backend, const DeviceDescription &desc)
{
    DeviceResult d;
    d.backend         = backend;
    // Trimmed here, once, rather than in every backend: a driver may pad a
    // name (Intel's OpenCL runtime ends the CPU's with five spaces), and two
    // paddings would be two names of one device.
    d.platform        = xpupeak::trimmed(desc.platform);
    if (d.platform.empty()) d.platform = backend;
    d.name            = xpupeak::trimmed(desc.name);
    d.type            = desc.type;
    d.platformIndex   = desc.platformIndex;
    d.deviceIndex     = desc.index;
    d.properties      = desc.properties;
    d.facts           = desc.facts;
    d.software        = desc.software;
    d.software.driver = xpupeak::trimmed(desc.software.driver);
    d.ext             = extFromJson(desc.ext);
    return d;
}
