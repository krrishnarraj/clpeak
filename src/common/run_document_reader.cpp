// The JSON reader of what run_document_writer.cpp writes: a result, a
// checkpoint, and a log's lines.  The model is run_document.cpp, and
// docs/format-v4.md says what a reader accepts.

#include <common/run_document.h>
#include <common/json.h>
#include <common/options.h>
#include <common/system_read.h>
#include <common/text.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <set>

#include "run_document_internal.h"

// ── JSON loader ────────────────────────────────────────────────────────────

namespace {

// Everything below reads what it knows and passes over the rest: a key,
// a value or a dim a newer build wrote is never an error (docs/format-v4.md,
// Compatibility).  Vocabulary values are kept as written.

// What a reader keeps of a quantity word it did not resolve: the word, when
// it is one this build does not know.
std::string unknownQuantityWord(Quantity q, const std::string &word)
{
    return q == Quantity::Unknown && word != quantityString(Quantity::Unknown) ? word : "";
}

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
    if (s.formFactorFrom == "default") s.formFactor.clear();
    if (s.formFactor.empty()) s.formFactorDetail.clear();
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
    s.socManufacturer = v.str("soc_manufacturer");
    s.socFrom = v.str("soc_from");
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
    if (const JsonValue *m = v.find("memory"); m && m->isObject())
    {
        s.memory.type      = m->str("type");
        s.memory.installedBytes = readBytes(*m, "installed_bytes");
        s.memory.installedFrom = m->str("installed_from");
        s.memory.speedMts  = readUint(*m, "speed_mts");
        s.memory.channels  = readUint(*m, "channels");
        s.memory.modules   = readUint(*m, "modules");
        s.memory.widthBits = readUint(*m, "width_bits");
    }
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
    f.idScheme = v.str("id_scheme");
    f.subsystemVendorId = v.str("subsystem_vendor_id");
    f.subsystemDeviceId = v.str("subsystem_device_id");
    f.revisionId   = v.str("revision_id");
    f.vendorName   = v.str("vendor_name");
    f.arch         = v.str("arch");
    f.integrated   = readTri(v, "integrated");
    f.computeUnits = readUint(v, "compute_units");
    f.computeUnit  = v.str("compute_unit");
    f.clockMhz     = readUint(v, "clock_mhz");
    f.memoryBytes  = readBytes(v, "memory_bytes");
    f.memoryKind = v.str("memory_kind");
    f.memoryBytesFrom = v.str("memory_bytes_from");
    f.dedicatedMemoryBytes = readBytes(v, "dedicated_memory_bytes");
    f.memoryType = v.str("memory_type");
    f.memoryBusWidthBits = readUint(v, "memory_bus_width_bits");
    f.powerLimitW  = readUint(v, "power_limit_w");

    CpuFacts &c = f.cpu;
    c.isa     = v.str("isa");
    c.cores   = readUint(v, "cores");
    c.threads = readUint(v, "threads");
    c.coresPerSocket = readUint(v, "cores_per_socket");
    c.threadsAvailable = readUint(v, "threads_available");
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
            pkg.kindFrom = p.str("kind_from");
            pkg.nameFrom = p.str("name_from");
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
            proc.nameFrom = p.str("name_from");
            proc.nameBackend = p.str("name_backend");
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
    return xpupeak::startsWith(root.str("schema"), "clpeak/run");
}

std::string refusal3x(const std::string &filename)
{
    return filename + " was written by clpeak 3.x, which this version does not read";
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
    if (!root.has("format_version"))
    {
        error = name + " is not an XpuPeak result file";   // another program's JSON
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
    if (!xpupeak::readFile(filename, text))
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
    if (!xpupeak::readFile(filename, text))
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
