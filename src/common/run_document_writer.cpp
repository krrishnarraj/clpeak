// The one JSON writer of a run: the result, its checkpoint, the head and the
// lines of its log, and the parts of them other documents embed.  The model is
// run_document.cpp and the reader run_document_reader.cpp; docs/format-v4.md
// is the format.

#include <common/run_document.h>
#include <common/diagnostics.h>
#include <common/inventory.h>
#include <common/json_writer.h>
#include <common/options.h>
#include <common/path_scrub.h>
#include <version.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "run_document_internal.h"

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
    w.strIf("soc_manufacturer", s.socManufacturer);
    w.strIf("soc_from", s.socFrom);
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
    if (const MemoryInfo &m = s.memory; !m.empty())
    {
        w.beginObjectInline("memory");
        w.strIf("type", m.type);
        if (m.installedBytes) w.uint("installed_bytes", m.installedBytes);
        w.strIf("installed_from", m.installedFrom);
        if (m.speedMts) w.uint("speed_mts", m.speedMts);
        if (m.channels) w.uint("channels", m.channels);
        if (m.modules) w.uint("modules", m.modules);
        if (m.widthBits) w.uint("width_bits", m.widthBits);
        w.endObject();
    }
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
    if (c.coresPerSocket) w.uint("cores_per_socket", c.coresPerSocket);
    if (c.threadsAvailable) w.uint("threads_available", c.threadsAvailable);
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
    w.strIf("id_scheme", f.idScheme);
    w.strIf("subsystem_vendor_id", f.subsystemVendorId);
    w.strIf("subsystem_device_id", f.subsystemDeviceId);
    w.strIf("revision_id", f.revisionId);
    w.strIf("vendor_name", f.vendorName);
    w.strIf("arch", f.arch);
    if (f.integrated >= 0) w.boolean("integrated", f.integrated != 0);
    if (f.computeUnits) w.uint("compute_units", f.computeUnits);
    w.strIf("compute_unit", f.computeUnit);
    if (f.clockMhz) w.uint("clock_mhz", f.clockMhz);
    if (f.memoryBytes) w.uint("memory_bytes", f.memoryBytes);
    w.strIf("memory_kind", f.memoryKind);
    w.strIf("memory_bytes_from", f.memoryBytesFrom);
    if (f.dedicatedMemoryBytes) w.uint("dedicated_memory_bytes", f.dedicatedMemoryBytes);
    w.strIf("memory_type", f.memoryType);
    if (f.memoryBusWidthBits) w.uint("memory_bus_width_bits", f.memoryBusWidthBits);
    if (f.powerLimitW) w.uint("power_limit_w", f.powerLimitW);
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
        w.strIf("kind_from", p.kindFrom);
        w.strIf("name_from", p.nameFrom);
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
        w.strIf("name_from", p.nameFrom);
        w.strIf("name_backend", p.nameBackend);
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
