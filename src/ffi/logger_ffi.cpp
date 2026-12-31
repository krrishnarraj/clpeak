#include "logger_ffi.h"

#include <common/common.h>
#include <common/json_writer.h>
#include <common/run_document.h>

#include <cstdlib>
#include <cstring>
#include <sstream>

namespace
{

const char *kindTag(LogEvent::Kind k)
{
    switch (k)
    {
    case LogEvent::Kind::BackendBegin:   return "backend_begin";
    case LogEvent::Kind::DeviceBegin:    return "device";
    case LogEvent::Kind::TestBegin:      return "test_begin";
    case LogEvent::Kind::Metric:         return "metric";
    case LogEvent::Kind::TestSkippedAll: return "test_skipped";
    case LogEvent::Kind::TestEnd:        return "test_end";
    case LogEvent::Kind::DeviceEnd:      return "device_end";
    case LogEvent::Kind::BackendEnd:     return "backend_end";
    case LogEvent::Kind::Log:            return "log";
    }
    return "unknown";
}

// The resolved test header, identical on test_begin and test_skipped: the GUI
// builds its test node from either, and both must describe the same thing.
void writeTestHeader(JsonWriter &w, const LogEvent &e)
{
    w.str("test",    e.testId);
    w.str("title",   e.testTitle);
    w.str("variant", e.testVariant);
    w.str("axis",    e.testAxis);
    w.str("category",  categoryString(e.category));
    w.str("shape",     shapeString(e.shape));
    w.str("direction", directionString(e.direction));
    w.str("quantity",  quantityString(e.quantity));
    w.str("unit",      e.unit);
    w.str("desc", e.testDescription);
    // The family and coordinates the document records (docs/format-v4.md).
    w.strIf("benchmark", e.testBenchmark);
    if (e.testRevision > 1) w.integer("revision", e.testRevision);
    if (!e.testDims.empty()) w.raw("dims", dimsToJson(e.testDims));
}

} // namespace

std::string ffiEventToJson(const LogEvent &e)
{
    std::ostringstream ss;
    JsonWriter w(ss, /*compact=*/true);
    w.beginObject();
    w.str("t", kindTag(e.kind));

    // Scope context — present on every scoped event.
    w.str("backend",  e.backend);
    w.str("platform", e.platform);
    w.str("device",   e.device);
    // Scope, not a DeviceBegin detail: a device name is not unique (MoltenVK
    // exposes one GPU twice), so every event has to say which one it is on.
    w.integer("device_index", e.deviceIndex);

    switch (e.kind)
    {
    case LogEvent::Kind::DeviceBegin:
        w.str("type", deviceTypeString(e.type));
        w.integer("platform_index", e.platformIndex);
        w.beginArray("props");
        for (const auto &p : e.props)
        {
            w.beginObject();
            w.str("k", p.key);
            w.str("v", p.value);
            w.endObject();
        }
        w.endArray();
        // The device as the document will record it, so a live device card
        // is the saved one: its own facts and its software path, in the
        // document's shapes (docs/format-v4.md, Device).
        if (!e.software.empty()) w.raw("software", softwareToJson(e.software));
        if (!e.facts.empty())    w.raw("facts", factsToJson(e.facts));
        break;

    case LogEvent::Kind::TestBegin:
        writeTestHeader(w, e);
        // A reopened test already has a node on the consumer's side; saying so
        // keeps it from being rebuilt and losing the readings already in it.
        w.boolean("reopened", e.reopened);
        break;

    case LogEvent::Kind::Metric:
        // Enough to find the open test's node, and no more: its header
        // arrived on test_begin and does not change per reading.
        w.str("test",    e.testId);
        w.str("variant", e.testVariant);
        w.str("metric",  e.metric.id);
        w.str("label",   e.metric.label);
        if (e.metric.status == ResultStatus::Ok)
        {
            w.num("value", e.metric.value);
        }
        else
        {
            w.str("status", statusString(e.metric.status));
            w.str("reason", e.metric.reason);
        }
        // Unit fields ride along only when this reading overrides its test's,
        // which is what lets one test carry both FLOPS and OPS readings.
        if (e.metric.hasUnit)
        {
            w.str("unit",     e.metric.unit);
            w.str("quantity", quantityString(e.metric.quantity));
        }
        if (e.metric.direction != Direction::FromUnit)
            w.str("direction", directionString(e.metric.direction));
        w.str("minfo", e.metric.description);
        if (!e.metric.dims.empty()) w.raw("dims", dimsToJson(e.metric.dims));
        break;

    case LogEvent::Kind::TestSkippedAll:
        writeTestHeader(w, e);
        w.beginArray("metrics");
        for (const std::string &name : e.metricNames) w.rawString(name);
        w.endArray();
        w.str("status", statusString(e.status));
        w.str("reason", e.reason);
        break;

    case LogEvent::Kind::Log:
        // The entry as the document records it (run_document.h LogEntry):
        // the consumer appends it to its own `log` and, when the run ends,
        // reads the same line back from the file.
        w.str("level",  xpupeak::logLevelString(e.log.level));
        w.str("source", e.log.source);
        w.num("elapsed_s", e.log.elapsedS);
        w.str("test",    e.testId);
        w.str("variant", e.testVariant);
        w.str("message", e.log.message);
        break;

    default:
        break;  // begin/end markers carry only the context
    }

    w.endObject();
    return ss.str();
}

void ffiEmitJson(XpuPeakEventCallback cb, void *userData, const std::string &json)
{
    if (!cb)
        return;
    char *out = static_cast<char *>(std::malloc(json.size() + 1));
    if (!out)
        return;
    std::memcpy(out, json.c_str(), json.size() + 1);
    cb(userData, out);  // ownership transfers to the callee
}

void LoggerFfi::onEvent(const LogEvent &e)
{
    ffiEmitJson(onEventCb, userData, ffiEventToJson(e));
}
