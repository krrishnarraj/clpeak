#include "xpupeak_ffi.h"
#include "launch.h"
#include "logger_ffi.h"

#include <common/backend_registry.h>
#include <common/common.h>
#include <common/inventory.h>
#include <common/json_writer.h>
#include <common/options.h>
#include <common/host_info.h>
#include <common/screen_hold.h>
#include <common/run_document.h>
#include <common/run_host.h>
#include <common/run_log.h>
#include <version.h>

// The setters of the three runtimes the app lets a person choose.
#ifdef ENABLE_ONNX
#include <onnx/onnx_backend.h>  // onnxSetLibraryOverride, onnxSetEpLibraries, onnxSetWinml
#endif
#ifdef ENABLE_LITERT
#include <litert/litert_backend.h>  // litertSetLibraryOverride, litertSetNpuDirOverride, ...
#endif
#ifdef ENABLE_WEBGPU
#include <webgpu/webgpu_backend.h>  // webgpuSetLibraryOverride
#endif

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace
{

char *copyString(const std::string &value)
{
    char *out = static_cast<char *>(std::malloc(value.size() + 1));
    if (!out)
        return nullptr;
    std::memcpy(out, value.c_str(), value.size() + 1);
    return out;
}

// A log entry recorded outside any backend's logger (the RunLog's fallback):
// forwarded as the same `log` event a logger would have sent.
void emitLogEntry(XpuPeakEventCallback cb, void *userData, const LogEntry &entry)
{
    LogEvent e;
    e.kind        = LogEvent::Kind::Log;
    e.backend     = entry.backend;
    e.device      = entry.device;
    e.deviceIndex = entry.deviceIndex;
    e.log         = entry;
    ffiEmitJson(cb, userData, ffiEventToJson(e));
}

// Why a launch cannot start (an argv that does not parse, a --resume that
// cannot continue, a --devices processor id that names nothing), as the
// `log` event any error is: through a RunLog of its own, since the run's is
// made only once the run starts.
void refuseLaunch(XpuPeakEventCallback cb, void *userData, const std::string &why)
{
    RunDocument doc;
    RunLog runLog(doc);
    runLog.setFallbackRenderer([&](const LogEntry &e) { emitLogEntry(cb, userData, e); });
    xpupeak::logMessage(xpupeak::LogLevel::Error, "", why);
}

// `durationS` is the saved document's `duration_s`, negative when there is
// none: for a resumed run only the native side knows the parts' time.
void emitDone(XpuPeakEventCallback cb, void *userData, int status, bool cancelled,
              double durationS = -1.0)
{
    std::string json = "{\"t\":\"done\",\"status\":" + std::to_string(status) +
                       ",\"cancelled\":" + (cancelled ? "true" : "false");
    if (durationS >= 0.0) json += ",\"duration_s\":" + JsonWriter::fmtNum(durationS);
    ffiEmitJson(cb, userData, json + "}");
}

// One launch at a time — the run loop and the cancel flag are process-global.
std::atomic<bool> g_running{false};

} // namespace

const char *xpupeak_version(void)
{
    return XPUPEAK_VERSION_STR;
}

namespace
{

// The status of a runtime the app lets a person choose: its backend's
// (BackendEntry::runtimeStatus) after `builtIn`, or in a build without the
// backend, the same envelope saying so.
char *copyRuntimeStatus(Backend b)
{
    const BackendEntry *entry = nullptr;
    for (const auto &be : backendRegistry())
        if (be.id == b)
            entry = &be;
    std::ostringstream out;
    JsonWriter w(out, /*compact=*/true);
    w.beginObject();
    w.boolean("builtIn", entry != nullptr);
    if (entry && entry->runtimeStatus)
        entry->runtimeStatus(w);
    else
    {
        w.boolean("available", false);
        w.str("version", "");
        w.str("path", "");
        w.str("error", std::string(backendInfo(b).name) + " backend not built in");
    }
    w.endObject();
    return copyString(out.str());
}

} // namespace

char *xpupeak_copy_backend_catalog_json(void)
{
    std::vector<BackendInventory> inv = enumerateBackends([](Backend) { return true; });
    // The hardware the devices are views of, linked as a run links them:
    // the processors a run screen can group its devices by.
    const InventoryHardware hw = linkInventory(inv);
    return copyString(inventoryToJson(inv, &hw));
}

void xpupeak_free_string(char *s)
{
    std::free(s);
}

char *xpupeak_copy_onnx_status_json(void)
{
    return copyRuntimeStatus(Backend::Onnx);
}

void xpupeak_set_onnx_library(const char *path)
{
#ifdef ENABLE_ONNX
    onnxSetLibraryOverride(path ? path : "");
#else
    (void)path;
#endif
}

void xpupeak_set_onnx_ep_libraries(const char *spec)
{
#ifdef ENABLE_ONNX
    std::vector<OnnxEpLibrary> libs;
    std::string text = spec ? spec : "";
    size_t pos = 0;
    while (pos <= text.size())
    {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        OnnxEpLibrary lib;
        if (line[0] == '!')
        {
            lib.named = false;
            line.erase(0, 1);
        }
        const size_t eq = line.find('=');
        // A malformed line is dropped rather than registered under a wrong
        // name; the GUI validates before it gets here.
        if (eq == std::string::npos || eq == 0 || eq + 1 == line.size())
            continue;
        lib.name = line.substr(0, eq);
        lib.path = line.substr(eq + 1);
        libs.push_back(std::move(lib));
    }
    onnxSetEpLibraries(std::move(libs));
#else
    (void)spec;
#endif
}

void xpupeak_set_onnx_winml(int enabled, const char *path)
{
#ifdef ENABLE_ONNX
    onnxSetWinml(enabled != 0, path ? path : "");
#else
    (void)enabled;
    (void)path;
#endif
}

char *xpupeak_copy_litert_status_json(void)
{
    return copyRuntimeStatus(Backend::Litert);
}

void xpupeak_set_litert_library(const char *path)
{
#ifdef ENABLE_LITERT
    litertSetLibraryOverride(path ? path : "");
#else
    (void)path;
#endif
}

char *xpupeak_copy_webgpu_status_json(void)
{
    return copyRuntimeStatus(Backend::WebGPU);
}

void xpupeak_set_webgpu_library(const char *path)
{
#ifdef ENABLE_WEBGPU
    webgpuSetLibraryOverride(path ? path : "");
#else
    (void)path;
#endif
}

void xpupeak_set_litert_npu_dir(const char *dir)
{
#ifdef ENABLE_LITERT
    litertSetNpuDirOverride(dir ? dir : "");
#else
    (void)dir;
#endif
}

void xpupeak_set_litert_npu_stage_dir(const char *dir)
{
#ifdef ENABLE_LITERT
    litertSetNpuStageDir(dir ? dir : "");
#else
    (void)dir;
#endif
}

void xpupeak_request_cancel(void)
{
    xpupeak::requestCancel();
}

void xpupeak_set_on_screen(int on_screen)
{
    xpupeak::setHostOnScreen(on_screen != 0);
}

void xpupeak_set_paused(int paused)
{
    xpupeak::setRunPaused(paused != 0);
}

void xpupeak_set_host_facts(const char *json)
{
    setHostFacts(json ? json : "");
}

int xpupeak_launch(int argc, const char **argv,
                   XpuPeakEventCallback on_event, void *user_data)
{
    return xpuPeakLaunch(argc, argv, on_event, user_data, /*resetControls=*/true);
}

int xpuPeakLaunch(int argc, const char **argv, XpuPeakEventCallback on_event,
                  void *user_data, bool resetControls)
{
    bool expected = false;
    if (!g_running.compare_exchange_strong(expected, true))
        return XPUPEAK_RUN_BUSY;  // no done event: the in-flight run owns the stream

    if (resetControls)
    {
        xpupeak::resetCancel();
        xpupeak::setRunPaused(false);
    }

    std::vector<char *> mutableArgv;
    mutableArgv.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; i++)
        mutableArgv.push_back(const_cast<char *>(argv[i]));

    // The run (include/common/run_host.h), as events: a backend's results
    // through its LoggerFfi, an entry recorded between backends as the same
    // `log` event a logger would have sent.
    RunHost host;
    host.makeLogger = [&](bool mirror) -> std::unique_ptr<logger> {
        return std::make_unique<LoggerFfi>(on_event, user_data, mirror);
    };
    host.renderLog = [&](const LogEntry &e) { emitLogEntry(on_event, user_data, e); };
    host.refuse = [&](const std::string &why) { refuseLaunch(on_event, user_data, why); };

    CliOptions opts;
    std::string parseError;
    std::optional<int> status;
    RunDocument doc;
    if (!parseCliOptionsNoExit(argc, mutableArgv.data(), opts, parseError))
        host.refuse(parseError);
    else
        status = runBenchmarks(host, opts, argc, mutableArgv.data(), doc);

    // A run that started ends `cancelled` when a cancel cut it short; its
    // partial results are saved (-o) all the same.
    const bool cancelled = status && doc.meta.cancelled;
    const int result = !status ? XPUPEAK_RUN_BAD_ARGS
                       : cancelled ? XPUPEAK_RUN_CANCELLED
                                   : *status;
    emitDone(on_event, user_data, result, cancelled,
             status ? doc.meta.durationS : -1.0);
    g_running.store(false);
    return result;
}
