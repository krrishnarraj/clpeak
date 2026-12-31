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
#include <common/run_workers.h>
#include <common/text.h>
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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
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

// The runtime setup as the setters were last given it, for the workers,
// which take it as --set-* options (runtimeSetupArgs()).  This process hands
// it to the backends too, for a build whose backends run here.
struct RuntimeSetup
{
    std::string onnxLibrary;
    std::string onnxEpLibraries;   // the setter's spec: [!]NAME=PATH per line
    bool        onnxWinml = false;
    std::string onnxWinmlPath;
    std::string litertLibrary;
    std::string litertNpuDir;
    std::string webgpuLibrary;
};
std::mutex   g_setupMutex;
RuntimeSetup g_setup;

// A change of the setup, made between runs: the worker launcher takes it at
// once, so a catalog or a launch never changes the launcher another may be
// starting a worker from.
template <class Change>
void changeSetup(Change &&change)
{
    {
        std::lock_guard<std::mutex> lock(g_setupMutex);
        change(g_setup);
    }
    appWorkersOn();
}

} // namespace

std::vector<std::string> runtimeSetupArgs()
{
    std::lock_guard<std::mutex> lock(g_setupMutex);
    std::vector<std::string> args;
    const auto add = [&args](const char *flag, const std::string &value) {
        args.push_back(flag);
        args.push_back(value);
    };
    if (!g_setup.onnxLibrary.empty())
        add("--set-onnx-library", g_setup.onnxLibrary);
    // One option per library, as the spec's lines are.
    std::stringstream spec(g_setup.onnxEpLibraries);
    for (std::string line; std::getline(spec, line);)
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            add("--set-onnx-ep", line);
    }
    if (g_setup.onnxWinml)
        add("--set-onnx-winml", g_setup.onnxWinmlPath);
    if (!g_setup.litertLibrary.empty())
        add("--set-litert-library", g_setup.litertLibrary);
    if (!g_setup.litertNpuDir.empty())
        add("--set-litert-npu-dir", g_setup.litertNpuDir);
    if (!g_setup.webgpuLibrary.empty())
        add("--set-webgpu-library", g_setup.webgpuLibrary);
    return args;
}

RunHost eventHost(XpuPeakEventCallback onEvent, void *userData)
{
    RunHost host;
    host.makeLogger = [onEvent, userData](bool mirror) -> std::unique_ptr<logger> {
        return std::make_unique<LoggerFfi>(onEvent, userData, mirror);
    };
    host.renderLog = [onEvent, userData](const LogEntry &e) {
        emitLogEntry(onEvent, userData, e);
    };
    host.refuse = [onEvent, userData](const std::string &why) {
        refuseLaunch(onEvent, userData, why);
    };
    return host;
}

const char *xpupeak_version(void)
{
    return XPUPEAK_VERSION_STR;
}

namespace
{

// The status of a runtime the app lets a person choose: its backend's
// (BackendEntry::runtimeStatus) after `builtIn` -- with workers, what the
// last scan's worker loaded, since nothing loads in this process -- or in a
// build without the backend, the same envelope saying so.
char *copyRuntimeStatus(Backend b)
{
    const BackendEntry *entry = nullptr;
    for (const auto &be : backendRegistry())
        if (be.id == b)
            entry = &be;
    const bool built = entry && entry->runtimeStatus;
    if (built && appWorkersOn())
    {
        // The worker's object, `builtIn` first.  Before any scan, nothing
        // loaded and no reason yet.
        std::string fields = xpupeak::workerRuntimeStatus(b);
        if (fields.size() < 2 || fields.front() != '{')
            fields = "{\"available\":false,\"version\":\"\",\"path\":\"\",\"error\":\"\"}";
        const bool empty = fields.find_first_not_of(" \t\r\n", 1) == fields.size() - 1;
        return copyString("{\"builtIn\":true" + std::string(empty ? "" : ",") + fields.substr(1));
    }
    std::ostringstream out;
    JsonWriter w(out, /*compact=*/true);
    w.beginObject();
    w.boolean("builtIn", entry != nullptr);
    if (built)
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

std::mutex  g_scanLogMutex;
std::string g_scanLogPath;

// Every backend's scan, in registry order, written to `path` as it goes: the
// one record of a scan that hangs, since the app shows nothing until the last
// backend has answered.  Debug entries: a file's, never the terminal's.
std::vector<BackendInventory> loggedScan(const std::string &path, InventoryHardware &hw)
{
    RunDocument doc;
    doc.meta.generator   = {RESULT_GENERATOR_NAME, XPUPEAK_VERSION_STR};
    doc.meta.generatedAt = isoTimestampUtc();
    doc.meta.system      = probeSystem();
    RunLog log(doc);
    // The sidecar adds its own `.log`.
    log.openSidecar(xpupeak::withoutEnd(path, ".log"));

    std::string setup;
    for (const std::string &a : runtimeSetupArgs())
        setup += " " + a;
    XPUPEAK_LOG(Debug, "device scan: %s%s",
                xpupeak::workerLauncher() ? "a process per backend" : "in the app's process",
                setup.c_str());

    std::vector<BackendInventory> all;
    for (const auto &be : backendRegistry())
    {
        const std::string name = backendInfo(be.id).name;
        XPUPEAK_LOG(Debug, "device scan: %s started", name.c_str());
        const double from = log.elapsedS();
        // --verbose for the workers alone: here it would outlast the scan, in
        // the runtimes this process keeps loaded.
        std::vector<BackendInventory> one = enumerateBackends(
            [&](Backend b) { return b == be.id; }, {"--verbose"});
        for (BackendInventory &inv : one)
        {
            const std::string found =
                inv.available ? xpupeak::counted(inv.devices.size(), "device")
                              : "unavailable (" + inv.unavailableReason + ")";
            XPUPEAK_LOG(Debug, "device scan: %s ended after %.2f s, %s", name.c_str(),
                        log.elapsedS() - from, found.c_str());
            all.push_back(std::move(inv));
        }
    }
    hw = linkInventory(all);
    XPUPEAK_LOG(Debug, "device scan: finished in %.2f s", log.elapsedS());
    return all;
}

} // namespace

void xpupeak_set_scan_log(const char *path)
{
    std::lock_guard<std::mutex> lock(g_scanLogMutex);
    g_scanLogPath = path ? path : "";
}

char *xpupeak_copy_backend_catalog_json(void)
{
    // Each backend's scan in a worker of its own where there are workers:
    // one runtime that aborts, or clashes with another's, then loses only
    // its own backend, which the catalog lists unavailable with how its
    // scan ended.
    appWorkersOn();
    std::string log;
    {
        std::lock_guard<std::mutex> lock(g_scanLogMutex);
        log = g_scanLogPath;
    }
    // And the hardware the devices are views of, linked as a run links them:
    // the processors a run screen can group its devices by.
    std::vector<BackendInventory> inv;
    InventoryHardware hw;
    if (log.empty())
    {
        inv = enumerateBackends([](Backend) { return true; }, {});
        hw  = linkInventory(inv);
    }
    else
        inv = loggedScan(log, hw);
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

int xpupeak_runs_in_workers(void)
{
    return appWorkersOn() ? 1 : 0;
}

void xpupeak_set_onnx_library(const char *path)
{
    changeSetup([&](RuntimeSetup &s) {
        s.onnxLibrary = path ? path : "";
    });
#ifdef ENABLE_ONNX
    onnxSetLibraryOverride(path ? path : "");
#else
    (void)path;
#endif
}

void xpupeak_set_onnx_ep_libraries(const char *spec)
{
    changeSetup([&](RuntimeSetup &s) {
        s.onnxEpLibraries = spec ? spec : "";
    });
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
    changeSetup([&](RuntimeSetup &s) {
        s.onnxWinml     = enabled != 0;
        s.onnxWinmlPath = path ? path : "";
    });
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
    changeSetup([&](RuntimeSetup &s) {
        s.litertLibrary = path ? path : "";
    });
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
    changeSetup([&](RuntimeSetup &s) {
        s.webgpuLibrary = path ? path : "";
    });
#ifdef ENABLE_WEBGPU
    webgpuSetLibraryOverride(path ? path : "");
#else
    (void)path;
#endif
}

void xpupeak_set_litert_npu_dir(const char *dir)
{
    changeSetup([&](RuntimeSetup &s) {
        s.litertNpuDir = dir ? dir : "";
    });
#ifdef ENABLE_LITERT
    litertSetNpuDirOverride(dir ? dir : "");
#else
    (void)dir;
#endif
}

// Android's alone, where every backend runs in the app's process: no worker
// is told it.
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
    bool expected = false;
    if (!g_running.compare_exchange_strong(expected, true))
    {
        // Its own `done` on its own callback, so the caller's stream ends;
        // the run in flight's goes on untouched.
        emitDone(on_event, user_data, XPUPEAK_RUN_BUSY, false);
        return XPUPEAK_RUN_BUSY;
    }

    // Each belongs to the launch it was aimed at.
    xpupeak::resetCancel();
    xpupeak::setRunPaused(false);

    std::vector<char *> mutableArgv;
    mutableArgv.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; i++)
        mutableArgv.push_back(const_cast<char *>(argv[i]));

    // The run (include/common/run_host.h), as events: a backend's results
    // through its LoggerFfi -- in this process, or in the backend's worker,
    // whose events come back as they were made and go out as they came --
    // and an entry recorded between backends as the same `log` event a
    // logger would have sent.  This process only supervises then: it loads
    // no vendor runtime, and its console is never muted.
    appWorkersOn();
    RunHost host = eventHost(on_event, user_data);
    host.initializing = [on_event, user_data](const std::string &backend) {
        std::ostringstream out;
        JsonWriter w(out, /*compact=*/true);
        w.beginObject();
        w.str("t", "backend_initializing");
        w.str("backend", backend);
        w.endObject();
        ffiEmitJson(on_event, user_data, out.str());
    };
    host.relayEvent = [on_event, user_data](std::string &json) {
        ffiEmitJson(on_event, user_data, json);
    };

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
