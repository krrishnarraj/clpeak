#ifndef XPUPEAK_RUN_HOST_H
#define XPUPEAK_RUN_HOST_H

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <common/benchmark_enums.h>
#include <common/inventory.h>
#include <common/options.h>
#include <common/run_document.h>

class logger;
struct ResumePlan;

// ── The run, as both hosts drive it ────────────────────────────────────────
//
// The CLI (src/cli/main.cpp) and the GUI bridge (src/ffi/xpupeak_ffi.cpp)
// run benchmarks through runBenchmarks(), and differ only in what they hand
// it: where a backend's results go, how a diagnostic recorded between
// backends is shown, and where a run that cannot start says why.

struct RunHost
{
    // A logger for one backend: the channel its results go out on (the
    // CLI's text, the app's events).  `mirror` is --verbose with -o: the
    // readings go onto the document's log too.
    std::function<std::unique_ptr<logger>(bool mirror)> makeLogger;
    // How an entry recorded while no backend's logger is open is shown
    // (RunLog::setFallbackRenderer).
    std::function<void(const LogEntry &)> renderLog;
    // Why the run cannot start, a line for the person: a --resume that
    // cannot continue, a --devices processor id that names nothing.
    std::function<void(const std::string &)> refuse;
    // Optional: the host's own step once the options are settled and before
    // the run starts, given the plan when it is resumed -- the CLI's
    // "Resuming" line and its --compare baseline.  False ends the run
    // there, unstarted, having said why.
    std::function<bool(const ResumePlan *resumed)> ready;
    // Before each scan and run attempt, including worker restarts. A backend may spend
    // time probing its runtime before it opens a logger scope.
    std::function<void(const std::string &)> initializing;
    // Optional: an event a backend's `run` worker sent of its host's own
    // (an `E` frame, include/common/run_workers.h), in the order it sent it
    // -- the app's, whose worker's logger is its event logger.
    std::function<void(std::string &event)> relayEvent;
};

// The run `opts` asks for, from --resume to the save: the run's own options
// for a resumed run (include/common/run_resume.h), the runtimes' options
// (configureBackends()), `--devices` processor ids resolved, the document's
// meta stamped, its RunLog, checkpoint and sidecar, every enabled backend in
// registry order with the machine held awake (keep_awake.h) and paused while
// too hot (thermal.h) -- each in a `run` worker of its own when a worker
// launcher is set (include/common/run_workers.h), else here -- then the
// devices linked to their processors and, with -o, the document saved.  A cancellation (xpupeak::requestCancel())
// skips the backends left and marks the document `cancelled`, whose
// checkpoint then stays for --resume.
//
// `opts` ends as the options the run ran with, and `doc` as the run saved.
// Empty when the run did not start (refuse or ready has said why); else the
// backends' statuses OR'd, with 1 for a document that failed to save.
std::optional<int> runBenchmarks(const RunHost &host, CliOptions &opts, int argc,
                                 char **argv, RunDocument &doc);

// Backend `b` run in this process: its Peak, reporting through the host's
// logger (`mirror`: --verbose with -o, as makeLogger takes it), runAll(),
// then `finished` given the logger's document while the backend still lives,
// and this process's Core ML compile cache purged.  runBenchmarks() runs each
// backend so when no worker launcher is set, and a `run` worker its one
// (include/common/run_workers.h).  runAll()'s status.
int runBackendHere(const RunHost &host, Backend b, const CliOptions &opts, bool mirror,
                   const std::function<void(const RunDocument &)> &finished);

// Every backend's runtime options (BackendEntry::configure), before anything
// enumerates: enumerating is what loads a runtime.
void configureBackends(const CliOptions &opts);

// The inventory of every backend `on` says, in registry order, each
// enumerated with vendor stderr muted (a listing's table is on stdout).
// With a worker launcher set, each in a `list` worker of its own
// (include/common/run_workers.h), which parses `args` -- the run's options
// as its argv gave them, less the program's name -- for the runtimes'
// options and --verbose; without one, here, after configureBackends().
std::vector<BackendInventory> enumerateBackends(
    const std::function<bool(Backend)> &on, const std::vector<std::string> &args,
    const std::function<void(const std::string &)> &initializing = {});

#endif // XPUPEAK_RUN_HOST_H
