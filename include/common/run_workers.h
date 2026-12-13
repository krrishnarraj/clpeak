#ifndef XPUPEAK_RUN_WORKERS_H
#define XPUPEAK_RUN_WORKERS_H

#include <functional>
#include <string>
#include <vector>

#include <common/benchmark_enums.h>
#include <common/inventory.h>
#include <common/options.h>
#include <common/run_document.h>
#include <common/run_host.h>

// ── One process per backend ────────────────────────────────────────────────
//
// Two vendor runtimes in one process can break each other: Debian's ROCm
// comgr and Mesa Rusticl's libclang-cpp both register clang's options in one
// shared libLLVM, and whichever loads second aborts the process.  So on
// desktop each backend finds its devices, and runs, in a process of its own,
// a worker, and the process that drives them -- the supervisor,
// enumerateBackends() and runBenchmarks() (run_host.h) -- calls into no
// vendor runtime: it maps the libraries the binary links at load time, and
// that is all.
//
// A worker is started by the launcher a host has set, and only when one is
// set: the CLI sets itself unless --in-process; the desktop app's bridge
// sets its worker host, `xpupeak-engine` (src/ffi/engine.cpp).  Android and
// iOS never start one -- an app there is one process -- and their builds
// hold none of this but the setter and the getters.
//
// Its argv, after the launcher's own words:
//
//   --worker list <backend flag> --channel <n> -- <the run's options>
//   --worker run <backend flag> --program <name> [--mirror]
//            [--devices-resolved <backend:index,...>] --channel <n> -- <the run's options>
//
// The run's options are parsed as the run parsed them.  A `list` worker
// reads the runtimes' options (configureBackends()) and --verbose; a `run`
// worker all of them, less what the supervisor keeps -- the output file and
// the save, --resume, --list-devices, --summary -- and with what it settled:
// `--program` the name messages give the program, `--mirror` the readings
// on the log (--verbose with -o), `--devices-resolved` the devices
// `--devices gpu0` stood for.  `--channel` names where the worker writes:
// fd 3 on POSIX, an inherited pipe handle's value on Windows.  It writes
// frames, each `<kind> <length>\n` and that many bytes, whole:
//
//   L  a diagnostic recorded in the worker (logEntryToJson): a `list`
//      worker's is handed to the supervisor's sink as if recorded there; a
//      `run` worker's, scoped by its logger and shown by it already, goes
//      onto the run's log and sidecar (RunLog::relayed)
//   I  the backend's inventory, raw identity included: never written to a
//      file, and linked by the supervisor under its own key
//   R  the backend's runtime status (BackendEntry::runtimeStatus), after the
//      scan, for a backend that loads a runtime of its own
//   A  a Benchmark admitted, {"backend", "device_index", "benchmark"}: where
//      the worker is, should it die before the next `P`
//   B  a risky step begun outside every Benchmark (Peak::riskyStep),
//      {"backend", "device_index", "step", "skipped"}: where the worker is,
//      should it die before the step's `C` or the next `A`
//   C  that step over, `{}`
//   P  the backend's document so far and its progress, in checkpoint form
//      (partialRunToJson), wherever its checkpoint would have written, and
//      once more, whole, when the backend is done; the supervisor's
//      checkpoint writes the run with it (RunCheckpoint::relayed)
//   D  done: {"status", "finished"} -- runAll()'s status, and whether it
//      ran to its end rather than being cancelled
//   E  an event of the host's own (sendWorkerEvent()), which the supervisor
//      hands to its RunHost::relayEvent in order with the rest: the app's
//      event JSON, its worker's logger being the app's event logger.  A CLI
//      worker sends none -- its text goes straight to the stdout it shares
//
// and reads its stdin: a `run` worker first its seed, `S <length>\n` and a
// checkpoint document (partialRunToJson) -- the run's evidence key, so the
// tokens of every worker's devices link as one run's; the backend's progress
// and devices so far, which it skips and holds as a resumed run does; an
// armed crash, `armed_crash`, which it records instead of running; and the
// risky steps the workers before it died at, `armed_steps` ({"backend",
// "device_index", "step", "ended"}), which it passes over -- then control
// lines: `cancel`, `pause`, `resume`.  End of file is a cancel,
// which is how a supervisor that dies takes its workers with it.  A worker
// that ends without `D` crashed, or was ended; how it ended only names it.

namespace xpupeak {

// How a worker is started: the executable, and the argv words before the
// worker's own, argv[0] first.  On Windows `path` is UTF-8 and the argv
// words are in the ANSI code page, the one main()'s argv is in -- or in
// UTF-8 with `utf8Argv`, the app's, whose host reads its argv as UTF-8.
struct WorkerLauncher
{
    std::string              path;
    std::vector<std::string> head;
    bool                     utf8Argv = false;
};

// Before anything enumerates, and again only between runs: a worker's argv
// is read from it as the worker starts.  A no-op on Android and iOS.
void setWorkerLauncher(WorkerLauncher launcher);
// The launcher, or nullptr: every backend in this process.
const WorkerLauncher *workerLauncher();
// Whether this build starts workers at all: desktop (Linux, Windows, macOS).
bool workersInThisBuild();

// This executable as the launcher of its own workers, named `argv0` in
// theirs so their messages name the program as this one's do.  False where
// it cannot find itself, or on a platform without workers.
bool selfWorkerLauncher(const char *argv0, WorkerLauncher &out);

// argv is a worker's: its argv[1] is `--worker`.  Before anything parses
// the options: the head is not one.
bool isWorkerArgv(int argc, char **argv);

// What a `run` worker's backend reports through, from the worker's
// options: the host's RunHost, whose makeLogger and renderLog it uses -- the
// CLI's text straight to the stdout the worker inherited.
using WorkerHostFor = std::function<RunHost(const CliOptions &opts)>;

// The worker's whole life.  Ends the process itself once it has sent `D`,
// without static destructors (vendor runtimes crash tearing down); returns
// only a usage error's exit status.
int runWorker(int argc, char **argv, const WorkerHostFor &hostFor);

// In a worker, an event of its host's own as an `E` frame, from any thread:
// what the app's worker sends each event its logger makes.  False outside
// a worker, and once the supervisor has gone.
bool sendWorkerEvent(const std::string &json);

// Backend `b`'s inventory, from a `list` worker given `args`: the run's
// options without the program's name.  A worker that ends without its
// listing leaves `b` unavailable, saying how it ended ("the device scan
// crashed (signal 6, SIGABRT)").  Needs a launcher.
BackendInventory listInWorker(Backend b, const std::vector<std::string> &args);

// What the last `list` worker of `b` said of the runtime it loaded, as a
// JSON object -- BackendEntry::runtimeStatus's fields -- or "" when none has.
std::string workerRuntimeStatus(Backend b);

// Backend `b` run by a `run` worker given `args` (the run's options, less the
// program's name) and what `opts` settled, inside runBenchmarks(): its
// diagnostics onto the run's RunLog, its writes into the run's checkpoint,
// its events to `host`'s relayEvent, its document folded into `doc` as it
// ends, the run's cancel and pause passed on while it runs.  A worker that
// ends without `D` keeps what its
// last `P` held, says on the log how it ended and where, and counts 1 in the
// status.  If it died in a Benchmark (an `A` its progress does not show
// finished), another is started with that crash armed: it records the
// Benchmark as crashed in its place (Peak::admit) and goes on past it.  If
// it died outside every Benchmark in a risky step (a `B` with no `C`) --
// a probe as a device opens -- another is started with that step added to
// the ones armed before: it passes over each (Peak::riskyStep), and the
// backend records what the step would have told it as refused.  Either at
// most a few times per backend all told, never once the run is cancelled,
// and not when it dies where the one before died or at a step it was armed
// to pass over.  Dying anywhere else -- bringing a runtime or a device up --
// stops the backend.  Needs a launcher.
int runInWorker(const RunHost &host, Backend b, const std::vector<std::string> &args,
                const CliOptions &opts, RunDocument &doc);

} // namespace xpupeak

#endif // XPUPEAK_RUN_WORKERS_H
