#ifndef XPUPEAK_RUN_CHECKPOINT_H
#define XPUPEAK_RUN_CHECKPOINT_H

#include <chrono>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include <common/benchmark_enums.h>
#include <common/run_document.h>

// ── The run's checkpoint ───────────────────────────────────────────────────
//
// A phone ends an app it has frozen off screen once it wants the memory, a
// user swipes it away, a driver crashes the process -- and a run can take
// most of an hour.  So with -o the finished part of the run is kept on disk
// as it goes: `<output>.partial.json` (`.json` swapped for `.partial.json`),
// a v4 document of every Benchmark finished so far with schema
// "xpupeak/run-partial", no log (the sidecar keeps that, run_log.h), and the
// run's progress: the backends finished, and per device the whole device or
// the Benchmarks finished on it.
//
// It is rewritten whole, through a temporary file and a rename so that a
// death mid-write leaves the one before, at each boundary that adds to it: a
// Benchmark finishing (Peak::admit's guard), a device or a backend closing
// (the logger's scopes), and the run about to wait at a boundary between
// readings -- a hold or a thermal pause, during which a phone may end the
// app.  Nothing is being timed at those moments.  It is
// removed with the sidecar once the document is saved, so one left behind is
// a run that did not finish, and `--resume <output>` continues it
// (run_resume.h) -- except that a cancelled run keeps it beside the document
// it saved, which can then be continued the same way.
//
// One per run, owned by the host beside its RunLog and current() while it
// lives.  Called on the run's thread only.
//
// A backend run in a worker process of its own (include/common/run_workers.h)
// has one there too, which writes no file: it relays each write and each
// Benchmark admitted to the supervisor, whose checkpoint takes the worker's
// part into its own file (relayed()).
class RunCheckpoint
{
public:
    // `doc` is the host's document: the backends already folded in.
    explicit RunCheckpoint(RunDocument &doc);
    ~RunCheckpoint();

    RunCheckpoint(const RunCheckpoint &) = delete;
    RunCheckpoint &operator=(const RunCheckpoint &) = delete;

    // The run's checkpoint, or nullptr outside a run.
    static RunCheckpoint *current();

    // `run.xpupeak.json` -> `run.xpupeak.partial.json`; a name without `.json`
    // gets `.partial.json` appended.
    static std::string pathFor(const std::string &outputFile);

    // Start keeping the checkpoint of `outputFile`.
    void open(const std::string &outputFile);

    // Stop; remove the file once the document it stood in for is saved.
    void close(bool remove);

    // A resumed run: what the parts before it finished, and how long they ran.
    void seed(const RunProgress &progress, double priorRunningS);

    // A resumed run: this part's `resumed` record -- when it started, and why
    // the part before ended -- which every rewrite carries as far as it goes,
    // so a part that is ended in turn is still one of the run's parts.
    // `before` is what the parts before left.
    void beginPart(const ResumeRecord &part, const RunDocument &before);

    // This part's record as of `doc`: with `from`, the first test in run
    // order that the parts before did not have, and where --skip-crashed
    // recorded its row.
    ResumeRecord partRecord(const RunDocument &doc) const;

    // Seconds spent running: the parts before this one, and this one so far.
    double runningS() const;

    // The run starts `backend`, as the document names it, and is done with
    // it: its time (BackendOutcome::durationS) goes onto the host's document
    // at the end, and as far as it goes into every write between.
    void beginBackend(const std::string &backend);
    void endBackend();

    const RunProgress &progress() const { return prog; }

    // The run's key for linking evidence (RunMeta::evidenceKey): what the
    // logger makes a device's tokens under as it opens.
    const std::string &evidenceKey() const { return doc.meta.evidenceKey; }

    // ---- What finished ---------------------------------------------------
    // `live` is the document of the backend in flight -- its logger's --
    // which the host folds into its own only once the backend is done.
    void benchmarkFinished(const std::string &backend, int deviceIndex, Benchmark b,
                           const RunDocument &live);
    void deviceFinished(const std::string &backend, int deviceIndex,
                        const RunDocument &live);
    void backendFinished(const std::string &backend, const RunDocument &live);

    // The run is about to wait at a boundary between readings on this
    // device: save what it has, the tests of the Benchmark in flight among
    // it, as held (RunProgress::Device::held).  If the app is ended while it
    // waits, a resumed run still measures that Benchmark again from its
    // start -- a runner cannot begin part-way -- but keeps the readings the
    // held tests had, and takes from its own only the ones they lack
    // (RunDocument::append).
    void held(const std::string &backend, int deviceIndex, const RunDocument &live);

    // ---- A backend in a worker process ------------------------------------
    // The worker's side: every write goes to `write` instead of a file -- the
    // backend's document so far and the progress, which the worker was
    // seeded with and adds to -- and each Benchmark Peak::admit() lets run
    // to `admitted`, so that a supervisor whose worker dies knows where.
    // And each step outside every Benchmark that may end the process
    // (Peak::riskyStep) to `stepBegun` as it starts and `stepEnded` once it
    // is over, so that one whose worker dies there knows that too.
    struct Relay {
        std::function<void(const RunDocument &live, const RunProgress &progress)> write;
        std::function<void(const std::string &backend, int deviceIndex, Benchmark b)> admitted;
        std::function<void(const std::string &backend, int deviceIndex, const std::string &step,
                           const std::string &skipped)> stepBegun;
        std::function<void()> stepEnded;
    };
    void relayTo(Relay relay);
    void benchmarkAdmitted(const std::string &backend, int deviceIndex, Benchmark b);
    void stepBegun(const std::string &backend, int deviceIndex, const std::string &step,
                   const std::string &skipped);
    void stepEnded();

    // The steps the workers before this one died at, from its seed: each is
    // passed over in its place (Peak::riskyStep).  The step armed for this
    // place, or nullptr.
    void armSteps(std::vector<ArmedStep> steps) { armedSteps = std::move(steps); }
    const ArmedStep *armedStep(const std::string &backend, int deviceIndex,
                               const std::string &step) const;

    // The supervisor's side: what the worker running `backend` relayed --
    // its progress, which replaces this run's for that backend, and its
    // document so far -- written as this process would have written it.
    void relayed(const std::string &backend, const RunProgress &part, const RunDocument &live);

    // ---- --skip-crashed ----------------------------------------------------
    // The part before died in a Benchmark: the first one a resumed run is
    // admitted to is where, so it is recorded instead of run (Peak::admit).
    using Crash = CrashSite;
    void armCrashSkip(Crash crash);
    // True once, for the first Benchmark asked after armCrashSkip().
    bool takeCrashSkip();
    const Crash &crash() const { return crashInfo; }

    // Where the skipped Benchmark's row was recorded, for `resumed[].skipped`.
    void noteCrashRecorded(const RunPlace &where) { crashPlace = where; }
    const RunPlace &crashRecorded() const { return crashPlace; }

private:
    void write(const RunDocument &live);

    // Every test the document has for this device, the ones in `live`
    // included: those of finished Benchmarks once one finishes.
    void finishTests(const std::string &backend, int deviceIndex, const RunDocument &live);

    RunDocument &doc;
    std::string  path;
    RunProgress  prog;
    double       priorS = 0.0;
    std::chrono::steady_clock::time_point start;
    std::string  backendOpen;          // between beginBackend() and endBackend()
    std::chrono::steady_clock::time_point backendStart;
    bool         warned = false;       // a failed write said so once

    Relay        relay;
    std::vector<ArmedStep> armedSteps;

    bool         armed = false;
    Crash        crashInfo;
    RunPlace     crashPlace;

    bool                  inPart = false;
    ResumeRecord          partStart;
    std::set<std::string> priorTests;   // device key + '\n' + test key
    std::set<std::string> finished;     // the same keys: tests of finished Benchmarks
};

#endif  // XPUPEAK_RUN_CHECKPOINT_H
