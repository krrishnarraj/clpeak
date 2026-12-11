#ifndef XPUPEAK_RUN_LOG_H
#define XPUPEAK_RUN_LOG_H

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <common/diagnostics.h>
#include <common/run_document.h>

class logger;

// ── The run's diagnostic stream ────────────────────────────────────────────
//
// One RunLog per run, owned by the run both hosts drive (runBenchmarks(),
// run_host.h) and alive for the whole of it.  It is the process's LogSink while it lives:
// every xpupeak::logMessage() -- a XPUPEAK_VLOG line in a backend, a logger's
// note(), a warning relayed from ONNX Runtime's logger, a line captured off
// a muted console -- lands here, and from here on the document's `log`.
//
// The per-backend loggers come and go underneath it.  The one that is open
// (attach()) supplies the scope an entry fired in -- backend, device, test --
// and renders it on its channel (the CLI's text, the GUI's event stream);
// with none open, the entry is recorded scope-less and rendered by the host's
// fallback, so a message between two backends is neither lost nor misfiled.
//
// Two things make the stream worth more than a terminal's:
//
//   The sidecar.  With -o, every entry is also appended to `<output>.log`
//   (`.json` swapped for `.log`) and flushed before the call returns, one
//   JSON object per line under a header line naming the run.  The document
//   is written when the run ends; a native crash inside a driver -- the case
//   --verbose exists for -- means it never is, and the sidecar is then the
//   only record.  It is removed once the document has been saved.
//
//   The caps.  A runtime that logs per node per session can produce more
//   text than a phone wants to share.  Only Debug is capped: Info is where
//   the run is and what it read, and with warnings and errors it always gets
//   through.  The document keeps kMaxDocumentDebugBytes of Debug text and
//   finish() counts what it left out; the sidecar, which is on disk, gone
//   once the document is saved, and read for the run's last minutes, keeps
//   kMaxSidecarDebugBytes.  Each says so in a warning the moment it starts
//   dropping, so a run that dies past its cap says it was cut.
//
// Callbacks from vendor runtimes fire on their own threads, so record() is
// serialised.  Scope is read from the open logger without locking it: the
// callbacks that arrive off-thread do so while the calling thread is inside
// the library call that triggered them, with its scope standing still.
class RunLog : public xpupeak::LogSink
{
public:
    // Entries go to `doc.log`; `doc.meta` is what the sidecar header names,
    // so stamp it before openSidecar().
    explicit RunLog(RunDocument &doc);
    ~RunLog() override;

    RunLog(const RunLog &) = delete;
    RunLog &operator=(const RunLog &) = delete;

    // The run's RunLog, or nullptr outside a run.
    static RunLog *current();

    // A line from the app hosting the run rather than from the run itself --
    // the app leaving the screen, say -- recorded on the in-flight run's log
    // and sidecar with `source`, and rendered nowhere.  A no-op outside a
    // run.  Safe from any thread at any moment of the run, which onLog() is
    // not: it neither reads the open logger nor outlives the RunLog, and
    // once finish() has run the document may be being written, so a later
    // note reaches the sidecar alone.
    static void hostNote(xpupeak::LogLevel level, const std::string &source,
                         const std::string &message);

    // Seconds on the run's clock: since `generated_at`, which is this
    // RunLog's creation -- or for a resumed run the first part's start, so
    // the clock goes on across the gap (seedPrior).
    double elapsedS() const;

    // Seconds since this RunLog was created: the part of the run this
    // process is running.
    double partElapsedS() const;

    // ---- Sidecar ---------------------------------------------------------

    // Start mirroring entries to the sidecar of `outputFile`.  Entries
    // already recorded are written first, so nothing recorded before the
    // output path was known is missing from it.  With `append` -- a resumed
    // run whose sidecar holds the part before -- the file is continued
    // instead: no header, and only the entries recorded since seedPrior().
    void openSidecar(const std::string &outputFile, bool append = false);

    // Stop mirroring; remove the file when the document it stood in for has
    // been saved.
    void closeSidecar(bool remove);

    // The sidecar path for an output file: `run.xpupeak.json` ->
    // `run.xpupeak.log`; a name without `.json` gets `.log` appended.
    static std::string sidecarPathFor(const std::string &outputFile);

    // ---- Recording -------------------------------------------------------

    // Append a fully-formed entry (scope already filled) -- what a logger
    // calls after adding its scope.  Stamps `elapsedS` on the caller's copy
    // too, so the event it goes on to render carries the same time.
    void record(LogEntry &entry);

    // The same, onto the sidecar alone: a reading without --verbose, which
    // the document holds in its device tree and keeps off its log.  A run
    // that dies leaves no tree, and the sidecar keeps the numbers it got to.
    void recordToSidecar(LogEntry &entry);

    // An entry a backend's worker recorded (include/common/run_workers.h),
    // its scope as the worker's logger gave it: stamped with this run's clock
    // as it arrives -- a frame takes no time to cross, and the run's clock is
    // the one every other entry and a resumed part are on -- and recorded,
    // onto the document too unless `toDocument` is false (a reading line of
    // a run without --verbose, which only the sidecar keeps).  Never
    // rendered: the worker's own logger has shown it.
    void relayed(LogEntry &entry, bool toDocument);

    // The worker's side: every entry, scoped and scrubbed as it would be
    // here, goes to `relay` -- the supervisor's RunLog, as an `L` frame --
    // and to neither this document nor a sidecar, which are the
    // supervisor's.  Notes from the app hosting the run (hostNote()) are
    // the supervisor's to record, and are dropped here.
    void relayTo(std::function<void(const LogEntry &)> relay);

    // LogSink: a message with no logger context of its own.  Scoped by the
    // attached logger when there is one, else recorded as-is.
    void onLog(xpupeak::LogLevel level, const std::string &source,
               const std::string &message) override;

    // The logger whose scope and channel entries use while it lives.
    void attach(logger *l);
    void detach(logger *l);

    // How an entry is shown when no logger is attached.  The CLI prints;
    // the GUI bridge forwards an event.  Unset: stderr, as with no run.
    void setFallbackRenderer(std::function<void(const LogEntry &)> render);

    // Record how much Debug the document left out, if any.  Call before
    // the document is saved.
    void finish();

    // ---- A resumed run (run_resume.h) --------------------------------------

    // Put the part before's entries ahead of everything recorded so far, and
    // set the clock to `clockOffsetS` past `generated_at`, entries already
    // recorded included.  `prior` is what the document keeps; its sidecar
    // already holds the whole of that part.
    void seedPrior(std::vector<LogEntry> prior, double clockOffsetS);

    // Debug message text each keeps before it starts dropping Debug.
    static constexpr std::size_t kMaxDocumentDebugBytes = 64u << 20;
    static constexpr std::size_t kMaxSidecarDebugBytes  = 128u << 20;

private:
    void appendLocked(LogEntry &entry, bool toDocument);
    void sidecarWriteLocked(const std::string &line);

    RunDocument &doc;
    std::chrono::steady_clock::time_point start;
    // Read from vendor threads by elapsedS(), set once by seedPrior().
    std::atomic<double> clockOffset{0.0};
    std::mutex   mutex;
    logger      *active = nullptr;
    std::function<void(const LogEntry &)> fallback;
    std::function<void(const LogEntry &)> relay;   // set before the run, then only read

    FILE        *sidecar = nullptr;
    std::string  sidecarPath;

    std::size_t  documentDebugBytes = 0;
    std::size_t  documentDropped    = 0;
    std::size_t  sidecarDebugBytes  = 0;
    std::size_t  sidecarDropped     = 0;
    bool         finished           = false;   // finish() has run (hostNote)
    std::size_t  priorEntries       = 0;       // doc.log's first, on disk already
};

#endif  // XPUPEAK_RUN_LOG_H
