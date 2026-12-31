#ifndef XPUPEAK_CONSOLE_MUTE_H
#define XPUPEAK_CONSOLE_MUTE_H

#include <atomic>
#ifdef _WIN32
#include <optional>
#endif
#include <string>
#include <thread>
#include <vector>

// Silence stdout+stderr at the file-descriptor level for a scope.
//
// Vendor runtimes print straight to the console, below any log level or
// callback XpuPeak can set: hipBLASLt walks instruction tables out loud, and
// loading an ONNX Runtime execution provider can emit hundreds of "Schema
// error: ... already registered" lines.  None of it is actionable, since the
// returned status says whether the call worked, and all of it wrecks a results
// table.
//
// Under --verbose the scope captures instead: both fds go to a pipe, and what
// the library printed is recorded on the run's log as `source: "console"`
// debug entries, the first kMaxLines of a scope and a count for the rest.  So
// it reaches a file exported from a phone, which has no console.  The CLI
// still shows them: the entries render to the real stderr, past the capture.

namespace xpupeak {

class ScopedConsoleMute
{
public:
  // Verbose: capture under --verbose, discard otherwise (the default).
  // Always: capture regardless, and keep the text for text() -- for a
  // library whose refusal reason only ever reaches the console.  TFLite's
  // kernel errors ("input->type != kTfLiteFloat32") go to its error reporter,
  // which is stderr, and a LiteRT compile that fails hands back a status
  // code and nothing else; the sentence that explains the row is here.
  enum class Capture { Verbose, Always };
  explicit ScopedConsoleMute(Capture mode = Capture::Verbose);
  // `watch` makes the scope note whether the muted stream ever contained any
  // of these substrings, readable through sawWatched(), even when the text is
  // otherwise discarded (a non-verbose scope) -- so a caller can silence a
  // library and still learn that it printed, say, "Device is lost".  Watching
  // forces the capture path (a pipe and a reader thread) that plain discarding
  // does not need.
  //
  // `stderrOnly` leaves stdout alone and mutes only stderr.  A benchmark's
  // result table is written to stdout while the vendor runtime's noise goes to
  // stderr, so a scope that must span whole tests -- to catch a library's
  // asynchronous worker-thread logging, which no per-call scope can bracket --
  // silences that noise without swallowing the rows.
  ScopedConsoleMute(Capture mode, std::vector<std::string> watch,
                    bool stderrOnly = false);
  ~ScopedConsoleMute();

  // Restore the console now (the destructor would otherwise), so text() can
  // be read while the scope is still in reach.  Idempotent.
  void finish();

  // Everything the library printed within this scope, Capture::Always only.
  const std::string &text() const { return captured; }

  // Did the muted stream contain any of the `watch` substrings?  Thread-safe,
  // so it may be read while the scope is still open (between the calls it is
  // muting) to react as soon as a marker appears.
  bool sawWatched() const { return watchHit.load(std::memory_order_relaxed); }

  ScopedConsoleMute(const ScopedConsoleMute &) = delete;
  ScopedConsoleMute &operator=(const ScopedConsoleMute &) = delete;

  // Lines a single scope records before it starts counting instead: Tensile
  // alone prints thousands, and the first few already say what is running.
  static constexpr unsigned kMaxLines = 200;

private:
  void drain();
  bool redirect(int fd);
  void restore();
  void record(const std::string &line);

  int savedOut = -1;
  int savedErr = -1;
  bool changedOut = false;
  bool changedErr = false;
  // The bypass an enclosing scope installed, or -1: what this scope's
  // rendered lines must reach (savedErr would be that scope's pipe), and
  // what finish() puts back.
  int outerRealErr = -1;

  // A stop signal separate from the captured bytes and any inherited writers.
  int         readFd = -1;
#ifdef _WIN32
  void *stopEvent = nullptr;
  // A GUI host may have installed Win32 handles distinct from its CRT fds.
  std::optional<void *> nativeOut, nativeErr;
#else
  int stopPipe[2] = {-1, -1};
#endif
  std::thread reader;
  std::string pending;    // an unterminated last line, flushed at scope end
  std::string captured;   // Capture::Always: every line, for text()
  bool        keepText = false;
  bool        stderrOnly = false;  // mute stderr but leave stdout (the table)
  bool        finished = false;
  unsigned    lines = 0;

  // Watching: substrings to look for, and whether one was seen.  The reader
  // thread sets the flag; sawWatched() reads it, possibly from another thread.
  std::vector<std::string> watch;
  std::atomic<bool>        watchHit{false};
};

} // namespace xpupeak

#endif // XPUPEAK_CONSOLE_MUTE_H
