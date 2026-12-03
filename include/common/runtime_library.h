#ifndef XPUPEAK_RUNTIME_LIBRARY_H
#define XPUPEAK_RUNTIME_LIBRARY_H

// The library a runtime a person can choose is loaded from: ONNX Runtime,
// LiteRT and WebGPU, chosen by --onnx-lib, --litert-lib and --webgpu-lib or
// the app's settings (the FFI setters).  Each of those backends keeps one,
// under its own mutex, beside what is its own: the default search, the
// symbol table, the version probe and its other state.
//
// The first library that loads is the one for the process.  Until one has,
// a choice takes effect at the next load, however many attempts that takes:
// a library that fails to load sets nothing up, and a failed attempt is not
// repeated until the choice changes.  From then on a choice is kept and
// pending() reports it, and it loads the next time the process starts: one
// process never holds a second runtime (src/onnx/AGENTS.md, "One runtime
// setup per process").
//
// A chosen library is the one to measure, and nothing else will do: it is
// opened by its absolute path (absoluteModulePath(), common/dynlib.h) and the
// default search is not tried in its place.  Falling back would report one
// runtime's numbers under the name of another.
//
// Not synchronised: the backend's mutex guards every call, as it guards the
// rest of the backend's loader state.

#include <initializer_list>
#include <string>
#include <vector>

namespace xpupeak {

class RuntimeLibrary
{
public:
  // Record a choice: a file, or empty for the default search.  Before a
  // library has loaded it applies at the next load(); after, it waits.
  void choose(const std::string &file);
  // Let the next load() try again after a failed attempt: another part of a
  // backend's setup changed what the default search finds (ONNX's Windows ML
  // catalog).  Nothing once a library has loaded.
  void retry();

  // Run `attempt` once per choice until a library has loaded; whether one
  // has.  An attempt ends in adopt() or with error() saying why it failed.
  template <typename F>
  bool load(F &&attempt)
  {
    if (begin())
      attempt();
    return loaded_;
  }

  // The choice in effect as it was given (empty for the default search), for
  // messages that name it; named() is its absolute path, taken as the
  // attempt began.
  const std::string &active() const { return active_; }
  const std::string &named() const { return named_; }

  // Open the chosen file, and only it; with none chosen, the first of
  // `search` that loads.  Null when nothing does, with the error set:
  // "could not load <what> from '<path>'" for a file, `notFound` for the
  // search.
  void *open(const char *what, const std::vector<std::string> &search, const char *notFound);
  // Open one file by its absolute path, with a file's error.
  void *openFile(const std::string &file, const char *what);
  // Where open()'s library came from: the chosen file, or the file the
  // search found (dynPath(); empty where the platform cannot say).
  std::string pathOf(void *lib, void *anySymbol) const;
  void fail(const std::string &why) { error_ = why; }
  // The library loaded, from `file`: the choice is fixed from here on.
  void adopt(const std::string &file);

  bool loaded() const { return loaded_; }
  // Why the last attempt failed, ready to show a user; empty when a library
  // loaded or nothing has tried yet.
  const std::string &error() const { return error_; }
  // The last choice, in effect or not.
  const std::string &requested() const { return requested_; }
  // Whether the last choice waits for the next start: made since a library
  // loaded, and not that library named by another spelling or named now
  // where the default search found it (sameModulePath()).
  bool pending() const;

private:
  bool begin();

  std::string requested_;
  std::string active_;   // `requested_` until a library loads, fixed after
  std::string named_;    // active_'s absolute path, for the attempt under way
  std::string path_;     // the file that loaded
  std::string error_;
  bool attempted_ = false;
  bool loaded_ = false;
};

// Where macOS is searched for a library given by file name, for each name in
// turn: the bare name (dyld's own search), the executable's directory and
// the loading image's, then Homebrew's prefixes, which dyld does not search.
std::vector<std::string> macLibrarySearch(std::initializer_list<const char *> names);

} // namespace xpupeak

#endif // XPUPEAK_RUNTIME_LIBRARY_H
