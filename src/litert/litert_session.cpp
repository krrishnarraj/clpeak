#ifdef ENABLE_LITERT

#include "litert_session.h"

#include <common/common.h>
#include <common/console_mute.h>
#include <common/ml/ml_build.h>
#include <common/text.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "litert/c/litert_profiler_event.h"

namespace
{

using Clock = std::chrono::steady_clock;

double elapsedUs(Clock::time_point t0)
{
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------
// LiteRT logs through a process-wide default logger, to stderr (or logcat)
// unless replaced.  It is replaced once per runtime with a sink logger: the
// console stays clean, every line reaches the run log at LiteRT's own
// severity under --verbose, and a session that fails to compile can quote
// what the runtime said instead of a bare status code -- which for an NPU
// compiler declining a graph is the whole answer.
std::mutex g_logMutex;
LiteRtLogger g_sink = nullptr;
const LitertRuntime *g_sinkRuntime = nullptr;

void installSink(const LitertRuntime &rt)
{
  std::lock_guard<std::mutex> lock(g_logMutex);
  if (g_sinkRuntime == &rt || !rt.api.LiteRtCreateSinkLogger || !rt.api.LiteRtSetDefaultLogger)
    return;
  LiteRtLogger sink = nullptr;
  if (rt.api.LiteRtCreateSinkLogger(&sink) != kLiteRtStatusOk || !sink)
    return;
  if (rt.api.LiteRtSetMinLoggerSeverity)
    rt.api.LiteRtSetMinLoggerSeverity(sink, kLiteRtLogSeverityInfo);
  if (rt.api.LiteRtSetDefaultLogger(sink) != kLiteRtStatusOk)
    return;
  g_sink = sink;
  g_sinkRuntime = &rt;
}

// LiteRT prefixes each sink line with its severity name and "[file:line]".
xpupeak::LogLevel levelOf(const std::string &line)
{
  if (xpupeak::startsWith(line, "ERROR"))
    return xpupeak::LogLevel::Error;
  if (xpupeak::startsWith(line, "WARNING"))
    return xpupeak::LogLevel::Warning;
  return xpupeak::LogLevel::Debug;
}

} // namespace

std::string litertDrainLog(const LitertRuntime &rt)
{
  std::lock_guard<std::mutex> lock(g_logMutex);
  std::string text;
  if (!g_sink || g_sinkRuntime != &rt || !rt.api.LiteRtGetSinkLoggerSize)
    return text;
  size_t n = 0;
  if (rt.api.LiteRtGetSinkLoggerSize(g_sink, &n) != kLiteRtStatusOk)
    return text;
  for (size_t i = 0; i < n; i++)
  {
    const char *msg = nullptr;
    if (rt.api.LiteRtGetSinkLoggerMessage(g_sink, i, &msg) != kLiteRtStatusOk || !msg)
      continue;
    std::string line = msg;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
      line.pop_back();
    if (line.empty())
      continue;
    const xpupeak::LogLevel lvl = levelOf(line);
    if (lvl != xpupeak::LogLevel::Debug || xpupeak::verboseEnabled())
      xpupeak::logMessage(lvl, "litert", line);
    text += line;
    text += '\n';
  }
  if (rt.api.LiteRtClearSinkLogger)
    rt.api.LiteRtClearSinkLogger(g_sink);
  return text;
}

const char *litertAccelName(LitertAccel a)
{
  switch (a)
  {
  case LitertAccel::Cpu: return "CPU";
  case LitertAccel::Gpu: return "GPU";
  case LitertAccel::Npu: return "NPU";
  }
  return "?";
}

namespace
{

// LiteRT's location marker, "ERROR: [file.cc:12]", wherever it sits: at the
// head of a line, and inside a message that quotes an error passed up to it
// ("Failed to initialize Dispatch API: ERROR: [dispatch_delegate.cc:176]").
// What went wrong follows on a line of its own (below), when it was said.
std::string withoutLocations(std::string s)
{
  for (const char *sev : {"ERROR: [", "WARNING: [", "INFO: [", "VERBOSE: [", "DEBUG: ["})
    for (size_t at; (at = s.find(sev)) != std::string::npos;)
    {
      const size_t end = s.find(']', at);
      if (end == std::string::npos)
        break;
      s.erase(at, end + 1 - at);
    }
  const size_t from = s.find_first_not_of(' ');
  if (from == std::string::npos)
    return std::string();
  return s.substr(from, s.find_last_not_of(' ') + 1 - from);
}

// The error and warning lines of what the runtime said -- its sink log and
// whatever it printed to the console -- each down to its sentence, in order.
// LiteRT's own lines look like "ERROR: [file.cc:12] text"; TFLite's kernel
// errors reach stderr as "ERROR: tflite/kernels/x.cc:302 text"; the
// accelerator libraries' glog lines ("E0000 ...") carry their severity in
// the first letter.
struct Said
{
  std::string text;
  bool error = false;
};

std::vector<Said> warningsAndErrors(const std::string &log)
{
  // An error LiteRT passes up keeps its cause on the next line, after "└ "
  // (litert_macros.h); one cause can hold another.  The cause is what says
  // what went wrong -- `dlopen failed: library "libQnnIr.so" not found`
  // under "Failed to load plugin at: ... with error:", from LiteRT 2.2.0's
  // Qualcomm plugin packaged without that library -- and it carries no
  // severity of its own, so it joins the line it belongs to.
  static const char kCause[] = "\xE2\x94\x94";   // U+2514
  std::vector<Said> lines;
  bool open = false;   // the line before was kept: a cause continues it
  size_t pos = 0;
  while (pos < log.size())
  {
    size_t nl = log.find('\n', pos);
    if (nl == std::string::npos)
      nl = log.size();
    std::string l = log.substr(pos, nl - pos);
    pos = nl + 1;
    if (xpupeak::startsWith(l, kCause))
    {
      const std::string cause = withoutLocations(l.substr(sizeof(kCause) - 1));
      if (!open || cause.empty())
        continue;
      std::string &line = lines.back().text;
      line += line.empty() ? cause : (line.back() == ':' ? " " : ": ") + cause;
      continue;
    }
    open = false;
    const bool glogBad = (l.size() > 5 && (l[0] == 'E' || l[0] == 'W') && l[1] == '0');
    const xpupeak::LogLevel level = levelOf(l);
    if (level == xpupeak::LogLevel::Debug && !glogBad)
      continue;
    const bool error = glogBad ? l[0] == 'E' : level == xpupeak::LogLevel::Error;
    if (glogBad)
    {
      // "E0000 00:00:123.456 7 file.cc:9] text"
      const size_t br = l.find("] ");
      if (br != std::string::npos)
        l = l.substr(br + 2);
    }
    else
    {
      const size_t colon = l.find(": ");
      if (colon != std::string::npos)
        l = l.substr(colon + 2);            // past "ERROR: "
      if (!l.empty() && l[0] == '[')
      {
        const size_t br = l.find("] ");     // "[file.cc:12] "
        if (br != std::string::npos)
          l = l.substr(br + 2);
      }
      else
      {
        // "tflite/kernels/x.cc:302 text": a path token then the sentence.
        const size_t sp = l.find(' ');
        if (sp != std::string::npos && l.find(".cc:") < sp)
          l = l.substr(sp + 1);
      }
    }
    lines.push_back({withoutLocations(l), error});   // kept even when empty: its cause may follow
    open = true;
  }
  for (Said &l : lines)
  {
    // A location with no cause after it leaves its colon behind.
    while (!l.text.empty() && (l.text.back() == ':' || l.text.back() == ' '))
      l.text.pop_back();
  }
  return lines;
}

// A warning with its numbers taken out, for telling one said again with
// another buffer size or tensor index from a new one.
std::string warningKey(const std::string &text)
{
  std::string key;
  for (char c : text)
    if (!std::isdigit((unsigned char)c))
      key += c;
    else if (key.empty() || key.back() != '#')
      key += '#';
  return key;
}

// Per accelerator, the warnings its sessions printed on the way to coming
// up fine: routine, and so no reason for a later one failing.  MediaTek's
// NPU stack warns on every session that the NeuronAdapter lacks an optional
// symbol (NeuronExecution_setConfig, NeuroPilot 8) and what buffer sizes its
// dispatch asked Neuron for; quoted as the reason a graph was refused, they
// stood in for the refusal itself.
std::mutex g_routineMutex;
std::map<int, std::set<std::string>> g_routineWarnings;

void noteRoutine(LitertAccel accel, const std::string &log)
{
  std::lock_guard<std::mutex> lock(g_routineMutex);
  std::set<std::string> &seen = g_routineWarnings[(int)accel];
  for (const Said &l : warningsAndErrors(log))
    if (!l.error && !l.text.empty())
      seen.insert(warningKey(l.text));
}

// Per accelerator, the least time a session took to create: the part of a
// creation that does not grow with its graph (litertCreateFloorUs).
std::map<int, double> g_createFloorUs;

void noteCreate(LitertAccel accel, double us)
{
  std::lock_guard<std::mutex> lock(g_routineMutex);
  auto it = g_createFloorUs.find((int)accel);
  if (it == g_createFloorUs.end() || us < it->second)
    g_createFloorUs[(int)accel] = us;
}

// Accelerators where a profiled run that worked named no kernel
// (litertProfilesNameKernels).
std::set<int> g_unnamedProfiles;

// The last few lines of what the runtime said while failing, for a row
// reason, less the warnings its sessions on this accelerator print anyway.
std::string lastLines(const std::string &log, LitertAccel accel, int keep = 3)
{
  std::set<std::string> routine;
  {
    std::lock_guard<std::mutex> lock(g_routineMutex);
    auto it = g_routineWarnings.find((int)accel);
    if (it != g_routineWarnings.end())
      routine = it->second;
  }
  std::vector<std::string> said;
  for (const Said &l : warningsAndErrors(log))
  {
    if (l.text.empty() || (!l.error && routine.count(warningKey(l.text))))
      continue;
    // A line said again counts where it was said last: a compiler refusing
    // operator after operator alternates two lines.
    said.erase(std::remove(said.begin(), said.end(), l.text), said.end());
    said.push_back(l.text);
  }
  if (said.size() > (size_t)keep)
    said.erase(said.begin(), said.end() - keep);
  return xpupeak::joined(said, "; ");
}

// What a compiler plugin took of the graph, from LiteRT's account of its
// partitioning ("Partitioned subgraph<0>, selected 2 ops, from a total of 19
// ops.", compiler_plugin.cc, at INFO): "the NPU compiler took 2 of the
// graph's 19 operators", or empty when it took them all or none was asked.
// It is the refusal when a vendor's own lines leave it out -- MediaTek's say
// nothing when Neuron declines operators its plugin had legalized.
std::string partitionWords(const std::string &log, const std::string &accelName)
{
  static const char kMark[] = "Partitioned subgraph<";
  long long taken = 0, total = 0;
  for (size_t at = log.find(kMark); at != std::string::npos; at = log.find(kMark, at + 1))
  {
    long long k = 0, m = 0;
    if (std::sscanf(log.c_str() + at, "Partitioned subgraph<%*d>, selected %lld ops, from a total of %lld ops", &k,
                    &m) == 2)
    {
      taken += k;
      total += m;
    }
  }
  if (total <= 0 || taken >= total)
    return std::string();
  if (total == 1)
    return "the " + accelName + " compiler did not take the graph's one operator";
  return "the " + accelName + " compiler took " + (taken == 0 ? std::string("none") : std::to_string(taken)) +
         " of the graph's " + std::to_string(total) + " operators";
}

// Where the runtime put the graph's operators, by its own count (LiteRT
// 2.4's delegation metrics): "GPU Metal took 14 of the graph's 16
// operators, in 2 partitions; the other 2 ran on the runtime's own CPU
// kernels".  Empty where the runtime has no metrics or answers nothing.  It
// words a refusal and does not decide one: the guard's two calls do.  On an
// NPU the compiler plugin may have rewritten what it took into a dispatch
// operator first, so partitionWords() still says what it took of the
// original graph (unverified on an NPU).
std::string delegationWords(const LitertRuntime &rt, LiteRtCompiledModel compiled)
{
  const LitertApi &a = rt.api;
  if (!a.LiteRtCompiledModelGetDelegationMetrics || !a.LiteRtGetDelegationMetricsTotalNodeCount ||
      !a.LiteRtGetNumDelegationMetricsAccelerators || !a.LiteRtGetDelegationMetricsAccelerator ||
      !a.LiteRtGetAcceleratorDelegationMetricsName ||
      !a.LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount ||
      !a.LiteRtGetAcceleratorDelegationMetricsPartitionCount)
    return std::string();
  LiteRtDelegationMetricsConst m = nullptr;
  int total = 0;
  LiteRtParamIndex n = 0;
  if (a.LiteRtCompiledModelGetDelegationMetrics(compiled, &m) != kLiteRtStatusOk || !m ||
      a.LiteRtGetDelegationMetricsTotalNodeCount(m, &total) != kLiteRtStatusOk || total <= 0 ||
      a.LiteRtGetNumDelegationMetricsAccelerators(m, &n) != kLiteRtStatusOk)
    return std::string();
  std::string out;
  int placed = 0;
  for (LiteRtParamIndex i = 0; i < n; i++)
  {
    LiteRtAcceleratorDelegationMetricsConst am = nullptr;
    const char *name = nullptr;
    int nodes = 0, parts = 0;
    if (a.LiteRtGetDelegationMetricsAccelerator(m, i, &am) != kLiteRtStatusOk || !am ||
        a.LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(am, &nodes) != kLiteRtStatusOk)
      continue;
    a.LiteRtGetAcceleratorDelegationMetricsName(am, &name);
    a.LiteRtGetAcceleratorDelegationMetricsPartitionCount(am, &parts);
    if (nodes <= 0)
      continue;
    placed += nodes;
    if (!out.empty())
      out += "; ";
    out += std::string(name && *name ? name : "an accelerator") + " took " + std::to_string(nodes) + " of the graph's " +
           std::to_string(total) + " operators";
    if (parts > 1)
      out += ", in " + std::to_string(parts) + " partitions";
  }
  if (placed == 0)
    return "all " + std::to_string(total) + " of the graph's operators ran on the runtime's own CPU kernels";
  if (placed < total)
    out += "; the other " + std::to_string(total - placed) + " ran on the runtime's own CPU kernels";
  return out;
}

// ---------------------------------------------------------------------------
// Environments
// ---------------------------------------------------------------------------
// One LiteRtEnvironment per accelerator for the life of the process.  An
// environment is where LiteRT loads and initialises accelerators (the GPU
// accelerator's OpenCL/Metal context, an NPU's dispatch library), which is
// expensive and, for the GPU, keeps a context alive that later sessions
// share.  Each is created with only its own accelerator registered, so the
// CPU device's runs never touch the GPU library and the GPU device's
// fallback path is the CPU built into the runtime rather than a delegate.
//
// Each belongs to the runtime that created it.  The GUI can point the
// backend at a different libLiteRt between runs (Settings), and an
// environment is an object of the library that made it -- handing it to
// another library's LiteRtCreateCompiledModel would run one build's code
// over another build's object, and would measure the old library's
// accelerator under the new one's name even when the builds happen to
// match.  So a record whose owner is not the current runtime is torn down
// with its owner's own entry points and rebuilt, and a remembered creation
// failure goes with it: the library that had no GPU accelerator beside it
// was the old one.  The owner is the library handle, unique per mapped file
// and never unmapped (common/dynlib.h), so the same path picked again keeps
// its environment.  Sessions are never alive across a switch -- the FFI
// refuses a library change during a run -- but the record checks anyway.
struct EnvRecord
{
  const void *owner = nullptr;   // LitertRuntime::lib of the runtime that created it
  LitertApi api;                 // that runtime's entry points, for the matching destroy
  LiteRtEnvironment env = nullptr;
  std::string error;             // why creation failed, when env is null
  std::string log;               // what LiteRT said while bringing it up
  int models = 0;                // compiled models created on it, ever
  int live = 0;                  // sessions currently alive on it
};
std::mutex g_envMutex;
std::map<int, EnvRecord> g_envs;   // by accelerator

// The Metal accelerator of LiteRT 2.2.0 adds a residency set to its
// command queue for every compiled model and never removes one, and
// IOGPUMetalCommandQueue asserts -- an abort -- on the 33rd ("command queue
// residency set limit of 32 exceeded").  Disabling the sets through the GPU
// options does not stop it, and neither does draining an autorelease pool;
// only a new command queue does, which means a new environment.  So on
// Apple the GPU environment of such a runtime is torn down and rebuilt
// after this many models, between sessions, at the cost of ~300 ms of Metal
// initialisation each time.  A doubling ladder over nine formats compiles
// that many models before its second test.  2.3.0 (ABI 1.1.0) reworked its
// residency and compiled 125 models in one environment on an M1 Pro, so its
// environment is kept (LitertRuntime::abi11).
#ifdef __APPLE__
constexpr int kGpuModelsPerEnvironment = 24;
#else
constexpr int kGpuModelsPerEnvironment = 0;   // no such limit known elsewhere
#endif

LiteRtAny anyString(const char *s)
{
  LiteRtAny a;
  a.type = kLiteRtAnyTypeString;
  a.str_value = s;
  return a;
}
LiteRtAny anyInt(int64_t v)
{
  LiteRtAny a;
  a.type = kLiteRtAnyTypeInt;
  a.int_value = v;
  return a;
}

LiteRtEnvironment environmentFor(const LitertRuntime &rt, LitertAccel accel, std::string &error)
{
  std::lock_guard<std::mutex> lock(g_envMutex);
  const int key = (int)accel;
  auto it = g_envs.find(key);
  if (it != g_envs.end() && it->second.owner != rt.lib)
  {
    // Another runtime's environment, or its refusal: see the note above.
    if (it->second.live > 0)
    {
      error = "the " + std::string(litertAccelName(accel)) +
              " environment of the previously loaded LiteRT still has sessions alive";
      return nullptr;
    }
    XPUPEAK_VLOG("litert: dropping the %s environment of the previously loaded runtime\n",
                 litertAccelName(accel));
    if (it->second.env)
      it->second.api.LiteRtDestroyEnvironment(it->second.env);
    g_envs.erase(it);
    it = g_envs.end();
  }
  if (it != g_envs.end() && it->second.env && accel == LitertAccel::Gpu && !rt.abi11 &&
      kGpuModelsPerEnvironment > 0 && it->second.models >= kGpuModelsPerEnvironment &&
      it->second.live == 0)
  {
    XPUPEAK_VLOG("litert: recreating the GPU environment after %d compiled models\n",
                 it->second.models);
    it->second.api.LiteRtDestroyEnvironment(it->second.env);
    g_envs.erase(it);
    it = g_envs.end();
  }
  if (it != g_envs.end())
  {
    if (!it->second.env)
    {
      error = it->second.error;
      return nullptr;
    }
    it->second.models++;
    it->second.live++;
    return it->second.env;
  }

  // Strings must outlive the call only; LiteRT copies option values.
  const std::string libDir = rt.libraryDir;
  const std::string npuDir = litertNpuDir();
  std::vector<LiteRtEnvOption> opts;
  int mask = 0;
  switch (accel)
  {
  case LitertAccel::Cpu: mask = kLiteRtHwAcceleratorCpu; break;
  case LitertAccel::Gpu: mask = kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu; break;
  case LitertAccel::Npu: mask = kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorNpu; break;
  }
  opts.push_back({kLiteRtEnvOptionTagAutoRegisterAccelerators, anyInt(mask)});
  if (!libDir.empty())
    opts.push_back({kLiteRtEnvOptionTagRuntimeLibraryDir, anyString(libDir.c_str())});
  if (accel == LitertAccel::Npu && !npuDir.empty())
  {
    opts.push_back({kLiteRtEnvOptionTagDispatchLibraryDir, anyString(npuDir.c_str())});
    opts.push_back({kLiteRtEnvOptionTagCompilerPluginLibraryDir, anyString(npuDir.c_str())});
  }

  LiteRtEnvironment env = nullptr;
  LiteRtStatus st;
  std::string logged;
  {
    // Accelerator libraries announce themselves on the console (the Metal
    // one through glog) below any logger LiteRT lets us set.
    xpupeak::ScopedConsoleMute mute(xpupeak::ScopedConsoleMute::Capture::Always);
    st = rt.api.LiteRtCreateEnvironment((int)opts.size(), opts.data(), &env);
    mute.finish();
    logged = mute.text();
  }
  logged += litertDrainLog(rt);
  EnvRecord rec;
  rec.owner = rt.lib;
  rec.api = rt.api;
  rec.log = logged;
  if (st != kLiteRtStatusOk || !env)
  {
    error = "LiteRT could not create an environment for the " + std::string(litertAccelName(accel)) +
            ": " + litertStatusText(rt, st);
    const std::string why = lastLines(logged, accel);
    if (!why.empty())
      error += " (" + why + ")";
    rec.error = error;
    g_envs[key] = rec;
    return nullptr;
  }
  rec.env = env;
  rec.models = 1;
  rec.live = 1;
  g_envs[key] = rec;
  return env;
}

void releaseEnvironment(LitertAccel accel)
{
  std::lock_guard<std::mutex> lock(g_envMutex);
  auto it = g_envs.find((int)accel);
  if (it != g_envs.end() && it->second.live > 0)
    it->second.live--;
}

// An opaque option: a TOML string under the identifier the accelerator
// reads it by (litert/c/options/*.cc upstream serialize exactly this).
bool addOpaque(const LitertRuntime &rt, LiteRtOptions options, const char *identifier,
               const std::string &toml, std::string &error)
{
  char *payload = static_cast<char *>(std::malloc(toml.size() + 1));
  if (!payload)
  {
    error = "out of memory";
    return false;
  }
  std::memcpy(payload, toml.data(), toml.size());
  payload[toml.size()] = 0;
  LiteRtOpaqueOptions opaque = nullptr;
  LiteRtStatus st = rt.api.LiteRtCreateOpaqueOptions(
      identifier, payload, [](void *p) { std::free(p); }, &opaque);
  if (st != kLiteRtStatusOk || !opaque)
  {
    std::free(payload);
    error = std::string("LiteRT rejected ") + identifier + " options: " + litertStatusText(rt, st);
    return false;
  }
  st = rt.api.LiteRtAddOpaqueOptions(options, opaque);
  if (st != kLiteRtStatusOk)
  {
    rt.api.LiteRtDestroyOpaqueOptions(opaque);
    error = std::string("LiteRT rejected ") + identifier + " options: " + litertStatusText(rt, st);
    return false;
  }
  return true;
}

// The most runs a timed batch leaves in flight on the WebGPU accelerator
// before it reads one back.  Dawn takes a fence for every queue submission
// and recycles them only when the device is next polled, which LiteRT's
// WebGPU accelerator does when an output is read; NVIDIA's Linux driver
// holds a file descriptor (/dev/nvidia0) for every fence.  A batch of 500
// runs read once at its end took ~950 descriptors on an RTX 5060 (LiteRT
// 2.3.0, driver 610.57), about two a run, reached the process's limit of
// 1024 and lost the device in the gemm test's first 1024-wide rung
// ("Ran out of file descriptors": vkCreateFence failed with
// VK_ERROR_OUT_OF_HOST_MEMORY).  The pool stays at its high-water mark; with
// this bound the device's every test ran in under 270 descriptors.  Each
// read drains the queue: it added ~4 us a run to the 50 us of a batched
// dispatch there, under half a percent of a millisecond's run.
constexpr unsigned kWebGpuRunsPerRead = 64;

// Map a compiled GPU model's tensor buffer requirements to its concrete GPU
// API.  OpenCL (with CL/GL interop) advertises OpenCL memory alongside GL
// buffers, so OpenCL and the other dedicated GPU memory types take precedence
// over GL; pure OpenGL / GLES delegates advertise only GL buffers.
std::string gpuBackendFromRequirements(const LitertRuntime &rt, LiteRtTensorBufferRequirements req)
{
  int nTypes = 0;
  if (rt.api.LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(req, &nTypes) != kLiteRtStatusOk)
    return std::string();
  bool hasGl = false;
  for (int i = 0; i < nTypes; i++)
  {
    LiteRtTensorBufferType bt = kLiteRtTensorBufferTypeUnknown;
    if (rt.api.LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(req, i, &bt) != kLiteRtStatusOk)
      continue;
    if (IsMetalMemory(bt))
      return "Metal";
    if (IsWebGpuMemory(bt))
      return "WebGPU";
    if (IsVulkanMemory(bt))
      return "Vulkan";
    if (IsOpenClMemory(bt))
      return "OpenCL";
    if (bt == kLiteRtTensorBufferTypeGlBuffer || bt == kLiteRtTensorBufferTypeGlTexture)
      hasGl = true;
  }
  return hasGl ? "OpenGL" : std::string();
}

} // namespace

bool litertPrepareEnvironment(const LitertRuntime &rt, LitertAccel accel, std::string &error)
{
  installSink(rt);
  LiteRtEnvironment env = environmentFor(rt, accel, error);
  if (env)
    releaseEnvironment(accel);   // environmentFor counted a session that is not coming
  return env != nullptr;
}

void litertResetEnvironment(const LitertRuntime &rt, LitertAccel accel)
{
  std::lock_guard<std::mutex> lock(g_envMutex);
  auto it = g_envs.find((int)accel);
  if (it == g_envs.end())
    return;
  if (it->second.env)
    it->second.api.LiteRtDestroyEnvironment(it->second.env);
  g_envs.erase(it);
  litertDrainLog(rt);
  std::lock_guard<std::mutex> routineLock(g_routineMutex);
  g_routineWarnings.erase((int)accel);
  g_createFloorUs.erase((int)accel);
  g_unnamedProfiles.erase((int)accel);
}

bool litertProfilesNameKernels(LitertAccel accel)
{
  std::lock_guard<std::mutex> lock(g_routineMutex);
  return g_unnamedProfiles.count((int)accel) == 0;
}

void litertNoteUnnamedProfile(LitertAccel accel)
{
  std::lock_guard<std::mutex> lock(g_routineMutex);
  g_unnamedProfiles.insert((int)accel);
}

double litertCreateFloorUs(LitertAccel accel)
{
  std::lock_guard<std::mutex> lock(g_routineMutex);
  auto it = g_createFloorUs.find((int)accel);
  return it == g_createFloorUs.end() ? 0.0 : it->second;
}

std::string litertEnvironmentLog(LitertAccel accel)
{
  std::lock_guard<std::mutex> lock(g_envMutex);
  auto it = g_envs.find((int)accel);
  return it == g_envs.end() ? std::string() : it->second.log;
}

// ---------------------------------------------------------------------------
// LitertSession
// ---------------------------------------------------------------------------

namespace
{

// Why a step of a session's creation failed, for its row: what it was doing,
// LiteRT's status, and what the runtime said meanwhile -- `console` what it
// printed, and the rest its logger's.
std::string creationError(const LitertRuntime &rt, LitertAccel accel, const std::string &accelName,
                          const std::string &what, LiteRtStatus st, const std::string &console)
{
  const std::string creationLog = console + litertDrainLog(rt);
  // Under --verbose the mute has already recorded the console line by
  // line, but only its first ScopedConsoleMute::kMaxLines, and what
  // explains a failure is usually last.  A failed session's console goes
  // on whole; one that came up needs no second copy.
  if (!console.empty() && xpupeak::verboseEnabled())
    XPUPEAK_VLOG("litert: console during creation:\n%s", console.c_str());
  std::string why = lastLines(creationLog, accel);
  if (const std::string took = partitionWords(creationLog, accelName); !took.empty())
    why = why.empty() ? took : took + "; " + why;
  return what + ": " + litertStatusText(rt, st) + (why.empty() ? std::string() : " (" + why + ")");
}

// ── A session's options, as the TOML each accelerator reads ────────────────

std::string cpuOptions(const LitertSessionConfig &cfg)
{
  int threads = cfg.cpuThreads;
  if (threads <= 0)
    threads = (int)std::thread::hardware_concurrency();
  if (threads <= 0)
    threads = 1;
  return "num_threads = " + std::to_string(threads) + "\n";
}

std::string gpuOptions(const LitertSessionConfig &cfg, bool webGpu)
{
  std::string toml;
  if (cfg.gpuPrecision != kLiteRtDelegatePrecisionDefault)
    toml += "precision = " + std::to_string((int)cfg.gpuPrecision) + "\n";
  if (cfg.gpuInt8Kernels)
    toml += "allow_src_quantized_fc_conv_ops = true\n";
  // Never to the WebGPU accelerator: it segfaults compiling any model with
  // sharing on, a one-node fp32 graph included -- its own copy of TFLite
  // reads the runtime's tflite::Subgraph with another layout (LiteRT 2.2.0
  // to 2.4.1; NOTES.md).  Its 8-bit kernels run without it: int8_weight's
  // answer moves from 1212 ppm to 3926 when they are allowed.
  if (cfg.gpuShareConstants && !webGpu)
    toml += "enable_constant_tensors_sharing = true\n";
  if (cfg.gpuIrModel)
    toml += "use_ir_model = true\n";
  return toml;
}

// Peak clocks, the way the ONNX backend asks QNN for "burst": every
// vendor's default performance mode is a power policy for an app, and
// the difference on sustained work is a large multiple.  The payload is
// the vendor's own TOML (the identifiers and keys of the
// litert/c/options/*.cc parsers; the values are the enums in the
// vendored headers), and only the vendor whose dispatch library came up
// gets one -- an identifier no plugin consumes would be ignored, but
// there is no reason to send it.  Returns that vendor's identifier, null for
// one with none.
const char *npuOptions(const std::string &vendor, std::string &toml)
{
  if (vendor == "Qualcomm")
  {
    // QNN's own log at warnings, not LiteRT's default of INFO: at INFO the
    // HTP narrates every tensor and node it is handed (QnnDsp <I>
    // QnnTensor_createGraphTensor, QnnBackend_validateOpConfig, ...), some
    // 25 KB per session, which on a Galaxy S24 was two thirds of the run
    // log's debug text by the time LiteRT's NPU tests were half done.  ONNX
    // Runtime's QNN provider never lets that level through either.
    toml = "log_level = " + std::to_string((int)kLiteRtQualcommLogLevelWarn) + "\n" +
           "htp_performance_mode = " +
           std::to_string((int)kLiteRtQualcommHtpPerformanceModeBurst) + "\n" +
           "dsp_performance_mode = " +
           std::to_string((int)kLiteRtQualcommDspPerformanceModeBurst) + "\n" +
           // Faster HTP context initialization (QAIRT 2.47 on; LiteRT 2.4
           // reads the key, older runtimes ignore it).  Qualcomm warns it
           // slows other graphs inferring meanwhile; a session here is the
           // only graph on the NPU while it initializes, and a timed loop
           // never overlaps a creation.
           "htp_context_init_acceleration = true\n";
    return "qualcomm";
  }
  if (vendor == "Google")
  {
    toml = "performance_mode = " +
           std::to_string((int)kLiteRtGoogleTensorOptionsPerformanceModeBurst) + "\n";
    return "google_tensor";
  }
  if (vendor == "MediaTek")
  {
    toml = "performance_mode = " +
           std::to_string((int)kLiteRtMediatekNeuronAdapterPerformanceModeNeuronPreferTurboBoost) +
           "\n";
    return "mediatek";
  }
  return nullptr;
}

// The options of a session on `dev` under `cfg`: the accelerator to compile for,
// and what that accelerator is asked.  False with what failed and its status.
bool setOptions(const LitertRuntime &rt, const litert_device_info_t &dev, const LitertSessionConfig &cfg, bool webGpu,
                LiteRtOptions &options, std::string &what, LiteRtStatus &st)
{
  st = rt.api.LiteRtCreateOptions(&options);
  if (st != kLiteRtStatusOk)
  {
    what = "LiteRT could not create options";
    return false;
  }

  LiteRtHwAcceleratorSet accel = kLiteRtHwAcceleratorCpu;
  switch (dev.accel)
  {
  case LitertAccel::Cpu: accel = kLiteRtHwAcceleratorCpu; break;
  case LitertAccel::Gpu: accel = kLiteRtHwAcceleratorGpu; break;
  case LitertAccel::Npu: accel = kLiteRtHwAcceleratorNpu; break;
  }
  st = rt.api.LiteRtSetOptionsHardwareAccelerators(options, accel);
  if (st != kLiteRtStatusOk)
  {
    what = "LiteRT rejected the accelerator selection";
    return false;
  }

  bool ok = true;
  if (dev.accel == LitertAccel::Cpu)
  {
    // Under both identifiers the CPU accelerator has read: "xnnpack" up to
    // LiteRT 2.3, "cpu_options" from 2.4.  A runtime ignores the one it does
    // not know, and without the one it does XNNPACK runs one thread -- 2.4.1
    // read a seventh of 2.3.0's rates on an M1 Pro.
    for (const char *identifier : {"cpu_options", "xnnpack"})
      ok = ok && addOpaque(rt, options, identifier, cpuOptions(cfg), what);
  }
  else if (dev.accel == LitertAccel::Gpu)
  {
    const std::string toml = gpuOptions(cfg, webGpu);
    ok = toml.empty() || addOpaque(rt, options, "gpu_options", toml, what);
  }
  else
  {
    std::string toml;
    const char *identifier = npuOptions(dev.vendor, toml);
    ok = !identifier || addOpaque(rt, options, identifier, toml, what);
  }
  if (ok && cfg.profile)
    ok = addOpaque(rt, options, "runtime_options_string", "enable_profiling = true\n", what);
  if (!ok)
    st = kLiteRtStatusErrorInvalidArgument;
  return ok;
}

} // namespace

std::unique_ptr<LitertSession> LitertSession::create(const LitertRuntime &rt,
                                                     const litert_device_info_t &dev,
                                                     xpupeak_tflite::TfliteBytes &&model,
                                                     const LitertSessionConfig &cfg,
                                                     std::string &error)
{
  // Every build states its plan first (include/common/ml/ml_build.h).
  error = xpupeak::mlBuildUnguarded();
  if (!error.empty())
    return nullptr;
  installSink(rt);
  litertDrainLog(rt);   // whatever an earlier failure left behind is not ours

  std::unique_ptr<LitertSession> s(new LitertSession());
  s->rt_ = &rt;
  s->bytes_ = std::move(model);
  s->profile_ = cfg.profile;
  s->accel_ = dev.accel;
  s->accelName_ = litertAccelName(dev.accel);
  const bool webGpu = dev.accel == LitertAccel::Gpu && dev.vendor == "WebGPU";
  if (webGpu)
    s->runsPerRead_ = kWebGpuRunsPerRead;

  s->env_ = environmentFor(rt, dev.accel, error);
  if (!s->env_)
    return nullptr;
  s->holdsEnv_ = true;

  std::string console, what;
  LiteRtStatus st = kLiteRtStatusOk;
  if (!setOptions(rt, dev, cfg, webGpu, s->options_, what, st) || !s->compile(console, what, st) ||
      !s->allocateBuffers(what, st))
  {
    error = creationError(rt, dev.accel, s->accelName_, what, st, console);
    return nullptr;
  }
  return s;
}

// Loads and compiles the model, `console` what the runtime printed meanwhile,
// and reads what it said of the result.
bool LitertSession::compile(std::string &console, std::string &what, LiteRtStatus &st)
{
  // Muted and captured: a kernel that refuses a type says so on stderr
  // through TFLite's error reporter, and that sentence is the row's reason.
  const auto t0 = Clock::now();
  {
    xpupeak::ScopedConsoleMute mute(xpupeak::ScopedConsoleMute::Capture::Always);
    st = rt_->api.LiteRtCreateModelFromBuffer(env_, bytes_.data(), bytes_.size(), &model_);
    if (st != kLiteRtStatusOk || !model_)
      what = "LiteRT could not load the model";
    else
    {
      st = rt_->api.LiteRtCreateCompiledModel(env_, model_, options_, &compiled_);
      if (st != kLiteRtStatusOk || !compiled_)
        what = "LiteRT could not compile the model for the " + accelName_;
    }
    mute.finish();
    console = mute.text();
  }
  if (!what.empty())
    return false;
  createUs = elapsedUs(t0);
  creationLog_ = console + litertDrainLog(*rt_);
  noteRoutine(accel_, creationLog_);
  noteCreate(accel_, createUs);
  took_ = partitionWords(creationLog_, accelName_);
  // Since 2.3.0 the OpenCL accelerator runs on OpenGL ES where there is no
  // OpenCL, and says so ("OpenCL not supported on this platform. Using
  // OpenGL instead.", ml_drift_cl_gl_accelerator.cc).  Whether its buffer
  // requirements then still list OpenCL memory is unverified; what it said is
  // not, so it names the API ahead of them.
  if (accel_ == LitertAccel::Gpu &&
      (creationLog_.find("Using OpenGL instead") != std::string::npos ||
       litertEnvironmentLog(accel_).find("Using OpenGL instead") != std::string::npos))
    gpuBackend_ = "OpenGL";
  // Where a session's time went, for the run log: the host generating the
  // model against the runtime loading and compiling it.  On a phone both
  // can dwarf the measurement that follows.
  XPUPEAK_VLOG("litert: %s: %.1f MB built in %.0f ms, loaded and compiled for the %s in %.0f ms\n",
               bytes_.description.c_str(), (double)bytes_.size() / 1048576.0, bytes_.buildUs / 1000.0,
               accelName_.c_str(), createUs / 1000.0);
  if (accel_ != LitertAccel::Cpu)
    readPlacement();
  return true;
}

// Every operation on the accelerator, by the runtime's own count.  The
// older answer counts what any delegate took, the CPU's XNNPACK one
// included; ABI 1.1.0's also requires that the CPU took nothing, which is
// the claim a GPU or NPU row makes, so it is asked as well where the
// runtime has it.
void LitertSession::readPlacement()
{
  bool full = false;
  LiteRtStatus st = rt_->api.LiteRtCompiledModelIsFullyAccelerated(compiled_, &full);
  fullyAccelerated_ = (st == kLiteRtStatusOk) && full;
  if (fullyAccelerated_ && rt_->api.LiteRtCompiledModelIsNonCpuFullyAccelerated)
  {
    bool nonCpu = false;
    st = rt_->api.LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled_, &nonCpu);
    fullyAccelerated_ = (st == kLiteRtStatusOk) && nonCpu;
  }
  const std::string placed = delegationWords(*rt_, compiled_);
  if (!placed.empty())
    XPUPEAK_VLOG("litert: %s: %s\n", bytes_.description.c_str(), placed.c_str());
  if (!fullyAccelerated_)
    placed_ = placed;
}

// Sizes and types come from the model LiteRT parsed; the requirements from
// the compiled model say which memory the accelerator wants them in, and
// a managed buffer of that kind is what a real application would use.
bool LitertSession::allocateBuffers(std::string &what, LiteRtStatus &st)
{
  auto fail = [&](const char *why, LiteRtStatus status) {
    what = why;
    st = status;
    return false;
  };
  LiteRtParamIndex mainIdx = 0;
  LiteRtSubgraph sg = nullptr;
  if (rt_->api.LiteRtGetMainModelSubgraphIndex(model_, &mainIdx) != kLiteRtStatusOk ||
      rt_->api.LiteRtGetModelSubgraph(model_, mainIdx, &sg) != kLiteRtStatusOk || !sg)
    return fail("LiteRT could not find the model's main subgraph", kLiteRtStatusErrorNotFound);

  LiteRtParamIndex nIn = 0, nOut = 0;
  rt_->api.LiteRtGetNumSubgraphInputs(sg, &nIn);
  rt_->api.LiteRtGetNumSubgraphOutputs(sg, &nOut);

  for (LiteRtParamIndex i = 0; i < nIn + nOut; i++)
  {
    const bool isIn = i < nIn;
    const LiteRtParamIndex idx = isIn ? i : i - nIn;
    LiteRtTensor tensor = nullptr;
    st = isIn ? rt_->api.LiteRtGetSubgraphInput(sg, idx, &tensor)
              : rt_->api.LiteRtGetSubgraphOutput(sg, idx, &tensor);
    if (st != kLiteRtStatusOk || !tensor)
      return fail("LiteRT could not read a model tensor", st);
    LiteRtRankedTensorType type;
    std::memset(&type, 0, sizeof type);
    st = rt_->api.LiteRtGetRankedTensorType(tensor, &type);
    if (st != kLiteRtStatusOk)
      return fail("LiteRT could not read a tensor's type", st);

    LiteRtTensorBufferRequirements req = nullptr;
    st = isIn ? rt_->api.LiteRtGetCompiledModelInputBufferRequirements(compiled_, 0, idx, &req)
              : rt_->api.LiteRtGetCompiledModelOutputBufferRequirements(compiled_, 0, idx, &req);
    if (st != kLiteRtStatusOk || !req)
      return fail("LiteRT could not report a buffer requirement", st);

    if (accel_ == LitertAccel::Gpu && gpuBackend_.empty())
      gpuBackend_ = gpuBackendFromRequirements(*rt_, req);

    LiteRtTensorBuffer buf = nullptr;
    st = rt_->api.LiteRtCreateManagedTensorBufferFromRequirements(env_, &type, req, &buf);
    if (st != kLiteRtStatusOk || !buf)
      return fail("LiteRT could not allocate a tensor buffer", st);
    size_t packed = 0;
    rt_->api.LiteRtGetTensorBufferPackedSize(buf, &packed);
    if (isIn)
    {
      inputs_.push_back(buf);
      inputBytes_.push_back(packed);
    }
    else
    {
      outputs_.push_back(buf);
      outputBytes_.push_back(packed);
    }
  }
  return true;
}

LitertSession::~LitertSession()
{
  if (!rt_)
    return;
  for (auto b : inputs_)
    rt_->api.LiteRtDestroyTensorBuffer(b);
  for (auto b : outputs_)
    rt_->api.LiteRtDestroyTensorBuffer(b);
  if (compiled_)
    rt_->api.LiteRtDestroyCompiledModel(compiled_);
  if (model_)
    rt_->api.LiteRtDestroyModel(model_);
  if (options_)
    rt_->api.LiteRtDestroyOptions(options_);
  if (holdsEnv_)
    releaseEnvironment(accel_);
  litertDrainLog(*rt_);
}

std::string LitertSession::offDevice() const
{
  if (fullyAccelerated_)
    return std::string();
  std::string why = took_;
  if (!placed_.empty())
    why += (why.empty() ? "" : "; ") + placed_;
  return "LiteRT handed part of this graph back to the CPU: the " + accelName_ +
         " accelerator did not take every operation" + (why.empty() ? "" : " (" + why + ")") +
         ", so this would not be a " + accelName_ + " number";
}

bool LitertSession::writeInput(size_t i, const void *data, size_t bytes, std::string &error)
{
  if (i >= inputs_.size())
  {
    error = "no input " + std::to_string(i);
    return false;
  }
  if (bytes != inputBytes_[i])
  {
    error = "input " + std::to_string(i) + " is " + std::to_string(inputBytes_[i]) +
            " bytes, not " + std::to_string(bytes);
    return false;
  }
  void *p = nullptr;
  LiteRtStatus st = rt_->api.LiteRtLockTensorBuffer(inputs_[i], &p, kLiteRtTensorBufferLockModeWrite);
  if (st != kLiteRtStatusOk || !p)
  {
    error = "LiteRT could not map an input buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  std::memcpy(p, data, bytes);
  st = rt_->api.LiteRtUnlockTensorBuffer(inputs_[i]);
  if (st != kLiteRtStatusOk)
  {
    error = "LiteRT could not unmap an input buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  return true;
}

bool LitertSession::run(std::string &error)
{
  // The CPU path prepares its kernels on the first inference rather than at
  // compile time, and a kernel that refuses a type says so on stderr then
  // ("input->type != kTfLiteFloat32 (BFLOAT16 != FLOAT32)").  The first run
  // is therefore muted and captured like creation is; every later one runs
  // bare, since a mute is two dup2 calls that a timed loop must not pay.
  std::string console;
  LiteRtStatus st;
  if (!ran_)
  {
    ran_ = true;
    const auto t0 = Clock::now();
    xpupeak::ScopedConsoleMute mute(xpupeak::ScopedConsoleMute::Capture::Always);
    st = rt_->api.LiteRtRunCompiledModel(compiled_, 0, inputs_.size(), inputs_.data(),
                                         outputs_.size(), outputs_.data());
    mute.finish();
    console = mute.text();
    if (st == kLiteRtStatusOk)
    {
      std::string ignored;
      sync(ignored);   // the first run's time is to completion, like the rest
    }
    firstRunUs = elapsedUs(t0);
    XPUPEAK_VLOG("litert: %s: first inference %.0f ms\n", bytes_.description.c_str(), firstRunUs / 1000.0);
  }
  else
    st = rt_->api.LiteRtRunCompiledModel(compiled_, 0, inputs_.size(), inputs_.data(),
                                         outputs_.size(), outputs_.data());
  if (st != kLiteRtStatusOk)
  {
    // Whole, as for a failed creation.
    if (!console.empty() && xpupeak::verboseEnabled())
      XPUPEAK_VLOG("litert: console during the first inference:\n%s", console.c_str());
    const std::string logged = console + litertDrainLog(*rt_);
    error = "inference failed: " + litertStatusText(*rt_, st);
    const std::string why = lastLines(logged, accel_);
    if (!why.empty())
      error += " (" + why + ")";
    return false;
  }
  return true;
}

bool LitertSession::sync(std::string &error)
{
  if (outputs_.empty())
    return true;
  void *p = nullptr;
  LiteRtStatus st = rt_->api.LiteRtLockTensorBuffer(outputs_[0], &p, kLiteRtTensorBufferLockModeRead);
  if (st != kLiteRtStatusOk)
  {
    error = "LiteRT could not wait for an inference: " + litertStatusText(*rt_, st);
    return false;
  }
  st = rt_->api.LiteRtUnlockTensorBuffer(outputs_[0]);
  if (st != kLiteRtStatusOk)
  {
    error = "LiteRT could not unmap an output buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  return true;
}

double LitertSession::timeRuns(unsigned n, std::string &error, bool syncEach)
{
  if (n == 0)
    return 0.0;
  // A read after every run, after every runsPerRead_ (0: no such limit), and
  // after the batch's last.
  const unsigned every = syncEach ? 1 : runsPerRead_;
  unsigned pending = 0;
  const auto t0 = Clock::now();
  for (unsigned i = 0; i < n; i++)
  {
    if (!run(error))
      return -1.0;
    if (++pending == every || i + 1 == n)
    {
      if (!sync(error))
        return -1.0;
      pending = 0;
    }
  }
  return elapsedUs(t0) / n;
}

bool LitertSession::outputBytes(size_t i, std::vector<uint8_t> &out, std::string &error)
{
  if (i >= outputs_.size())
  {
    error = "no output " + std::to_string(i);
    return false;
  }
  void *p = nullptr;
  LiteRtStatus st = rt_->api.LiteRtLockTensorBuffer(outputs_[i], &p, kLiteRtTensorBufferLockModeRead);
  if (st != kLiteRtStatusOk || !p)
  {
    error = "LiteRT could not map an output buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  out.assign(static_cast<const uint8_t *>(p), static_cast<const uint8_t *>(p) + outputBytes_[i]);
  st = rt_->api.LiteRtUnlockTensorBuffer(outputs_[i]);
  if (st != kLiteRtStatusOk)
  {
    error = "LiteRT could not unmap an output buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  return true;
}

bool LitertSession::fillOutput(size_t i, uint8_t byte, std::string &error)
{
  if (i >= outputs_.size())
  {
    error = "no output " + std::to_string(i);
    return false;
  }
  void *p = nullptr;
  LiteRtStatus st = rt_->api.LiteRtLockTensorBuffer(outputs_[i], &p, kLiteRtTensorBufferLockModeWrite);
  if (st != kLiteRtStatusOk || !p)
  {
    error = "LiteRT could not map an output buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  std::memset(p, byte, outputBytes_[i]);
  st = rt_->api.LiteRtUnlockTensorBuffer(outputs_[i]);
  if (st != kLiteRtStatusOk)
  {
    error = "LiteRT could not unmap an output buffer: " + litertStatusText(*rt_, st);
    return false;
  }
  return true;
}

std::vector<std::string> LitertSession::profileOps(std::string &error, bool *runFailed)
{
  std::vector<std::string> out;
  if (runFailed)
    *runFailed = false;
  if (!profile_ || !rt_->api.LiteRtCompiledModelGetProfiler || !rt_->api.LiteRtStartProfiler ||
      !rt_->api.LiteRtStopProfiler || !rt_->api.LiteRtGetNumProfilerEvents ||
      !rt_->api.LiteRtGetProfilerEvents)
  {
    error = "profiling is not available";
    return out;
  }
  LiteRtProfiler prof = nullptr;
  if (rt_->api.LiteRtCompiledModelGetProfiler(compiled_, &prof) != kLiteRtStatusOk || !prof)
  {
    error = "LiteRT exposes no profiler for this model";
    return out;
  }
  if (rt_->api.LiteRtResetProfiler)
    rt_->api.LiteRtResetProfiler(prof);
  rt_->api.LiteRtStartProfiler(prof);
  const bool ok = run(error);
  rt_->api.LiteRtStopProfiler(prof);
  if (!ok)
  {
    if (runFailed)
      *runFailed = true;
    return out;
  }
  int n = 0;
  if (rt_->api.LiteRtGetNumProfilerEvents(prof, &n) != kLiteRtStatusOk || n <= 0)
    return out;
  std::vector<ProfiledEventData> events((size_t)n);
  if (rt_->api.LiteRtGetProfilerEvents(prof, n, events.data()) != kLiteRtStatusOk)
    return out;
  for (const auto &e : events)
  {
    if (!(e.event_type & (OPERATOR_INVOKE_EVENT | DELEGATE_OPERATOR_INVOKE_EVENT |
                          DELEGATE_PROFILED_OPERATOR_INVOKE_EVENT)))
      continue;
    std::string line = e.tag ? e.tag : "?";
    switch (e.event_source)
    {
    case TFLITE_INTERPRETER: line += " [interpreter]"; break;
    case TFLITE_DELEGATE: line += " [delegate]"; break;
    case LITERT: line += " [litert]"; break;
    }
    out.push_back(line);
  }
  return out;
}

#endif // ENABLE_LITERT
