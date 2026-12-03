#include <common/options.h>
#include <common/benchmark_enums.h>
#include <common/hardware_link.h>  // parseProcessorId
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <version.h>

// The command line has three kinds of selection flag, all spelt the same
// way: --<x> runs only what is named (an allow-list; several combine) and
// --no-<x> subtracts.  Backends say WHERE, categories and tests say WHAT,
// and the two are independent -- a test flag applies to every backend that
// runs.  So there is no --cuda-gemm or --onnx-gemm: `--cuda --gemm` is
// cuBLASLt and `--onnx --gemm` is a MatMul through an execution provider.
//
// Every flag parses in every build.  A script that says --no-cuda must work
// on a Mac, and the GUI emits the same argv on every platform.  A backend
// that is not built in is simply absent from the run (and named, when it
// was asked for -- see CliOptions::requestedButNotBuilt); a test no built-in
// backend implements runs nothing.

// ---- Backend table --------------------------------------------------------

#ifdef ENABLE_OPENCL
#define XPUPEAK_BUILT_OPENCL true
#else
#define XPUPEAK_BUILT_OPENCL false
#endif
#ifdef ENABLE_VULKAN
#define XPUPEAK_BUILT_VULKAN true
#else
#define XPUPEAK_BUILT_VULKAN false
#endif
#ifdef ENABLE_CUDA
#define XPUPEAK_BUILT_CUDA true
#else
#define XPUPEAK_BUILT_CUDA false
#endif
#ifdef ENABLE_ROCM
#define XPUPEAK_BUILT_ROCM true
#else
#define XPUPEAK_BUILT_ROCM false
#endif
#ifdef ENABLE_METAL
#define XPUPEAK_BUILT_METAL true
#else
#define XPUPEAK_BUILT_METAL false
#endif
#ifdef ENABLE_ONEAPI
#define XPUPEAK_BUILT_ONEAPI true
#else
#define XPUPEAK_BUILT_ONEAPI false
#endif
#ifdef ENABLE_CPU
#define XPUPEAK_BUILT_CPU true
#else
#define XPUPEAK_BUILT_CPU false
#endif
#ifdef ENABLE_ONNX
#define XPUPEAK_BUILT_ONNX true
#else
#define XPUPEAK_BUILT_ONNX false
#endif
#ifdef ENABLE_COREML
#define XPUPEAK_BUILT_COREML true
#else
#define XPUPEAK_BUILT_COREML false
#endif
#ifdef ENABLE_LITERT
#define XPUPEAK_BUILT_LITERT true
#else
#define XPUPEAK_BUILT_LITERT false
#endif
#ifdef ENABLE_WEBGPU
#define XPUPEAK_BUILT_WEBGPU true
#else
#define XPUPEAK_BUILT_WEBGPU false
#endif

struct BackendRow
{
  BackendInfo info;
  const char *blurb; // one line for --help
};

// Indexed by Backend: one row per enum value, in enum order, which the
// static_asserts below enforce so a row can never describe the wrong
// backend.
static constexpr BackendRow backendTable[] = {
    {{Backend::Cuda, "CUDA", "cuda", XPUPEAK_BUILT_CUDA}, "CUDA"},
    {{Backend::Rocm, "ROCm", "rocm", XPUPEAK_BUILT_ROCM}, "ROCm/HIP"},
    {{Backend::Metal, "Metal", "metal", XPUPEAK_BUILT_METAL}, "Metal"},
    {{Backend::Oneapi, "oneAPI", "oneapi", XPUPEAK_BUILT_ONEAPI}, "oneAPI/SYCL"},
    {{Backend::Vulkan, "Vulkan", "vulkan", XPUPEAK_BUILT_VULKAN}, "Vulkan"},
    {{Backend::OpenCL, "OpenCL", "opencl", XPUPEAK_BUILT_OPENCL}, "OpenCL"},
    {{Backend::WebGPU, "WebGPU", "webgpu", XPUPEAK_BUILT_WEBGPU}, "WebGPU"},
    {{Backend::Cpu, "CPU", "cpu", XPUPEAK_BUILT_CPU}, "native CPU"},
    {{Backend::Coreml, "CoreML", "coreml", XPUPEAK_BUILT_COREML}, "Core ML (Apple Neural Engine / GPU / CPU)"},
    {{Backend::Litert, "LiteRT", "litert", XPUPEAK_BUILT_LITERT}, "LiteRT (NPU / GPU / CPU accelerators; Android's native AI runtime)"},
    {{Backend::Onnx, "ONNX", "onnx", XPUPEAK_BUILT_ONNX}, "ONNX Runtime (NPU / GPU / CPU via execution providers)"},
};
static constexpr int numBackends = sizeof(backendTable) / sizeof(backendTable[0]);
static_assert(numBackends == static_cast<int>(Backend::COUNT),
              "backendTable must have one row per Backend");

static constexpr bool backendTableInEnumOrder()
{
  for (int i = 0; i < numBackends; i++)
    if (backendTable[i].info.id != static_cast<Backend>(i))
      return false;
  return true;
}
static_assert(backendTableInEnumOrder(),
              "backendTable rows must be in Backend enum order");

const BackendInfo &backendInfo(Backend b)
{
  return backendTable[static_cast<size_t>(b)].info;
}

std::vector<Backend> CliOptions::requestedButNotBuilt() const
{
  std::vector<Backend> out;
  for (int i = 0; i < numBackends; i++)
    if (requestedBackends.test(static_cast<size_t>(i)) && !backendTable[i].info.builtIn)
      out.push_back(backendTable[i].info.id);
  return out;
}

// ---- Category and test tables ------------------------------------------------

struct CategoryFlag
{
  const char *name;
  Category cat;
  const char *blurb;
};

static const CategoryFlag categoryFlags[] = {
    {"compute", Category::Compute, "arithmetic, matrix engines and library GEMM (flops / ops)"},
    {"crypto", Category::Crypto, "crypto/hash silicon (bps)"},
    {"string", Category::String, "string/text processing (bps)"},
    {"bandwidth", Category::Bandwidth, "memory and transfer bandwidth (bps)"},
    {"latency", Category::Latency, "launch, memory and micro-architectural latency (s)"},
    {"ai", Category::Ai, "AI composites: the transformer block (flops, bps, s)"},
};
static const int numCategoryFlags = sizeof(categoryFlags) / sizeof(categoryFlags[0]);

struct TestFlag
{
  const char *name; // flag suffix; e.g. "gemm" matches --gemm / --no-gemm
  Benchmark test;
  const char *blurb;
};

// --help groups these by categoryOf(test), in table order within a group,
// so a test can never be listed under the wrong heading.
//
// A flag's name is also its family's in every result file (`benchmark`,
// docs/format-v4.md § Families), and a family never changes its name once
// 4.0.0 ships: a reader groups and compares by it.  A new spelling for the
// command line is an alias beside the old one, never a rename.
static const TestFlag testFlags[] = {
    {"single-precision-compute", Benchmark::ComputeSP, "fp32"},
    {"half-precision-compute", Benchmark::ComputeHP, "fp16"},
    {"double-precision-compute", Benchmark::ComputeDP, "fp64"},
    {"mixed-precision-compute", Benchmark::ComputeMP, "fp16 inputs, fp32 accumulate"},
    {"bfloat16-compute", Benchmark::ComputeBF16, "bf16"},
    {"integer-compute", Benchmark::ComputeInt, "int32"},
    {"integer-compute-fast", Benchmark::ComputeIntFast, "24-bit integer (mad24)"},
    {"integer-compute-char", Benchmark::ComputeChar, "8-bit integer vectors"},
    {"integer-compute-short", Benchmark::ComputeShort, "16-bit integer vectors"},
    {"int8-dot-product-compute", Benchmark::ComputeInt8DP, "int8 dot product (DP4a / VNNI / SDOT / dot())"},
    {"int16-dot-product-compute", Benchmark::ComputeInt16DP, "int16 dot product (x86 VNNI)"},
    {"fp8-dot-product-compute", Benchmark::ComputeFP8DP, "fp8 dot product (ARM FP8)"},
    {"divide-sqrt-compute", Benchmark::ComputeDivSqrt, "fp divide and sqrt throughput"},
    {"integer-divide-compute", Benchmark::ComputeIntDiv, "64-bit integer divide throughput"},
    {"matrix-compute", Benchmark::MatrixCompute, "matrix engine via intrinsics: tensor cores, MFMA/WMMA,\n"
                                                 "coopmat, simdgroup_matrix, joint_matrix, AMX/SME"},
    {"gemm", Benchmark::Gemm, "the vendor library's tuned matmul: cuBLASLt, hipBLASLt,\n"
                              "oneMKL, MPS, Accelerate, ONNX MatMul, Core ML"},
    {"attention", Benchmark::Attention, "scaled-dot-product attention through the vendor library"},
    {"convolution", Benchmark::Conv, "2-D convolution peak through a graph runtime"},
    {"numeric-error", Benchmark::NumericError, "accuracy cost of each dtype vs an fp32 reference (ppm)"},
    {"smt-scaling", Benchmark::SmtScaling, "fp32 FMA at one thread per core vs every SMT thread"},

    {"aes", Benchmark::CryptoAes, "AES-128 (AES-NI / VAES / ARM AES)"},
    {"sha256", Benchmark::CryptoSha256, "SHA-256 (SHA-NI / ARM SHA2)"},
    {"sha512", Benchmark::CryptoSha512, "SHA-512 (ARM SHA512)"},
    {"crc32c", Benchmark::CryptoCrc32c, "CRC32-C"},
    {"string-scan", Benchmark::StringScan, "memchr-style SIMD byte scan"},
    {"utf8-validate", Benchmark::Utf8Validate, "UTF-8 validation (PSHUFB / TBL)"},

    {"global-memory-bandwidth", Benchmark::GlobalBW, "device memory"},
    {"local-memory-bandwidth", Benchmark::LocalBW, "work-group local / shared memory"},
    {"image-memory-bandwidth", Benchmark::ImageBW, "image / texture memory"},
    {"transfer-bandwidth", Benchmark::TransferBW, "host <-> device, each direction"},
    {"tensor-bandwidth", Benchmark::TensorBW, "resident-tensor read through a graph runtime"},
    {"activation", Benchmark::Activation, "softmax / layer-norm / SiLU throughput through a graph\n"
                                          "runtime"},
    {"cache-bandwidth", Benchmark::CacheBandwidth, "per cache level and DRAM"},
    {"texture-sample", Benchmark::TextureSample, "bilinear texel rate"},

    {"kernel-launch-latency", Benchmark::KernelLatency, "the fixed cost of one submission: a kernel launch, a\n"
                                                        "session run, a prediction"},
    {"memory-latency", Benchmark::MemoryLatency, "pointer chase per memory level, MLP and TLB"},
    {"atomics", Benchmark::Atomics, "atomic fetch-add, uncontended and contended"},
    {"branch-penalty", Benchmark::BranchPenalty, "branch mispredict cost"},
    {"store-forward", Benchmark::StoreForward, "store-to-load forwarding round trip"},

    {"transformer-block", Benchmark::TransformerBlock, "one decoder block: prefill, decode and latency at each\n"
                                                       "precision"},
};
static const int numTestFlags = sizeof(testFlags) / sizeof(testFlags[0]);
static_assert(numTestFlags == static_cast<int>(Benchmark::COUNT),
              "every Benchmark needs exactly one flag");

const char *benchmarkFlag(Benchmark b)
{
  for (int t = 0; t < numTestFlags; t++)
    if (testFlags[t].test == b)
      return testFlags[t].name;
  return "";
}

bool benchmarkFromFlag(const std::string &flag, Benchmark &out)
{
  for (int t = 0; t < numTestFlags; t++)
    if (flag == testFlags[t].name)
    {
      out = testFlags[t].test;
      return true;
    }
  return false;
}

bool backendFromName(const std::string &name, Backend &out)
{
  for (int i = 0; i < numBackends; i++)
    if (name == backendTable[i].info.name)
    {
      out = backendTable[i].info.id;
      return true;
    }
  return false;
}

// ---- Help ---------------------------------------------------------------------

// One help entry: the flag, padded to the description column, then the
// text; a '\n' inside the text continues on the next line at that column.
static void helpLine(std::string &s, const std::string &flag, const char *text,
                     int indent = 2)
{
  const size_t column = 33;
  s += std::string(static_cast<size_t>(indent), ' ');
  s += flag;
  if (flag.size() + static_cast<size_t>(indent) + 2 > column)
  {
    s += "\n";
    s += std::string(column, ' ');
  }
  else
  {
    s += std::string(column - flag.size() - static_cast<size_t>(indent), ' ');
  }
  for (const char *c = text; *c; c++)
  {
    s += *c;
    if (*c == '\n')
      s += std::string(column, ' ');
  }
  s += "\n";
}

// ---- Program name ------------------------------------------------------------

static std::string &programNameSlot()
{
  static std::string name = "xpupeak";
  return name;
}

void setProgramName(const char *argv0)
{
  std::string name = argv0 ? argv0 : "";
#ifdef _WIN32
  const size_t sep = name.find_last_of("/\\:");
#else
  const size_t sep = name.find_last_of('/');
#endif
  if (sep != std::string::npos)
    name.erase(0, sep + 1);
  // Less .exe, however the shell spelt it.
  if (name.size() > 4)
  {
    std::string ext = name.substr(name.size() - 4);
    for (char &c : ext)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".exe")
      name.resize(name.size() - 4);
  }
  programNameSlot() = name.empty() ? "xpupeak" : name;
}

const char *programName() { return programNameSlot().c_str(); }

static std::string helpText()
{
  std::string s;
  s += std::string("\n ") + programName() + " [OPTIONS]\n";
  s += "\n";
  s += " Selection flags come in pairs: --<x> runs only what is named (an allow-list;\n";
  s += " several combine) and --no-<x> subtracts.  Backends say where, categories and\n";
  s += " tests say what, and a test flag applies to every backend that runs.\n";
  s += "\n";
  s += " GLOBAL OPTIONS:\n";
  helpLine(s, "-h, --help", "display help message");
  helpLine(s, "-v, --version", "display version");
  helpLine(s, "-i, --iters num", "force a fixed iter count (overrides --max-time-gpu calibration)");
  helpLine(s, "-w, --warmup num", "number of warm-up kernel runs before timing (default: 2)");
  helpLine(s, "--max-time-gpu ms", "how long a GPU may be kept busy in one go (default:\n"
                                   "500 ms): every backend but CPU, ONNX Runtime, LiteRT\n"
                                   "and Core ML sizes a test's timed phase to it.  Set it\n"
                                   "lower if you hit a GPU watchdog");
  helpLine(s, "--max-time-ml-gpu ms", "the longest one run of ONNX Runtime, LiteRT or Core ML\n"
                                      "may keep a GPU busy (default: 1000 ms): a GPU's size\n"
                                      "sweep stops before one run would take longer.  Set it\n"
                                      "lower if you hit a GPU watchdog");
  helpLine(s, "--max-time-cpu ms", "per-test time budget for the CPU backend (default: 2000 ms)");
  helpLine(s, "--verbose", "print backend debug logs (kernel build logs, API errors);\n"
                           "with -o, record them in the file's log, with the device\n"
                           "inventory, so the file alone can be debugged");
  helpLine(s, "--describe", "explain what each test and each reading measures");
  helpLine(s, "--list-devices", "list the system, each processor and the devices that\n"
                                "reach it -- the names --devices takes -- then exit;\n"
                                "with --verbose, each one's detail");
  helpLine(s, "-o, --output file", "save results to a JSON file");
  helpLine(s, "--resume file", "continue a run that was saved to this file and ended\n"
                               "part-way or was cancelled: only what it had not\n"
                               "finished runs, with the options it started with, into\n"
                               "the same file.  Its checkpoint, the name with\n"
                               ".partial.json for .json, names the run too");
  helpLine(s, "--skip-crashed", "with --resume, for a run that crashed: record the test\n"
                                "it died in instead of running it again");
  helpLine(s, "--compare file", "compare this run with a saved one: beside each row, its\n"
                                "reading there on the same device (backend, name, and\n"
                                "which of that name); then the processors paired by kind\n"
                                "and model, their headlines and, for two different parts,\n"
                                "every measure both have.  Two revisions of one test say\n"
                                "\"method changed\"");
  helpLine(s, "--summary", "after the run, each processor's headlines: its peak\n"
                           "floating-point and integer compute and memory bandwidth,\n"
                           "the best reading over every backend, as the app's\n"
                           "Summary shows them");
  helpLine(s, "--annotate key=value", "a fact only you know, saved in the file's annotations\n"
                                      "(repeatable): system.name, cooling, power_limit,\n"
                                      "overclock, memory, gpu_board, notes, or a key of\n"
                                      "your own");
  helpLine(s, "--onnx-lib path", "the ONNX Runtime library to load; decides which\n"
                                 "providers exist before anything below adds more\n"
                                 "(default: the platform's conventional names)");
  helpLine(s, "--onnx-ep NAME=path", "add one more provider the loaded runtime does not\n"
                                     "include -- most vendor NPUs ship this way now, e.g.\n"
                                     "QNNExecutionProvider=<dir>/onnxruntime_providers_qnn.dll\n"
                                     "(ONNX Runtime 1.22+; repeatable)");
#ifdef _WIN32
  helpLine(s, "--onnx-winml [path]", "Windows 11 24H2+: install and add those same vendor\n"
                                     "providers automatically, from the Microsoft Store,\n"
                                     "instead of naming them with --onnx-ep; path names\n"
                                     "Microsoft.Windows.AI.MachineLearning.dll or its\n"
                                     "directory (default: beside the loaded runtime, then\n"
                                     "the executable)");
#endif
  helpLine(s, "--litert-lib path", "LiteRT shared library (libLiteRt) to load\n"
                                   "(default: the platform's conventional names)");
  helpLine(s, "--litert-npu-dir dir", "where LiteRT's NPU dispatch / compiler-plugin\n"
                                      "libraries and the vendor runtime are (default: beside\n"
                                      "the LiteRT library)");
  helpLine(s, "--webgpu-lib path", "WebGPU shared library to load\n"
                                   "(default: the platform's conventional names)");
  s += "\n";
  s += " BACKENDS (--<backend> / --no-<backend>; default: every one in this build):\n";
  for (int i = 0; i < numBackends; i++)
  {
    std::string text = backendTable[i].blurb;
    if (!backendTable[i].info.builtIn)
      text += "  (not in this build)";
    helpLine(s, std::string("--") + backendTable[i].info.flag, text.c_str());
  }
  s += "\n";
  s += " DEVICES (default: every device of every backend that runs):\n";
  helpLine(s, "--devices list", "run only these devices: comma-separated backend:index\n"
                                "items, or processor ids for every device on that\n"
                                "processor, exactly as --list-devices prints them\n"
                                "(e.g. --devices cuda:0,vulkan:1 or --devices gpu0)");
  s += "\n";
  s += " CATEGORIES (--<category> / --no-<category>; default: all):\n";
  for (int i = 0; i < numCategoryFlags; i++)
    helpLine(s, std::string("--") + categoryFlags[i].name, categoryFlags[i].blurb);
  s += "\n";
  s += " TESTS (--<test> / --no-<test>; default: every test a backend supports):\n";
  for (int c = 0; c < numCategoryFlags; c++)
  {
    s += "  ";
    s += categoryFlags[c].name;
    s += "\n";
    for (int t = 0; t < numTestFlags; t++)
      if (categoryOf(testFlags[t].test) == categoryFlags[c].cat)
        helpLine(s, std::string("--") + testFlags[t].name, testFlags[t].blurb, 3);
  }
  s += "\n";
  return s;
}

static void printHelpAndExit(int code)
{
  std::cout << helpText();
  std::cout.flush();
  std::exit(code);
}

// ---- Value parsing ---------------------------------------------------------------

static bool parseUnsignedLongArg(const char *arg, unsigned long &value)
{
  char *end = nullptr;
  errno = 0;
  value = strtoul(arg, &end, 0);
  return (errno != ERANGE) && (end != arg) && (*end == '\0');
}

static bool parseUIntArg(const char *arg, unsigned int &value, bool allowZero = true)
{
  unsigned long parsed;
  if (!parseUnsignedLongArg(arg, parsed) ||
      parsed > std::numeric_limits<unsigned int>::max() ||
      (!allowZero && parsed == 0))
    return false;
  value = static_cast<unsigned int>(parsed);
  return true;
}

static bool parseIntArg(const char *arg, int &value)
{
  unsigned long parsed;
  if (!parseUnsignedLongArg(arg, parsed) ||
      parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
    return false;
  value = static_cast<int>(parsed);
  return true;
}

static void trimInPlace(std::string &s)
{
  const char *ws = " \t\r\n";
  const size_t b = s.find_first_not_of(ws);
  if (b == std::string::npos)
  {
    s.clear();
    return;
  }
  s = s.substr(b, s.find_last_not_of(ws) - b + 1);
}

static const BackendRow *findBackendFlag(const std::string &flag)
{
  for (int i = 0; i < numBackends; i++)
    if (flag == backendTable[i].info.flag)
      return &backendTable[i];
  return nullptr;
}

// Parse the --devices list: comma-separated `backend:index` items and
// processor ids, the tokens --list-devices prints.  Empty items
// ("cuda:0,,cuda:2"), unknown backends, negative indices and words that are
// neither fail; `why` names the offending item.  A processor id is kept as
// written, for the host to resolve against a listing (CliOptions::
// deviceProcessors).
static bool parseDeviceList(const char *arg, std::vector<DeviceSelector> &out,
                            std::vector<std::string> &processors,
                            std::bitset<static_cast<size_t>(Backend::COUNT)> &requested,
                            std::string &why)
{
  std::vector<DeviceSelector> parsed;
  std::vector<std::string> parsedProcessors;
  std::stringstream ss(arg);
  std::string tok;
  while (std::getline(ss, tok, ','))
  {
    DeviceSelector sel;
    const size_t colon = tok.find(':');
    if (colon == std::string::npos)
    {
      xpupeak::ProcessorKind kind;
      unsigned ordinal = 0;
      if (xpupeak::parseProcessorId(tok, kind, ordinal))
      {
        parsedProcessors.push_back(tok);
        continue;
      }
      why = "'" + tok + "': expected backend:index or a processor id (cpu0, gpu0, npu0), "
            "as --list-devices prints them";
      return false;
    }
    const std::string backendPart = tok.substr(0, colon);
    const BackendRow *row = findBackendFlag(backendPart);
    if (!row)
    {
      why = "'" + tok + "': unknown backend '" + backendPart + "'";
      return false;
    }
    sel.backend = row->info.id;
    requested.set(static_cast<size_t>(row->info.id));
    const std::string indexPart = tok.substr(colon + 1);
    if (indexPart.empty() || !parseIntArg(indexPart.c_str(), sel.index))
    {
      why = "'" + tok + "': expected backend:index, as --list-devices prints it";
      return false;
    }
    parsed.push_back(sel);
  }
  if (parsed.empty() && parsedProcessors.empty()) // arg was empty string
  {
    why = "empty list";
    return false;
  }
  out.insert(out.end(), parsed.begin(), parsed.end());
  for (const std::string &p : parsedProcessors)
    if (std::find(processors.begin(), processors.end(), p) == processors.end())
      processors.push_back(p);
  return true;
}

// ---- Parser ------------------------------------------------------------------------

// Parse outcome of the exit-free core.  parseCliOptions maps Help/Version/
// Error onto the historical print-and-exit behavior; parseCliOptionsNoExit
// surfaces them as a bool + message so embedders (xpupeak_ffi) never die on
// a bad argv.
enum class ParseResult
{
  Ok,
  Help,
  Version,
  Error
};

static const char *nextArg(int argc, char **argv, int &i)
{
  if (i + 1 >= argc)
    return nullptr;
  return argv[++i];
}

static ParseResult missingArg(std::string &err, const char *flag)
{
  err = std::string(programName()) + ": missing argument for " + flag + "\n";
  return ParseResult::Error;
}

static ParseResult invalidValue(std::string &err, const char *flag, const char *v)
{
  err = std::string(programName()) + ": invalid value for " + flag + ": " + v + "\n";
  return ParseResult::Error;
}

// Split "--<name>" / "--no-<name>" into the name and its polarity.  Returns
// false for anything that is not a long flag.
static bool splitSelectionFlag(const char *flag, std::string &name, bool &negated)
{
  if (flag[0] != '-' || flag[1] != '-')
    return false;
  const char *body = flag + 2;
  if (strncmp(body, "no-", 3) == 0)
  {
    name = body + 3;
    negated = true;
  }
  else
  {
    name = body;
    negated = false;
  }
  return !name.empty();
}

// One allow-list flip, shared by backends, categories and tests: the first
// positive flag clears the set and switches to "only what is named";
// --no-<x> always subtracts.
template <size_t N>
static void applySelection(std::bitset<N> &set, size_t bit, bool negated, bool &forced)
{
  if (negated)
  {
    set.reset(bit);
    return;
  }
  if (!forced)
  {
    set.reset();
    forced = true;
  }
  set.set(bit);
}

static ParseResult parseCore(int argc, char **argv, CliOptions &out,
                             std::string &err)
{
  bool forcedBackends = false;
  bool forcedTests = false;
  bool forcedCategories = false;
  // Options other than --resume and --skip-crashed, which --resume refuses:
  // a continued run is the run it continues, and its options are that run's.
  const char *otherOption = nullptr;

  for (int i = 1; i < argc; i++)
  {
    const char *a = argv[i];

    // ---- help / version / modes --------------------------------------------
    if (!strcmp(a, "-h") || !strcmp(a, "--help"))
      return ParseResult::Help;
    if (!strcmp(a, "-v") || !strcmp(a, "--version"))
      return ParseResult::Version;
    if (!strcmp(a, "--resume"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.resumeFile = v;
      continue;
    }
    if (!strcmp(a, "--skip-crashed"))
    {
      out.skipCrashed = true;
      continue;
    }
    if (!otherOption)
      otherOption = a;
    if (!strcmp(a, "--verbose"))
    {
      out.verbose = true;
      continue;
    }
    if (!strcmp(a, "--describe"))
    {
      out.describe = true;
      continue;
    }
    if (!strcmp(a, "--list-devices"))
    {
      out.listDevices = true;
      continue;
    }

    // ---- iters / warmup / budgets --------------------------------------------
    if (!strcmp(a, "-i") || !strcmp(a, "--iters"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      unsigned int parsed;
      if (!parseUIntArg(v, parsed, /*allowZero=*/false))
        return invalidValue(err, a, v);
      out.forceIters = true;
      out.iters = parsed;
      continue;
    }
    if (!strcmp(a, "-w") || !strcmp(a, "--warmup"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      unsigned int parsed;
      if (!parseUIntArg(v, parsed))
        return invalidValue(err, a, v);
      out.warmupCount = parsed;
      continue;
    }
    if (!strcmp(a, "--max-time-gpu") || !strcmp(a, "--max-time-ml-gpu") ||
        !strcmp(a, "--max-time-cpu"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      unsigned int parsed;
      if (!parseUIntArg(v, parsed, /*allowZero=*/false) ||
          parsed > std::numeric_limits<unsigned int>::max() / 1000u)
        return invalidValue(err, a, v);
      if (!strcmp(a, "--max-time-gpu"))
        out.targetTimeUs = parsed * 1000u; // ms -> us
      else if (!strcmp(a, "--max-time-ml-gpu"))
        out.targetTimeUsMlGpu = parsed * 1000u;
      else
        out.targetTimeUsCpu = parsed * 1000u;
      continue;
    }

    // ---- devices ---------------------------------------------------------------
    if (!strcmp(a, "--devices"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      // Naming a device is asking for its backend, so a backend this build
      // lacks gets reported (CliOptions::requestedButNotBuilt) rather than
      // silently running nothing.
      std::string why;
      if (!parseDeviceList(v, out.devices, out.deviceProcessors, out.requestedBackends, why))
      {
        err = std::string(programName()) + ": invalid --devices " + why + "\n";
        return ParseResult::Error;
      }
      continue;
    }

    // ---- output / compare / runtime ---------------------------------------------
    if (!strcmp(a, "-o") || !strcmp(a, "--output"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.outputFile = v;
      out.enableOutput = true;
      continue;
    }
    if (!strcmp(a, "--compare"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.compareFile = v;
      continue;
    }
    if (!strcmp(a, "--summary"))
    {
      out.summary = true;
      continue;
    }
    if (!strcmp(a, "--annotate"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      // key=value; the key ends at the first '=', so a value may hold more.
      const char *eq = strchr(v, '=');
      std::string key = eq ? std::string(v, eq - v) : std::string();
      std::string value = eq ? std::string(eq + 1) : std::string();
      trimInPlace(key);
      trimInPlace(value);
      if (key.empty() || value.empty())
      {
        err = std::string(programName()) +
              ": --annotate expects key=value, a key and what to say under it "
              "(system.name=..., cooling=..., notes=...); got '" + v + "'\n";
        return ParseResult::Error;
      }
      out.annotations[key] = value;
      continue;
    }
    if (!strcmp(a, "--onnx-lib"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.onnxLibPath = v;
      continue;
    }
    if (!strcmp(a, "--onnx-ep"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      // NAME=PATH; the '=' after the name is the first one, since a path
      // may carry its own (a Windows drive letter never does, a URL-ish
      // directory might).
      const char *eq = strchr(v, '=');
      if (!eq || eq == v || !eq[1])
      {
        err = std::string(programName()) +
              ": --onnx-ep expects NAME=PATH, the "
              "registration name the provider wants (Qualcomm's "
              "QNN: QNNExecutionProvider) and the library to load; got '" +
              v + "'\n";
        return ParseResult::Error;
      }
      out.onnxEpLibraries.emplace_back(std::string(v, eq - v), std::string(eq + 1));
      continue;
    }
#ifdef _WIN32
    // Windows ML is a Windows 11 feature with nothing to parse elsewhere --
    // unlike --onnx-lib (a no-op on iOS) or --litert-npu-dir (harmless with
    // no NPU), there is no "default's fine, ignore it" reading of this flag
    // off Windows, so a build for another platform does not know it at all
    // and rejects it the way any other unsupported flag would.
    if (!strcmp(a, "--onnx-winml"))
    {
      out.onnxWinml = true;
      // The path is optional: the next word is one unless it is a flag.
      if (i + 1 < argc && argv[i + 1][0] != '-')
        out.onnxWinmlPath = argv[++i];
      continue;
    }
#endif
    if (!strcmp(a, "--litert-lib"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.litertLibPath = v;
      continue;
    }
    if (!strcmp(a, "--litert-npu-dir"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.litertNpuDir = v;
      continue;
    }
    if (!strcmp(a, "--webgpu-lib"))
    {
      const char *v = nextArg(argc, argv, i);
      if (!v)
        return missingArg(err, a);
      out.webgpuLibPath = v;
      continue;
    }

    // ---- backend / category / test selection -------------------------------------
    std::string name;
    bool negated = false;
    if (splitSelectionFlag(a, name, negated))
    {
      if (const BackendRow *row = findBackendFlag(name))
      {
        const size_t bit = static_cast<size_t>(row->info.id);
        applySelection(out.enabledBackends, bit, negated, forcedBackends);
        if (!negated)
          out.requestedBackends.set(bit);
        continue;
      }
      bool matched = false;
      for (int t = 0; t < numCategoryFlags && !matched; t++)
        if (name == categoryFlags[t].name)
        {
          applySelection(out.enabledCategories,
                         static_cast<size_t>(categoryFlags[t].cat), negated,
                         forcedCategories);
          matched = true;
        }
      for (int t = 0; t < numTestFlags && !matched; t++)
        if (name == testFlags[t].name)
        {
          applySelection(out.enabledTests,
                         static_cast<size_t>(testFlags[t].test), negated,
                         forcedTests);
          matched = true;
        }
      if (matched)
        continue;
    }

    err = std::string(programName()) + ": unknown option '" + a + "'\n";
    return ParseResult::Error;
  }

  if (!out.resumeFile.empty() && otherOption)
  {
    err = std::string(programName()) +
          ": --resume continues a run with the options it started with, "
          "so it takes none but --skip-crashed; got '" +
          otherOption + "'\n";
    return ParseResult::Error;
  }
  if (out.skipCrashed && out.resumeFile.empty())
  {
    err = std::string(programName()) + ": --skip-crashed goes with --resume\n";
    return ParseResult::Error;
  }

  // `--devices cuda:0 --vulkan` selects nothing: every device named is on a
  // backend the backend flags switched off.  Contradictory, so say so.  A
  // processor's devices are not known until it is resolved, which says the
  // same of one that has none on a backend that runs.
  if (!out.devices.empty() && out.deviceProcessors.empty())
  {
    bool any = false;
    for (const DeviceSelector &sel : out.devices)
      if (out.enabledBackends.test(static_cast<size_t>(sel.backend)))
        any = true;
    if (!any)
    {
      err = std::string(programName()) +
            ": --devices names only devices of backends that are switched off\n";
      return ParseResult::Error;
    }
  }

  return ParseResult::Ok;
}

int parseCliOptions(int argc, char **argv, CliOptions &out)
{
  std::string err;
  switch (parseCore(argc, argv, out, err))
  {
  case ParseResult::Ok:
    break;
  case ParseResult::Help:
    printHelpAndExit(0);
    break;
  case ParseResult::Version:
    std::cout << programName() << " version: " << XPUPEAK_VERSION_STR << "\n";
    std::exit(0);
    break;
  case ParseResult::Error:
    std::cerr << err;
    printHelpAndExit(-1);
    break;
  }
  return 0;
}

bool parseCliOptionsNoExit(int argc, char **argv, CliOptions &out,
                           std::string &errorMsg)
{
  switch (parseCore(argc, argv, out, errorMsg))
  {
  case ParseResult::Ok:
    return true;
  case ParseResult::Help:
    errorMsg = std::string(programName()) + ": --help is not available in embedded mode\n";
    return false;
  case ParseResult::Version:
    errorMsg = std::string(programName()) + ": --version is not available in embedded mode\n";
    return false;
  case ParseResult::Error:
  default:
    return false;
  }
}

// ---- Invocation record ----------------------------------------------------

Invocation invocationFrom(const CliOptions &opts, int argc, char **argv)
{
  Invocation inv;

  for (int i = 0; i < argc; i++)
    if (argv[i])
      inv.argv.push_back(argv[i]);

  inv.targetTimeUs = opts.targetTimeUs;
  inv.targetTimeUsCpu = opts.targetTimeUsCpu;
  inv.targetTimeUsMlGpu = opts.targetTimeUsMlGpu;
  inv.warmup = opts.warmupCount;
  // Only when pinned with -i.  Left at 0 the run calibrated each test to a
  // time budget instead, which is the normal mode and the comparable one.
  inv.iters = opts.forceIters ? opts.iters : 0;

  for (int c = 0; c < numCategoryFlags; c++)
    if (opts.enabledCategories.test(static_cast<size_t>(categoryFlags[c].cat)))
      inv.categories.push_back(categoryString(categoryFlags[c].cat));

  // Recorded only when the run was narrowed.  A full run would list every
  // test there is, which says nothing.
  if (!opts.enabledTests.all())
    for (int t = 0; t < numTestFlags; t++)
      if (opts.enabledTests.test(static_cast<size_t>(testFlags[t].test)))
        inv.tests.push_back(testFlags[t].name);

  inv.verbose = opts.verbose;

  // This build's defaults, and nothing narrowed: the run a leaderboard can
  // rank.  Which backends and devices ran is a choice of hardware, not of
  // method, so it leaves a run standard.
  const CliOptions defaults;
  inv.standard = !opts.forceIters && opts.warmupCount == defaults.warmupCount &&
                 opts.targetTimeUs == defaults.targetTimeUs &&
                 opts.targetTimeUsCpu == defaults.targetTimeUsCpu &&
                 opts.targetTimeUsMlGpu == defaults.targetTimeUsMlGpu &&
                 opts.enabledTests.all() && opts.enabledCategories.all();
  return inv;
}
