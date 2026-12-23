#if defined(ENABLE_CPU) && defined(__APPLE__)

// Apple Accelerate-framework GEMM tests: the sanctioned route to the matrix
// coprocessor Apple does not expose as an ISA (AMX on M1-M3, SME units on
// M4+; AVX on Intel Macs).  The per-ISA microbench rows in cpu_matrix.cpp
// probe only *architectural* engines (BFMMLA/SMMLA/SME), so on M1-M3 they
// report Unsupported while ~2/3 of the chip's CPU matrix throughput lives
// behind Accelerate -- these rows close that gap.
//
//   * Accelerate GEMM: cblas_sgemm / cblas_dgemm over a size sweep.  The
//     coprocessor has a real size cliff (fp64 peaks near N=512, fp32 near
//     N=2048, both sag at larger N), so the headline row is the sweep peak
//     and an "8k" row reports the large-N sustained rate.  Per-size results
//     go to stderr under --verbose.
//   * BNNS matmul: fp16 / bf16 via the direct BNNSMatMul call.
//   * BNNS int8: BNNSMatMul refuses it, so it goes through the fully connected
//     layer, int8 x int8 into int32 -- the same product, its weights the
//     transposed operand.  BNNSGraph takes int8 operands too, between
//     dequantize and quantize, but widens them: the multiply is the fp16 row's
//     own matfp loop, a tenth of its codes are off by one, and its 3.8 "TOPS"
//     would be fp16's rate under int8's name.  So it has no int8 row.
//   * BNNSGraph matmul: the API that replaces BNNSMatMul (macOS 15 / iOS 18),
//     and the fp16 path Core ML's CPU unit runs.  On an M1 Pro it keeps its
//     totals in fp16 and runs at over twice the direct call's rate, whose
//     totals are wider.  Two accumulators are two measurements, so the rows
//     stand side by side (`fp16`, `fp16 acc_fp16`) and do not race.
//
// The library picks the kernel, so every row's data type is checked against a
// product (common/arith_proof.h): once the sizes have been timed, the fastest
// runs once more on operands that other arithmetic gets wrong.
//   fp32, fp64   whether the operands kept their width.  A size that did not is
//                passed over for the next fastest.
//   int8         whether the sums are the exact integers, likewise.
//   fp16, bf16   what type the products were added up in, which `acc` and the
//                row's text then say.  It refuses nothing.  On an M1 Pro
//                BNNSMatMul's total is wide and, from N=1024, rounded to 16
//                bits once, halfway along K: a small term in the first half is
//                lost beside a large one, and one in the second half is not.
// A CPU without arithmetic in a 16-bit type has no row for it: BNNS takes bf16
// on an M1 all the same, and multiplies it in something else.
//
// Accelerate threads internally -- all but the fully connected layer, which
// Int8Layer drives from several threads -- so these are single rows (no ST/MT
// split): the number is the library/coprocessor peak, not a per-core figure.

#include "cpu_peak.h"
#include <common/common.h>
#include "compute_common.h"

#include <common/ml/answer_check.h>
#include <common/arith_proof.h>
#include <common/float_formats.h>

#include <Accelerate/Accelerate.h>
#include <Availability.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

// BNNSGraph is in the SDK from macOS 15 / iOS 18.
#if (defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000) || \
    (defined(__IPHONE_OS_VERSION_MAX_ALLOWED) && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000)
#define XPUPEAK_HAVE_BNNSGRAPH 1
#endif

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

namespace {

double nowUs()
{
  using clock = std::chrono::high_resolution_clock;
  return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
             clock::now().time_since_epoch()).count() / 1000.0;
}

// Best FLOPS over a few repetitions of one gemm() call (2*N^3 flops).
// GEMM calls are chunky and low-variance: 1 warmup, then rep until ~250 ms
// of timed work or 6 reps, whichever comes first (always >= 2).
template <class Fn>
double bestFlops(uint64_t n, Fn gemm)
{
  const double flops = 2.0 * (double)n * (double)n * (double)n;
  gemm();  // warmup (first call pays internal setup / thread spin-up)

  double best = 0.0, spentUs = 0.0;
  for (int r = 0; r < 6; r++)
  {
    double t0 = nowUs();
    gemm();
    double us = nowUs() - t0;
    spentUs += us;
    if (us > 0.0)
      best = std::max(best, flops / (us * 1e-6));
    if (r >= 1 && spentUs >= 250e3)
      break;
  }
  return best;
}

// Skip sizes whose three square buffers would not comfortably fit in RAM.
bool fitsInMem(uint64_t n, size_t elemBytes, uint64_t totalMemBytes)
{
  uint64_t need = 3ull * n * n * elemBytes;
  uint64_t cap  = totalMemBytes ? totalMemBytes / 4 : (2ull << 30);
  return need <= std::min(cap, 2ull << 30);
}

// One size of a sweep and its rate; n is 0 for none.
struct SizeRate {
  uint64_t n   = 0;
  double flops = 0.0;
};

// Every size that ran, smallest first.
template <class RunSize>
std::vector<SizeRate> sweep(const std::vector<uint64_t> &sizes, size_t elemBytes,
                            uint64_t totalMemBytes, const std::string &label, RunSize runSize)
{
  std::vector<SizeRate> ran;
  for (uint64_t n : sizes)
  {
    if (!fitsInMem(n, elemBytes, totalMemBytes))
      break;
    const double g = runSize(n);
    if (g <= 0.0)
      continue;
    XPUPEAK_VLOG("  [accelerate] %s N=%llu: %.1f FLOPS\n", label.c_str(),
                 (unsigned long long)n, g);
    ran.push_back({n, g});
  }
  return ran;
}

// The fastest size whose answer stands.  `refusal(n)` runs the library once at
// that size on a probe's operands and says why it does not, or "".  With no
// size standing n is 0, and `why` is the fastest one's refusal.
template <class Refusal>
SizeRate fastestStanding(std::vector<SizeRate> ran, std::string &why, Refusal refusal)
{
  std::stable_sort(ran.begin(), ran.end(),
                   [](const SizeRate &x, const SizeRate &y) { return x.flops > y.flops; });
  for (const SizeRate &s : ran)
  {
    const std::string no = refusal(s.n);
    if (no.empty())
      return s;
    if (why.empty())
      why = no;
  }
  return {};
}

// A probe's verdict, always recorded where it is not the expected one.
void logVerdict(bool expected, const std::string &label, uint64_t n, const std::string &summary)
{
  if (expected)
    XPUPEAK_VLOG("  [accelerate] %s N=%llu answer: %s\n", label.c_str(), (unsigned long long)n, summary.c_str());
  else
    XPUPEAK_LOG(Info, "%s N=%llu answer: %s", label.c_str(), (unsigned long long)n, summary.c_str());
}

// ---- Accelerate: fp32 / fp64 ----

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
void gemm(uint64_t n, const float *a, const float *b, float *c)
{
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n,
              1.0f, a, (int)n, b, (int)n, 0.0f, c, (int)n);
}
void gemm(uint64_t n, const double *a, const double *b, double *c)
{
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n,
              1.0, a, (int)n, b, (int)n, 0.0, c, (int)n);
}
#pragma clang diagnostic pop

template <class T>
double gemmFlops(uint64_t n)
{
  std::vector<T> a(n * n, (T)1), b(n * n, (T)0.5), c(n * n, (T)0);
  return bestFlops(n, [&] { gemm(n, a.data(), b.data(), c.data()); });
}

// Why an N x N gemm's answer is not T's arithmetic; empty where it is.
template <class T>
std::string gemmRefusal(uint64_t n)
{
  const DType type = std::is_same<T, double>::value ? DType::Fp64 : DType::Fp32;
  xpupeak::WidthSpec spec;
  spec.type = type;
  spec.rows = spec.depth = spec.cols = (int64_t)n;
  const xpupeak::OperandWidthProbe probe(spec);
  std::vector<T> a(n * n), b(n * n), c(n * n);
  probe.writeA(a.data(), n, 1);
  probe.writeB(b.data(), 1, n);
  gemm(n, a.data(), b.data(), c.data());
  const xpupeak::ArithProof p =
      probe.judge(xpupeak::ProductView::rowMajor(c.data(), type, spec.rows, spec.cols));
  logVerdict(p.proven(), toString(type), n, xpupeak::proofSummary(p));
  return xpupeak::refutedReason(p, "Accelerate's", toString(type));
}

// ---- BNNS's fully connected layer: int8 ----

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
// An N x N int8 matmul into int32, its weights the transposed second operand.
// The layer runs a batch on the thread that calls it, whatever n_threads says,
// and one thread keeps one AMX unit busy; there is one per cluster, so the rows
// are split over a few callers.
class Int8Layer
{
public:
  Int8Layer(uint64_t n, const int8_t *weights) : n_(n)
  {
    auto vec = [&](BNNSDataType t) {
      BNNSNDArrayDescriptor d;
      std::memset(&d, 0, sizeof(d));
      d.layout     = BNNSDataLayoutVector;
      d.size[0]    = n;
      d.data_type  = t;
      d.data_scale = 1.0f;
      return d;
    };
    BNNSLayerParametersFullyConnected params;
    std::memset(&params, 0, sizeof(params));
    params.i_desc = vec(BNNSDataTypeInt8);
    params.o_desc = vec(BNNSDataTypeInt32);
    params.w_desc = vec(BNNSDataTypeInt8);
    params.w_desc.layout  = BNNSDataLayoutRowMajorMatrix;
    params.w_desc.size[1] = n;
    params.w_desc.data    = const_cast<int8_t *>(weights);
    params.activation.function = BNNSActivationFunctionIdentity;
    BNNSFilterParameters fp;
    std::memset(&fp, 0, sizeof(fp));
    fp.n_threads = 1;
    layer_ = BNNSFilterCreateLayerFullyConnected(&params, &fp);
  }
  ~Int8Layer()
  {
    if (layer_)
      BNNSFilterDestroy(layer_);
  }
  Int8Layer(const Int8Layer &) = delete;
  Int8Layer &operator=(const Int8Layer &) = delete;

  // Why there is no layer, or a run of it failed; empty where all went well.
  std::string error() const
  {
    return !layer_   ? "BNNS takes no int8 fully connected layer on this machine"
           : failed_ ? "BNNS did not run an int8 fully connected layer"
                     : "";
  }

  void run(CpuThreadPool &pool, int callers, const int8_t *x, int32_t *z)
  {
    const std::function<void(int)> body = [&](int t) {
      const uint64_t lo = n_ * t / callers, hi = n_ * (t + 1) / callers;
      if (!layer_ || BNNSFilterApplyBatch(layer_, hi - lo, x + lo * n_, n_, z + lo * n_, n_) != 0)
        failed_ = true;
    };
    pool.run(callers, body);
  }

private:
  uint64_t n_;
  BNNSFilter layer_ = nullptr;
  std::atomic<bool> failed_{false};
};
#pragma clang diagnostic pop

// The rate of an N x N int8 matmul at the caller count it runs best with
// (`callers`), 0 when it did not run (`error` says why).  M1 Pro, two
// performance clusters: 1.4 TOPS from one caller, 2.8 from two, 2.9 from four,
// 2.6 from ten.
double int8Ops(uint64_t n, CpuThreadPool &pool, int &callers, std::string &error)
{
  std::vector<int8_t> x(n * n), w(n * n);
  std::vector<int32_t> z(n * n, 0);
  for (uint64_t i = 0; i < n * n; i++)
  {
    x[i] = (int8_t)((int)((i * 7919) % 255) - 127);
    w[i] = (int8_t)((int)((i * 104729) % 251) - 125);
  }
  Int8Layer layer(n, w.data());
  double best = 0.0;
  for (int c = 1; c <= pool.maxThreads() && layer.error().empty(); c *= 2)
  {
    const double rate = bestFlops(n, [&] { layer.run(pool, c, x.data(), z.data()); });
    XPUPEAK_VLOG("  [accelerate] bnns int8 N=%llu, %d callers: %.1f OPS\n",
                 (unsigned long long)n, c, rate);
    if (rate > best)
    {
      best = rate;
      callers = c;
    }
  }
  if (layer.error().empty())
    return best;
  error = layer.error();
  return 0.0;
}

// Why an N x N int8 matmul's answer was not shown to be int8's; empty where it
// was.  An integer row has to be proven, so a probe that could not tell
// refuses too.
std::string int8Refusal(uint64_t n, CpuThreadPool &pool, int callers)
{
  xpupeak::ExactSumSpec spec;
  spec.rows = spec.depth = spec.cols = (int64_t)n;
  const xpupeak::ExactSumProbe probe(spec);
  std::vector<int8_t> x(n * n), w(n * n);
  std::vector<int32_t> z(n * n, 0);
  probe.writeA(x.data(), DType::Int8, n, 1);
  probe.writeB(w.data(), DType::Int8, n, 1);
  Int8Layer layer(n, w.data());
  layer.run(pool, callers, x.data(), z.data());
  const std::string error = layer.error();
  const xpupeak::ArithProof p =
      error.empty() ? probe.judge(xpupeak::ProductView::rowMajor(z.data(), DType::Int32, spec.rows, spec.cols))
                    : xpupeak::unproven(xpupeak::Probe::ExactSum, error);
  logVerdict(p.proven(), "bnns int8", n, xpupeak::proofSummary(p));
  return xpupeak::unprovenReason(p, "BNNS's", "int8");
}

// ---- 16-bit floats: BNNSMatMul and BNNSGraph ----

// One N x N matmul of 16-bit operands, row-major: z = x y.  False where the
// library did not run it.
using Matmul16 = std::function<bool(uint16_t *x, uint16_t *y, uint16_t *z)>;

// A library's 16-bit matmul and how its row treats it.
struct Library16
{
  const char *name;
  std::vector<uint64_t> sizes;
  // The matmul at one size; empty where the library refused, with why.
  std::function<Matmul16(uint64_t n, std::string &error)> make;
  ResultStatus refused; // what a refusal at every size is
};

// The rate of `mm` at N, 0 when it did not run, and its answer measured into
// `check`: the probe below reads a product of zeros as a 16-bit total, so a
// wrong answer has to be caught here.
double matmul16Flops(const Matmul16 &mm, uint64_t n, DType type, const char *library,
                     xpupeak::AnswerCheck &check)
{
  const bool bf16 = type == DType::Bf16;
  auto narrow = [&](float f) { return bf16 ? xpupeak::floatToBf16(f) : xpupeak::floatToHalf(f); };
  auto widen = [&](uint16_t v) { return bf16 ? xpupeak::bf16ToFloat(v) : xpupeak::halfToFloat(v); };
  // Few distinct values, both signs.
  std::vector<uint16_t> x(n * n), y(n * n), z(n * n, 0);
  for (uint64_t i = 0; i < n * n; i++)
  {
    x[i] = narrow((float)((i * 7919) % 17) / 16.0f - 0.5f);
    y[i] = narrow((float)((i * 104729) % 13) / 12.0f - 0.5f);
  }
  bool ran = true;
  const double flops = bestFlops(n, [&] { ran = mm(x.data(), y.data(), z.data()) && ran; });
  if (!ran)
    return 0.0;

  // A scattered sample of the answer against a double-precision sum.
  constexpr size_t kSamples = 256;
  float got[kSamples];
  double ref[kSamples];
  for (size_t s = 0; s < kSamples; s++)
  {
    const uint64_t i = (s * 7907) % n, j = (s * 6101) % n;
    double sum = 0.0;
    for (uint64_t k = 0; k < n; k++)
      sum += (double)widen(x[i * n + k]) * (double)widen(y[k * n + j]);
    got[s] = widen(z[i * n + j]);
    ref[s] = sum;
  }
  const std::string who = std::string(library) + "'s";
  xpupeak::judgeAnswer(check, got, ref, kSamples,
                       {who.c_str(), "gemm", "the double-precision reference",
                        "the double-precision reference"});
  XPUPEAK_VLOG("  [accelerate] %s %s N=%llu error: %.0f ppm\n", library, toString(type),
               (unsigned long long)n, check.ppm);
  return flops;
}

// The type `library` adds an N x N matmul's products up in.
xpupeak::TotalProof runningTotal(const Library16 &library, uint64_t n, DType type)
{
  xpupeak::AbsorbSpec spec;
  spec.act = spec.weight = type;
  spec.rows = spec.depth = spec.cols = (int64_t)n;
  const xpupeak::AbsorbProbe probe(spec);
  std::string error;
  const Matmul16 mm = library.make(n, error);
  bool ran = false;
  // The product starts as NaNs: one the library left alone must not read as
  // the zeros of a 16-bit total.
  std::vector<uint16_t> x(n * n), y(n * n), z(n * n, 0xffff);
  if (mm)
  {
    probe.writeA(x.data(), type, n, 1);
    probe.writeB(y.data(), type, 1, n);
    ran = mm(x.data(), y.data(), z.data());
  }
  const xpupeak::TotalProof t =
      ran ? probe.judge(xpupeak::ProductView::rowMajor(z.data(), type, spec.rows, spec.cols))
          : xpupeak::unknownTotal(error.empty() ? std::string(library.name) + " did not run it" : error);
  logVerdict(t.total != xpupeak::Total::Unknown, std::string(library.name) + " " + toString(type), n,
             xpupeak::proofSummary(t));
  return t;
}

#define XPUPEAK_BNNSMATMUL_API API_AVAILABLE(macos(13.0), ios(16.0))

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
XPUPEAK_BNNSMATMUL_API
Matmul16 makeBnnsMatmul(uint64_t n, DType type)
{
  auto desc = [=](void *data) {
    BNNSNDArrayDescriptor d;
    std::memset(&d, 0, sizeof(d));
    d.layout    = BNNSDataLayoutRowMajorMatrix;
    d.size[0]   = n;
    d.size[1]   = n;
    d.data      = data;
    d.data_type = type == DType::Bf16 ? BNNSDataTypeBFloat16 : BNNSDataTypeFloat16;
    return d;
  };
  auto work = std::make_shared<std::vector<char>>();
  return [=](uint16_t *x, uint16_t *y, uint16_t *z) {
    const BNNSNDArrayDescriptor a = desc(x), b = desc(y), c = desc(z);
    if (work->empty())
      work->resize((size_t)std::max<ssize_t>(
          BNNSMatMulWorkspaceSize(false, false, 1.0f, &a, &b, &c, nullptr), 1));
    return BNNSMatMul(false, false, 1.0f, &a, &b, &c, work->data(), nullptr) == 0;
  };
}
#pragma clang diagnostic pop

#ifdef XPUPEAK_HAVE_BNNSGRAPH

#define XPUPEAK_BNNSGRAPH_API API_AVAILABLE(macos(15.0), ios(18.0))

// The compiler's and the executor's complaints, kept for the skip reason.
XPUPEAK_BNNSGRAPH_API
void bnnsGraphMessage(BNNSGraphMessageLevel level, const char *msg, const char *,
                      bnns_user_message_data_t *user)
{
  XPUPEAK_VLOG("  [bnnsgraph] %s\n", msg);
  if (level == BNNSGraphMessageLevelError && user && user->data)
    *static_cast<std::string *>(user->data) = msg;
}

// Compile an N x N fp16 matmul of two runtime operands.  BNNSGraph reads a
// compiled Core ML model, which is a directory holding its program as text
// (MIL); with no constant weights that text is the whole model, so it is
// written out, compiled (a few ms, into memory) and deleted here.  The text is
// the first MIL version, whose scalars are spelled `tensor<bool, []>`: the
// parser refuses the newer spelling under `program(1.0)`.
XPUPEAK_BNNSGRAPH_API
bnns_graph_t compileFp16Matmul(uint64_t n, std::string &error)
{
  bnns_graph_t graph{};
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path dir = fs::temp_directory_path(ec) /
                       ("xpupeak-bnns-" + std::to_string((int)getpid()) + ".mlmodelc");
  if (!ec)
    fs::create_directories(dir, ec);
  std::FILE *f = ec ? nullptr : std::fopen((dir / "model.mil").c_str(), "w");
  if (!f)
  {
    error = "cannot write a temporary model";
    return graph;
  }
  const std::string t = "tensor<fp16, [" + std::to_string(n) + ", " + std::to_string(n) + "]>";
  const std::string mil =
      "program(1.0)\n{\n"
      "  func main<ios16>(" + t + " x, " + t + " y) {\n"
      "    tensor<bool, []> no = const()[name = tensor<string, []>(\"no\"), "
      "val = tensor<bool, []>(false)];\n"
      "    " + t + " z = matmul(transpose_x = no, transpose_y = no, x = x, y = y)"
      "[name = tensor<string, []>(\"z\")];\n"
      "  } -> (z);\n}\n";
  const bool written = std::fwrite(mil.data(), 1, mil.size(), f) == mil.size();
  if (std::fclose(f) == 0 && written)
  {
    bnns_graph_compile_options_t opts = BNNSGraphCompileOptionsMakeDefault();
    bnns_user_message_data_t user{sizeof(error), &error};
    BNNSGraphCompileOptionsSetMessageLogCallback(opts, bnnsGraphMessage, &user);
    graph = BNNSGraphCompileFromFile(dir.c_str(), nullptr, opts);
    BNNSGraphCompileOptionsDestroy(opts);
    if (!graph.data && error.empty())
      error = "BNNSGraph did not compile an fp16 matmul";
  }
  else
    error = "cannot write a temporary model";
  fs::remove_all(dir, ec);
  return graph;
}

// A compiled matmul, its context and its workspace.
class XPUPEAK_BNNSGRAPH_API GraphMatmul
{
public:
  GraphMatmul(uint64_t n, std::string &error) : n_(n), graph_(compileFp16Matmul(n, error))
  {
    if (!graph_.data)
      return;
    ctx_ = BNNSGraphContextMake(graph_);
    const size_t page = (size_t)getpagesize();
    workBytes_ = ctx_.data ? BNNSGraphContextGetWorkspaceSize(ctx_, nullptr) : SIZE_MAX;
    if (workBytes_ != SIZE_MAX)
      workBytes_ = (std::max<size_t>(workBytes_, 1) + page - 1) / page * page;
    if (workBytes_ == SIZE_MAX || posix_memalign(&work_, page, workBytes_) != 0)
    {
      work_ = nullptr;
      error = "BNNSGraph gave no workspace for an fp16 matmul";
      return;
    }
    const char *names[3] = {"x", "y", "z"};
    ready_ = BNNSGraphContextSetArgumentType(ctx_, BNNSGraphArgumentTypePointer) == 0;
    for (int i = 0; i < 3 && ready_; i++)
      ready_ = (at_[i] = BNNSGraphGetArgumentPosition(graph_, nullptr, names[i])) < 3;
    if (!ready_)
      error = "BNNSGraph did not take an fp16 matmul's arguments";
  }
  ~GraphMatmul()
  {
    std::free(work_);
    if (ctx_.data)
      BNNSGraphContextDestroy(ctx_);
    std::free(graph_.data);
  }
  GraphMatmul(const GraphMatmul &) = delete;
  GraphMatmul &operator=(const GraphMatmul &) = delete;

  bool ready() const { return ready_; }
  bool run(uint16_t *x, uint16_t *y, uint16_t *z)
  {
    bnns_graph_argument_t args[3] = {};
    uint16_t *data[3] = {x, y, z};
    for (int i = 0; i < 3; i++)
    {
      args[at_[i]].data_ptr = data[i];
      args[at_[i]].data_ptr_size = n_ * n_ * sizeof(uint16_t);
    }
    return BNNSGraphContextExecute(ctx_, nullptr, 3, args, workBytes_, (char *)work_) == 0;
  }

private:
  uint64_t n_;
  bnns_graph_t graph_;
  bnns_graph_context_t ctx_{};
  void *work_ = nullptr;
  size_t workBytes_ = 0;
  size_t at_[3] = {};
  bool ready_ = false;
};

XPUPEAK_BNNSGRAPH_API
Matmul16 makeGraphMatmul(uint64_t n, std::string &error)
{
  auto mm = std::make_shared<GraphMatmul>(n, error);
  if (!mm->ready())
    return nullptr;
  return [mm](uint16_t *x, uint16_t *y, uint16_t *z) { return mm->run(x, y, z); };
}

#endif // XPUPEAK_HAVE_BNNSGRAPH

} // namespace

int CpuPeak::runAppleBlas(benchmark_config_t &cfg)
{
  (void)cfg;
  // Each library is a test of the family, named by its variant.  The engine
  // under it (AMX, SME) is the processor's `engines` fact.

  // ---- Accelerate BLAS GEMM: fp32 + fp64 ----
  {
    auto test = currentDeviceScope->beginTest(
        {"flops",
         "Matrix-multiply speed through Apple's Accelerate library, the only way "
         "to reach the matrix coprocessor Apple ships but does not expose as "
         "instructions.  The library uses every core itself, so there is no "
         "single-thread row.",
         // Precision and problem size both vary, so no one noun heads the
         // column -- but none of the three readings stands for the others.
         TestShape::Heterogeneous, "", Direction::FromUnit, "Accelerate",
         {{Dim::Impl, dim::Impl::Accelerate}}});

    const std::vector<SizeRate> sp = sweep({256, 512, 1024, 2048, 4096, 8192}, sizeof(float),
                                           info.totalMemBytes, "sgemm", gemmFlops<float>);
    // fp64 sweep stops at 4096: the fp64 peak sits at small N anyway and the
    // large sizes only add multi-second runtime at a known-sagging rate.
    const std::vector<SizeRate> dp = sweep({256, 512, 1024, 2048, 4096}, sizeof(double),
                                           info.totalMemBytes, "dgemm", gemmFlops<double>);
    std::string spWhy, dpWhy;
    const SizeRate spPeak = fastestStanding(sp, spWhy, gemmRefusal<float>);
    const SizeRate dpPeak = fastestStanding(dp, dpWhy, gemmRefusal<double>);

    // Which N peaked is the AMX/SME size-cliff signature -- worth recording
    // when validating a new Apple part.
    XPUPEAK_VLOG("  [accelerate] peak sizes: sgemm N=%llu, dgemm N=%llu\n",
                 (unsigned long long)spPeak.n, (unsigned long long)dpPeak.n);

    // Each reading's dims name its data type, and the size it was best at.  A
    // sweep's peak is named by its data type alone, since the size it peaked
    // at is the machine's (`fp32`); the large-N row by its size as well
    // (`fp32 n8192`).
    auto emitPeak = [&](DType type, const SizeRate &peak, const std::string &why, const char *call,
                        const char *note) {
      Dims d{{Dim::Dtype, type}};
      const std::string id = cpuReadingId(*this, d, {Dim::Dtype});
      if (peak.n)
      {
        d.set({Dim::ProblemSize, peak.n});
        test.emit(id, (float)peak.flops, note, d);
      }
      else if (!why.empty())
        test.skip(id, ResultStatus::Unsupported, why, note, d);
      else
        test.skip(id, ResultStatus::Error, std::string(call) + " sweep failed", note, d);
    };
    emitPeak(DType::Fp32, spPeak, spWhy, "sgemm",
             "Best 32-bit result over a sweep of matrix sizes; the "
             "coprocessor is fastest at one particular size.");
    // Large-N sustained row only when the 8k size actually ran (RAM-gated).
    if (!sp.empty() && sp.back().n >= 8192)
    {
      const SizeRate &big = sp.back();
      const Dims large{{Dim::Dtype, DType::Fp32}, {Dim::ProblemSize, big.n}};
      const std::string id = cpuReadingId(*this, large, {Dim::Dtype, Dim::ProblemSize});
      const char *note = "The 32-bit rate on 8192x8192 matrices -- what large, realistic "
                         "problems actually sustain.";
      const std::string why = big.n == spPeak.n ? std::string() : gemmRefusal<float>(big.n);
      if (why.empty())
        test.emit(id, (float)big.flops, note, large);
      else
        test.skip(id, ResultStatus::Unsupported, why, note, large);
    }
    emitPeak(DType::Fp64, dpPeak, dpWhy, "dgemm", "Best 64-bit result over the same size sweep.");
  }

  // One 16-bit float row: `library`'s best rate over its sizes, and the type
  // its products were added up in.  `missing` is the reading a skip stands for.
  auto run16 = [&](logger::TestScope &test, DType type, const Library16 &library, const Dims &missing) {
    const std::string operands = toString(type);
    auto idOf = [&](const Dims &d) { return cpuReadingId(*this, d, {Dim::Dtype, Dim::Acc}); };
    auto skip = [&](ResultStatus status, const std::string &why) {
      test.skip(idOf(missing), status, why, operands + " operands.", missing);
    };
    if (xpupeak::cpuLacksArithmetic(type))
      return skip(ResultStatus::Unsupported, xpupeak::cpuLacksReason(type));

    std::string error;
    xpupeak::AnswerCheck wrong;
    const std::vector<SizeRate> ran = sweep(library.sizes, sizeof(uint16_t), info.totalMemBytes,
                                            std::string(library.name) + " " + operands, [&](uint64_t n) {
      const Matmul16 mm = library.make(n, error);
      if (!mm)
        return 0.0;
      xpupeak::AnswerCheck check;
      const double rate = matmul16Flops(mm, n, type, library.name, check);
      if (rate > 0.0 && check.wrong())
      {
        wrong = check;
        return 0.0;
      }
      return rate;
    });
    if (ran.empty() && wrong.wrong())
      return skip(ResultStatus::Error,
                  wrong.nonFinite ? wrong.error
                                  : std::string(library.name) + "'s " + operands + " answer is wrong (" +
                                        std::to_string((long long)wrong.ppm) +
                                        " ppm against the double-precision reference)");
    if (ran.empty())
      return skip(library.refused,
                  error.empty() ? std::string(library.name) + " ran no " + operands + " matmul" : error);

    const SizeRate peak = *std::max_element(ran.begin(), ran.end(), [](const SizeRate &x, const SizeRate &y) {
      return x.flops < y.flops;
    });
    // Which accumulator ran is the library's choice, so the answer says it:
    // the reading is `fp16 acc_fp16` only where the total was fp16.
    const xpupeak::TotalProof total = runningTotal(library, peak.n, type);
    Dims d{{Dim::Dtype, type}, {Dim::ProblemSize, peak.n}};
    if (total.narrow())
      d.set({Dim::Acc, xpupeak::totalAcc(total, type)});
    test.emit(idOf(d), (float)peak.flops, (xpupeak::totalClause(total, operands) + ".").c_str(), d);
  };

  // ---- BNNS matmul: fp16 / bf16, and int8 through a layer ----
  {
    auto test = currentDeviceScope->beginTest(
        {"flops",
         "Matrix-multiply speed through the direct calls of Apple's BNNS library, "
         "in 16-bit floats and 8-bit whole numbers.",
         TestShape::Heterogeneous, "data type", Direction::FromUnit, "BNNS",
         {{Dim::Impl, dim::Impl::Bnns}}});

    for (DType type : {DType::Fp16, DType::Bf16})
    {
      const Dims missing{{Dim::Dtype, type}};
      if (__builtin_available(macOS 13.0, iOS 16.0, *))
        run16(test, type,
              {"BNNSMatMul", {512, 1024, 2048, 4096},
               [type](uint64_t n, std::string &) { return makeBnnsMatmul(n, type); },
               ResultStatus::Unsupported},
              missing);
      else
        test.skip(cpuReadingId(*this, missing, {Dim::Dtype}), ResultStatus::Unsupported,
                  "BNNSMatMul needs macOS 13 / iOS 16", std::string(toString(type)) + " operands.", missing);
    }

    // In ops, not the test's flops.
    logger::EmitOptions int8Opts;
    int8Opts.description = "8-bit whole-number inputs.";
    int8Opts.unit        = "ops";
    int8Opts.dims        = {{Dim::Dtype, DType::Int8}};
    const std::string int8Id = cpuReadingId(*this, int8Opts.dims, {Dim::Dtype});
    // From 2048: sums of 1024 products fit an fp32 total, so an answer that
    // size cannot show that they were added up as integers.
    std::string error, why;
    std::map<uint64_t, int> callers;
    const std::vector<SizeRate> ran =
        sweep({2048, 4096}, 2, info.totalMemBytes, "bnns int8",
              [&](uint64_t n) { return int8Ops(n, *pool, callers[n], error); });
    const SizeRate peak =
        fastestStanding(ran, why, [&](uint64_t n) { return int8Refusal(n, *pool, callers[n]); });
    if (peak.n)
    {
      int8Opts.description = "8-bit whole-number inputs, summed in 32-bit whole numbers.";
      int8Opts.dims.set({Dim::ProblemSize, peak.n});
      test.emit(int8Id, (float)peak.flops, int8Opts);
    }
    else
      test.skip(int8Id, ResultStatus::Unsupported,
                !why.empty() ? why : !error.empty() ? error : "BNNS ran no int8 matmul", int8Opts);
  }

  // ---- BNNSGraph matmul: fp16 ----
  {
    auto test = currentDeviceScope->beginTest(
        {"flops",
         "16-bit matrix-multiply speed through BNNSGraph, the part of Apple's "
         "BNNS library that Core ML itself runs on the CPU.",
         TestShape::Homogeneous, "", Direction::FromUnit, "BNNSGraph",
         {{Dim::Impl, dim::Impl::Bnns}}});

    const Dims missing{{Dim::Dtype, DType::Fp16}, {Dim::Acc, DType::Fp16}};
    auto skip = [&](const char *why) {
      test.skip(cpuReadingId(*this, missing, {Dim::Dtype, Dim::Acc}), ResultStatus::Unsupported, why,
                "fp16 operands.", missing);
    };
#ifdef XPUPEAK_HAVE_BNNSGRAPH
    // 1536 and 3072 too: the peak sits between the powers of two (M1 Pro:
    // 1536 runs a fifth faster than 1024 or 2048).
    if (__builtin_available(macOS 15.0, iOS 18.0, *))
      run16(test, DType::Fp16,
            {"BNNSGraph", {512, 1024, 1536, 2048, 3072, 4096},
             [](uint64_t n, std::string &error) { return makeGraphMatmul(n, error); },
             ResultStatus::Error},
            missing);
    else
      skip("BNNSGraph needs macOS 15 / iOS 18");
#else
    skip("built with an SDK older than macOS 15 / iOS 18, which has no BNNSGraph");
#endif
  }

  return 0;
}

#endif // ENABLE_CPU && __APPLE__
