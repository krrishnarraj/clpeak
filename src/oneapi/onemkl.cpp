#ifdef ENABLE_ONEAPI

#include "oneapi_peak.h"
#include <common/common.h>
#include <common/reading_id.h>
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <vector>

using xpupeak::Dim; using xpupeak::DType;

#if __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
#include <sycl/ext/oneapi/bfloat16.hpp>
#define XPUPEAK_ONEMKL_HAS_BF16 1
#endif

#ifdef XPUPEAK_ONEAPI_HAS_ONEMKL
#include <oneapi/mkl.hpp>
#include <common/arith_proof.h>
#include <common/host_resources.h>
#endif

// oneMKL GEMM peak — analog of rocBLAS / cuBLAS / MPSGraph.  FP category
// reports flops for FP32, FP64, FP16, BF16 (each gated by device aspect);
// INT category reports ops for INT8 (32-bit totals, through gemm_bias or
// gemm's int8 overload, whichever runs faster).  This mirrors the datatype
// coverage of the joint_matrix microbenchmark so every SDK-supported GEMM
// dtype is measured by both the raw and the library path.  oneMKL picks the
// kernel, so a row says only what its answer shows (RowProbe, below).
//
// Sizing matches the ROCm rocBLAS benchmark: D = round_up_256(2048 + 128*CUs),
// clamped to [2048, 16384], halved while 3*D*D*8 > totalGlobalMem/4.

static uint32_t pickOnemklGemmDim(const oneapi_device_info_t &info)
{
  uint32_t cus = (uint32_t)(info.numCUs > 0 ? info.numCUs : 16);
  uint64_t D = 2048 + (uint64_t)cus * 128;
  D = (D + 255) & ~uint64_t(255);
  if (D < 2048)  D = 2048;
  if (D > 16384) D = 16384;
  uint64_t budget = info.totalGlobalMem ? info.totalGlobalMem / 4 : ((uint64_t)4 << 30);
  while (D > 1024 && 3ULL * D * D * 8 > budget)
    D /= 2;
  return (uint32_t)D;
}

#ifdef XPUPEAK_ONEAPI_HAS_ONEMKL
namespace
{

// What a row may say once its answer was looked at.
struct Answer
{
  std::string claim;   // its description's first sentence
  std::string refusal; // why it is not published; empty where it is
  std::string summary; // for the log
  std::string share;   // how many outputs a refused answer got wrong
  bool known = false;  // whether the probe could tell
  Dims dims;           // the row's, `acc` as the answer shows it
};

// The check a row's data type calls for (common/arith_proof.h), on square
// operands of `n`: the product of operands that other arithmetic gets wrong.
//   fp32, fp64   whether the operands kept their width, which can refuse it
//   int8         whether the sum is the exact integer one, which must be shown:
//                a check that could not be made refuses the row too
//   fp16, bf16   what type the products were added up in, which names `acc` and
//                the row's text, and refuses nothing
//
// A probe's weights go in A and its activations in B, so its product is C read
// transposed: B is the operand one of oneMKL's int8 calls takes unsigned, and
// activations are what a probe writes unsigned.
class RowProbe
{
public:
  // `weightMax` as ExactSumSpec has it: the largest magnitude in A, for int8.
  RowProbe(DType type, const Dims &dims, std::int64_t n, int weightMax = 0)
      : type_(type), dims_(dims), n_(n)
  {
    if (type == DType::Int8)
    {
      xpupeak::ExactSumSpec s;
      s.rows = s.depth = s.cols = n, s.weightMax = weightMax;
      sum_.reset(new xpupeak::ExactSumProbe(s));
    }
    else if (type == DType::Fp32 || type == DType::Fp64)
    {
      xpupeak::WidthSpec s;
      s.type = type, s.rows = s.depth = s.cols = n;
      width_.reset(new xpupeak::OperandWidthProbe(s));
    }
    else
    {
      xpupeak::AbsorbSpec s;
      s.act = s.weight = type, s.rows = s.depth = s.cols = n;
      total_.reset(new xpupeak::AbsorbProbe(s));
    }
  }

  const std::string &invalid() const
  {
    return sum_ ? sum_->invalid() : width_ ? width_->invalid() : total_->invalid();
  }

  // The operands, column-major, each stored transposed where `t`.  `b` is the
  // type the call takes B in: the row's own, or Uint8, its codes 128 higher.
  size_t operandBytes() const { return bytes(type_); }
  void writeA(void *dst, bool t) const
  {
    const size_t line = t ? (size_t)n_ : 1, depth = t ? 1 : (size_t)n_;
    if (sum_)
      sum_->writeB(dst, type_, line, depth);
    else if (width_)
      width_->writeB(dst, line, depth);
    else
      total_->writeB(dst, type_, line, depth);
  }
  void writeB(void *dst, DType b, bool t) const
  {
    const size_t line = t ? 1 : (size_t)n_, depth = t ? (size_t)n_ : 1;
    if (sum_)
      sum_->writeA(dst, b, line, depth);
    else if (width_)
      width_->writeA(dst, line, depth);
    else
      total_->writeA(dst, type_, line, depth);
  }

  // Bytes a product in `product` takes, and its answer.  The int8 calls are
  // timed with B's offset at zero, and another offset may be another kernel, so
  // an unsigned B is left 128 too high and what that adds to each sum, 128
  // times A's row, is taken off here.  In int32 that is exact, and a sum an
  // fp32 total cannot hold stays one with it on.
  size_t bytes(DType t) const { return xpupeak::proofBytes(t, (uint64_t)n_ * (uint64_t)n_); }
  Answer judge(void *c, DType product, DType b) const
  {
    if (sum_ && b == DType::Uint8)
    {
      std::int32_t *const sums = static_cast<std::int32_t *>(c);
      std::vector<std::int32_t> high((size_t)n_, 0);
      for (std::int64_t i = 0; i < n_; i++)
        for (std::int64_t k = 0; k < n_; k++)
          high[(size_t)i] += 128 * sum_->b(i, k);
      for (std::int64_t j = 0; j < n_; j++)
        for (std::int64_t i = 0; i < n_; i++)
        {
          std::int32_t &v = sums[(size_t)(j * n_ + i)];
          v = (std::int32_t)((std::uint32_t)v - (std::uint32_t)high[(size_t)i]);
        }
    }
    const auto view = xpupeak::ProductView::rowMajor(c, product, n_, n_);
    return sum_ ? read(sum_->judge(view)) : width_ ? read(width_->judge(view)) : read(total_->judge(view));
  }
  // For a probe that did not run.
  Answer unknown(const std::string &why) const
  {
    return total_ ? read(xpupeak::unknownTotal(why))
                  : read(xpupeak::unproven(sum_ ? xpupeak::Probe::ExactSum : xpupeak::Probe::OperandWidth, why));
  }

private:
  Answer read(const xpupeak::ArithProof &p) const
  {
    const std::string name = xpupeak::toString(type_);
    Answer a;
    a.dims = dims_;
    a.refusal = sum_ ? xpupeak::unprovenReason(p, "oneMKL's", name) : xpupeak::refutedReason(p, "oneMKL's", name);
    a.summary = xpupeak::proofSummary(p);
    a.share = xpupeak::outputShare(p.wrong, p.outputs);
    a.known = p.proven() || p.refuted();
    a.claim = name + " operands";
    // A total that lost 2^-20 beside 1 would have failed fp32's check, and
    // 2^-40 fp64's, so theirs is as wide as the operands.  An int8 sum that is
    // proven is one an fp32 total cannot hold.
    if (p.proven())
      a.claim += sum_ ? ", int32 accumulator" : " and accumulator";
    return a;
  }
  Answer read(const xpupeak::TotalProof &t) const
  {
    Answer a;
    a.dims = dims_;
    a.summary = xpupeak::proofSummary(t);
    a.known = t.total != xpupeak::Total::Unknown;
    a.claim = xpupeak::totalClause(t, xpupeak::toString(type_));
    if (a.known)
      a.dims.set({Dim::Acc, xpupeak::totalAcc(t, type_)});
    return a;
  }

  DType type_;
  Dims dims_;
  std::int64_t n_;
  // One of the three.
  std::unique_ptr<xpupeak::OperandWidthProbe> width_;
  std::unique_ptr<xpupeak::AbsorbProbe> total_;
  std::unique_ptr<xpupeak::ExactSumProbe> sum_;
};

} // namespace
#endif // XPUPEAK_ONEAPI_HAS_ONEMKL

int OneapiPeak::runOnemkl(OneapiDevice &dev, benchmark_config_t &)
{

  // One row per data type and its coordinates.  fp16's two outputs, and int8's
  // two overloads (s8 x u8 and s8 x s8), are forms of one measurement: the
  // winner says which as its `form`, as cuBLASLt's raced algorithms say nothing
  // at all.  A row's accumulator is the one its answer shows (RowProbe).
  const Dims fp32Dims = {{Dim::Dtype, DType::Fp32}};
  const Dims fp64Dims = {{Dim::Dtype, DType::Fp64}};
  const Dims fp16Dims = {{Dim::Dtype, DType::Fp16}};
  const Dims bf16Dims = {{Dim::Dtype, DType::Bf16}};
  const Dims int8Dims = {{Dim::Dtype, DType::Int8}};
  // Its id is its data type (`bf16`), and its accumulator where that is not the
  // usual one (`fp16 acc_fp16`).
  auto rowId = [&](const Dims &dims)
  { return xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc}, openFamily()); };

  logger::TestSpec spec{"flops",
                        "Peak GEMM rate through Intel's oneMKL library, on a large square problem.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "oneMKL";
  spec.dims = {{Dim::Impl, xpupeak::dim::Impl::Onemkl}};
  // 2: each data type races oneMKL's overloads and layouts since 3.0.2.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  // A row's description, dims and unit, on every emit and skip path below.
  // `claim` is what its answer showed (Answer::claim); a row that has none
  // claims its operands alone.  The note stands beside a refusal too, so it
  // says nothing of what the kernel did.
  auto rowOpts = [&](DType type, const Dims &dims, const std::string &claim = std::string()) {
    logger::EmitOptions o;
    o.description = (claim.empty() ? std::string(xpupeak::toString(type)) + " operands" : claim) + ".";
    if (type == DType::Fp64)
      o.description += "  On a smaller matrix than the other rows.";
    o.dims = dims;
    if (type == DType::Int8)
      o.unit = "ops";
    return o;
  };
  auto skipRow = [&](DType type, const Dims &dims, ResultStatus status, const std::string &why) {
    test.skip(rowId(dims), status, why, rowOpts(type, dims));
  };

#ifndef XPUPEAK_ONEAPI_HAS_ONEMKL
  skipRow(DType::Fp32, fp32Dims, ResultStatus::Unsupported, "oneMKL not found at configure time");
  skipRow(DType::Fp64, fp64Dims, ResultStatus::Unsupported, "oneMKL not found at configure time");
  skipRow(DType::Fp16, fp16Dims, ResultStatus::Unsupported, "oneMKL not found at configure time");
  skipRow(DType::Bf16, bf16Dims, ResultStatus::Unsupported, "oneMKL not found at configure time");
  skipRow(DType::Int8, int8Dims, ResultStatus::Unsupported, "oneMKL not found at configure time");
  return 0;
#else
  namespace mkl = oneapi::mkl;
  using mkl::transpose;
  const std::int64_t D = pickOnemklGemmDim(dev.info);
  // A SYCL CPU device is the host's own CPU.
  const bool hostCpu = dev.info.deviceType == DeviceType::Cpu;

  // fp64 throughput on most GPUs is a small fraction of fp32 (often 1/16..1/64+,
  // measured ~1/16 on Arc-class parts).  A full-size fp64 GEMM can therefore run
  // for many seconds in a SINGLE call and trip the GPU watchdog, surfacing as
  // CL_OUT_OF_RESOURCES.  Shrink the fp64 tile so one call stays short;
  // pickIters() then runs proportionally more iterations to still fill the 5 s
  // budget, so the measured peak is unaffected (a 3584^3 GEMM still saturates).
  const std::int64_t fp64Dim = std::max<std::int64_t>(1024, D / 4);

  // One way to put a dtype's GEMM to oneMKL: an overload and a layout.
  // issue(q, dA, dB, dC, dCo, dim) issues one square dim*dim*dim GEMM (dCo is
  // the int8 bias buffer, unused by the other forms).  Buffers are sized at
  // fp64 width and reinterpreted per form.
  using GemmIssue = std::function<void(sycl::queue &, void *, void *, void *, void *, std::int64_t)>;
  struct GemmForm
  {
    std::string name;   // as the reading's note says it: "fp16 out, TN"
    GemmIssue issue;
    DType b, product;   // the types the call takes B in and writes C in
    std::string form;   // as its `form` dim does, where forms raced: "fp16_out_tn"
    bool tA = false, tB = false; // whether A and B are stored transposed
  };

  // Run ONE GEMM dtype in full isolation: its own context + queue + buffers,
  // all torn down before the next dtype.  Two reasons:
  //  1. A faulting GEMM (e.g. fp64 returning a *sticky* CL_OUT_OF_RESOURCES on
  //     some drivers) corrupts only this disposable context, so the shared
  //     dev.stream stays healthy for every later benchmark.
  //  2. Per-dtype isolation means each dtype reports its own pass/fail instead
  //     of one bad dtype poisoning all the rest — a precise signal for the
  //     driver team about exactly which GEMM dtype faults.
  //
  // A dtype with several forms races them, as cuBLASLt's and hipBLASLt's
  // candidate algorithms are raced (cuda_blas.cpp): each form runs its warm-up
  // -- the first call builds its kernel, so it is never timed -- and then a
  // short probe, and the fastest is timed over the 5 s budget.  oneMKL picks
  // the kernel, and nothing in its interface says which overload and layout
  // reach its fastest one on a given GPU.  That form's answer is then looked
  // at, after its timing, so that a check which faults the context costs the
  // row nothing; where the answer refuses it, the next fastest is timed.
  auto measure = [&](DType type, const Dims &dims, std::int64_t dim, const std::vector<GemmForm> &forms) {
    const std::string id = rowId(dims);
    const char *const label = id.c_str();
    const size_t cells = (size_t)dim * (size_t)dim;
    const double flops = 2.0 * (double)dim * (double)dim * (double)dim;
    const char *unit = type == DType::Int8 ? "ops" : "flops";
    sycl::queue q = [&]() -> sycl::queue {
      try
      {
        return sycl::queue(sycl::context(dev.dev), dev.dev,
                           sycl::property::queue::in_order{});
      }
      catch (const std::exception &e)
      {
        XPUPEAK_VLOG("oneMKL %s: private context create failed (%s); shared queue\n",
                     label, e.what());
        return dev.stream;
      }
    }();

    void *dA  = sycl::malloc_device(cells * sizeof(double), q);
    void *dB  = sycl::malloc_device(cells * sizeof(double), q);
    void *dC  = sycl::malloc_device(cells * sizeof(double), q);
    void *dCo = sycl::malloc_device(sizeof(std::int32_t), q);  // int8 bias
    auto freeAll = [&]() {
      if (dA)  { try { sycl::free(dA,  q); } catch (...) {} }
      if (dB)  { try { sycl::free(dB,  q); } catch (...) {} }
      if (dC)  { try { sycl::free(dC,  q); } catch (...) {} }
      if (dCo) { try { sycl::free(dCo, q); } catch (...) {} }
    };
    if (!dA || !dB || !dC || !dCo)
    {
      skipRow(type, dims, ResultStatus::Error, "Failed to allocate GEMM buffers");
      freeAll();
      return;
    }
    // Every form is timed on this fill; a check, which puts its own operands
    // there, puts it back.
    auto fillOperands = [&]() {
      try { q.memset(dA,  0x3f, cells * sizeof(double)).wait(); } catch (...) {}
      try { q.memset(dB,  0x3f, cells * sizeof(double)).wait(); } catch (...) {}
    };
    fillOperands();
    try { q.memset(dC,  0,    cells * sizeof(double)).wait(); } catch (...) {}
    try { q.memset(dCo, 0,    sizeof(std::int32_t)).wait();   } catch (...) {}

    // Mean microseconds per call over n calls of one form, or -1 when it throws.
    auto runBatch = [&](const GemmForm &form, unsigned int n) -> double {
      try
      {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (unsigned int i = 0; i < n; i++)
          form.issue(q, dA, dB, dC, dCo, dim);
        q.wait_and_throw();
        auto t1 = std::chrono::high_resolution_clock::now();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        return (double)ns / 1000.0 / (double)n;
      }
      catch (const std::exception &e)
      {
        // Contained to this dtype's private context (see above).
        XPUPEAK_VLOG("oneMKL %s as %s failed: %s\n", label, form.name.c_str(), e.what());
        return -1.0;
      }
    };

    // Run `form` once on `probe`'s operands.  They are the row's own size and go
    // in its own buffers, so the device holds nothing more for it; the host
    // holds one buffer, for A, B and the product in turn.  `with` is what the
    // log says of the operands.
    auto ask = [&](const RowProbe &probe, const GemmForm &form, const char *with = "") -> Answer {
      const size_t hostBytes = std::max(probe.operandBytes(), probe.bytes(form.product));
      std::unique_ptr<unsigned char[]> host;
      std::string why = probe.invalid();
      if (why.empty() && hostBytes <= xpupeak::memoryBudget(2ULL << 30))
        host.reset(new (std::nothrow) unsigned char[hostBytes]);
      if (why.empty() && !host)
        why = "the host has no room for its operands";
      if (why.empty())
      {
        try
        {
          probe.writeA(host.get(), form.tA);
          q.memcpy(dA, host.get(), probe.operandBytes()).wait_and_throw();
          probe.writeB(host.get(), form.b, form.tB);
          q.memcpy(dB, host.get(), probe.operandBytes()).wait_and_throw();
          form.issue(q, dA, dB, dC, dCo, dim);
          q.wait_and_throw();
          q.memcpy(host.get(), dC, probe.bytes(form.product)).wait_and_throw();
        }
        catch (const std::exception &e)
        {
          why = std::string("oneMKL refused it: ") + e.what();
        }
        fillOperands();
      }
      const Answer a = why.empty() ? probe.judge(host.get(), form.product, form.b) : probe.unknown(why);
      if (a.known && a.refusal.empty())
        XPUPEAK_VLOG("oneMKL %s as %s%s: %s\n", label, form.name.c_str(), with, a.summary.c_str());
      else
        XPUPEAK_LOG(Info, "oneMKL %s as %s%s: %s", label, form.name.c_str(), with, a.summary.c_str());
      return a;
    };
    auto checkAnswer = [&](const GemmForm &form) -> Answer {
      const Answer full = ask(RowProbe(type, dims, dim), form);
      if (type != DType::Int8 || !hostCpu || !full.known || full.refusal.empty())
        return full;
      // An x86 kernel without VNNI sums products in pairs of 16 bits, which
      // saturate on full-range codes.  With A's within 7 bits they cannot, so
      // an answer that is exact there is integer arithmetic, and the row says
      // what becomes of it beyond.
      Answer narrow = ask(RowProbe(type, dims, dim, 63), form, ", A within 7 bits");
      if (!narrow.refusal.empty())
        return full;
      narrow.claim += "; full-range values saturate sums on the way (" + full.share + " differ)";
      return narrow;
    };

    // The probe: one timed call, then up to three more while they fit in
    // 200 ms -- enough to rank forms on a GPU, where a call takes a few
    // milliseconds, without spending seconds a form on the CPU fallback.
    const unsigned int warm = warmupCount > 0 ? warmupCount : 2;
    const unsigned int probeMaxIters = 4;
    const double probeBudgetUs = 200000.0;
    std::vector<size_t> order;
    std::vector<double> raceUs(forms.size(), 0.0);
    for (size_t f = 0; f < forms.size(); f++)
    {
      if (runBatch(forms[f], warm) <= 0.0)
        continue;
      double us = runBatch(forms[f], 1);
      if (us <= 0.0)
        continue;
      unsigned int probeIters = 1;
      const unsigned int more =
          (unsigned int)std::min<double>(probeMaxIters - 1, probeBudgetUs / us);
      if (more > 0)
      {
        const double moreUs = runBatch(forms[f], more);
        if (moreUs <= 0.0)
          continue;
        us = (us + moreUs * more) / (more + 1);
        probeIters += more;
      }
      if (forms.size() > 1)
        XPUPEAK_VLOG("oneMKL %s as %s: %.1f %s over a %u-call probe\n", label,
                     forms[f].name.c_str(), flops * 1.0e6 / us, unit, probeIters);
      raceUs[f] = us;
      order.push_back(f);
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return raceUs[x] < raceUs[y]; });

    auto settle = [&]() {
      if (order.empty())
      {
        skipRow(type, dims, ResultStatus::Error, "timing probe failed");
        return;
      }
      std::string refusal;   // the fastest form's
      for (size_t f : order)
      {
        const GemmForm &form = forms[f];
        unsigned int iters = pickIters(raceUs[f], 5000000u, forceIters ? specifiedIters : 0);
        double meanUs = runBatch(form, iters);
        if (meanUs <= 0.0)
        {
          skipRow(type, dims, ResultStatus::Error, "oneMKL GEMM failed");
          return;
        }
        const Answer answer = checkAnswer(form);
        if (answer.refusal.empty())
        {
          logger::EmitOptions opts = rowOpts(type, answer.dims, answer.claim);
          if (forms.size() > 1)
          {
            opts.description += "  Fastest form: " + form.name + ".";
            opts.dims.set({Dim::Form, form.form});
          }
          test.emit(rowId(answer.dims), (float)(flops * 1.0e6 / meanUs), opts);
          return;
        }
        if (refusal.empty())
          refusal = answer.refusal;
        // What kept one form's check from running keeps the others' from it.
        if (!answer.known)
          break;
      }
      skipRow(type, dims, ResultStatus::Unsupported, refusal);
    };
    settle();
    freeAll();
    // q and its private context are destroyed here.
  };

  // All four layouts of one overload, for a dtype on the matrix engine: NN,
  // NT, TN -- A stored transposed so both inputs keep K contiguous, the
  // layout cuBLASLt's tensor-core kernels are tuned around (cuda_blas.cpp) --
  // and TT.  How oneMKL picks its kernel is not public, and the layout alone
  // can move it by several times: an Arc A380 (driver 8993) read int8 at 11.6
  // TOPS NN and 37.6 TN through the same call, where oneDNN's catalog for
  // DG2 (src/gpu/intel/gemm/jit/selector/db/kernel.db there) has the two 13%
  // apart.
  using LayoutGemm = std::function<void(sycl::queue &, transpose, transpose, void *, void *,
                                        void *, void *, std::int64_t)>;
  auto layouts = [](std::vector<GemmForm> &forms, const std::string &what,
                    const std::string &whatForm, DType b, DType product, LayoutGemm gemm) {
    for (transpose ta : {transpose::nontrans, transpose::trans})
      for (transpose tb : {transpose::nontrans, transpose::trans})
      {
        const bool tA = ta == transpose::trans, tB = tb == transpose::trans;
        forms.push_back({what + ", " + (tA ? "T" : "N") + (tB ? "T" : "N"),
                         [=](sycl::queue &q, void *dA, void *dB, void *dC, void *dCo,
                             std::int64_t n) { gemm(q, ta, tb, dA, dB, dC, dCo, n); },
                         b, product, whatForm + "_" + (tA ? "t" : "n") + (tB ? "t" : "n"), tA, tB});
      }
  };

  measure(DType::Fp32, fp32Dims, D,
          {{"NN", [](sycl::queue &q, void *dA, void *dB, void *dC, void *, std::int64_t n) {
             mkl::blas::column_major::gemm(
               q, transpose::nontrans, transpose::nontrans, n, n, n, 1.0f,
               (const float *)dA, n, (const float *)dB, n, 0.0f, (float *)dC, n);
           }, DType::Fp32, DType::Fp32, ""}});

  if (dev.info.fp64Supported)
    measure(DType::Fp64, fp64Dims, fp64Dim,
            {{"NN", [](sycl::queue &q, void *dA, void *dB, void *dC, void *, std::int64_t n) {
               mkl::blas::column_major::gemm(
                 q, transpose::nontrans, transpose::nontrans, n, n, n, 1.0,
                 (const double *)dA, n, (const double *)dB, n, 0.0, (double *)dC, n);
             }, DType::Fp64, DType::Fp64, ""}});
  else
    skipRow(DType::Fp64, fp64Dims, ResultStatus::Unsupported, "fp64 not supported by this oneAPI device");

  // fp16 writes its result either as fp16 or as fp32.  That catalog lists no
  // matrix-engine kernel for DG2 that takes fp16 in to fp16 out -- its four
  // for that run on the vector units -- and an Arc A380 (driver 8993) read
  // this row at 8.77 TFLOPS with fp16 out: 90% of its vector fp16 rate,
  // where its matrix engine reads 15.5 through joint_matrix.
  if (hostCpu && xpupeak::cpuLacksArithmetic(DType::Fp16))
    skipRow(DType::Fp16, fp16Dims, ResultStatus::Unsupported, xpupeak::cpuLacksReason(DType::Fp16));
  else if (dev.info.fp16Supported)
  {
    std::vector<GemmForm> forms;
    layouts(forms, "fp16 out", "fp16_out", DType::Fp16, DType::Fp16,
            [](sycl::queue &q, transpose ta, transpose tb,
               void *dA, void *dB, void *dC, void *, std::int64_t n) {
      mkl::blas::column_major::gemm(
        q, ta, tb, n, n, n, sycl::half(1.0f),
        (const sycl::half *)dA, n, (const sycl::half *)dB, n,
        sycl::half(0.0f), (sycl::half *)dC, n);
    });
    layouts(forms, "fp32 out", "fp32_out", DType::Fp16, DType::Fp32,
            [](sycl::queue &q, transpose ta, transpose tb,
               void *dA, void *dB, void *dC, void *, std::int64_t n) {
      mkl::blas::column_major::gemm(
        q, ta, tb, n, n, n, 1.0f,
        (const sycl::half *)dA, n, (const sycl::half *)dB, n, 0.0f, (float *)dC, n);
    });
    measure(DType::Fp16, fp16Dims, D, forms);
  }
  else
    skipRow(DType::Fp16, fp16Dims, ResultStatus::Unsupported, "fp16 not supported by this oneAPI device");

  // BF16: bf16 inputs, fp32 output + accumulate (HPA) -- the dtype combo the
  // Intel XMX bf16 GEMM peak is quoted against, matching joint_matrix.cpp.
#if defined(XPUPEAK_ONEMKL_HAS_BF16)
  if (hostCpu && xpupeak::cpuLacksArithmetic(DType::Bf16))
    skipRow(DType::Bf16, bf16Dims, ResultStatus::Unsupported, xpupeak::cpuLacksReason(DType::Bf16));
  else if (dev.info.bf16Supported)
  {
    using bfloat16 = sycl::ext::oneapi::bfloat16;
    std::vector<GemmForm> forms;
    layouts(forms, "fp32 out", "fp32_out", DType::Bf16, DType::Fp32,
            [](sycl::queue &q, transpose ta, transpose tb,
               void *dA, void *dB, void *dC, void *, std::int64_t n) {
      mkl::blas::column_major::gemm(
        q, ta, tb, n, n, n, 1.0f,
        (const bfloat16 *)dA, n, (const bfloat16 *)dB, n, 0.0f, (float *)dC, n);
    });
    measure(DType::Bf16, bf16Dims, D, forms);
  }
  else
    skipRow(DType::Bf16, bf16Dims, ResultStatus::Unsupported, "bf16 not supported by this oneAPI device");
#else
  skipRow(DType::Bf16, bf16Dims, ResultStatus::Unsupported,
          "SYCL bfloat16 header not available in this oneAPI toolchain");
#endif

  // INT8 through both of oneMKL's int8 entry points: gemm_bias (s8 x u8, its
  // A and B offsets zero) and gemm's int8 overload (s8 x s8, which takes no
  // offsets), since a nonzero offset needs row and column sums and the
  // catalog's fastest DG2 int8 kernels compute none.  On an Arc A380 (driver
  // 8993) the two read alike and the layout decided it: 11.6-11.8 TOPS NN,
  // 37.4-37.6 TN.
  if (!dev.info.xmxSupported)
    skipRow(DType::Int8, int8Dims, ResultStatus::Unsupported,
            "int8 GEMM requires Intel XMX (Arc/PVC/Battlemage)");
  else
  {
    std::vector<GemmForm> forms;
    layouts(forms, "gemm_bias s8 x u8", "gemm_bias_s8u8", DType::Uint8, DType::Int32,
            [](sycl::queue &q, transpose ta, transpose tb,
               void *dA, void *dB, void *dC, void *dCo, std::int64_t n) {
      mkl::blas::column_major::gemm_bias(
        q, ta, tb, mkl::offset::fix, n, n, n, 1.0f,
        (const std::int8_t *)dA, n, (std::int8_t)0,
        (const std::uint8_t *)dB, n, (std::uint8_t)0,
        0.0f, (std::int32_t *)dC, n, (const std::int32_t *)dCo);
    });
    layouts(forms, "gemm s8 x s8", "gemm_s8s8", DType::Int8, DType::Int32,
            [](sycl::queue &q, transpose ta, transpose tb,
               void *dA, void *dB, void *dC, void *, std::int64_t n) {
      mkl::blas::column_major::gemm(
        q, ta, tb, n, n, n, 1.0f,
        (const std::int8_t *)dA, n, (const std::int8_t *)dB, n, 0.0f, (std::int32_t *)dC, n);
    });
    measure(DType::Int8, int8Dims, D, forms);
  }

  return 0;
#endif
}

#endif // ENABLE_ONEAPI