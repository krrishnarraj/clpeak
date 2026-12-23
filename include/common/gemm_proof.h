#ifndef XPUPEAK_GEMM_PROOF_H
#define XPUPEAK_GEMM_PROOF_H

// The GEMM tests of the GPU vendors' libraries: the size they run at, and the
// check of each row's answer.
//
// The library picks the kernel, so a row's data type is a claim, read from the
// product of operands that other arithmetic gets wrong (arith_proof.h).
// GemmProbe picks the probe the type calls for, and turns its verdict into
// what the row may say.  The backend runs the library's own call once, on the
// probe's operands, at the size and in the layout it times:
//
//   const GemmProbe probe("rocBLAS", "fp16", dims, M, K, N);
//   std::string why;
//   const auto host = probe.hostBuffer(DType::Fp16, why);
//   if (host)
//     ... writeA(), copy, writeB(), copy, multiply, copy the product back,
//         with `why` set by a step that fails ...
//   const GemmAnswer answer = why.empty() ? probe.judge(product) : probe.unknown(why);
//   answer.log("rocBLAS fp16");
//
// The strides of the operands of C = A B, in elements:
//
//   A, column-major [M, K]     writeA(p, 1, M)     transposed [K, M]     (p, K, 1)
//   B, column-major [K, N]     writeB(p, K, 1)     transposed [N, K]     (p, 1, N)
//
// What one library alone needs, such as where a block-scaled format's scales
// lie, its backend builds on total() and sum().

#include <common/arith_proof.h>
#include <common/diagnostics.h>
#include <common/host_resources.h>
#include <common/run_document.h>
#include <common/vocabulary.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <string>

namespace xpupeak
{

// The side of the square GEMM a library is timed on: 2048 and `perUnit` for
// each of the device's compute units, so that small and large GPUs take
// similar times, as a multiple of 256 up to 16384, halved while three fp64
// matrices would take more than a quarter of the device's memory.
inline uint32_t gemmDim(int units, uint32_t perUnit, uint64_t memoryBytes)
{
  uint64_t d = 2048 + (uint64_t)(units > 0 ? units : 16) * perUnit;
  d = std::min<uint64_t>((d + 255) & ~uint64_t(255), 16384);
  const uint64_t budget = memoryBytes ? memoryBytes / 4 : (uint64_t)4 << 30;
  while (d > 1024 && 3 * d * d * sizeof(double) > budget)
    d /= 2;
  return (uint32_t)d;
}

// The type a row's dims name under `key`, or `otherwise` without one.
inline DType dimType(const Dims &dims, Dim key, DType otherwise)
{
  const DimValue *v = dims.find(toString(key));
  DType t;
  return v && fromString(v->str(), t) ? t : otherwise;
}

// What a row may say once its answer was looked at.
struct GemmAnswer
{
  std::string claim;   // its description's first sentence, without the stop
  std::string refusal; // why it is not published; empty where it is
  std::string summary; // for the log
  bool known = false;  // whether the probe could tell
  Dims dims;           // the row's, `acc` as the answer shows it
  // The verdict they are read from: `total` for a row that is asked what its
  // products were added up in, `proof` for every other.
  ArithProof proof;
  TotalProof total;

  // On the run's log as "<what>: <summary>", without --verbose too where the
  // row is refused or its answer could not be read.
  void log(const std::string &what) const
  {
    if (known && refusal.empty())
      XPUPEAK_VLOG("%s: %s\n", what.c_str(), summary.c_str());
    else
      XPUPEAK_LOG(Info, "%s: %s", what.c_str(), summary.c_str());
  }
};

// The check a row's data type calls for:
//
//   fp32, fp64, tf32   whether the operands kept their width, which can refuse
//                      the row
//   int8, int4         whether the sum is the exact integer one, which must be
//                      shown: a check that could not be made refuses the row too
//   every other        what type the products were added up in, which names
//                      `acc` and refuses nothing
class GemmProbe
{
public:
  // `library` answers ("rocBLAS"), `operands` is the operands' name in the
  // row's text, and `dims` are the row's, whose `dtype` and `weights` are the
  // types of A and B.  The product is M x N, each output a sum over K.
  // `weightMax` is ExactSumSpec's.
  GemmProbe(const std::string &library, const std::string &operands, const Dims &dims, int64_t m,
            int64_t k, int64_t n, int weightMax = 0)
      : library_(library), operands_(operands), dims_(dims), a_(dimType(dims, Dim::Dtype, DType::Fp32)),
        b_(dimType(dims, Dim::Weights, a_)), m_(m), k_(k), n_(n)
  {
    if (isInteger(a_))
    {
      ExactSumSpec s;
      s.act = a_, s.weight = b_, s.rows = m, s.depth = k, s.cols = n, s.weightMax = weightMax;
      sum_.emplace(s);
    }
    else if (a_ == DType::Fp32 || a_ == DType::Fp64 || a_ == DType::Tf32)
    {
      WidthSpec s;
      s.type = a_, s.rows = m, s.depth = k, s.cols = n;
      width_.emplace(s);
    }
    else
    {
      AbsorbSpec s;
      s.act = a_, s.weight = b_, s.rows = m, s.depth = k, s.cols = n;
      total_.emplace(s);
    }
  }

  // Why the probe cannot tell at this size; empty where it can.
  const std::string &invalid() const
  {
    return sum_ ? sum_->invalid() : width_ ? width_->invalid() : total_->invalid();
  }

  // The probe itself, where the row is of its kind.
  const ExactSumProbe *sum() const { return sum_ ? &*sum_ : nullptr; }
  const AbsorbProbe *total() const { return total_ ? &*total_ : nullptr; }

  size_t aBytes() const { return proofBytes(a_, (uint64_t)m_ * (uint64_t)k_); }
  size_t bBytes() const { return proofBytes(b_, (uint64_t)k_ * (uint64_t)n_); }
  size_t productBytes(DType product) const { return proofBytes(product, (uint64_t)m_ * (uint64_t)n_); }

  // Host memory for A, B and the product in turn; null, with the reason in
  // `why`, where the probe cannot tell or the host has no room.
  std::unique_ptr<unsigned char[]> hostBuffer(DType product, std::string &why) const
  {
    why = invalid();
    if (!why.empty())
      return nullptr;
    const size_t bytes = std::max({aBytes(), bBytes(), productBytes(product)});
    std::unique_ptr<unsigned char[]> host;
    if (bytes <= memoryBudget(2ULL << 30))
      host.reset(new (std::nothrow) unsigned char[bytes]);
    if (!host)
      why = "the host has no room for its operands";
    return host;
  }

  void writeA(void *dst, size_t rowStride, size_t depthStride) const
  {
    if (sum_)
      sum_->writeA(dst, a_, rowStride, depthStride);
    else if (width_)
      width_->writeA(dst, rowStride, depthStride);
    else
      total_->writeA(dst, a_, rowStride, depthStride);
  }
  void writeB(void *dst, size_t colStride, size_t depthStride) const
  {
    if (sum_)
      sum_->writeB(dst, b_, colStride, depthStride);
    else if (width_)
      width_->writeB(dst, colStride, depthStride);
    else
      total_->writeB(dst, b_, colStride, depthStride);
  }

  GemmAnswer judge(const ProductView &product) const
  {
    return sum_ ? read(sum_->judge(product)) : width_ ? read(width_->judge(product)) : read(total_->judge(product));
  }
  // For a check that did not run.
  GemmAnswer unknown(const std::string &why) const
  {
    return total_ ? read(unknownTotal(why)) : read(unproven(sum_ ? Probe::ExactSum : Probe::OperandWidth, why));
  }

private:
  GemmAnswer read(const ArithProof &p) const
  {
    const std::string who = library_ + "'s", name = toString(a_);
    GemmAnswer a;
    a.dims = dims_;
    a.proof = p;
    a.refusal = sum_ ? unprovenReason(p, who, name) : refutedReason(p, who, name);
    a.summary = proofSummary(p);
    a.known = p.proven() || p.refuted();
    a.claim = operands_ + " operands";
    // A total that lost 2^-20 beside 1 would have failed fp32's check, and
    // 2^-40 fp64's, so theirs is as wide as the operands.  An exact integer
    // sum shows an int32 total only where it is one an fp32 total cannot hold,
    // which int8's are and int4's never.
    if (p.proven() && sum_ && sum_->pastFp32())
      a.claim += ", int32 accumulator";
    else if (p.proven() && width_ && a_ != DType::Tf32)
      a.claim += " and accumulator";
    return a;
  }
  GemmAnswer read(const TotalProof &t) const
  {
    GemmAnswer a;
    a.dims = dims_;
    a.total = t;
    a.summary = proofSummary(t);
    a.known = t.total != Total::Unknown;
    a.claim = totalClause(t, operands_);
    if (a.known)
      a.dims.set({Dim::Acc, totalAcc(t, a_)});
    return a;
  }

  std::string library_, operands_;
  Dims dims_;
  DType a_, b_;
  int64_t m_, k_, n_;
  // One of the three.
  std::optional<OperandWidthProbe> width_;
  std::optional<AbsorbProbe> total_;
  std::optional<ExactSumProbe> sum_;
};

} // namespace xpupeak

#endif // XPUPEAK_GEMM_PROOF_H
