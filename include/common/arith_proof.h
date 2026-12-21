#ifndef XPUPEAK_ARITH_PROOF_H
#define XPUPEAK_ARITH_PROOF_H

// Whether an answer shows the arithmetic its row is named for.
//
// Where a runtime or a vendor library picks the kernel, a row's data type is
// a claim: an int8 graph can be dequantized and multiplied as floats, and the
// timing looks the same.  The probes here are matmuls whose operands are built
// so that the named arithmetic and any other give different answers.  A
// backend runs a row's form once with a probe's operands and hands the product
// back; the probe says Proven, Refuted or Unknown.
//
//   CancelProbe        quantized matmuls with a scale (the ML runtimes' int8,
//                      int16x8, fp8, fp4, nvfp4 and weight-only graphs):
//                      products cancel in pairs, which codes do exactly and
//                      scaled values do not
//   AbsorbProbe        which type the running total is kept in (fp16, bf16,
//                      fp8 and block-scaled fp4 operands, and a weight-only
//                      graph's): a large value, a tiny one, minus the large
//                      one
//   OperandWidthProbe  whether operands were held at fp32's or fp64's width,
//                      or at tf32's
//   ExactSumProbe      raw integer codes into int32: the exact sum, past what
//                      an fp32 total can hold
//
// An answer proves what was computed, never which circuit computed it, so
// nothing here says "instruction" or "unit".  It also cannot tell whether
// fp16, bf16, fp8 or mxfp4 operands were multiplied at their own width or
// widened first when the total is fp32: the two agree to the bit.  Text about
// such a row claims the operands and the total only (totalClause).
//
// A verdict has no threshold: one wrong output refutes.  Each probe checks
// that it can tell the arithmetics apart at the sizes and scales it was asked
// for, and where it cannot, invalid() says why and judge() returns Unknown.
//
// Operands are functions of their indices: a(row, k) and b(col, k) give one
// element, writeA() and writeB() fill a buffer in any element type and layout,
// 4-bit types packed two to a byte, the first in the low half.  Rows (M) index
// A, columns (N) B, and k runs along the depth (K) both share.  Strides count
// elements:
//
//   matmul A [M, K]            writeA(p, t, K, 1)      1x1 conv A [K, M]  (1, M)
//   matmul B [K, N]            writeB(p, t, 1, N)      B [N, K] or [N, K, 1, 1]  (K, 1)
//   3x3 conv B [N, K, 3, 3]    writeB(p, t, 9 * K, 9, 1)
//   3x3 conv B [N, 3, 3, K]    writeB(p, t, 9 * K, 1, K)

#include <common/cpu_features.h>
#include <common/float_formats.h>
#include <common/vocabulary.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace xpupeak
{

// ── Elements ───────────────────────────────────────────────────────────────

// Bytes `count` elements of `t` take in a buffer; 0 for a type no probe
// reads or writes.  tf32 operands are stored as fp32, and a block-scaled
// type's scales are the caller's own buffer.
inline size_t proofBytes(DType t, uint64_t count);

namespace detail
{

inline int proofBits(DType t)
{
  switch (t)
  {
  case DType::Fp64:
    return 64;
  case DType::Fp32: case DType::Tf32: case DType::Int32:
    return 32;
  case DType::Fp16: case DType::Bf16: case DType::Int16:
    return 16;
  case DType::Int8: case DType::Uint8:
  case DType::Fp8E4m3: case DType::Fp8E5m2: case DType::Fp8E4m3Fnuz: case DType::Fp8E5m2Fnuz:
    return 8;
  case DType::Int4: case DType::Fp4E2m1: case DType::Mxfp4: case DType::Nvfp4:
    return 4;
  default:
    return 0;
  }
}

// fp8's "fnuz" encodings (AMD's CDNA3): one more in the exponent bias than
// the OCP format, no infinity, and no negative zero, whose code 0x80 is the
// only NaN.  The largest code is 0x7f either way: 240 and 57344.
inline uint8_t toFnuz(float f, int manBits, int bias)
{
  const uint32_t x = floatBits(f), a = x & 0x7fffffffu;
  const uint32_t code = a >= 0x7f800000u ? 0x7fu : std::min(roundToNarrow(a, manBits, bias), 0x7fu);
  return (uint8_t)(code ? ((x >> 24) & 0x80u) | code : 0u);
}

inline float fromFnuz(uint8_t v, int manBits, int bias)
{
  if (v == 0x80u)
    return bitsFloat(0x7fc00000u);
  const int exp = (v & 0x7f) >> manBits, man = v & ((1 << manBits) - 1);
  const float mag = exp ? std::ldexp((float)((1 << manBits) + man), exp - bias - manBits)
                        : std::ldexp((float)man, 1 - bias - manBits);
  return (v & 0x80u) ? -mag : mag;
}

constexpr double kFp4Values[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

// Store `v` as element `i` of a buffer of `t`.  Every value a probe stores as
// a code is one the type holds (proofHolds); Uint8 centres on 128.
inline void proofStore(void *dst, uint64_t i, DType t, double v)
{
  unsigned char *p = static_cast<unsigned char *>(dst);
  const float f = (float)v;
  switch (t)
  {
  case DType::Fp64:
    std::memcpy(p + 8 * i, &v, 8);
    return;
  case DType::Fp32: case DType::Tf32:
    std::memcpy(p + 4 * i, &f, 4);
    return;
  case DType::Int32: { const int32_t x = (int32_t)v; std::memcpy(p + 4 * i, &x, 4); return; }
  case DType::Int16: { const int16_t x = (int16_t)v; std::memcpy(p + 2 * i, &x, 2); return; }
  case DType::Fp16: { const uint16_t x = floatToHalf(f); std::memcpy(p + 2 * i, &x, 2); return; }
  case DType::Bf16: { const uint16_t x = floatToBf16(f); std::memcpy(p + 2 * i, &x, 2); return; }
  case DType::Int8: p[i] = (unsigned char)(int8_t)v; return;
  case DType::Uint8: p[i] = (unsigned char)((int)v + 128); return;
  case DType::Fp8E4m3: p[i] = floatToFp8E4M3(f); return;
  case DType::Fp8E5m2: p[i] = floatToFp8E5M2(f); return;
  case DType::Fp8E4m3Fnuz: p[i] = toFnuz(f, 3, 8); return;
  case DType::Fp8E5m2Fnuz: p[i] = toFnuz(f, 2, 16); return;
  default:
    break;
  }
  unsigned nib = 0;
  if (t == DType::Int4)
    nib = (unsigned)(int)v & 0xfu;
  else
  {
    const double mag = v < 0.0 ? -v : v;
    while (nib < 7 && kFp4Values[nib] < mag)
      nib++;
    nib |= v < 0.0 ? 8u : 0u;
  }
  unsigned char &b = p[i / 2];
  b = (unsigned char)((i & 1) ? (b & 0x0fu) | (nib << 4) : (b & 0xf0u) | nib);
}

// Element `i` of a buffer of `t`, with Uint8's 128 taken off.
inline double proofLoad(const void *src, uint64_t i, DType t)
{
  const unsigned char *p = static_cast<const unsigned char *>(src);
  switch (t)
  {
  case DType::Fp64: { double v; std::memcpy(&v, p + 8 * i, 8); return v; }
  case DType::Fp32: case DType::Tf32: { float v; std::memcpy(&v, p + 4 * i, 4); return v; }
  case DType::Int32: { int32_t v; std::memcpy(&v, p + 4 * i, 4); return v; }
  case DType::Int16: { int16_t v; std::memcpy(&v, p + 2 * i, 2); return v; }
  case DType::Fp16: { uint16_t v; std::memcpy(&v, p + 2 * i, 2); return halfToFloat(v); }
  case DType::Bf16: { uint16_t v; std::memcpy(&v, p + 2 * i, 2); return bf16ToFloat(v); }
  case DType::Int8: return (int8_t)p[i];
  case DType::Uint8: return (int)p[i] - 128;
  case DType::Fp8E4m3: return fp8E4M3ToFloat(p[i]);
  case DType::Fp8E5m2: return fp8E5M2ToFloat(p[i]);
  case DType::Fp8E4m3Fnuz: return fromFnuz(p[i], 3, 8);
  case DType::Fp8E5m2Fnuz: return fromFnuz(p[i], 2, 16);
  default:
    break;
  }
  const unsigned nib = (p[i / 2] >> (i & 1 ? 4 : 0)) & 0xfu;
  if (t == DType::Int4)
    return nib & 8u ? (int)nib - 16 : (int)nib;
  return nib & 8u ? -kFp4Values[nib & 7u] : kFp4Values[nib];
}

// Equality and finiteness read from the bits, as nonFiniteReason() does: a
// backend built with finite-math-only (DPC++'s default) may compile a NaN
// into an equal.
inline uint64_t proofDoubleBits(double v)
{
  uint64_t x;
  std::memcpy(&x, &v, 8);
  return x;
}
inline bool proofSame(double a, double b)
{
  const uint64_t x = proofDoubleBits(a), y = proofDoubleBits(b);
  return x == y || ((x | y) << 1) == 0;   // either zero is zero
}
inline bool proofFinite(double v)
{
  return (proofDoubleBits(v) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

// `v` as `t` rounds it, and whether `t` holds it exactly.
inline double proofRound(double v, DType t)
{
  unsigned char b[8] = {};
  proofStore(b, 0, t, v);
  return proofLoad(b, 0, t);
}
inline bool proofHolds(double v, DType t) { return proofSame(proofRound(v, t), v); }

// Element k of each of `n` lines, from packed lines `bytes` apart into a
// buffer where a line's elements lie `step` apart.  Across the lines first:
// that is the direction in which such a buffer is contiguous.
template <size_t Size, class Start, class Source>
void proofScatter(unsigned char *out, int64_t first, int64_t n, int64_t depth, size_t step, Start start,
                  Source source)
{
  for (int64_t k = 0; k < depth; k++)
    for (int64_t i = 0; i < n; i++)
      std::memcpy(out + Size * (start(first + i) + (size_t)k * step), source(i) + Size * (size_t)k, Size);
}

// Fill `lines` lines of `depth` elements, line l starting at start(l) and its
// elements `step` apart.  Line l repeats line l % `distinct`: a few distinct
// lines are encoded once and copied.
template <class Start, class Value>
void proofWrite(void *dst, DType t, int64_t lines, int64_t distinct, int64_t depth, size_t step,
                Start start, Value value)
{
  constexpr int64_t kGroup = 64;
  const int bits = proofBits(t);
  const size_t bytes = proofBytes(t, (uint64_t)depth);
  const bool once = distinct <= kGroup;
  std::vector<unsigned char> packed((size_t)std::min(lines, kGroup) * bytes);
  unsigned char *out = static_cast<unsigned char *>(dst);
  for (int64_t g = 0; g < lines; g += kGroup)
  {
    const int64_t n = std::min(kGroup, lines - g);
    auto source = [&](int64_t i) { return &packed[(size_t)(once ? (g + i) % distinct : i) * bytes]; };
    for (int64_t i = 0; i < (once ? (g ? 0 : std::min(distinct, n)) : n); i++)
      for (int64_t k = 0; k < depth; k++)
        proofStore(&packed[(size_t)i * bytes], (uint64_t)k, t, value((g + i) % distinct, k));
    if (bits == 4)
      for (int64_t i = 0; i < n; i++)
        for (int64_t k = 0; k < depth; k++)
        {
          const size_t at = start(g + i) + (size_t)k * step;
          const unsigned nib = (source(i)[k / 2] >> (k & 1 ? 4 : 0)) & 0xfu;
          out[at / 2] = (unsigned char)(at & 1 ? (out[at / 2] & 0x0fu) | (nib << 4) : (out[at / 2] & 0xf0u) | nib);
        }
    else if (step == 1)
      for (int64_t i = 0; i < n; i++)
        std::memcpy(out + start(g + i) * (size_t)(bits / 8), source(i), bytes);
    else if (bits == 8)
      proofScatter<1>(out, g, n, depth, step, start, source);
    else if (bits == 16)
      proofScatter<2>(out, g, n, depth, step, start, source);
    else if (bits == 32)
      proofScatter<4>(out, g, n, depth, step, start, source);
    else if (bits == 64)
      proofScatter<8>(out, g, n, depth, step, start, source);
  }
}

} // namespace detail

inline size_t proofBytes(DType t, uint64_t count)
{
  return (size_t)((count * (uint64_t)detail::proofBits(t) + 7) / 8);
}

// ── Verdicts ───────────────────────────────────────────────────────────────

enum class Verdict
{
  Unknown, // the probe did not run, or cannot tell at this size
  Proven,  // every output is what the named arithmetic gives
  Refuted, // at least one is not
};

// What a probe asks, which its reasons are worded by.
enum class Probe
{
  Cancel,
  OperandWidth,
  ExactSum,
};

// One verdict.
struct ArithProof
{
  Probe probe = Probe::Cancel;
  Verdict verdict = Verdict::Unknown;
  uint64_t wrong = 0;   // outputs that are not what the named arithmetic gives
  uint64_t outputs = 0; // outputs looked at
  double worst = 0.0;   // the largest error, in output codes; infinite for a NaN
  std::string why;      // Unknown: why, as a clause
  // The products an output may sum and still be exact, where deeper sums were
  // asked and were not (proveByDepth); 0 where none was found.
  int64_t upTo = 0;

  bool proven() const { return verdict == Verdict::Proven; }
  bool provenAt(int64_t depth) const { return proven() && (upTo == 0 || depth <= upTo); }
  bool refuted() const { return verdict == Verdict::Refuted; }
};

// An Unknown verdict, for a probe the backend could not run: `why` is the
// runtime's refusal or a fence's reason, as a clause.
inline ArithProof unproven(Probe probe, const std::string &why)
{
  ArithProof p;
  p.probe = probe;
  p.why = why;
  return p;
}

// The type a running total is kept in, as AbsorbProbe reads it.
enum class Total
{
  Unknown,
  Wide,    // every tiny term survived: the total is wider than 16 bits
  Rounded, // some did: a wider total, with partial sums rounded on the way
  Narrow,  // none did: the total is kept in 16 bits
};

struct TotalProof
{
  Total total = Total::Unknown;
  // The outputs that tell the totals apart: every one but the control
  // column's (AbsorbProbe::control).
  uint64_t outputs = 0, kept = 0, lost = 0;
  // Where along K the surviving tiny terms sat; -1 when none did.
  int64_t firstKept = -1, lastKept = -1;
  std::string why; // Unknown: why, as a clause
  // Where a deep sum lost every tiny term and a shallower one none
  // (totalByDepth): how many products each summed.
  int64_t wideTo = 0, roundedAt = 0;

  bool narrow() const { return total == Total::Narrow; }
};

inline TotalProof unknownTotal(const std::string &why)
{
  TotalProof p;
  p.why = why;
  return p;
}

// A product as its backend read it back: element (row, col) is
// row * rowStride + col * colStride elements in.  A 1x1 or 3x3 convolution's
// rows are its output positions and its cols its output channels.
struct ProductView
{
  const void *data = nullptr;
  DType type = DType::Fp32;
  int64_t rows = 0, cols = 0;
  size_t rowStride = 0, colStride = 0;
  // The buffer holds output codes as floats: a graph whose last dequantize
  // has a scale of 1.
  bool codes = false;

  // [rows, cols]; a channels-last convolution's output.
  static ProductView rowMajor(const void *data, DType type, int64_t rows, int64_t cols)
  {
    return {data, type, rows, cols, (size_t)cols, 1, false};
  }
  // Column-major BLAS output; a channels-first convolution's.
  static ProductView colMajor(const void *data, DType type, int64_t rows, int64_t cols)
  {
    return {data, type, rows, cols, 1, (size_t)rows, false};
  }
};

namespace detail
{

inline std::string viewGap(const ProductView &v, int64_t cols)
{
  if (!v.data || v.rows <= 0 || proofBits(v.type) == 0)
    return "no product came back";
  if (v.cols != cols)
    return "the product came back with " + std::to_string(v.cols) + " columns, not " + std::to_string(cols);
  return std::string();
}

template <class Each>
void eachOutput(const ProductView &v, Each each)
{
  // Along whichever axis is contiguous, so a product of tens of millions of
  // elements is read in memory order.
  const bool byRow = v.colStride <= v.rowStride;
  for (int64_t o = 0; o < (byRow ? v.rows : v.cols); o++)
    for (int64_t i = 0; i < (byRow ? v.cols : v.rows); i++)
    {
      const int64_t r = byRow ? o : i, c = byRow ? i : o;
      each(c, proofLoad(v.data, (uint64_t)r * v.rowStride + (uint64_t)c * v.colStride, v.type));
    }
}

inline void countOutput(ArithProof &p, bool right, double err)
{
  p.outputs++;
  if (right)
    return;
  p.wrong++;
  p.worst = proofFinite(err) ? std::max(p.worst, std::fabs(err)) : std::numeric_limits<double>::infinity();
}

inline ArithProof &settle(ArithProof &p)
{
  p.verdict = p.wrong ? Verdict::Refuted : Verdict::Proven;
  return p;
}

inline uint32_t proofHash(uint32_t a, uint32_t b, uint32_t c)
{
  return hash32(hash32(hash32(a ^ 0x9e3779b9u) ^ b) ^ c);
}

} // namespace detail

// ── Cancel ─────────────────────────────────────────────────────────────────

// Output codes are this many times finer than the product of the operands'
// scales: output scale = activation scale x weight scale / 64.  At 1 an fp32
// kernel's noise rounds away and it passes.
constexpr double kCancelGain = 64.0;

// The depth to probe at, and the fewest products an output must sum.  fp32
// passes at 64 and is barely caught at 256.  A 3x3 convolution over 256
// channels sums 2304.  A quantized output at 1024 hides an fp32 total split 64
// ways, so there the probe says Unknown (blindSpot).
constexpr int64_t kCancelDepth = 4096;
constexpr int64_t kCancelMinProducts = 1024;

// The depths a verdict is taken at, the deepest first.  A unit may cut a deep
// sum into parts and store each in the output's type before adding them: on a
// Dimensity 7300 MediaTek's APU answers int8 exactly over 2048 products and
// with 0 or a clipped code over 4096, whatever the output scale; int16x8
// exactly over 1024; and its fp16 total is wide over 1024 and loses every tiny
// term over 2048.  At 4096 alone its integer kernels read as floats and its
// fp16 total as a 16-bit one, for rows that peak at 1024.
constexpr int64_t kProofDepths[] = {kCancelDepth, 2048, 1024};

// The verdict of `ask(depth)`, the CancelProbe at one depth.  Where the deepest
// is refuted the next is asked, and a proof there holds up to that depth
// alone: a wider layer's rate is not the format's.  It is as strong a proof --
// a scaled float kernel fails at every depth the probe does not itself decline
// (blindSpot) -- and with none the deepest's refutation stands.
template <class Ask>
ArithProof proveByDepth(Ask ask)
{
  const ArithProof deepest = ask(kProofDepths[0]);
  if (!deepest.refuted())
    return deepest;
  for (int64_t depth : kProofDepths)
  {
    if (depth == kProofDepths[0])
      continue;
    ArithProof p = ask(depth);
    if (!p.proven())
      continue;
    p.upTo = depth;
    return p;
  }
  return deepest;
}

// The same for AbsorbProbe's total.  One that is kept in 16 bits loses the
// tiny term at any depth, so a total that reads narrow over the deepest sum and
// wide over the shallowest is a wide one, whose parts were rounded.
template <class Ask>
TotalProof totalByDepth(Ask ask)
{
  constexpr int64_t deep = kProofDepths[0], shallow = kProofDepths[2];
  TotalProof p = ask(deep);
  if (!p.narrow() || ask(shallow).total != Total::Wide)
    return p;
  p.total = Total::Rounded;
  p.wideTo = shallow;
  p.roundedAt = deep;
  return p;
}

// How far a +-1 target may land from its value when the output is a float:
// eight units in the last place of an fp16, for the few roundings a kernel
// makes in applying its scales, which it may do in fp16 whatever the graph's
// type.  It is no line between arithmetics.  The outputs whose target is 0 sum
// the same kind of terms and must be exactly 0, which is where a float kernel's
// noise shows; the +-1 ones catch an answer too coarse to show any, such as
// one that is 0 throughout, and that misses them by their whole size.
constexpr double kScaleRounding = 8.0 / 1024.0;

// An nvfp4 operand's scale is an fp8 block scale times one fp32 scale both
// operands share.  The probe's are 1 for every block of A and this for every
// block of B, with actScale() the shared one.  Equal ones would round alike
// and cancel.
constexpr float kNvfp4BlockScaleB = 1.375f;

struct CancelSpec
{
  // What the codes are: Int8, Uint8, Int16, an fp8 type, Fp4E2m1 or Nvfp4 for
  // A, and Int8, Int4 or A's own float type for B.  A weight-only graph's A is
  // Int8, what its kernel would quantize the activations to.
  DType act = DType::Int8;
  DType weight = DType::Int8;
  // Rows (positions), depth (channels) and columns (output channels).
  int64_t rows = 256, depth = kCancelDepth, cols = 256;
  // Weights per channel: 9 for a 3x3 kernel.  Each of them cancels by itself
  // and the centre one carries the target, so padding, and a stride, change
  // nothing.
  int taps = 1;
  // Weights that share a scale along K, for a block-scaled format; 0 for one
  // scale throughout.  Every block cancels by itself, so a kernel that scales
  // block by block still sums to nothing.  Nvfp4 sets 16 itself.
  int64_t block = 0;
  // Let A span -127..127 instead of -128..127, for a kernel that rescales
  // activations by their largest magnitude alone, with no zero point: -128
  // would shift every code it makes.
  bool symmetricAct = false;
  // Whether the graph quantizes the product back to A's type.  False for
  // weight-only graphs, whose product is a float, as nvfp4's is: Nvfp4 sets it
  // itself.
  bool quantizedOut = true;
  // The type the graph holds its scales in, which rounds them.
  DType scaleType = DType::Fp32;
  // 0 takes the probe's own, near 0.12, or ten times that where an fp4 output
  // has to be judged.  Not powers of two, nor anything else with few
  // significant bits: a scaled code would then be exact in fp32 too.  Much
  // smaller ones put the output scale under fp16's normal range.
  float actScale = 0.0f, weightScale = 0.0f;
};

// Every true sum is -1, 0 or +1 in units of the two smallest codes: x holds
// 3m, then -m, where w holds n, then 3n, so each pair of products is 3mn - 3mn
// through different codes, whose rounding errors as scaled values differ.  The
// rest is there to pass kernels that are real integer kernels:
//
//   * x sums to zero along every row and w down every column, so a correction
//     for a zero point vanishes, however coarsely it is computed;
//   * both reach the ends of their type's range, at positions where the other
//     is 0, so a kernel that rescales activations to their own range gets the
//     same codes back;
//   * live weights stay within 7 bits, since x86 without VNNI adds pairs of
//     products in 16 bits;
//   * one scale serves all channels, since per-channel ones are rescaled in
//     fp16 by kernels that are otherwise exact.
//
// The signs run so that the total climbs to a quarter of all products before
// it comes back, which is where an fp32 total rounds.
class CancelProbe
{
public:
  explicit CancelProbe(const CancelSpec &spec) : s_(spec)
  {
    if (s_.act == DType::Nvfp4)
    {
      s_.block = 16;
      s_.quantizedOut = false;
    }
    span_ = s_.block > 0 ? s_.block : s_.depth;
    quarter_ = (span_ - kTail) / 8;
    const bool fp4Out = s_.quantizedOut && s_.act == DType::Fp4E2m1;
    const float by = fp4Out ? 10.0f : 1.0f;
    auto scale = [&](float given, float own) {
      return (float)detail::proofRound(given > 0.0f ? given : own * by, s_.scaleType);
    };
    if (s_.scaleType == DType::Fp32 || s_.scaleType == DType::Fp16)
    {
      s_.actScale = scale(s_.actScale, 0.123f);
      s_.weightScale = scale(s_.weightScale, ownWeightScale());
      // An fp4 output saturates at 6, whatever the gain, so it takes a larger
      // one to show noise in a 0: its first code above 0 is 0.5.
      outScale_ = (float)detail::proofRound(
          (double)s_.actScale * s_.weightScale / (kCancelGain * (fp4Out ? 64.0 : 1.0)), s_.scaleType);
    }
    aRange(s_.act, aMin_, aMax_);
    if (s_.symmetricAct)
      aMin_ = -aMax_;
    aRange(s_.weight, bMin_, bMax_);
    if (s_.weight == DType::Int8 || s_.weight == DType::Int4)
      bMin_ = -bMax_; // -128 and -8 are codes some weight formats leave out
    invalid_ = gap();
    if (invalid_.empty())
      invalid_ = blindSpot();
  }

  // Why this probe cannot tell at the sizes and scales asked for; empty when
  // it can.
  const std::string &invalid() const { return invalid_; }
  const CancelSpec &spec() const { return s_; }
  float actScale() const { return s_.actScale; }
  float weightScale() const { return s_.weightScale; }
  // The scale the graph quantizes its product by, when it does.
  float outScale() const { return outScale_; }

  // Codes, before any zero point.
  double a(int64_t row, int64_t k) const
  {
    const int64_t o = k % span_, live = 4 * quarter_, b = k / span_;
    if (o < 2 * live)
      return o < live ? 3.0 * magnitude(0, row, b, o, kActSigns) : -magnitude(0, row, b, o - live, kActSigns);
    switch (o - 2 * live)
    {
    case 0: return b == 0 ? unit() : 0.0;
    case 1: return b == 0 ? -unit() : 0.0;
    case 5: return -(aMin_ + aMax_);
    case 6: return aMin_;
    case 7: return aMax_;
    default: return 0.0;
    }
  }
  double b(int64_t col, int64_t k, int tap = 0) const
  {
    const int64_t o = k % span_, live = 4 * quarter_, b = k / span_, line = col * s_.taps + tap;
    if (o < 2 * live)
      return o < live ? magnitude(1, line, b, o, kWeightSigns) : 3.0 * magnitude(1, line, b, o - live, kWeightSigns);
    const double t = b == 0 && tap == s_.taps / 2 ? target(col) * unit() : 0.0;
    switch (o - 2 * live)
    {
    case 0: return t;
    case 2: return -t;
    case 3: return bMax_;
    case 4: return bMin_;
    default: return 0.0;
    }
  }
  // The true sum in every row of a column, in units of the smallest product.
  static int target(int64_t col) { return (int)(col % 5 % 3) - 1; }

  // Fill an operand: codes where `t` is the spec's own type (or Uint8 for
  // Int8, centred on 128), and the values they stand for, code x scale, where
  // it is a float the graph takes instead.
  void writeA(void *dst, DType t, size_t rowStride, size_t depthStride) const
  {
    const double by = value(t, s_.act) ? s_.actScale : 1.0;
    if (invalid_.empty())
      detail::proofWrite(dst, t, s_.rows, s_.rows, s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * rowStride; },
                         [&](int64_t l, int64_t k) { return a(l, k) * by; });
  }
  void writeB(void *dst, DType t, size_t colStride, size_t depthStride, size_t tapStride = 0) const
  {
    const double by = value(t, s_.weight) ? s_.weightScale : 1.0;
    const int64_t lines = s_.cols * s_.taps;
    if (invalid_.empty())
      detail::proofWrite(dst, t, lines, lines, s_.depth, depthStride,
                         [&](int64_t l) {
                           return (size_t)(l / s_.taps) * colStride + (size_t)(l % s_.taps) * tapStride;
                         },
                         [&](int64_t l, int64_t k) { return b(l / s_.taps, k, (int)(l % s_.taps)) * by; });
  }

  // Judge the product, or any reduction of it over rows: every row of a
  // column has the same target.
  ArithProof judge(const ProductView &got) const
  {
    ArithProof p;
    p.probe = Probe::Cancel;
    p.why = !invalid_.empty() ? invalid_ : detail::viewGap(got, s_.cols);
    if (!p.why.empty())
      return p;
    const bool asCodes = got.codes || detail::proofBits(got.type) <= 8 || isInteger(got.type);
    detail::eachOutput(got, [&](int64_t col, double v) {
      double err = 0.0;
      const bool right = rightOutput(asCodes ? v : v / outUnit(), target(col), asCodes, err);
      detail::countOutput(p, right, err);
    });
    return detail::settle(p);
  }

private:
  static constexpr int64_t kTail = 8; // positions per block that carry the target and the range
  // The sign of each quarter of the live positions.  Every row and column
  // sums to zero, and the products' signs go + + - -.
  static constexpr int kActSigns[4] = {1, -1, 1, -1};
  static constexpr int kWeightSigns[4] = {1, -1, -1, 1};

  // fp8 e5m2 and fp4 have only powers of two, and three times them, to draw
  // from, so every pair rounds by the same ratio and one pair of scales decides
  // whether it shows.  At 0.123 x 0.117 it does not in bf16; at these it does
  // in fp32, fp16 and bf16 alike.
  float ownWeightScale() const
  {
    switch (s_.act)
    {
    case DType::Nvfp4: return s_.actScale * kNvfp4BlockScaleB;
    case DType::Fp4E2m1: return s_.quantizedOut ? 0.114f : 0.11f;
    case DType::Fp8E5m2: case DType::Fp8E5m2Fnuz: return 0.11f;
    default: return 0.117f;
    }
  }
  static bool fp4(DType t) { return t == DType::Fp4E2m1 || t == DType::Nvfp4; }
  double unit() const { return fp4(s_.act) ? 0.5 : 1.0; }
  // Whether a buffer of `t` takes values rather than the codes of `own`.
  static bool value(DType t, DType own)
  {
    return (t == DType::Fp32 || t == DType::Fp64 || t == DType::Fp16 || t == DType::Bf16) && t != own;
  }
  // What one output code, or one unit of the sum, is worth in the product.
  double outUnit() const
  {
    return s_.quantizedOut ? (double)outScale_ : (double)s_.actScale * s_.weightScale;
  }
  // The output a target asks for: its code, or the sum itself.
  double wanted(int t) const
  {
    const double sum = t * unit() * unit();
    if (!s_.quantizedOut)
      return sum;
    const double code = std::nearbyint(sum * s_.actScale * s_.weightScale / outScale_);
    return std::max(aMin_, std::min(aMax_, code));
  }
  bool rightOutput(double v, int t, bool asCodes, double &err) const
  {
    const double want = wanted(t);
    err = v - want;
    if (t == 0 || asCodes)
      return detail::proofSame(v, want);
    return detail::proofFinite(v) && std::fabs(err) <= kScaleRounding * std::fabs(want);
  }

  static void aRange(DType t, double &lo, double &hi)
  {
    switch (t)
    {
    case DType::Int8: case DType::Uint8: lo = -128.0; hi = 127.0; return;
    case DType::Int16: lo = -32768.0; hi = 32767.0; return;
    case DType::Int4: lo = -8.0; hi = 7.0; return;
    case DType::Fp8E4m3: hi = 448.0; break;
    case DType::Fp8E4m3Fnuz: hi = 240.0; break;
    case DType::Fp8E5m2: case DType::Fp8E5m2Fnuz: hi = 57344.0; break;
    case DType::Fp4E2m1: case DType::Nvfp4: hi = 6.0; break;
    default: hi = 0.0; break; // no code of its own here
    }
    lo = -hi;
  }

  // One of the magnitudes m (A) or n (B) is drawn from, such that 3m, m, n and
  // 3n are all codes.
  double drawn(DType t, bool weight, uint32_t h) const
  {
    static constexpr double e4m3[5] = {1, 2, 3, 4, 5}, e5m2[3] = {1, 2, 4}, e2m1[3] = {0.5, 1, 2};
    switch (t)
    {
    case DType::Int8: case DType::Uint8: return 1.0 + h % (weight ? 21u : 42u);
    case DType::Int4: return 1.0 + h % 2u;
    case DType::Int16:
    {
      // No order of adding the products up passes an int32.
      const double most = 2147483647.0 / ((double)s_.depth * s_.taps * 3.0 * 21.0);
      return 1.0 + h % (uint32_t)std::max(1.0, std::min(most, 10922.0));
    }
    case DType::Fp8E4m3: case DType::Fp8E4m3Fnuz: return e4m3[h % 5u];
    case DType::Fp8E5m2: case DType::Fp8E5m2Fnuz: return e5m2[h % 3u];
    default: return e2m1[h % 3u];
    }
  }
  // The signed magnitude at live position `o` of block `b`.  Each value in a
  // positive quarter comes back negated in a negative one, shuffled, so the
  // line sums to zero.
  double magnitude(int operand, int64_t line, int64_t b, int64_t o, const int signs[4]) const
  {
    const int q = (int)(o / quarter_);
    int rank = 0;
    for (int i = 0; i < q; i++)
      rank += signs[i] == signs[q];
    const int64_t half = 2 * quarter_;
    int64_t at = rank * quarter_ + o % quarter_;
    if (signs[q] < 0)
      at = (at * (half % 10007 ? 10007 : 10009) + 3) % half;
    const uint32_t h = detail::proofHash((uint32_t)line * 2u + (uint32_t)operand, (uint32_t)b, (uint32_t)at);
    return signs[q] * drawn(operand ? s_.weight : s_.act, operand != 0, h);
  }

  std::string gap() const
  {
    const bool intAct = s_.act == DType::Int8 || s_.act == DType::Uint8 || s_.act == DType::Int16;
    if (aMax_ <= 0.0 || s_.act == DType::Int4 ||
        (intAct ? s_.weight != DType::Int8 && s_.weight != DType::Int4 : s_.weight != s_.act))
      return std::string("there is no probe for ") + toString(s_.act) + " x " + toString(s_.weight) + " codes";
    if (outScale_ <= 0.0f)
      return std::string("there is no probe with scales held in ") + toString(s_.scaleType);
    if (s_.rows < 1 || s_.cols < 3 || s_.taps < 1 || s_.depth < 1)
      return "the probe needs at least 3 output columns";
    if (quarter_ < 1 || s_.depth % span_)
      return "a depth of " + std::to_string(s_.depth) + " does not hold whole blocks of " + std::to_string(span_);
    if (s_.depth * s_.taps < kCancelMinProducts)
      return "sums of " + std::to_string(s_.depth * s_.taps) +
             " products are too short to show a float kernel's rounding";
    return std::string();
  }

  // Run the probe on this host the way a float kernel would: the scaled values
  // in fp32, fp16 and bf16, summed in fp32 over as many running totals as a
  // wide vector unit keeps.  Each must get an output wrong, or the probe would
  // pass it.
  std::string blindSpot() const
  {
    const int64_t rows = std::min<int64_t>(s_.rows, 2), cols = std::min<int64_t>(s_.cols, 15);
    const int64_t products = s_.depth * s_.taps;
    std::vector<float> x((size_t)(rows * s_.depth)), w((size_t)(cols * products));
    for (DType t : {DType::Fp32, DType::Fp16, DType::Bf16})
    {
      for (int64_t r = 0; r < rows; r++)
        for (int64_t k = 0; k < s_.depth; k++)
          x[(size_t)(r * s_.depth + k)] = (float)detail::proofRound(a(r, k) * s_.actScale, t);
      for (int64_t c = 0; c < cols; c++)
        for (int64_t k = 0; k < products; k++)
          w[(size_t)(c * products + k)] =
              (float)detail::proofRound(b(c, k % s_.depth, (int)(k / s_.depth)) * s_.weightScale, t);
      uint64_t wrong = 0;
      for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
        {
          float lane[64] = {}, sum = 0.0f;
          for (int64_t k = 0; k < products; k++)
            lane[k % 64] += x[(size_t)(r * s_.depth + k % s_.depth)] * w[(size_t)(c * products + k)];
          for (float l : lane)
            sum += l;
          double v = sum / outUnit(), err = 0.0;
          if (s_.quantizedOut)
            v = std::max(aMin_, std::min(aMax_, isInteger(s_.act) ? std::nearbyint(v) : detail::proofRound(v, s_.act)));
          wrong += !rightOutput(v, target(c), s_.quantizedOut, err);
        }
      if (!wrong)
        return std::string("at these sizes and scales ") + toString(t) + " arithmetic would give the same answer";
    }
    return std::string();
  }

  CancelSpec s_;
  int64_t span_ = 0, quarter_ = 0;
  float outScale_ = 0.0f;
  double aMin_ = 0.0, aMax_ = 0.0, bMin_ = 0.0, bMax_ = 0.0;
  std::string invalid_;
};

// ── Absorb ─────────────────────────────────────────────────────────────────

struct AbsorbSpec
{
  // The operands' types: Fp16, Bf16, an fp8 type, or Nvfp4 / Mxfp4, which need
  // their block scales (aScale, bScale).  A weight-only graph's weights are
  // Int8 or Int4 codes at a scale of 1 throughout, and `act` is the float type
  // of its activations.
  DType act = DType::Fp16;
  DType weight = DType::Fp16;
  int64_t rows = 256, depth = 4096, cols = 256;
  // What the running total climbs to, and no further: 32768 for a library,
  // 2048 for an ML runtime, whose unit may hold intermediates in a limited
  // range -- the Neural Engine misbehaves past about 32768.  A power of two.
  double total = 32768.0;
  // Positions the large value is spread over, a power of two, so that every
  // lane of a total split up to this many ways carries it: in one place, a
  // split total would look wide.  A spread of 1 asks another question, once
  // the total is known to be wide: how many neighbouring products are added in
  // 16 bits before they join it (firstKept).
  int64_t spread = 64;
};

// Every row of x is the same: a, then ones, then -a.  Every column of w is b
// at both ends and one tiny term in between, at a position of its own, spread
// evenly over K.  Each output is +total, +tiny, -total: exactly the tiny term,
// or 0 where a 16-bit total absorbed it.
//
// Integer weights have no range to put a tiny term in, so there the range is
// the activations': a, then a tiny value, then -a, against weights of one code
// or 0.  A recipe that scales each column, block or table of weights by its
// largest magnitude has to come to this probe's scale of 1, so that magnitude
// is the type's largest code: int4's one code is its largest, and int8's, 64,
// leaves 127 to a position where every activation is 0 (range()), since 64
// products of 127 are no exact fp16 sum.  A kernel that quantizes the
// activations rounds the tiny value to 0 in every column, the control's too,
// and reads Unknown: its total is an integer one, which is CancelProbe's to
// show.
//
// One column, control(), has no large value at its ends, so no total of any
// width loses its tiny term.  A product of zeros, or one never written, is
// wrong there, and without it would read as a 16-bit total's.
class AbsorbProbe
{
public:
  explicit AbsorbProbe(const AbsorbSpec &spec) : s_(spec)
  {
    block_ = blockOf(s_.act);
    int e = 0;
    const double each = s_.spread > 0 ? s_.total / (double)s_.spread : 0.0;
    if (each >= 1.0 && std::frexp(each, &e) == 0.5 && (s_.spread & (s_.spread - 1)) == 0)
    {
      if (isInteger(s_.weight))
      {
        // The tiny product is 2^-13 of the large one where the float form's
        // is 2^-12: int4's large ones are 7/8 of `each`, below which fp16's
        // last place is half as large.
        b_ = bTiny_ = s_.weight == DType::Int4 ? 7.0 : 64.0;
        a_ = each / (s_.weight == DType::Int4 ? 8.0 : 64.0);
        aTiny_ = std::ldexp(a_, -13);
        tiny_ = b_ * aTiny_;
      }
      else
      {
        a_ = std::ldexp(1.0, e / 2); // 2^ceil(log2(each) / 2)
        b_ = each / a_;
        bTiny_ = tiny_ = std::ldexp(each, -12); // a quarter of fp16's last place at `each`
      }
    }
    invalid_ = gap();
  }

  const std::string &invalid() const { return invalid_; }
  const AbsorbSpec &spec() const { return s_; }
  // What every output is when nothing is lost.
  double tiny() const { return tiny_; }
  // The column every total answers with the tiny term: the last, whose
  // position along K another column has too where there are more columns than
  // positions.
  int64_t control() const { return s_.cols - 1; }
  // Where column `col`'s tiny term sits along K.
  int64_t position(int64_t col) const
  {
    const int64_t n = s_.depth - 2 * s_.spread - (s_.weight == DType::Int8 ? 1 : 0);
    if (s_.cols >= n)
      return s_.spread + col % n;
    const int64_t lo = col * n / s_.cols, hi = (col + 1) * n / s_.cols;
    return s_.spread + lo + (int64_t)(hash32((uint32_t)col) % (uint32_t)(hi - lo));
  }

  // Where int8 weights hold 127 and every activation is 0: the last position
  // before the closing large value.  -1 for every other type.
  int64_t range() const { return s_.weight == DType::Int8 ? s_.depth - s_.spread - 1 : -1; }

  // Values, or for a block-scaled type the codes its block scales multiply.
  double a(int64_t, int64_t k) const
  {
    if (k == range())
      return 0.0;
    const double v = end(k) ? (block_ ? 4.0 : a_) : aTiny_;
    return k >= s_.depth - s_.spread ? -v : v;
  }
  double b(int64_t col, int64_t k) const
  {
    if (end(k))
      return col == control() ? 0.0 : block_ ? 4.0 : b_;
    if (k == range())
      return 127.0;
    return k == position(col) ? (block_ ? 0.5 : bTiny_) : 0.0;
  }
  // A block-scaled type's scales, all powers of two: one per blockSize()
  // elements along K, for every row of A the same.
  int64_t blockSize() const { return block_; }
  double aScale(int64_t blk) const { return end(blk * block_) ? a_ / 4.0 : 1.0; }
  double bScale(int64_t col, int64_t blk) const
  {
    if (end(blk * block_))
      return b_ / 4.0;
    return blk == position(col) / block_ ? 2.0 * tiny_ : 1.0;
  }

  void writeA(void *dst, DType t, size_t rowStride, size_t depthStride) const
  {
    if (invalid_.empty())
      detail::proofWrite(dst, t, s_.rows, 1, s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * rowStride; },
                         [&](int64_t l, int64_t k) { return a(l, k); });
  }
  void writeB(void *dst, DType t, size_t colStride, size_t depthStride) const
  {
    if (invalid_.empty())
      detail::proofWrite(dst, t, s_.cols, s_.cols, s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * colStride; },
                         [&](int64_t l, int64_t k) { return b(l, k); });
  }

  // Judge the product, or its maximum over rows.  An output that is neither
  // the tiny term nor 0, or a control output that is not the tiny term, says
  // the product is not this matmul's, and then nothing is known of its total.
  TotalProof judge(const ProductView &got) const
  {
    TotalProof p;
    p.why = !invalid_.empty() ? invalid_ : detail::viewGap(got, s_.cols);
    if (!p.why.empty())
      return p;
    uint64_t controls = 0, broken = 0;
    detail::eachOutput(got, [&](int64_t col, double v) {
      if (col == control())
      {
        controls++;
        broken += !detail::proofSame(v, tiny_);
        return;
      }
      p.outputs++;
      p.lost += detail::proofSame(v, 0.0);
      if (!detail::proofSame(v, tiny_))
        return;
      p.kept++;
      const int64_t at = position(col);
      p.firstKept = p.firstKept < 0 ? at : std::min(p.firstKept, at);
      p.lastKept = std::max(p.lastKept, at);
    });
    if (broken)
      p.why = std::to_string(broken) + " of " + std::to_string(controls) +
              " outputs that no running total can lose came back wrong";
    else if (p.kept + p.lost != p.outputs)
      p.why = std::to_string(p.outputs - p.kept - p.lost) + " of " + std::to_string(p.outputs) +
              " outputs are neither the small term nor 0";
    else
      p.total = p.kept == p.outputs ? Total::Wide : p.kept ? Total::Rounded : Total::Narrow;
    return p;
  }

private:
  static int64_t blockOf(DType t) { return t == DType::Nvfp4 ? 16 : t == DType::Mxfp4 ? 32 : 0; }
  bool end(int64_t k) const { return k < s_.spread || k >= s_.depth - s_.spread; }

  std::string gap() const
  {
    if (tiny_ <= 0.0)
      return "the large value and its spread must be powers of two";
    if (s_.rows < 1 || s_.cols < 2)
      return "the probe needs at least 2 output columns";
    if (s_.depth <= 2 * s_.spread)
      return "a depth of " + std::to_string(s_.depth) + " leaves no room between the two large values";
    if (block_ != blockOf(s_.weight))
      return "only one operand is block-scaled";
    if (block_)
      return s_.depth % block_ || s_.spread % block_ ? "the depth does not hold whole blocks" : std::string();
    // Integer weights are held as the activations' type once they are widened.
    const bool codes = s_.weight == DType::Int8 || s_.weight == DType::Int4;
    const DType weight = codes ? s_.act : s_.weight;
    for (double v : {a_, aTiny_, b_, bTiny_, tiny_})
      if (detail::proofBits(s_.act) == 0 || detail::proofBits(weight) == 0 || isInteger(s_.act) ||
          isInteger(weight) || !detail::proofHolds(v, s_.act) || !detail::proofHolds(v, weight))
        return std::string(toString(s_.act)) + " x " + toString(s_.weight) + " cannot hold the probe's values";
    return std::string();
  }

  AbsorbSpec s_;
  int64_t block_ = 0;
  double a_ = 0.0, b_ = 0.0;             // the large product's two factors
  double aTiny_ = 1.0, bTiny_ = 0.0;     // and the tiny one's
  double tiny_ = 0.0;
  std::string invalid_;
};

// The accumulator a row of `operand` is keyed by (Dim::Acc): its own 16-bit
// type where the total is narrow -- fp16 for fp8 and fp4 operands -- and
// otherwise the usual one, which is also what an absent key means.  A
// weight-only row's `operand` is its activations' type.
inline DType totalAcc(const TotalProof &p, DType operand)
{
  if (!p.narrow())
    return usualAccumulator(operand);
  return operand == DType::Bf16 ? DType::Bf16 : DType::Fp16;
}

// ── Operand width ──────────────────────────────────────────────────────────

struct WidthSpec
{
  DType type = DType::Fp32; // Fp32, Fp64 or Tf32
  int64_t rows = 256, depth = 256, cols = 256;
};

// One operand is 1 + 2^-20 (2^-40 for fp64) and a product of -1 takes the 1
// away.  Even columns meet the wide value in A, odd ones in B, each pair at a
// position of its own.  Kept, every output is 2^-20; lost, it is 0, which is
// what tf32's ten mantissa bits give.
class OperandWidthProbe
{
public:
  explicit OperandWidthProbe(const WidthSpec &spec) : s_(spec)
  {
    eps_ = std::ldexp(1.0, s_.type == DType::Fp64 ? -40 : -20);
    if (s_.type != DType::Fp32 && s_.type != DType::Fp64 && s_.type != DType::Tf32)
      invalid_ = std::string("there is no operand width probe for ") + toString(s_.type);
    else if (s_.rows < 1 || s_.cols < 2 || s_.depth < 4)
      invalid_ = "the probe needs at least 2 columns and a depth of 4";
  }

  const std::string &invalid() const { return invalid_; }
  const WidthSpec &spec() const { return s_; }
  double epsilon() const { return eps_; }

  double a(int64_t, int64_t k) const { return k % 2 ? -1.0 : k % 4 ? 1.0 : 1.0 + eps_; }
  double b(int64_t col, int64_t k) const
  {
    const int64_t pair = col % pairs();
    if (k / 2 != pair)
      return 0.0;
    return pair % 2 && k % 2 == 0 ? 1.0 + eps_ : 1.0;
  }

  // The operands are stored in the call's element type: fp64 for fp64, fp32
  // for fp32 and tf32.
  void writeA(void *dst, size_t rowStride, size_t depthStride) const
  {
    if (invalid_.empty())
      detail::proofWrite(dst, s_.type, s_.rows, 1, s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * rowStride; },
                         [&](int64_t l, int64_t k) { return a(l, k); });
  }
  void writeB(void *dst, size_t colStride, size_t depthStride) const
  {
    if (invalid_.empty())
      detail::proofWrite(dst, s_.type, s_.cols, pairs(), s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * colStride; },
                         [&](int64_t l, int64_t k) { return b(l, k); });
  }

  // Proven is "the operands were as wide as the type named": every output the
  // small term for fp32 and fp64, every output 0 for tf32.
  ArithProof judge(const ProductView &got) const
  {
    ArithProof p;
    p.probe = Probe::OperandWidth;
    p.why = !invalid_.empty() ? invalid_ : detail::viewGap(got, s_.cols);
    if (!p.why.empty())
      return p;
    const double want = s_.type == DType::Tf32 ? 0.0 : eps_;
    detail::eachOutput(got, [&](int64_t, double v) {
      detail::countOutput(p, detail::proofSame(v, want), v - want);
    });
    return detail::settle(p);
  }

private:
  // Whole groups of four positions, so both kinds of column are always there.
  int64_t pairs() const { return s_.depth / 4 * 2; }

  WidthSpec s_;
  double eps_ = 0.0;
  std::string invalid_;
};

// ── Exact sum ──────────────────────────────────────────────────────────────

struct ExactSumSpec
{
  DType act = DType::Int8; // Int8 or Int4
  DType weight = DType::Int8;
  int64_t rows = 256, depth = 4096, cols = 256;
  // The largest weight magnitude; 0 for the type's whole range.  63 tells a
  // kernel that saturates 16-bit pair sums (x86 without VNNI), which is exact
  // there and wrong on full-range codes, from one that is not integer at all.
  int weightMax = 0;
};

// Codes of matching signs, so the totals keep climbing: int8's pass 2^24 and
// are not multiples of fp32's spacing there, so no total that is ever held in
// fp32 gives them, however it was split.  int4's products are 64 at most, and
// no depth a library runs takes their sum past 2^24; there an fp32 total gives
// the int32 answer, and pastFp32() is false: a pass excludes 16-bit totals,
// and text must not claim an int32 one on its strength.
class ExactSumProbe
{
public:
  explicit ExactSumProbe(const ExactSumSpec &spec) : s_(spec)
  {
    const bool known = (s_.act == DType::Int8 || s_.act == DType::Int4) &&
                       (s_.weight == DType::Int8 || s_.weight == DType::Int4);
    if (!known)
    {
      invalid_ = std::string("there is no exact sum probe for ") + toString(s_.act) + " x " + toString(s_.weight);
      return;
    }
    if (s_.rows < 1 || s_.cols < 1 || s_.depth < 1)
    {
      invalid_ = "the product is empty";
      return;
    }
    // The smallest magnitude that still takes the total past 2^24: deep sums
    // use the whole range, shallow ones only its upper end.
    const int aMax = s_.act == DType::Int8 ? 127 : 7, bAll = s_.weight == DType::Int8 ? 127 : 7;
    const int bMax = s_.weightMax > 0 ? std::min(s_.weightMax, bAll) : bAll;
    const bool int8 = s_.act == DType::Int8 && s_.weight == DType::Int8;
    const double share = std::sqrt(1.1 * 16777216.0 / ((double)s_.depth * aMax * bMax));
    const double low = int8 ? std::max(0.0, std::min(0.95, 2.0 * share - 1.0)) : 0.0;
    a_ = codes(0, kRows, aMax, low, true);
    b_ = codes(1, kCols, bMax, low, s_.weightMax <= 0);
    sums_.assign((size_t)(kRows * kCols), 0);
    const int64_t fp16Most = 2048, fp32Most = 16777216;
    bool past16 = false;
    for (int64_t r = 0; r < kRows; r++)
      for (int64_t c = 0; c < kCols; c++)
      {
        const int8_t *x = &a_[(size_t)(r * s_.depth)], *w = &b_[(size_t)(c * s_.depth)];
        int64_t sum = 0;
        for (int64_t k = 0; k < s_.depth; k++)
          sum += (int)x[k] * (int)w[k];
        sums_[(size_t)(r * kCols + c)] = sum;
        // A sum whose significant bits outnumber the mantissa's is one a float
        // of that width cannot be.
        if (r < s_.rows && c < s_.cols)
        {
          pastFp32_ = pastFp32_ || odd(sum) >= fp32Most;
          past16 = past16 || odd(sum) >= fp16Most;
        }
        if (sum > 2147483647 || sum < -2147483647)
          invalid_ = "sums of " + std::to_string(s_.depth) + " products do not fit an int32";
      }
    if (invalid_.empty() && !(int8 ? pastFp32_ : past16))
      invalid_ = "sums of " + std::to_string(s_.depth) + " products are small enough for a float total to be exact";
  }

  const std::string &invalid() const { return invalid_; }
  const ExactSumSpec &spec() const { return s_; }
  bool pastFp32() const { return pastFp32_; }

  int a(int64_t row, int64_t k) const { return a_[(size_t)(row % kRows * s_.depth + k)]; }
  int b(int64_t col, int64_t k) const { return b_[(size_t)(col % kCols * s_.depth + k)]; }
  int64_t sum(int64_t row, int64_t col) const { return sums_[(size_t)(row % kRows * kCols + col % kCols)]; }

  // `t` is the operand's type, or Uint8 for Int8 where the call takes unsigned
  // codes with a zero point of 128.
  void writeA(void *dst, DType t, size_t rowStride, size_t depthStride) const
  {
    if (invalid_.empty())
      detail::proofWrite(dst, t, s_.rows, kRows, s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * rowStride; },
                         [&](int64_t l, int64_t k) { return (double)a(l, k); });
  }
  void writeB(void *dst, DType t, size_t colStride, size_t depthStride) const
  {
    if (invalid_.empty())
      detail::proofWrite(dst, t, s_.cols, kCols, s_.depth, depthStride,
                         [&](int64_t l) { return (size_t)l * colStride; },
                         [&](int64_t l, int64_t k) { return (double)b(l, k); });
  }

  ArithProof judge(const ProductView &got) const
  {
    ArithProof p;
    p.probe = Probe::ExactSum;
    p.why = !invalid_.empty() ? invalid_ : detail::viewGap(got, s_.cols);
    if (p.why.empty() && got.rows != s_.rows)
      p.why = "the product came back with " + std::to_string(got.rows) + " rows, not " + std::to_string(s_.rows);
    if (!p.why.empty())
      return p;
    const bool byRow = got.colStride <= got.rowStride;
    for (int64_t o = 0; o < (byRow ? got.rows : got.cols); o++)
      for (int64_t i = 0; i < (byRow ? got.cols : got.rows); i++)
      {
        const int64_t r = byRow ? o : i, c = byRow ? i : o;
        const double v = detail::proofLoad(got.data, (uint64_t)r * got.rowStride + (uint64_t)c * got.colStride, got.type);
        const double want = (double)sum(r, c);
        detail::countOutput(p, detail::proofSame(v, want), v - want);
      }
    return detail::settle(p);
  }

private:
  // Distinct lines of A and of B: enough that a kernel meets many sums, few
  // enough that the reference costs the host milliseconds at any size.
  static constexpr int64_t kRows = 31, kCols = 37;

  static int64_t odd(int64_t v)
  {
    v = v < 0 ? -v : v;
    while (v && v % 2 == 0)
      v /= 2;
    return v;
  }
  // `lines` lines of codes: magnitudes from low x max up to max, a sign per
  // position shared by A and B, and one per line of B so that totals come in
  // both signs.  The most negative code stands in for a few of the largest.
  std::vector<int8_t> codes(int operand, int64_t lines, int max, double low, bool full) const
  {
    std::vector<int8_t> v((size_t)(lines * s_.depth));
    const int from = std::max(1, (int)std::ceil(low * max));
    for (int64_t l = 0; l < lines; l++)
      for (int64_t k = 0; k < s_.depth; k++)
      {
        const uint32_t h = detail::proofHash((uint32_t)operand + 2u, (uint32_t)l, (uint32_t)k);
        int m = from + (int)(h % (uint32_t)(max - from + 1));
        if ((detail::proofHash(1u, 0u, (uint32_t)k) & 1u) != (uint32_t)(operand && l % 2))
          m = full && m == max ? -max - 1 : -m;
        v[(size_t)(l * s_.depth + k)] = (int8_t)m;
      }
    return v;
  }

  ExactSumSpec s_;
  std::vector<int8_t> a_, b_;
  std::vector<int64_t> sums_;
  bool pastFp32_ = false;
  std::string invalid_;
};

// ── Evidence without a probe ───────────────────────────────────────────────

// Whether a CPU has no arithmetic in `t`, so that a row of that type on it ran
// in something wider whatever the runtime reports.  fp16 and bf16 only; false
// for every other type.  Asked only for a device that is the host's own CPU.
inline bool cpuLacksArithmetic(DType t, const CpuFeatures &f = cpuFeatures())
{
  if (t == DType::Fp16)
    return !(f.avx512fp16 || f.amx_fp16 || f.fp16);
  if (t == DType::Bf16)
    return !(f.avx512bf16 || f.amx_bf16 || f.avx10_2_512 || f.bf16);
  return false;
}

// ── Words ──────────────────────────────────────────────────────────────────
//
// `who` is the answering unit, possessive ("this accelerator's"), and `what`
// the format as the row spells it ("int8", "int16x8", "nvfp4").  A reason
// gives the fact and the figure and names no type the probe did not prove.

// "99.9% of outputs", "12 of 262144 outputs": a share that rounds to nothing
// is counted, and only all of them is 100%.
inline std::string outputShare(uint64_t part, uint64_t whole)
{
  if (whole == 0 || part * 1000 < whole)
    return std::to_string(part) + " of " + std::to_string(whole) + " outputs";
  char pct[32];
  std::snprintf(pct, sizeof pct, part == whole ? "%.0f%%" : "%.1f%%",
                std::floor(1000.0 * (double)part / (double)whole) / 10.0);
  return std::string(pct) + " of outputs";
}

// Why a row is skipped whose claim must be proven: the refutation, or for an
// Unknown verdict that it could not be checked.  Empty when it was proven, over
// sums of `depth` products where the row's are that deep at the least.
inline std::string unprovenReason(const ArithProof &p, const std::string &who, const std::string &what,
                                  int64_t depth = 0)
{
  if (p.provenAt(depth))
    return std::string();
  const std::string so = ", so its rate is not " + what + "'s";
  if (p.proven())
    return who + " answer is exact " + what + " arithmetic over sums of " + std::to_string(p.upTo) +
           " products and not over the " + std::to_string(depth) + " summed here" + so;
  if (!p.refuted())
    return "whether " + who + " answer is " + what + " arithmetic could not be checked (" + p.why +
           "), so its rate is not reported";
  const std::string share = outputShare(p.wrong, p.outputs);
  switch (p.probe)
  {
  case Probe::Cancel:
    return who + " answer was not exact " + what + " arithmetic (" + share + " differ)" + so;
  case Probe::ExactSum:
    return who + " answer was not the exact sum of its " + what + " products (" + share + " differ)" + so;
  case Probe::OperandWidth:
    break;
  }
  if (what == toString(DType::Tf32))
    return who + " answer kept a term " + what + " operands cannot hold (" + share + ")" + so;
  return who + " answer lost a term " + what + " operands hold (" + share + " differ)" + so;
}

// The same for a claim that stands unless refuted, a float's: empty when the
// verdict is Unknown.
inline std::string refutedReason(const ArithProof &p, const std::string &who, const std::string &what)
{
  return p.refuted() ? unprovenReason(p, who, what) : std::string();
}

// Why a row is skipped on a host CPU cpuLacksArithmetic() says lacks `t`.
inline std::string cpuLacksReason(DType t)
{
  const std::string what = toString(t);
  return "this CPU has no " + what + " arithmetic, so it multiplies " + what +
         " operands in a wider type, and the rate is not " + what + "'s";
}

// Why a row is skipped whose runtime's own profile says the multiply ran in
// `ran`.  `runtime` is not possessive: "this provider".
inline std::string ranWiderReason(const std::string &runtime, const std::string &what, const std::string &ran)
{
  return runtime + " ran the " + what + " multiply in " + ran + " by its own profile, so its rate is not " +
         what + "'s";
}

// How a total was kept, after "their products": "added up in 16 bits".
inline std::string totalWords(const TotalProof &p)
{
  switch (p.total)
  {
  case Total::Wide:
    return "added up in more than 16 bits";
  case Total::Rounded:
    if (p.wideTo > 0)
      return "added up in more than 16 bits over " + std::to_string(p.wideTo) +
             " of them, with partial sums rounded to 16 bits over " + std::to_string(p.roundedAt);
    return "added up in more than 16 bits, with partial sums rounded to 16 bits on the way (" +
           outputShare(p.lost, p.outputs) + " lose a small term)";
  case Total::Narrow:
    return "added up in 16 bits";
  case Total::Unknown:
    break;
  }
  return "added up in a type that could not be established";
}

// What a float row's description says of its arithmetic: the operands and the
// total, which is all an answer can show.  `operands` is the type's name.
inline std::string totalClause(const TotalProof &p, const std::string &operands)
{
  if (p.total == Total::Unknown)
    return operands + " operands; the type their products are added up in could not be established";
  return operands + " operands, their products " + totalWords(p);
}

// The sentence a proven row adds where the proof stops at a depth; empty
// where it does not.
inline std::string depthClause(const ArithProof &p)
{
  return p.proven() && p.upTo > 0 ? "  Sums of more than " + std::to_string(p.upTo) + " products were not exact."
                                  : std::string();
}

// A verdict for the log: "refuted, 99.9% of outputs differ, by up to 192".
inline std::string proofSummary(const ArithProof &p)
{
  if (p.proven())
    return "proven, all " + std::to_string(p.outputs) + " outputs exact" +
           (p.upTo > 0 ? " up to sums of " + std::to_string(p.upTo) + " products" : "");
  if (!p.refuted())
    return "unknown, " + p.why;
  char by[48];
  std::snprintf(by, sizeof by, ", by up to %.4g", p.worst);
  return "refuted, " + outputShare(p.wrong, p.outputs) + " differ" + by;
}

inline std::string proofSummary(const TotalProof &p)
{
  if (p.total == Total::Unknown)
    return "unknown total, " + p.why;
  const std::string name = p.total == Total::Wide ? "wide total" : p.narrow() ? "narrow total" : "wide total, rounded on the way";
  return name + ", " + outputShare(p.kept, p.outputs) + " kept the small term" +
         (p.total == Total::Rounded && p.kept > 0 ? " (first at " + std::to_string(p.firstKept) + " along K, last at " +
                                          std::to_string(p.lastKept) + ")"
                                    : "");
}

} // namespace xpupeak

#endif // XPUPEAK_ARITH_PROOF_H
