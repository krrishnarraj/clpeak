#ifdef ENABLE_ONEAPI

#include <oneapi/oneapi_peak.h>
#include <common/common.h>
#include <common/reading_id.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

using xpupeak::Dim; using xpupeak::DType;

#ifdef XPUPEAK_ONEAPI_HAS_JOINT_MATRIX
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#if __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
#include <sycl/ext/oneapi/bfloat16.hpp>
#define XPUPEAK_ONEAPI_JM_HAS_BF16 1
#endif
#include "joint_matrix_spread.h"
#endif

// XMX matrix engine peak — Intel's analog of rocWMMA / cuda WMMA / Vulkan
// coopMatrix / Metal simdgroup_matrix.
//
// The row list is not hardcoded: every combination the device advertises in
// its `matrix_combinations` table becomes a row.  Each entry names the A, B
// and accumulator element types plus a tile shape, where a dimension the
// hardware leaves free is reported as 0 with a `max_*` bound (Xe reports M
// that way) and a fixed dimension carries its single legal size.  Alchemist
// (A380/A770) advertises seven: four 8-bit sign combinations at 8x8x32, fp16
// and bf16 at 8x8x16, and a second, large bf16 tile at 32x32x16.  PVC / Xe2 /
// Xe3 report N=16 and add tf32.
//
// joint_matrix needs M, N and K at compile time, so the shapes below are the
// compiled set; a device advertising anything else records a row naming the
// shape rather than dropping it silently, which is how we learn what to add.
//
// Ops accounting is per sub-group: each sub-group runs its own accumulator
// chain, and how many sub-groups the compiler packs into a work-group is its
// choice — see the note on JM_SG_COUNT_NOTE below.

#ifdef XPUPEAK_ONEAPI_HAS_JOINT_MATRIX

namespace xpupeak_oneapi {
float runJmBlock(OneapiPeak &peak, OneapiDevice &dev, void *out, uint32_t *sgCount,
                 uint32_t numBlocks, uint32_t blockSize,
                 sycl::ext::oneapi::experimental::matrix::matrix_type at,
                 sycl::ext::oneapi::experimental::matrix::matrix_type bt,
                 sycl::ext::oneapi::experimental::matrix::matrix_type ct,
                 uint32_t M, uint32_t N, uint32_t K, uint32_t accumulators, uint32_t trips,
                 uint32_t spread, unsigned int targetTimeUs, unsigned int forced);
}

namespace {

namespace syclex = sycl::ext::oneapi::experimental::matrix;

// MMA iterations per sub-group.  Fixed rather than scaled per tile: the block
// count is derived from a fixed output-byte budget (JM_OUT_BYTES), so blocks
// fall as the tile grows and the work per launch comes out the same for every
// row of a given K.  That keeps launch duration bounded on the large 32x32
// tile -- a fixed block count there would make the launch 16x longer, into
// Windows TDR range on a slow part -- and keeps the end-of-chain store the
// same small fraction of every row, so the rows compare directly.
constexpr uint32_t JM_ITERS = 256;

// Output budget for the test, clamped by device memory at the call site.
// Sized so the 8x8 tile keeps exactly the block count this benchmark has
// always used, which puts the single store at the end of the chain at ~1% of
// a launch.
constexpr uint64_t JM_OUT_BYTES = 512ull << 20;

// Per-instantiation kernel-name tag: SYCL needs a distinct type per
// parallel_for, and the template arguments already are the distinction.
template <typename At, typename Bt, typename Acc, int M, int N, int K, bool SPREAD> struct JmTag;

// The most accumulator a lane may hold for a tile to be timed as blocks on
// four accumulators (runJmBlock): 128 bytes, counted at the
// narrowest sub-group the device offers.  Four of Alchemist's 8x8 fp32 tiles
// at SIMD8 come to exactly that, and so do four 8x16 tiles at SIMD16 on
// PVC/Xe2; four of Alchemist's 32x32 bf16 tiles would be 2 KB a lane, which
// could only spill.  Mirrors Vulkan's kAltAccumulatorBytesPerLane.
constexpr uint32_t JM_FOUR_ACC_BYTES_PER_LANE = 128;

// Returned when the device advertises a tile whose shape has no compiled
// instantiation.  Distinct from -1 (launch failed) so the row can say which
// of the two actually happened.
constexpr float JM_NOT_COMPILED = -2.0f;

// Long spelling, for the verbose combination dump.
static const char *mtName(syclex::matrix_type t)
{
  using mt = syclex::matrix_type;
  switch (t)
  {
    case mt::bf16:   return "bf16";
    case mt::fp16:   return "fp16";
    case mt::tf32:   return "tf32";
    case mt::fp32:   return "fp32";
    case mt::fp64:   return "fp64";
    case mt::sint8:  return "sint8";
    case mt::sint16: return "sint16";
    case mt::sint32: return "sint32";
    case mt::sint64: return "sint64";
    case mt::uint8:  return "uint8";
    case mt::uint16: return "uint16";
    case mt::uint32: return "uint32";
    case mt::uint64: return "uint64";
    default:         return "?";
  }
}

// Compact spelling, for row names and tile labels ("s8xu8+s32").
static const char *mtShort(syclex::matrix_type t)
{
  using mt = syclex::matrix_type;
  switch (t)
  {
    case mt::bf16:   return "bf16";
    case mt::fp16:   return "fp16";
    case mt::tf32:   return "tf32";
    case mt::fp32:   return "fp32";
    case mt::fp64:   return "fp64";
    case mt::sint8:  return "s8";
    case mt::sint16: return "s16";
    case mt::sint32: return "s32";
    case mt::sint64: return "s64";
    case mt::uint8:  return "u8";
    case mt::uint16: return "u16";
    case mt::uint32: return "u32";
    case mt::uint64: return "u64";
    default:         return "x";
  }
}

// Pull the device's joint_matrix combination table.  Sets `threw` so callers
// can distinguish "queried OK, none" from "couldn't query at all".
static std::vector<syclex::combination> queryCombos(const sycl::device &d, bool &threw)
{
  threw = false;
  try {
    return d.get_info<
      sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
  } catch (const std::exception &e) {
    XPUPEAK_VLOG("joint_matrix: matrix_combinations query threw: %s\n", e.what());
    threw = true;
    return {};
  }
}

// Verbose-only: print every (a/b/c/d type, M/N/K, max M/N/K) the device accepts.
// This is the ground truth the row list below is derived from.
static void dumpMatrixCombinations(const std::vector<syclex::combination> &combos)
{
  if (!::xpupeak::verboseEnabled()) return;
  XPUPEAK_VLOG("joint_matrix: device reports %zu matrix combination(s):\n",
               combos.size());
  for (const auto &c : combos)
    XPUPEAK_VLOG("  a=%-5s b=%-5s c=%-5s d=%-5s  M=%zu N=%zu K=%zu  "
                 "(max M=%zu N=%zu K=%zu)\n",
                 mtName(c.atype), mtName(c.btype), mtName(c.ctype), mtName(c.dtype),
                 c.msize, c.nsize, c.ksize,
                 c.max_msize, c.max_nsize, c.max_ksize);
}

// ---------------------------------------------------------------------------
// One row: a combination from the device's table resolved to a concrete tile.
// ---------------------------------------------------------------------------

struct JmTile {
  syclex::matrix_type at{}, bt{}, ct{};
  uint32_t    M = 0, N = 0, K = 0;
  bool        advertised = true;  // false => placeholder for a canonical row
                                  // this device does not offer at all
  std::string metric;             // its reading id: "bf16", "bf16 32x32x16", "u8u8"
  std::string shape;              // "8x8x16"
  std::string label;              // "bf16xbf16+fp32"

  uint64_t volume() const { return (uint64_t)M * N * K; }
};

// A free dimension is reported as 0 with a max_* bound; a fixed one carries
// its single legal size.  Take the largest tile the entry permits.
static uint32_t resolveDim(size_t fixed, size_t maxv)
{
  return (uint32_t)(fixed != 0 ? fixed : maxv);
}

// Row stem for an (A,B) type pair, which orders the rows and groups a pair's
// tiles: a same-type FP pair is its data type (bf16/fp16/tf32), signed8 x
// signed8 "int8", and every other pair spells out both operands: "u8u8",
// "s8u8", "u8s8" -- the id of a row whose dims cannot tell it apart
// (finalizeTiles).
static std::string jmBaseName(syclex::matrix_type at, syclex::matrix_type bt)
{
  using mt = syclex::matrix_type;
  if (at == bt)
  {
    switch (at)
    {
      case mt::bf16: case mt::fp16: case mt::tf32:
      case mt::fp32: case mt::fp64:
        return mtShort(at);
      case mt::sint8:
        return "int8";
      default:
        break;
    }
  }
  return std::string(mtShort(at)) + mtShort(bt);
}

// Note for one row, with the tile shape appended so a reader can tell the two
// bf16 rows on Alchemist apart without decoding the name.  The row name says
// which operand of a mixed-sign pair is the unsigned one.
static std::string jmNote(const JmTile &t)
{
  using mt = syclex::matrix_type;
  std::string s;

  if (t.at == mt::bf16 && t.bt == mt::bf16)
    s = "bf16 inputs, fp32 accumulator";
  else if (t.at == mt::fp16 && t.bt == mt::fp16)
    s = "fp16 inputs, fp32 accumulator";
  else if (t.at == mt::tf32 && t.bt == mt::tf32)
    s = "fp32 inputs rounded to tf32, fp32 accumulator";
  else if (t.at == mt::sint8 && t.bt == mt::sint8)
    s = "int8 inputs, int32 accumulator";
  else if (t.at == mt::uint8 && t.bt == mt::uint8)
    s = "uint8 inputs, int32 accumulator";
  else if ((t.at == mt::uint8 && t.bt == mt::sint8) ||
           (t.at == mt::sint8 && t.bt == mt::uint8))
    s = "Mixed-sign 8-bit inputs, int32 accumulator";
  else
    s = std::string(mtShort(t.at)) + " x " + mtShort(t.bt) + " inputs, " +
        mtShort(t.ct) + " accumulator";

  if (!t.shape.empty())
    s += " (tile " + t.shape + ")";
  return s + ".";
}

// True when this accumulator type makes the combination an integer one.
// The benchmark reports integer rows in TOPS and floating-point rows in TFLOPS
// within the single Compute category (integer rows carry a per-reading unit).
static bool jmIsIntAcc(syclex::matrix_type t)
{
  using mt = syclex::matrix_type;
  switch (t)
  {
    case mt::sint8:  case mt::uint8:
    case mt::sint16: case mt::uint16:
    case mt::sint32: case mt::uint32:
    case mt::sint64: case mt::uint64:
      return true;
    default:
      return false;
  }
}

// A matrix_type as the format's data type; false for one the vocabulary has
// no word for (none today: every matrix_type maps).
static bool jmDType(syclex::matrix_type t, DType &out)
{
  using mt = syclex::matrix_type;
  switch (t)
  {
    case mt::bf16:   out = DType::Bf16;   return true;
    case mt::fp16:   out = DType::Fp16;   return true;
    case mt::tf32:   out = DType::Tf32;   return true;
    case mt::fp32:   out = DType::Fp32;   return true;
    case mt::fp64:   out = DType::Fp64;   return true;
    case mt::sint8:  out = DType::Int8;   return true;
    case mt::sint16: out = DType::Int16;  return true;
    case mt::sint32: out = DType::Int32;  return true;
    case mt::sint64: out = DType::Int64;  return true;
    case mt::uint8:  out = DType::Uint8;  return true;
    case mt::uint16: out = DType::Uint16; return true;
    case mt::uint32: out = DType::Uint32; return true;
    case mt::uint64: out = DType::Uint64; return true;
    default:         return false;
  }
}

// A row's coordinates, from the combination it ran: A's type as the row's
// data type, B's as its weights where the two differ, the accumulator where
// it is not the usual one, and the tile.  8-bit integer inputs are int8
// whatever their signs, and so is their 32-bit accumulator
// (docs/format-v4.md, Data types): an s8 x u8 tile and an s8 x s8 one are
// the device's int8 path, as x86's VPDPBUSD and Arm's SDOT are each CPU's,
// so they share a key and the faster is the peak.  The row name still says
// which operand is the unsigned one.
static bool jmByte(syclex::matrix_type t)
{
  return t == syclex::matrix_type::sint8 || t == syclex::matrix_type::uint8;
}

static Dims jmDims(const JmTile &t)
{
  using mt = syclex::matrix_type;
  Dims d;
  DType a, b, c;
  if (jmDType(t.at, a))
  {
    const bool bytes = jmByte(t.at) && jmByte(t.bt);
    if (bytes) a = DType::Int8;
    d.set({Dim::Dtype, a});
    if (!bytes && jmDType(t.bt, b) && b != a) d.set({Dim::Weights, b});
    const bool int32Acc = bytes && (t.ct == mt::sint32 || t.ct == mt::uint32);
    if (!int32Acc && jmDType(t.ct, c) && c != xpupeak::usualAccumulator(a))
      d.set({Dim::Acc, c});
  }
  if (!t.shape.empty()) d.set({Dim::Tile, t.shape});
  return d;
}

// Resolve the device's table into the concrete tiles this category will run.
static std::vector<JmTile> resolveTiles(const std::vector<syclex::combination> &combos,
                                        bool wantInt)
{
  std::vector<JmTile> out;
  for (const auto &c : combos)
  {
    // c and d are the accumulator in and out.  Xe always reports them equal
    // and the kernel below feeds one accumulator back into itself, so a
    // combination that separates them is not something this test can express.
    if (c.ctype != c.dtype) continue;
    if (jmIsIntAcc(c.ctype) != wantInt) continue;

    JmTile t;
    t.at = c.atype;
    t.bt = c.btype;
    t.ct = c.ctype;
    t.M  = resolveDim(c.msize, c.max_msize);
    t.N  = resolveDim(c.nsize, c.max_nsize);
    t.K  = resolveDim(c.ksize, c.max_ksize);
    if (t.M == 0 || t.N == 0 || t.K == 0) continue;   // unresolvable entry

    // Some drivers list one shape twice (once fixed, once as a free dimension
    // whose max lands on the same size).  One row per distinct tile.
    const bool dup = std::any_of(out.begin(), out.end(), [&](const JmTile &o) {
      return o.at == t.at && o.bt == t.bt && o.ct == t.ct &&
             o.M == t.M && o.N == t.N && o.K == t.K;
    });
    if (!dup) out.push_back(t);
  }
  return out;
}

// Make sure the historical row set always appears.  An explicit "tf32 not in
// this device's combinations" row is more useful to a reader than a silently
// missing one, and it keeps the row set stable across devices so baselines
// still compare.
static void addMissingCanonical(std::vector<JmTile> &tiles, bool wantInt)
{
  using mt = syclex::matrix_type;
  struct Canon { mt at, bt, ct; };
  static const Canon fpCanon[]  = {{mt::bf16, mt::bf16, mt::fp32},
                                   {mt::fp16, mt::fp16, mt::fp32},
                                   {mt::tf32, mt::tf32, mt::fp32}};
  static const Canon intCanon[] = {{mt::sint8, mt::sint8, mt::sint32}};

  const Canon *list = wantInt ? intCanon : fpCanon;
  const size_t n    = wantInt ? (sizeof(intCanon) / sizeof(intCanon[0]))
                              : (sizeof(fpCanon)  / sizeof(fpCanon[0]));

  for (size_t i = 0; i < n; i++)
  {
    const std::string want = jmBaseName(list[i].at, list[i].bt);
    const bool have = std::any_of(tiles.begin(), tiles.end(), [&](const JmTile &o) {
      return jmBaseName(o.at, o.bt) == want;
    });
    if (have) continue;
    JmTile t;
    t.at = list[i].at;
    t.bt = list[i].bt;
    t.ct = list[i].ct;
    t.advertised = false;
    tiles.push_back(t);
  }
}

// Order the rows and name them.  Grouping by stem and putting the smallest
// tile of a stem first makes the naming rule below independent of the order
// the driver happened to list its combinations in.
static void finalizeTiles(std::vector<JmTile> &tiles)
{
  std::stable_sort(tiles.begin(), tiles.end(), [](const JmTile &a, const JmTile &b) {
    const std::string an = jmBaseName(a.at, a.bt);
    const std::string bn = jmBaseName(b.at, b.bt);
    if (an != bn) return an < bn;
    return a.volume() < b.volume();
  });

  using mt = syclex::matrix_type;
  std::vector<std::string> ids;   // the rows named so far
  auto taken = [&](const std::string &id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
  };
  for (size_t i = 0; i < tiles.size(); i++)
  {
    JmTile &t = tiles[i];
    if (t.advertised)
      t.shape = std::to_string(t.M) + "x" + std::to_string(t.N) + "x" + std::to_string(t.K);
    t.label = std::string(mtShort(t.at)) + "x" + mtShort(t.bt) + "+" + mtShort(t.ct);

    // A row's id is its dims' words: its data type, its accumulator where
    // that is not the usual one (`fp16 acc_fp16`), and its tile where an
    // earlier row already has those -- Alchemist advertises bf16 at both
    // 8x8x16 and 32x32x16 (`bf16`, `bf16 32x32x16`).  Smallest tile first, so
    // the bare id goes to the same tile on every run.
    //
    // 8-bit operands of mixed signs have int8's dims (jmDims), so no word of
    // theirs tells them from the signed pair: such a row keeps its stem
    // (`u8u8`, `s8u8`, `u8s8`), as does any row whose dims' words an earlier
    // row already took.
    const Dims dims = jmDims(t);
    const bool mixedSigns = jmByte(t.at) && jmByte(t.bt) &&
                            !(t.at == mt::sint8 && t.bt == mt::sint8);
    std::string id = xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc});
    if (taken(id))
      id = xpupeak::readingId(dims, {Dim::Dtype, Dim::Acc, Dim::Tile});
    if (mixedSigns || taken(id))
    {
      id = jmBaseName(t.at, t.bt);
      if (taken(id))
        id += " " + t.shape;
    }
    t.metric = id;
    ids.push_back(id);
  }
}

// ---------------------------------------------------------------------------
// The kernel.
// ---------------------------------------------------------------------------

// Run one matrix-engine variant.  At/Bt are the joint_matrix element types
// (bfloat16, sycl::half, precision::tf32, int8_t, uint8_t); FillA/FillB are
// the types used to fill A/B (float for tf32, otherwise == At/Bt); Acc is the
// accumulator/output element type.  M, N and K are the compile-time tile.
//
// SPREAD builds A and B the way every block kernel does, behind `spread`, the
// flag the host leaves 0 (joint_matrix_spread.h).  Without it they stay
// filled, one value to IGC, which holds such a tile in a few registers and
// copies it out to full width at each DPAS.  That costs issue slots where the
// tiles fit the registers, and is what keeps a tile that does not fit out of
// spills: an A380's bf16 32x32x16 tile, whose accumulator alone fills its
// 128 registers at SIMD8, read 18.7 TFLOPS on filled tiles and 2.25 on
// spread ones, where its 8x8x16 chain read 15.5 and 16.3.  So the chain is
// timed both ways and the faster is kept.
template <typename At, typename Bt, typename Acc, int M, int N, int K, bool SPREAD,
          typename FillA, typename FillB>
static float runJmVariant(OneapiPeak &peak, OneapiDevice &dev,
                          Acc *outBuf, uint32_t *sgCountBuf,
                          uint32_t numBlocks, uint32_t blockSize,
                          FillA aFill, FillB bFill, uint32_t spread,
                          unsigned int targetTimeUs, unsigned int forced)
{
  const uint64_t totalThreads = (uint64_t)numBlocks * blockSize;

  auto submit = [=](sycl::queue &q) -> sycl::event {
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<JmTag<At, Bt, Acc, M, N, K, SPREAD>>(
        sycl::nd_range<1>(totalThreads, blockSize),
        [=](sycl::nd_item<1> it) {
          auto sg = it.get_sub_group();
          syclex::joint_matrix<sycl::sub_group, At,  syclex::use::a, M, K, syclex::layout::row_major>       a;
          // Intel XMX requires the B operand in VNNI/packed layout; a row_major
          // B is rejected at launch on Xe-HPG (Arc/DG2).
          syclex::joint_matrix<sycl::sub_group, Bt,  syclex::use::b, K, N, syclex::layout::ext_intel_packed> b;
          syclex::joint_matrix<sycl::sub_group, Acc, syclex::use::accumulator, M, N> c;
          syclex::joint_matrix_fill(sg, a, aFill);
          syclex::joint_matrix_fill(sg, b, bFill);
          syclex::joint_matrix_fill(sg, c, (Acc)0);
          if constexpr (SPREAD)
          {
            if (spread != 0)
            {
              xpupeak_oneapi::jmSpread(sg, a);
              xpupeak_oneapi::jmSpread(sg, b);
            }
          }
          #pragma unroll 1
          for (uint32_t i = 0; i < JM_ITERS; i++)
            syclex::joint_matrix_mad(sg, c, a, b, c);

          // JM_SG_COUNT_NOTE: the ops accounting is per sub-group, because
          // every sub-group in the work-group runs the whole chain above.  How
          // many sub-groups a work-group holds is IGC's choice: the work-group
          // is sized to the device's widest sub-group, but reqd_sub_group_size
          // cannot be used to pin it (the attribute triggers an IGC "Divide by
          // zero" internal compiler error on DG2 with any non-default size),
          // and DG2's dpas is a SIMD8 instruction, so a 32-wide work-group can
          // compile to four sub-groups.  Assuming one would under-report by
          // exactly that factor, so report the real count back to the host
          // instead of assuming.
          const uint32_t sgPerWG = (uint32_t)sg.get_group_range()[0];
          if (it.get_global_linear_id() == 0) *sgCountBuf = sgPerWG;

          // One output tile per work-group, written by every sub-group in it.
          // They all ran the same chain from the same fill values, so they
          // store identical bytes and the race is benign -- and sharing the
          // slot keeps both the buffer and the store traffic independent of
          // how many sub-groups the compiler decided to pack in.
          Acc *blockOut = outBuf + (size_t)it.get_group(0) * (size_t)(M * N);
          syclex::joint_matrix_store(sg, c,
            sycl::address_space_cast<sycl::access::address_space::global_space,
                                     sycl::access::decorated::no>(blockOut),
            N, syclex::layout::row_major);
        });
    });
  };
  return peak.runKernel(dev, submit, targetTimeUs, forced);
}

// Tile shapes with a compiled instantiation.  Covers every (M,N) Intel Xe
// advertises today: 8x8 (DG2/Alchemist), 8x16 (PVC/Xe2/Xe3), 16x16, and the
// large 32x32 bf16 tile Alchemist reports alongside its 8x8 one.  A shape
// outside this list records a row that names it rather than vanishing, so the
// next unusual part tells us exactly which instantiation to add.
#define XPUPEAK_JM_SHAPES(X)  X(8, 8)  X(8, 16)  X(16, 16)  X(32, 32)

template <typename At, typename Bt, typename Acc, int K, typename FillA, typename FillB>
static float dispatchJmShape(OneapiPeak &peak, OneapiDevice &dev,
                             Acc *out, uint32_t *sgCount,
                             uint32_t numBlocks, uint32_t blockSize,
                             FillA aFill, FillB bFill, uint32_t spread, bool spreadTiles,
                             unsigned int targetTimeUs, unsigned int forced,
                             uint32_t M, uint32_t N)
{
#define XPUPEAK_JM_CASE(MM, NN)                                                 \
  if (M == (MM) && N == (NN))                                                   \
    return spreadTiles                                                          \
        ? runJmVariant<At, Bt, Acc, MM, NN, K, true, FillA, FillB>(              \
              peak, dev, out, sgCount, numBlocks, blockSize,                     \
              aFill, bFill, spread, targetTimeUs, forced)                        \
        : runJmVariant<At, Bt, Acc, MM, NN, K, false, FillA, FillB>(             \
              peak, dev, out, sgCount, numBlocks, blockSize,                     \
              aFill, bFill, spread, targetTimeUs, forced);
  XPUPEAK_JM_SHAPES(XPUPEAK_JM_CASE)
#undef XPUPEAK_JM_CASE
  return JM_NOT_COMPILED;
}

// Floating-point tiles: fp32 accumulator, three A/B element types.  K is fixed
// by the element width on Xe (32 bytes per row of A), so a table entry that
// asks for a different K has no instantiation and says so.
static float runJmFp(OneapiPeak &peak, OneapiDevice &dev,
                     float *out, uint32_t *sgCount,
                     uint32_t numBlocks, uint32_t blockSize, uint32_t spread, bool spreadTiles,
                     unsigned int targetTimeUs, unsigned int forced, const JmTile &t)
{
  using mt = syclex::matrix_type;
  if (t.ct != mt::fp32) return JM_NOT_COMPILED;
#ifdef XPUPEAK_ONEAPI_JM_HAS_BF16
  using bfloat16 = sycl::ext::oneapi::bfloat16;
  if (t.at == mt::bf16 && t.bt == mt::bf16 && t.K == 16)
    return dispatchJmShape<bfloat16, bfloat16, float, 16>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        (bfloat16)1.f, (bfloat16)1.f, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);
#endif
  if (t.at == mt::fp16 && t.bt == mt::fp16 && t.K == 16)
    return dispatchJmShape<sycl::half, sycl::half, float, 16>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        (sycl::half)1.f, (sycl::half)1.f, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);

  // tf32: the matrix element type is precision::tf32, filled with a float.
  if (t.at == mt::tf32 && t.bt == mt::tf32 && t.K == 8)
    return dispatchJmShape<syclex::precision::tf32, syclex::precision::tf32, float, 8>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        1.f, 1.f, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);

  return JM_NOT_COMPILED;
}

// Integer tiles: int32 accumulator, all four signed/unsigned 8-bit A/B pairs.
static float runJmInt(OneapiPeak &peak, OneapiDevice &dev,
                      int32_t *out, uint32_t *sgCount,
                      uint32_t numBlocks, uint32_t blockSize, uint32_t spread, bool spreadTiles,
                      unsigned int targetTimeUs, unsigned int forced, const JmTile &t)
{
  using mt = syclex::matrix_type;
  if (t.ct != mt::sint32 || t.K != 32) return JM_NOT_COMPILED;

  if (t.at == mt::sint8 && t.bt == mt::sint8)
    return dispatchJmShape<int8_t, int8_t, int32_t, 32>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        (int8_t)1, (int8_t)1, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);
  if (t.at == mt::uint8 && t.bt == mt::uint8)
    return dispatchJmShape<uint8_t, uint8_t, int32_t, 32>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        (uint8_t)1, (uint8_t)1, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);
  if (t.at == mt::uint8 && t.bt == mt::sint8)
    return dispatchJmShape<uint8_t, int8_t, int32_t, 32>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        (uint8_t)1, (int8_t)1, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);
  if (t.at == mt::sint8 && t.bt == mt::uint8)
    return dispatchJmShape<int8_t, uint8_t, int32_t, 32>(
        peak, dev, out, sgCount, numBlocks, blockSize,
        (int8_t)1, (uint8_t)1, spread, spreadTiles, targetTimeUs, forced, t.M, t.N);

  return JM_NOT_COMPILED;
}

} // namespace

#endif // XPUPEAK_ONEAPI_HAS_JOINT_MATRIX

int OneapiPeak::runJointMatrix(OneapiDevice &dev, benchmark_config_t &cfg)
{
  // One test for all data types -- integer readings carry their own unit.
  logger::TestSpec spec{"flops",
                        "Peak rate of the device's matrix engine through SYCL joint_matrix.  One "
                        "row per input-type pair and tile shape the device advertises.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "joint_matrix";
  // 2: it runs the tiles the device advertises since 2.1.4, and races its
  // chain against spread tiles and sixteen-product blocks since 3.0.2.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  // Note for the int8 row, used by the paths that skip before any enumeration
  // has happened.  The FP rows there go without one; every row says its data
  // type all the same.
  const char *int8Note = "int8 inputs, int32 accumulator.";

  auto skipEverything = [&](ResultStatus status, const char *reason) {
    for (DType t : {DType::Bf16, DType::Fp16, DType::Tf32})
    {
      const Dims dims = {{Dim::Dtype, t}};
      test.skip(xpupeak::readingId(dims, {Dim::Dtype}), status, reason, "", dims);
    }
    logger::EmitOptions o; o.description = int8Note; o.unit = "ops";
    o.dims = {{Dim::Dtype, DType::Int8}};
    test.skip(xpupeak::readingId(o.dims, {Dim::Dtype}), status, reason, o);
  };

#ifndef XPUPEAK_ONEAPI_HAS_JOINT_MATRIX
  skipEverything(ResultStatus::Unsupported,
                 "joint_matrix header not available in this oneAPI toolchain");
  return 0;
#else
  auto jmOpts = [&](const JmTile &t) {
    logger::EmitOptions o;
    o.description = jmNote(t);
    if (jmIsIntAcc(t.ct)) o.unit = "ops";
    o.dims = jmDims(t);
    return o;
  };

  // Query the device's matrix-combination table ONCE: it is both the verbose
  // dump and the source of the row list below.
  bool combosThrew = false;
  const auto combos = queryCombos(dev.dev, combosThrew);

  if (!combosThrew)
    dumpMatrixCombinations(combos);

  if (!dev.info.xmxSupported)
  {
    skipEverything(ResultStatus::Unsupported,
                   "XMX matrix engine not available on this device");
    return 0;
  }

  std::vector<JmTile> tilesFp = resolveTiles(combos, false);
  std::vector<JmTile> tilesInt = resolveTiles(combos, true);
  bool haveFp = !tilesFp.empty();
  bool haveInt = !tilesInt.empty();
  if (!haveFp && !haveInt)
  {
    skipEverything(ResultStatus::Unsupported,
                   combosThrew
                     ? "device's matrix-combination table could not be queried"
                     : "device advertises no matrix combinations");
    return 0;
  }
  if (haveFp) { addMissingCanonical(tilesFp, false); finalizeTiles(tilesFp); }
  if (haveInt) { addMissingCanonical(tilesInt, true); finalizeTiles(tilesInt); }
  std::vector<JmTile> tiles;
  tiles.reserve(tilesFp.size() + tilesInt.size());
  tiles.insert(tiles.end(), tilesFp.begin(), tilesFp.end());
  tiles.insert(tiles.end(), tilesInt.begin(), tilesInt.end());

  // The work-group is the device's widest sub-group, but IGC decides the SIMD
  // width it compiles at, so a work-group may end up holding several sub-groups
  // -- see JM_SG_COUNT_NOTE in the kernel, which reports the real count back.
  // maxSgPerWG (widest work-group split into narrowest sub-groups) is the
  // sanity bound that readback is checked against.
  uint32_t blockSize = dev.info.preferredSubGroupSize;
  if (blockSize == 0) blockSize = 32;      // fallback
  uint32_t minSgSize = blockSize;
  for (size_t s : dev.info.subGroupSizes)
    if (s > 0 && (uint32_t)s < minSgSize) minSgSize = (uint32_t)s;
  const uint32_t maxSgPerWG =
      std::max<uint32_t>(1u, blockSize / std::max<uint32_t>(1u, minSgSize));

  // One allocation shared by every row, sized to a fixed byte budget; each row
  // then takes as many blocks as its own tile fits into it.  Blocks therefore
  // fall as the tile grows, which is what keeps the work per launch -- and so
  // the launch duration and the store overhead -- the same for every row.
  uint64_t maxTileElems = 0;
  for (const auto &t : tiles)
    if (t.advertised)
      maxTileElems = std::max<uint64_t>(maxTileElems, (uint64_t)t.M * t.N);

  const uint64_t globalThreads = targetGlobalThreads((uint32_t)dev.info.numCUs);
  const uint64_t wantBlocks    = globalThreads / blockSize;
  // fp32 and int32 accumulators are both 4 bytes, so one figure covers both.
  uint64_t outElems = std::min(JM_OUT_BYTES, dev.info.totalGlobalMem / 4) / 4;
  if (outElems < maxTileElems) outElems = maxTileElems;   // room for one block

  const unsigned int forced = forceIters ? specifiedIters : 0;

  // Left 0, so every tile runs as filled; it reaches each kernel as an
  // argument only so no compiler can treat a tile as one value
  // (joint_matrix_spread.h).
  const uint32_t spread = 0;

  auto skipRows = [&](ResultStatus status, const std::string &reason) {
    for (const auto &t : tiles)
      test.skip(t.metric, status, reason, jmOpts(t));
  };

  void *out = (void *)sycl::malloc_device<float>(outElems, dev.stream);
  uint32_t *sgCount = sycl::malloc_device<uint32_t>(1, dev.stream);
  if (!out || !sgCount)
  {
    if (out)     sycl::free(out, dev.stream);
    if (sgCount) sycl::free(sgCount, dev.stream);
    skipRows(ResultStatus::Error, "Failed to allocate output buffer");
    return -1;
  }

  for (const auto &t : tiles)
  {
    if (!t.advertised)
    {
      test.skip(t.metric, ResultStatus::Unsupported,
                t.label + " not in this device's matrix-engine combinations",
                jmOpts(t));
      continue;
    }

    const uint64_t tileElems = (uint64_t)t.M * t.N;
    const bool isInt = jmIsIntAcc(t.ct);

    // One timing of this tile: `blockAccs` 0 is the accumulator chain, on
    // spread tiles or filled ones as `spreadTiles` says (runJmVariant), else
    // runJmBlock's sixteen-product blocks on that many accumulators, which
    // stores that many tiles a block.  As many blocks as the tile fits into
    // the shared buffer -- see the sizing note above.  Returns the
    // microseconds a launch took (JM_NOT_COMPILED / <= 0 as the runners do)
    // and the ops that launch issued.
    auto timeTile = [&](uint32_t blockAccs, bool spreadTiles, double &ops) -> float {
      const uint64_t perBlock = tileElems * (blockAccs ? blockAccs : 1);
      if (outElems < perBlock)
        return -1.0f;
      uint64_t blocks = std::min<uint64_t>(wantBlocks, outElems / perBlock);
      if (blocks == 0) blocks = 1;
      const uint32_t numBlocks = (uint32_t)blocks;

      float us;
      if (blockAccs)
        us = xpupeak_oneapi::runJmBlock(*this, dev, out, sgCount, numBlocks, blockSize,
                                        t.at, t.bt, t.ct, t.M, t.N, t.K, blockAccs,
                                        JM_ITERS / 16, spread, cfg.targetTimeUs, forced);
      else if (isInt)
        us = runJmInt(*this, dev, (int32_t *)out, sgCount, numBlocks, blockSize, spread,
                      spreadTiles, cfg.targetTimeUs, forced, t);
      else
        us = runJmFp(*this, dev, (float *)out, sgCount, numBlocks, blockSize, spread,
                     spreadTiles, cfg.targetTimeUs, forced, t);
      if (us <= 0.0f)
        return us;

      // How many chains actually ran per work-group (JM_SG_COUNT_NOTE).
      uint32_t sgPerWG = 0;
      try {
        dev.stream.memcpy(&sgPerWG, sgCount, sizeof(uint32_t)).wait();
      } catch (const std::exception &e) {
        XPUPEAK_VLOG("joint_matrix: sub-group count readback failed: %s\n", e.what());
        sgPerWG = 0;
      }
      // maxSgPerWG is a hard upper bound (widest work-group over narrowest
      // advertised sub-group), so a value outside it means the readback is not
      // to be trusted; fall back to the historical assumption and say so.
      if (sgPerWG == 0 || sgPerWG > maxSgPerWG)
      {
        XPUPEAK_VLOG("joint_matrix: implausible sub-group count %u (bound %u), "
                     "assuming 1\n", sgPerWG, maxSgPerWG);
        sgPerWG = 1;
      }
      XPUPEAK_VLOG("joint_matrix: %s %s%s -- %u work-items/work-group ran as %u "
                   "sub-group(s), %u blocks\n",
                   t.label.c_str(), t.shape.c_str(),
                   blockAccs == 1 ? " as one-accumulator blocks"
                   : blockAccs ? " as four-accumulator blocks"
                   : spreadTiles ? " as a chain" : " as a chain on filled tiles",
                   blockSize, sgPerWG, numBlocks);
      // Both shapes issue JM_ITERS mads a sub-group: the blocks as
      // JM_ITERS / 16 trips of sixteen.
      const double mads = (double)JM_ITERS;
      ops = (double)numBlocks * (double)sgPerWG * (double)t.volume() * 2.0 * mads;
      return us;
    };

    // The chain on filled tiles first: it is the form this test has always
    // run, so it is what every other form faces the fold guard against.
    double ops = 0.0;
    const float us = timeTile(0, false, ops);
    if (us == JM_NOT_COMPILED)
    {
      test.skip(t.metric, ResultStatus::Unsupported,
                "tile " + t.label + " " + t.shape +
                  " has no compiled instantiation in this build",
                jmOpts(t));
      continue;
    }
    if (us <= 0.0f)
    {
      test.skip(t.metric, ResultStatus::Error, "kernel launch failed", jmOpts(t));
      continue;
    }
    float value = (float)(ops * 1.0e6 / us);

    // And on spread tiles, then as runJmBlock's sixteen-product blocks: on
    // one accumulator, and -- where the tile leaves room for them -- on four
    // (the blocks spread their tiles always: they are built only for tiles
    // that fit the registers).  A failure here is not an error: the chain
    // already produced a reading.
    logger::EmitOptions opts = jmOpts(t);
    const float chain = value;
    const char *shapeNames[4] = {"mad chain on filled tiles",
                                 "mad chain",
                                 "16-mad blocks, 1 accumulator",
                                 "16-mad blocks, 4 accumulators"};
    // The same four as the reading's `form`, when it raced more than one.
    const char *shapeForms[4] = {"chain_filled", "chain_spread", "blocks_1acc", "blocks_4acc"};
    int ran = 1;
    int best = 0;
    for (int shape : {1, 2, 3})
    {
      const uint32_t accs = shape == 1 ? 0u : shape == 2 ? 1u : 4u;
      const uint64_t fourAccBytes = 4ull * tileElems * 4;   // fp32 and int32 alike
      if (accs == 4 && fourAccBytes > (uint64_t)JM_FOUR_ACC_BYTES_PER_LANE * minSgSize)
        continue;
      double formOps = 0.0;
      const float formUs = timeTile(accs, true, formOps);
      if (formUs <= 0.0f)
        continue;
      const float form = (float)(formOps * 1.0e6 / formUs);
      XPUPEAK_VLOG("joint_matrix: %s %s chain on filled tiles %.1f, %s %.1f %s\n",
                   t.label.c_str(), t.shape.c_str(), chain, shapeNames[shape], form,
                   isInt ? "ops" : "flops");
      if (form > chain * MAX_ALT_CHAIN_RATIO)
      {
        XPUPEAK_VLOG("joint_matrix: %s %s %s %.1fx faster -- rejecting it as a "
                     "compiler fold\n",
                     t.label.c_str(), t.shape.c_str(), shapeNames[shape], form / chain);
        continue;
      }
      ran++;
      if (form > value)
      {
        value = form;
        best = shape;
      }
    }
    if (ran > 1)
    {
      opts.description += std::string("  Fastest form: ") + shapeNames[best] + ".";
      opts.dims.set({Dim::Form, shapeForms[best]});
    }
    test.emit(t.metric, value, opts);
  }

  sycl::free(out, dev.stream);
  sycl::free(sgCount, dev.stream);
  return 0;
#endif
}

#endif // ENABLE_ONEAPI
