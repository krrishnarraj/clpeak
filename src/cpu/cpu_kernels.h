#ifndef XPUPEAK_CPU_KERNELS_H
#define XPUPEAK_CPU_KERNELS_H

#ifdef ENABLE_CPU

#include <cstddef>
#include <cstdint>
#include <vector>

#include <common/vocabulary.h>

// ===========================================================================
// Runtime ISA dispatch.  The compute / read kernels are compiled once per
// feature TU (cpu_kernels_tu.cpp built N times with different -m/-arch flags;
// see CMakeLists.txt).  At runtime cpu_dispatch.cpp reads cpuFeatures()
// (include/common/cpu_features.h) and assembles `kernels()` by picking, per
// kernel, the best variant whose full feature set the *running* CPU supports.
// Taking the address of a higher-ISA function is safe at baseline; it is only
// ever *called* once guarded.
// ===========================================================================

namespace xpupeak_cpu {

const char       *isaName();        // widest active compute ISA, e.g. "AVX-512" / "NEON"
int               sveVLBytes();     // active SVE vector length in bytes (0 if no SVE)
int               smeSVLBytes();    // active SME streaming vector length in bytes (0 if no SME)

// A compute chain runs `outer` outer-iterations and returns a sink value.
using ChainFn = double (*)(uint64_t outer);
// A streaming read returns a checksum sink over `iters` passes of `M` floats.
using ReadFn = uint64_t (*)(const float *p, size_t M, uint64_t iters);
// Streaming write (fill) / copy over `iters` passes of `M` floats -- cached
// vector stores, NOT libc memset/memcpy (those go non-temporal at size and
// bypass the cache under test).
using WriteFn = void (*)(float *p, size_t M, uint64_t iters);
using CopyFn  = void (*)(float *dst, const float *src, size_t M, uint64_t iters);

struct ChainVariant {
  ChainFn fn = nullptr;
  double  opsPerIter = 0.0;   // flops/ops one thread performs per outer-iteration
  // Where the same work has several spellings and which is fastest depends on
  // the core (how many accumulators, which registers feed the operands), the
  // others ride in `alts` and emitCompute() races them against this one,
  // reporting the fastest by its `form`.  Unset when there is one spelling.
  const char         *form  = nullptr;
  const ChainVariant *alts  = nullptr;
  int                 nAlts = 0;
};

// One feature TU's offered kernels (null entries = not provided by that ISA).
struct CpuKernelTable {
  ChainVariant fp32, fp64, int32, fp16, bf16, mp, int8dp, mat_int8, mat_fp;
  // fp32 with ONE accumulator: the latency-bound twin of `fp32` (same
  // instruction, same TU).  Only the SMT scaling test runs it.
  ChainVariant fp32lat;
  // Newer x86 matrix/vector dtypes: AMX fp16 (Granite Rapids), AMX fp8 (Diamond
  // Rapids), and native bf16 vector FMA (AVX10.2, full-rate, not a dot).
  ChainVariant mat_fp16, mat_fp8, bf16fma;
  // int16 dot (x86 PMADDWD / VPDPWSSD / VPDPWSUD, ARM SVE SDOT into int64) and
  // ARM fp8 dot (FEAT_FP8DOT4 FDOT).
  ChainVariant int16dp, fp8dp;
  // The int32 chain's multiply-add on 16- and 8-bit lanes (non-widening):
  // x86 PMULLW+PADDW (int16 only -- no x86 byte multiply), NEON MLA, SVE MAD.
  ChainVariant int16, int8;
  // ARM SME: fp32/fp64 ZA outer products (no x86 engine has these dtypes) and
  // the streaming-SVE vector chains (the only scalable-vector path on Apple,
  // which has SME but no non-streaming SVE): MAD chains and the int8/int16
  // SDOT dots.  The SME TU also fills mat_fp / mat_fp16 / mat_int8 with its
  // BFMOPA / FMOPA-f16 / SMOPA kernels.  The int16 outer products are two
  // measurements, told apart by their accumulator: SME2's 2-way SMOPA into
  // int32 tiles (`mat_int16`, the usual int16 accumulator) and FEAT_SME_I16I64's
  // 4-way SMOPA into int64 tiles (`mat_int16_i64`).
  ChainVariant mat_fp32, mat_fp64, ssve_fp32, ssve_fp64, ssve_int8dp, ssve_int16dp;
  ChainVariant ssve_int16, ssve_int8;
  ChainVariant mat_int16, mat_int16_i64;
  // Crypto/hash kernels (opsPerIter counts BYTES processed per outer iteration,
  // so emitCompute's rate() yields B/s) and the fp divide/sqrt + scalar u64
  // integer-divide chains (opsPerIter counts divides/sqrts per outer iteration).
  ChainVariant aes, sha256, sha512, crc32c;
  ChainVariant div32, div64, sqrt32, sqrt64, intdiv;
  ReadFn       readsum  = nullptr;
  WriteFn      writefill = nullptr;
  CopyFn       copybuf   = nullptr;
  const char  *isaName = "";
  // SVE vector length in bytes (svcntb()), set only by an SVE TU's table so the
  // dispatcher can report it in the device header.  0 on non-SVE tables.
  int          sveVLBytes = 0;
  // SME streaming vector length in bytes (svcntsb()), set only by an SME TU's
  // table.  0 on non-SME tables.
  int          smeSVLBytes = 0;
};

// The best kernels for THIS host (assembled once on first call).  Used by the
// bandwidth path (readsum), which is memory-bound and only needs one variant.
const CpuKernelTable &kernels();

// One compute variant tagged with its canonical ISA label (e.g. "AVX-512").
// The label lives here, not in ChainVariant, so it can differ per kernel slot
// for the same TU (a feature TU's int8dp is "AVX-512 VNNI" while its base fp32
// would be "AVX-512").  Beside it, the two dims the label stands for, authored
// with it at the menu push (kernelMenu()): the instruction set the kernel is
// written in -- a feature such as VNNI or DotProd is the processor's, so
// AVX-VNNI is an `avx2` kernel -- and the width of the registers it works on.
struct IsaVariant {
  ChainVariant v;
  const char  *isa = "";
  xpupeak::dim::Isa isaDim = xpupeak::dim::Isa::Scalar;   // the test's `isa`
  int          simdBits = 0;                                // its `simd_bits`
};

// A kernel the running CPU has the feature for, but this binary cannot run --
// recorded so a skip names whose gap it is instead of blaming the CPU.
struct MissingKernel {
  enum Why {
    NotBuilt,          // CMake skipped the TU, or the TU compiled without it
    TileStateRefused,  // AMX: the OS did not grant the tile state
  } why;
  const char *feature;   // "FEAT_SME", "AMX-FP16"
};

// One compute kernel's menu: every variant this host runs, and the kernels it
// cannot run although the CPU has their feature (one entry per feature).
struct MenuSlot {
  std::vector<IsaVariant>    vars;
  std::vector<MissingKernel> missing;
};

// ALL supported variants of each compute kernel for THIS host, baseline-first
// (low ISA -> high ISA).  The compute tests run every entry so the user can
// compare instruction sets, rather than only the widest one (see kernels()).
struct CpuKernelMenu {
  MenuSlot fp32, fp64, int32, fp16, bf16, mp, int8dp, mat_int8, mat_fp;
  // Pushed beside each non-streaming fp32 entry under the same ISA label, so
  // the SMT scaling test can pair them by label.
  MenuSlot fp32lat;
  MenuSlot mat_fp16, mat_fp8, bf16fma;
  MenuSlot int16dp, fp8dp, mat_fp32, mat_fp64, mat_int16, mat_int16_i64;
  MenuSlot int16, int8;
  MenuSlot aes, sha256, sha512, crc32c;
  MenuSlot div32, div64, sqrt32, sqrt64;
  // (the SME streaming-SVE fp32/fp64 chains, int8/int16 dots and int16/int8
  //  lane chains ride in the fp32/fp64/int8dp/int16dp/int16/int8 menus above,
  //  labeled "SSVE" -- they are just
  //  another ISA variant of those tests.
  //  The scalar u64 intdiv has no per-ISA variants: it is read directly from
  //  kernels().intdiv, identical in every TU.)
};

// Assembled once on first call.
const CpuKernelMenu &kernelMenu();

} // namespace xpupeak_cpu

#endif // ENABLE_CPU
#endif // XPUPEAK_CPU_KERNELS_H
