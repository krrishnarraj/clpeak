#ifdef ENABLE_CPU

#include "cpu_peak.h"
#include <common/common.h>
#include "cpu_kernels.h"
#include "compute_common.h"

using xpupeak_cpu::kernelMenu;
using xpupeak_cpu::kernels;

int CpuPeak::runComputeInt32(benchmark_config_t &cfg)
{
  emitVariants(*this, withDims({"ops",
                                "Peak speed on 32-bit whole numbers -- the arithmetic behind "
                                "array indexing, hashing, compression and address math."},
                               {{Dim::Dtype, DType::Int32}}),
               kernelMenu().int32, "no SIMD int32 path for this CPU", cfg);
  return 0;
}

// The int32 test's multiply-add on 16- and 8-bit lanes, non-widening (the low
// half of each product), under the families the GPUs' 16- and 8-bit integer
// vectors report in -- integer-compute-short / -char, 2 ops per lane, so a
// CPU's and a GPU's readings meet under one measure.  x86 has a 16-bit
// multiply (PMULLW) but no 8-bit one, so on x86 runAll() opens no int8 test
// rather than time a stand-in sequence.
int CpuPeak::runComputeInt16(benchmark_config_t &cfg)
{
  emitVariants(*this, withDims({"ops",
                                "Peak speed on 16-bit whole numbers: a multiply and an add on "
                                "every lane, keeping the low 16 bits -- the arithmetic of "
                                "pixel, audio and video-codec loops."},
                               {{Dim::Dtype, DType::Int16}}),
               kernelMenu().int16, "no SIMD int16 path for this CPU", cfg);
  return 0;
}

int CpuPeak::runComputeInt8(benchmark_config_t &cfg)
{
  emitVariants(*this, withDims({"ops",
                                "Peak speed on 8-bit whole numbers: a multiply and an add on "
                                "every lane, keeping the low 8 bits."},
                               {{Dim::Dtype, DType::Int8}}),
               kernelMenu().int8, "no SIMD int8 path for this CPU", cfg);
  return 0;
}

// The integer dot products: int8 under --int8-dot-product-compute and int16
// under --int16-dot-product-compute, a test each, as each family's admit opens
// it.  Where the CPU has a dot instruction (VPDPBUSD / SDOT, VPDPWSSD) a row
// runs it; every x86 also runs the sequence those instructions replaced
// (PMADDUBSW + PMADDWD + PADDD for int8 from SSSE3, PMADDWD + PADDD for int16
// from SSE2), as its own ISA row, so a CPU without VNNI still has a number and
// one with it shows what VNNI buys.
// On Arm the int16 dot is SVE's SDOT into 64-bit lanes, plain or streaming
// (SME); NEON has none, so a NEON-only core holds the test's skip.  Other
// architectures have no int16 dot kernel, so no int16 test.
//
// x86's VPDPBUSD and PMADDUBSW multiply unsigned by signed bytes where SDOT and
// VPDPBSSD take two signed ones; all are `int8`, since the signedness changes
// nothing the rate is compared on.
namespace {

std::vector<FamilyRow> int8DotRows()
{
  return {
      { "Four 8-bit products summed into a 32-bit total -- the workhorse of "
        "quantized (compressed) neural networks running on the CPU.  One "
        "instruction with VNNI or SDOT; before VNNI, x86 takes three "
        "(PMADDUBSW, whose 16-bit pair sums saturate, then PMADDWD and PADDD).",
        "no int8 dot product on this CPU",
        &xpupeak_cpu::kernelMenu().int8dp, nullptr,
        {{Dim::Dtype, DType::Int8}} },
  };
}

std::vector<FamilyRow> int16DotRows()
{
  std::vector<FamilyRow> rows;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  // PMADDWD + PADDD on every x86-64; VPDPWSSD in every VNNI CPU since Cascade
  // Lake; AVX-VNNI-INT16 adds the mixed-sign forms on Diamond Rapids / Nova Lake.
  rows.push_back(
      { "Two 16-bit products summed into a 32-bit total -- the wider cousin, "
        "for work where 8 bits loses too much accuracy.  One instruction with "
        "VNNI; two before it (PMADDWD, then PADDD).",
        "no int16 dot product on this CPU",
        &xpupeak_cpu::kernelMenu().int16dp, nullptr,
        {{Dim::Dtype, DType::Int16}} });
#elif defined(__aarch64__) || defined(_M_ARM64)
  // SVE's SDOT .D, .H (base SVE, and streaming SVE on SME) is a 4-way dot into
  // int64 -- not the family's usual int32 accumulator, so the row says so.
  // The 2-way 16->32 form is SVE2.1 / SME2, which no kernel here uses.
  rows.push_back(
      { "Four 16-bit products summed into a 64-bit total, in one instruction -- "
        "the wider cousin of the int8 dot, for work where 8 bits loses too "
        "much accuracy.",
        "no int16 dot product on this CPU (Arm has one in SVE and SME, not NEON)",
        &xpupeak_cpu::kernelMenu().int16dp, nullptr,
        {{Dim::Dtype, DType::Int16}, {Dim::Acc, DType::Int64}} });
#endif
  return rows;
}

const logger::TestSpec kInt8DotSpec = {"ops",
    "Peak speed of int8 dot products: four pairs of 8-bit whole numbers "
    "multiplied and summed, in one step where the CPU has a dot-product "
    "instruction and in three on older x86 -- the rows show both.  Having it "
    "fast is what makes a CPU worth running a quantized model on.",
    TestShape::Heterogeneous, "data type"};

const logger::TestSpec kInt16DotSpec = {"ops",
#if defined(__aarch64__) || defined(_M_ARM64)
    "Peak speed of int16 dot products: four pairs of 16-bit whole numbers "
    "multiplied and summed into a 64-bit total in one step, by SVE's SDOT -- "
    "on the core, or on the SME unit in streaming mode.",
#else
    "Peak speed of int16 dot products: two pairs of 16-bit whole numbers "
    "multiplied and summed, in one step with VNNI and in two without -- the "
    "rows show both.",
#endif
    TestShape::Heterogeneous, "data type"};

} // namespace

int CpuPeak::runComputeInt8DP(benchmark_config_t &cfg)
{
  emitFamily(*this, kInt8DotSpec, int8DotRows(), {}, cfg);
  return 0;
}

int CpuPeak::runComputeInt16DP(benchmark_config_t &cfg)
{
  const std::vector<FamilyRow> rows = int16DotRows();
  if (!rows.empty())
    emitFamily(*this, kInt16DotSpec, rows, {}, cfg);
  return 0;
}

int CpuPeak::runComputeIntDiv(benchmark_config_t &cfg)
{
  // Scalar u64 divide: there is no SIMD integer divide on x86 or NEON, so this
  // is a single test with no per-ISA variants -- the kernel is identical in
  // every TU and read straight from kernels().intdiv (always present via the
  // generic floor).  The number is the scalar DIV unit's throughput in Gops.
  const auto &v = kernels().intdiv;
  logger::TestSpec spec{"ops",
                        "How many 64-bit whole-number divisions the CPU sustains per "
                        "second.  No CPU has a vector integer divide, so this is one "
                        "narrow scalar unit and usually the slowest instruction on "
                        "the chip.",
                        TestShape::Homogeneous, "threads"};
  // One scalar kernel on general registers, whatever the TU: its ISA dims
  // say so, with no variant to tell ISAs apart.
  spec.dims = {{Dim::Dtype, DType::Uint64}, {Dim::Isa, dim::Isa::Scalar},
               {Dim::SimdBits, 8 * (int)sizeof(void *)}};
  auto test = currentDeviceScope->beginTest(spec);
  if (v.fn)
    emitCompute(*this, test, {}, v, cfg);
  else
    test.skip(cpuReadingId(*this, {}, {}, dim::Scope::Core), ResultStatus::Unsupported,
              "no integer divide kernel", "", {{Dim::Scope, dim::Scope::Core}});
  return 0;
}

#endif // ENABLE_CPU
