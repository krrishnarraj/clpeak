#ifdef ENABLE_CPU

#include "cpu_peak.h"
#include <common/common.h>
#include "cpu_kernels.h"
#include "compute_common.h"

// CPU matrix engine (tensor-core analog): Intel AMX (x86) / SMMLA + BFMMLA +
// SME (ARM).  The variant is compiled per-ISA and selected at runtime.
//
// One test, one reading per data type -- the engine is a single unit and the
// interesting question is which formats it runs and how fast, which six
// near-identical one-reading tests answered only by their names.  The integer
// rows (int8, and int16 on Arm) carry their own unit (ops) so they share the
// test with the floating-point rows.

using xpupeak_cpu::kernelMenu;

int CpuPeak::runCpuMatrix(benchmark_config_t &cfg)
{
  const logger::TestSpec base = {"flops",
      "Peak speed of the CPU's built-in matrix engine -- Intel AMX tiles or "
      "Arm SMMLA/BFMMLA/SME, a small tensor unit beside the ordinary vector "
      "units.  Each reading is a different input format; which of them the "
      "engine supports is the main thing that separates one generation from "
      "the next.",
      TestShape::Heterogeneous, "data type"};

  std::vector<FamilyRow> rows = {
        { "bfloat16 -- the AI-oriented 16-bit format, and the one every matrix "
          "engine supports first.",
          "no CPU bf16 matrix engine (AMX / BFMMLA / SME) on this CPU",
          &kernelMenu().mat_fp, nullptr,
          {{Dim::Dtype, DType::Bf16}} },
    };

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86) || \
    defined(__aarch64__) || defined(_M_ARM64)
    // fp16 matrix exists on both architectures: AMX-FP16 (Granite Rapids) and
    // SME widening FMOPA (Apple M4+, Oryon Gen 3).  Skip the row elsewhere
    // (armv7 / unknown arch), where no fp16 tile engine can exist.
    rows.push_back(
        { "Ordinary half precision, which keeps more digits than bf16 over a "
          "narrower range.",
          "no CPU fp16 matrix engine (AMX-FP16 / SME) on this CPU",
          &kernelMenu().mat_fp16, nullptr,
          {{Dim::Dtype, DType::Fp16}} });
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    // fp8 matrix is AMX-only (Diamond Rapids) -- x86 exclusive, so only emit it
    // (incl. the Unsupported row) on an x86 build.  On ARM there is no tile
    // instruction for this dtype today, so the row would be noise.
    rows.push_back(
        { "8-bit floats, the narrowest format the engine multiplies directly.",  // E4M3 (HF8)
          "no CPU fp8 matrix engine (AMX-FP8) on this CPU",
          &kernelMenu().mat_fp8, nullptr,
          {{Dim::Dtype, DType::Fp8E4m3}} });
#elif defined(__aarch64__) || defined(_M_ARM64)
    // fp32/fp64 matrix are SME-only (fp32 FMOPA is base SME; fp64 needs
    // FEAT_SME_F64F64, which Apple M4+ has) -- ARM exclusive: no x86 engine
    // does fp32/fp64 tiles, so only emit these rows on an arm64 build.
    rows.push_back(
        { "Full 32-bit precision, which only Arm's SME engine offers -- x86 "
          "tiles stop at 16 bits.",
          "no CPU fp32 matrix engine (SME) on this CPU",
          &kernelMenu().mat_fp32, nullptr,
          {{Dim::Dtype, DType::Fp32}} });
    rows.push_back(
        { "64-bit precision, for scientific work rather than AI.",
          "no CPU fp64 matrix engine (SME F64F64) on this CPU",
          &kernelMenu().mat_fp64, nullptr,
          {{Dim::Dtype, DType::Fp64}} });
#endif

  rows.push_back(
      { "8-bit whole numbers, the format quantized neural networks "
        "run on -- and the fastest thing the engine does.",
        "no CPU int8 matrix engine (AMX / I8MM / SME) on this CPU",
        &kernelMenu().mat_int8,
        "ops", {{Dim::Dtype, DType::Int8}} });

#if defined(__aarch64__) || defined(_M_ARM64)
  // int16 matrix is SME-only -- no x86 tile and no NEON matrix instruction
  // takes it -- so, like fp32/fp64, only an arm64 build emits the rows.  Two
  // rows, because the accumulator is part of what is measured: SME2's 2-way
  // SMOPA into int32 tiles (the usual int16 accumulator, so no `acc` dim) and
  // FEAT_SME_I16I64's 4-way SMOPA into int64 tiles.  `acc` is named in the ids
  // so the two stay apart (`int16 ST`, `int16 acc_int64 ST`); the other rows
  // carry no `acc` and spell as before.
  rows.push_back(
      { "16-bit whole numbers summed in pairs into 32-bit totals, for "
        "quantized work that needs more range than 8 bits.",
        "no CPU int16 matrix engine (SME2) on this CPU",
        &kernelMenu().mat_int16,
        "ops", {{Dim::Dtype, DType::Int16}} });
  rows.push_back(
      { "16-bit whole numbers summed in fours into 64-bit totals -- the "
        "optional int16 form of the first SME generation.",
        "no CPU int16 matrix engine with 64-bit totals (SME I16I64) on this CPU",
        &kernelMenu().mat_int16_i64,
        "ops", {{Dim::Dtype, DType::Int16}, {Dim::Acc, DType::Int64}} });
#endif

  emitFamily(*this, base, rows, {Dim::Dtype, Dim::Acc}, cfg);
  return 0;
}

#endif // ENABLE_CPU
