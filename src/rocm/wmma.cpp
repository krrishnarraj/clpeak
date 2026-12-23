#ifdef ENABLE_ROCM

#include "rocm_peak.h"
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim;
#include <string>

// Raw WMMA (matrix-core) peak microbenchmarks for RDNA. Counterpart to mfma.cpp
// (CDNA): RDNA3 (gfx11) and RDNA4 (gfx12) have WMMA, not MFMA, and drive their
// matrix units via __builtin_amdgcn_wmma_*. This is the native, library-free
// path to the datasheet matrix peaks (e.g. on RX 9070 XT / gfx1201: 195 TFLOPS
// fp16, 389 TOPS int8) -- the analogue of the Vulkan cooperative-matrix tests.
//
// Distinct from rocwmma.cpp (the rocWMMA *library* path, which needs headers at
// configure time) and from mfma.cpp (CDNA-only). Capability is gated on the
// RDNA-WMMA family (gfx11/gfx12); the exact per-datatype support is then which
// archs each kernel was built for (fp8 is gfx12 only) -- a GPU a kernel's arch
// group leaves out is reported Unsupported, never a fabricated number.
namespace {

constexpr uint32_t kWmmaIters = 512;
constexpr uint32_t kWmmaAcc = 8;
constexpr uint32_t kWmmaPerWave = kWmmaIters * kWmmaAcc;

struct WmmaEntry
{
  const rocm_kernels::Blob *blob;
  const char *kernelName;
  uint32_t M, N, K;
  const char *description;  // what this row is, next to the name
  // The reading's data type; its tile is M x N x K above, and every row
  // accumulates in the usual type (fp32, int32), so says no `acc`.  RDNA4's
  // fp8 is the OCP encoding (rocmFp8Format).
  xpupeak::DType dtype;
};

// WMMA lives on RDNA3+ (gfx11) and RDNA4 (gfx12). RDNA1/2 (gfx10) and CDNA
// (gfx9) are excluded; CDNA uses MFMA (mfma.cpp). The precise per-datatype
// capability is which archs each kernel was built for.
bool isRdnaWmmaFamily(const std::string &base)
{
  return base.compare(0, 5, "gfx11") == 0 || base.compare(0, 5, "gfx12") == 0;
}

} // namespace

int RocmPeak::runWmma(RocmDevice &dev, benchmark_config_t &cfg)
{

  static const WmmaEntry entries[] = {
    {&rocm_kernels::wmma_fp16, "wmma_fp16",
     16, 16, 16,
     "fp16 inputs, fp32 accumulator (WMMA 16x16x16).",
     xpupeak::DType::Fp16},
    {&rocm_kernels::wmma_bf16, "wmma_bf16",
     16, 16, 16,
     "bf16 inputs, fp32 accumulator (WMMA 16x16x16).",
     xpupeak::DType::Bf16},
    {&rocm_kernels::wmma_fp8, "wmma_fp8_e4m3",
     16, 16, 16,
     "fp8 E4M3 inputs (more precision, less range), fp32 accumulator "
     "(WMMA 16x16x16).  RDNA4 only.",
     xpupeak::DType::Fp8E4m3},
    {&rocm_kernels::wmma_fp8, "wmma_fp8_e5m2",
     16, 16, 16,
     "fp8 E5M2 inputs (more range, less precision), fp32 accumulator "
     "(WMMA 16x16x16).  RDNA4 only.",
     xpupeak::DType::Fp8E5m2},
    {&rocm_kernels::wmma_int8, "wmma_int8",
     16, 16, 16,
     "int8 inputs, int32 accumulator (WMMA 16x16x16).",
     xpupeak::DType::Int8},
  };

  // An arch without WMMA (CDNA, RDNA1/2) opens no test: CDNA's engine is MFMA.
  const std::string archBase = rocmArchBase(dev.info.archName);
  if (!isRdnaWmmaFamily(archBase))
    return 0;

  // WMMA builtins are wave32 (_w32). HIP defaults to wave32 on RDNA; if a part
  // is compiled wave64 the _w32 builtin layout would not match, so restrict to
  // wave32 rather than emit a misleading number.
  const uint32_t waveSize = dev.info.warpSize > 0 ? (uint32_t)dev.info.warpSize : 32;

  // The reading's own note rides along on every path, and the integer reading
  // carries its own unit -- that override is what lets it share the test with
  // the floating-point ones.
  auto unitOpts = [&](const WmmaEntry &en) {
    logger::EmitOptions o;
    if (en.description) o.description = en.description;
    if (xpupeak::isInteger(en.dtype)) o.unit = "ops";
    o.dims = {{Dim::Dtype, rocmFp8Format(en.dtype, archBase)},
              {Dim::Tile, rocmTile(en.M, en.N, en.K)}};
    return o;
  };

  // A row's id is its data type, in the vocabulary's words.
  auto labelOf = [&](const WmmaEntry &en) {
    return xpupeak::readingId(unitOpts(en).dims, {Dim::Dtype});
  };

  // One scope for the whole family -- all data types in one test.
  logger::TestSpec spec{"flops",
                        "Peak rate of the RDNA3 and RDNA4 matrix cores (WMMA, wave32), with no "
                        "memory traffic.  CDNA parts use MFMA instead.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "WMMA";
  auto test = currentDeviceScope->beginTest(spec);

  // The arch groups in CMakeLists.txt build each data type only where its
  // instruction exists; a GPU they leave out reads Unsupported.
  for (const WmmaEntry &me : entries)
    if (waveSize != 32)
      test.skip(labelOf(me), ResultStatus::Unsupported,
                "WMMA peak measured only in wave32 mode on this build", unitOpts(me));
    else
      runMatrixRow(dev, cfg, test,
                   {me.blob, me.kernelName, "WMMA instruction for this datatype not available on this GPU",
                    me.M, me.N, me.K, kWmmaPerWave, waveSize, waveSize},
                   labelOf(me), unitOpts(me));

  return 0;
}

#endif // ENABLE_ROCM
