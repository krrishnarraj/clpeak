#ifdef ENABLE_ROCM

#include <rocm/rocm_peak.h>
#include <common/common.h>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;
#include <string>

// Raw MFMA (matrix-core) peak microbenchmarks. Unlike the vector-ALU FMA
// compute tests (single/half/double/mp/bf16), these drive the matrix cores
// directly via __builtin_amdgcn_mfma_* and target the datasheet's PFLOPS/POPS
// numbers (FP16/BF16 1.3 PFLOPS, INT8 2.6 POPS, FP8 2.61 PFLOPS on MI300X).
//
// The 2:4 structured-sparse instructions (__builtin_amdgcn_smfmac_*, CDNA3+)
// are readings of the same test, for the datasheet's "with Structured
// Sparsity" columns: a sparse instruction consumes a 2:4-compressed A operand
// and does the work of a dense tile twice the K depth in the same time, so the
// *effective* throughput is ~2x the dense MFMA (MI300X: fp16/bf16 2.61 PFLOPS,
// int8 5.22 POPS, fp8 5.22 PFLOPS).  Their FLOPs are counted with the
// DENSE-equivalent K (the work the instruction actually does), which is what
// yields the sparse 2x figure, and they say `sparsity: 2:4` -- the dim that
// keeps them apart from the dense rows of their data type.
//
// Capability detection is intentionally NOT a per-arch equality/threshold list:
//   * A numeric "gfx >= N" compare is unsafe -- the gfx space is partitioned by
//     family, not capability. gfx9xx (CDNA / data-center) has MFMA; gfx10/11/12
//     (RDNA / consumer) have WMMA instead and no MFMA, yet sort numerically
//     ABOVE gfx9xx. So a threshold would wrongly claim MFMA on RDNA.
//   * Exact arch lists silently exclude future CDNA parts.
// Instead we gate on the one stable invariant -- MFMA lives on the CDNA family
// (gfx9xx) -- and leave the exact per-datatype support to each kernel's arch
// group in CMakeLists.txt: clang hard-gates each mfma builtin per sub-target, so
// a datatype is only built where it exists, and a CDNA part its group leaves out
// is reported Unsupported. A part missing from the build altogether reads as an
// Error naming its arch, never as a missing instruction. The kernels' op count
// (MFMA_ITERS * MFMA_ACC, SMFMAC_ITERS * SMFMAC_ACC) must match the #defines in
// mfma_*.hip and smfmac_*.hip.
namespace {

constexpr uint64_t kMfmaIters = 512;
constexpr uint64_t kMfmaAcc = 8;
constexpr uint64_t kMfmaPerWave = kMfmaIters * kMfmaAcc;

struct MfmaEntry
{
  // Reading id within the family test.  nullptr on a sparse row, whose id is
  // its dims' words (`fp16 2:4`).
  const char *label;
  const rocm_kernels::Blob *blob;
  const char *kernelName;
  uint32_t M, N, K;     // K is dense-equivalent on a sparse row: the op count
  bool isInt;           // output buffer element type, and the `ops` unit
  bool sparse;          // 2:4 structured sparsity (SMFMAC)
  const char *description;  // what this row is, next to the name
  // Why a CDNA part the kernel's arch group leaves out has no slice of it.
  const char *notBuilt;
  // The reading's data type; its tile is M x N x K above, and every row
  // accumulates in the usual type (fp32, int32), so says no `acc`.  "fp8" is
  // E4M3 in the arch's encoding: FNUZ on CDNA3, OCP on CDNA4 (rocmFp8Format).
  DType dtype;
};

// Strip the gcnArchName feature suffix (e.g. "gfx942:sramecc+:xnack-").
std::string archBaseOf(const std::string &a)
{
  return a.substr(0, a.find(':'));
}

// MFMA exists only on the CDNA / data-center line (gfx9xx). RDNA (gfx10/11/12)
// has WMMA, not MFMA. This family check is the only hardcoded assumption; the
// precise per-datatype capability is which archs each kernel was built for.
bool isCdnaFamily(const std::string &base)
{
  return base.compare(0, 4, "gfx9") == 0;
}

constexpr const char *kDenseMissing = "MFMA instruction for this datatype not available on this GPU";
constexpr const char *kSparseMissing =
    "Sparse MFMA instruction for this datatype not available on this GPU";

} // namespace

int RocmPeak::runMfma(RocmDevice &dev, benchmark_config_t &cfg)
{
  // Each data type's sparse row beside its dense one.
  static const MfmaEntry entries[] = {
    {"fp16", &rocm_kernels::mfma_fp16, "mfma_fp16",
     16, 16, 16, false, false,
     "fp16 inputs, fp32 accumulator (MFMA 16x16x16).",
     kDenseMissing, DType::Fp16},
    {nullptr, &rocm_kernels::smfmac_fp16, "smfmac_fp16",
     16, 16, 32, false, true,
     "fp16 inputs, fp32 accumulator, 2:4 structured sparsity (SMFMAC 16x16x32).  "
     "CDNA3 and newer.",
     kSparseMissing, DType::Fp16},
    {"bf16", &rocm_kernels::mfma_bf16, "mfma_bf16",
     16, 16, 16, false, false,
     "bf16 inputs, fp32 accumulator (MFMA 16x16x16).  CDNA2 and newer.",
     kDenseMissing, DType::Bf16},
    {nullptr, &rocm_kernels::smfmac_bf16, "smfmac_bf16",
     16, 16, 32, false, true,
     "bf16 inputs, fp32 accumulator, 2:4 structured sparsity (SMFMAC 16x16x32).  "
     "CDNA3 and newer.",
     kSparseMissing, DType::Bf16},
    {"fp8", &rocm_kernels::mfma_fp8, "mfma_fp8",
     16, 16, 32, false, false,
     "fp8 E4M3 inputs (more precision, less range), fp32 accumulator "
     "(MFMA 16x16x32).  CDNA3 and newer.",
     kDenseMissing, DType::Fp8E4m3},
    {nullptr, &rocm_kernels::smfmac_fp8, "smfmac_fp8",
     16, 16, 64, false, true,
     "fp8 E4M3 inputs, fp32 accumulator, 2:4 structured sparsity "
     "(SMFMAC 16x16x64).  CDNA3 and newer.",
     kSparseMissing, DType::Fp8E4m3},
    {"mxfp4", &rocm_kernels::mfma_mxfp4, "mfma_mxfp4",
     16, 16, 128, false, false,
     "fp4 E2M1 inputs, one shared scale per 32 values, OCP MX (scaled MFMA "
     "16x16x128).  CDNA4 only.",
     kDenseMissing, DType::Mxfp4},
    {"int8", &rocm_kernels::mfma_int8, "mfma_int8",
     16, 16, 32, true, false,
     "int8 inputs, int32 accumulator (MFMA 16x16x32).  CDNA3 and newer.",
     kDenseMissing, DType::Int8},
    {nullptr, &rocm_kernels::smfmac_int8, "smfmac_int8",
     16, 16, 64, true, true,
     "int8 inputs, int32 accumulator, 2:4 structured sparsity (SMFMAC 16x16x64).  "
     "CDNA3 and newer.",
     kSparseMissing, DType::Int8},
  };

  // An arch without MFMA (every RDNA part) opens no test: WMMA is its engine.
  const std::string archBase = archBaseOf(dev.info.archName);
  if (!isCdnaFamily(archBase))
    return 0;

  const uint32_t waveSize = dev.info.warpSize > 0 ? (uint32_t)dev.info.warpSize : 64;
  const uint32_t blockSize = waveSize;
  uint64_t globalThreads = targetGlobalThreads((uint32_t)dev.info.numCUs);
  uint64_t wantBlocks = globalThreads / blockSize;

  // The reading's own note rides along on every path, and the integer reading
  // carries its own unit -- that override is what lets it share the test with
  // the floating-point ones instead of needing a twin.
  auto unitOpts = [&](const MfmaEntry &en) {
    logger::EmitOptions o;
    if (en.description) o.description = en.description;
    if (en.isInt) o.unit = "ops";
    o.dims = {{Dim::Dtype, rocmFp8Format(en.dtype, archBase)},
              {Dim::Tile, rocmTile(en.M, en.N, en.K)}};
    if (en.sparse)
      o.dims.set({Dim::Sparsity, dim::Sparsity::S2_4});
    return o;
  };
  // A sparse row's id is its data type and sparsity, in the vocabulary's words.
  auto labelOf = [&](const MfmaEntry &en) -> std::string {
    if (en.label)
      return en.label;
    return std::string(xpupeak::toString(rocmFp8Format(en.dtype, archBase))) + " " +
           dim::toString(dim::Sparsity::S2_4);
  };

  // One scope for the whole family -- all data types, dense and sparse, in one
  // test.
  logger::TestSpec spec{"flops",
                        "Peak rate of the CDNA matrix cores (MFMA), with no memory traffic.  "
                        "The 2:4 structured-sparse readings (SMFMAC) count their work as "
                        "dense-equivalent.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "MFMA";
  auto test = currentDeviceScope->beginTest(spec);

  for (const MfmaEntry &me : entries)
  {
    const std::string label = labelOf(me);

    // The arch groups in CMakeLists.txt build each data type only where
    // its instruction exists; a GPU they leave out reads Unsupported.
    RocmKernel k = dev.getKernel(*me.blob, me.kernelName, me.notBuilt);
    if (!k)
    {
      test.skip(label, k.status, k.reason, unitOpts(me));
      continue;
    }

    const uint32_t elemSize = me.isInt ? (uint32_t)sizeof(int) : (uint32_t)sizeof(float);
    uint64_t bytesPerBlock = (uint64_t)blockSize * elemSize;
    uint64_t maxBlocks = dev.info.totalGlobalMem / 4 / bytesPerBlock;
    uint64_t pickBlocks = (wantBlocks < maxBlocks) ? wantBlocks : maxBlocks;
    if (pickBlocks == 0)
      pickBlocks = 1;
    uint32_t numBlocks = (uint32_t)pickBlocks;

    void *outBuf = nullptr;
    if (hipMalloc(&outBuf, (uint64_t)numBlocks * bytesPerBlock) != hipSuccess)
    {
      test.skip(label, ResultStatus::Error,
                "Failed to allocate output buffer", unitOpts(me));
      continue;
    }

    void *args[1] = {&outBuf};
    float us = runKernel(dev, k.fn, numBlocks, blockSize, args,
                         cfg.targetTimeUs, forceIters ? specifiedIters : 0);
    if (us <= 0.0f)
    {
      (void)hipFree(outBuf);
      test.skip(label, ResultStatus::Error,
                "kernel launch failed", unitOpts(me));
      continue;
    }

    // Each wave issues kMfmaPerWave MFMA ops, each doing 2*M*N*K flops/ops --
    // a full dense-equivalent result on a sparse row.
    const double ops = (double)numBlocks * (double)kMfmaPerWave *
                       2.0 * (double)me.M * (double)me.N * (double)me.K;
    float value = (float)(ops * 1.0e6 / us);
    test.emit(label, value, unitOpts(me));

    (void)hipFree(outBuf);
  }

  return 0;
}

#endif // ENABLE_ROCM
