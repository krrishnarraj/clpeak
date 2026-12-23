#ifdef ENABLE_CUDA

#include "cuda_peak.h"
#include <common/common.h>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

namespace {

// What a kernel's scalar argument and the results it writes are held in.  An
// Int32 row counts operations, not flops.
enum class Elem { Fp32, Fp64, Int32 };

using Info = cuda_device_info_t;

struct WmmaRow
{
  const cuda_kernels::Blob *blob;
  const char *kernelName;
  Dims dims;                 // the row's data type, accumulator, sparsity and tile
  const char *description;   // what this row is; its instruction in parentheses
  uint32_t work;             // operations per thread, in COOPMAT_WORK_PER_WI:
                             // iterations x chains x 2MNK / 32, as the kernel counts
  uint32_t outElems;         // results written per block
  Elem elem;
  bool Info::*supported;     // the instruction's own gate, beside wmmaSupported
  const char *skipMsg;
  bool namesTile = false;    // cuda_compute_desc_t::metricNamesTile
};

} // namespace

int CudaPeak::runWmma(CudaDevice &dev, benchmark_config_t &cfg)
{
  static const WmmaRow rows[] = {
    {&cuda_kernels::wmma_fp16, "wmma_fp16",
     {{Dim::Dtype, DType::Fp16}, {Dim::Tile, "16x16x16"}},
     "fp16 inputs, fp32 accumulator (WMMA 16x16x16).  GeForce runs it at half "
     "rate; see fp16 acc_fp16.",
     4, 16 * 16, Elem::Fp32, &Info::wmmaSupported,
     "WMMA requires sm_70 or newer (Volta+)! Skipped"},
    // An fp32 accumulator is what GeForce holds at half rate, for fp16 and fp8
    // alike: each acc_fp16 row reads the full rate beside its fp32 one.
    {&cuda_kernels::wmma_fp16_f16, "wmma_fp16_f16",
     {{Dim::Dtype, DType::Fp16}, {Dim::Acc, DType::Fp16}, {Dim::Tile, "16x8x16"}},
     "fp16 inputs and accumulator (mma.sync m16n8k16).",
     4, 32, Elem::Fp32, &Info::bf16Supported,   // sm_80+, as bf16 is
     "FP16 mma.sync m16n8k16 requires sm_80 or newer (Ampere+)! Skipped"},
    {&cuda_kernels::wmma_bf16, "wmma_bf16",
     {{Dim::Dtype, DType::Bf16}, {Dim::Tile, "16x16x16"}},
     "bf16 inputs, fp32 accumulator (WMMA 16x16x16).",
     4, 16 * 16, Elem::Fp32, &Info::bf16Supported,
     "bf16 WMMA requires sm_80 or newer (Ampere+)! Skipped"},
    {&cuda_kernels::wmma_tf32, "wmma_tf32",
     {{Dim::Dtype, DType::Tf32}, {Dim::Tile, "16x8x8"}},
     "fp32 inputs rounded to tf32, fp32 accumulator (mma.sync m16n8k8).",
     2, 16 * 8, Elem::Fp32, &Info::tf32GemmSupported,
     "TF32 mma.sync m16n8k8 requires sm_80 or newer (Ampere+)! Skipped"},
    {&cuda_kernels::wmma_fp64, "wmma_fp64",
     {{Dim::Dtype, DType::Fp64}, {Dim::Tile, "8x8x4"}},
     "fp64 inputs and accumulator (WMMA 8x8x4).  Full rate on datacenter parts "
     "only.",
     1, 8 * 8, Elem::Fp64, &Info::dpTensorSupported,
     "FP64 WMMA requires sm_80 or newer (Ampere+)! Skipped"},
    {&cuda_kernels::wmma_fp8_e4m3, "wmma_fp8_e4m3",
     {{Dim::Dtype, DType::Fp8E4m3}, {Dim::Tile, "16x8x32"}},
     "fp8 E4M3 inputs, fp32 accumulator (mma.sync m16n8k32).  GeForce runs it "
     "at half rate; see fp8_e4m3 acc_fp16.",
     8, 16 * 8, Elem::Fp32, &Info::fp8MmaSupported,
     "FP8 mma.sync requires sm_89 or newer (Ada/Hopper+)! Skipped"},
    {&cuda_kernels::wmma_fp8_e5m2, "wmma_fp8_e5m2",
     {{Dim::Dtype, DType::Fp8E5m2}, {Dim::Tile, "16x8x32"}},
     "fp8 E5M2 inputs (more range, less precision), fp32 accumulator (mma.sync "
     "m16n8k32).",
     8, 16 * 8, Elem::Fp32, &Info::fp8MmaSupported,
     "FP8 mma.sync requires sm_89 or newer (Ada/Hopper+)! Skipped"},
    // The shape of the fp32-accumulate E4M3 row, so the pair isolates the
    // accumulator's width.
    {&cuda_kernels::wmma_fp8_f16, "wmma_fp8_f16",
     {{Dim::Dtype, DType::Fp8E4m3}, {Dim::Acc, DType::Fp16}, {Dim::Tile, "16x8x32"}},
     "fp8 E4M3 inputs, fp16 accumulator (mma.sync m16n8k32).",
     8, 32, Elem::Fp32, &Info::fp8MmaSupported,
     "FP8 mma.sync with fp16 accumulate requires sm_89 or newer (Ada/Hopper+)! Skipped"},
    {&cuda_kernels::wmma_fp8_sparse, "wmma_fp8_sparse",
     {{Dim::Dtype, DType::Fp8E4m3}, {Dim::Sparsity, dim::Sparsity::S2_4}, {Dim::Tile, "16x8x64"}},
     "fp8 E4M3 inputs, fp32 accumulator, 2:4 structured sparsity (mma.sp "
     "m16n8k64).",
     16, 16 * 8, Elem::Fp32, &Info::fp8MmaSparseSupported,
     "FP8 mma.sp 2:4 sparsity requires sm_89 or newer (Ada/Hopper+)! Skipped"},
    // Both effects at once: the row above doubles the half rate GeForce holds
    // an fp32 accumulator to, this one the full rate.
    {&cuda_kernels::wmma_fp8_sparse_f16, "wmma_fp8_sparse_f16",
     {{Dim::Dtype, DType::Fp8E4m3}, {Dim::Acc, DType::Fp16},
      {Dim::Sparsity, dim::Sparsity::S2_4}, {Dim::Tile, "16x8x64"}},
     "fp8 E4M3 inputs, fp16 accumulator, 2:4 structured sparsity (mma.sp "
     "m16n8k64).",
     16, 32, Elem::Fp32, &Info::fp8MmaSparseF16Supported,
     "FP8 mma.sp 2:4 sparsity with fp16 accumulate requires Blackwell sm_120a or newer! Skipped"},
    {&cuda_kernels::wmma_fp4_e2m1, "wmma_fp4_e2m1",
     {{Dim::Dtype, DType::Fp4E2m1}, {Dim::Tile, "16x8x32"}},
     "fp4 E2M1 inputs with no block scale (mma.sync m16n8k32).  sm_120+ only, "
     "not datacenter Blackwell.",
     8, 16 * 8, Elem::Fp32, &Info::fp4MmaSupported,
     "FP4 mma.sync requires Blackwell sm_120a or newer! Skipped"},
    {&cuda_kernels::wmma_mxf4_e2m1, "wmma_mxf4_e2m1",
     {{Dim::Dtype, DType::Mxfp4}, {Dim::Tile, "16x8x64"}},
     "fp4 E2M1 inputs, one shared scale per 32 values (OCP MX, mma.sync "
     "m16n8k64).",
     16, 16 * 8, Elem::Fp32, &Info::fp4MmaSupported,
     "MXFP4 mma.sync requires Blackwell sm_120a or newer! Skipped"},
    {&cuda_kernels::wmma_nvf4_e2m1, "wmma_nvf4_e2m1",
     {{Dim::Dtype, DType::Nvfp4}, {Dim::Tile, "16x8x64"}},
     "fp4 E2M1 inputs, one shared scale per 16 values (NVFP4, mma.sync "
     "m16n8k64).",
     16, 16 * 8, Elem::Fp32, &Info::fp4MmaSupported,
     "NVFP4 mma.sync requires Blackwell sm_120a or newer! Skipped"},
    {&cuda_kernels::wmma_mxf4_sparse, "wmma_mxf4_sparse",
     {{Dim::Dtype, DType::Mxfp4}, {Dim::Sparsity, dim::Sparsity::S2_4}, {Dim::Tile, "16x8x128"}},
     "fp4 E2M1 inputs, one scale per 32 values, 2:4 structured sparsity (OCP "
     "MX, mma.sp m16n8k128).",
     32, 16 * 8, Elem::Fp32, &Info::fp4MmaSparseSupported,
     "MXFP4 mma.sp 2:4 sparsity requires Blackwell sm_120a or newer! Skipped"},
    {&cuda_kernels::wmma_nvf4_sparse, "wmma_nvf4_sparse",
     {{Dim::Dtype, DType::Nvfp4}, {Dim::Sparsity, dim::Sparsity::S2_4}, {Dim::Tile, "16x8x128"}},
     "fp4 E2M1 inputs, one scale per 16 values, 2:4 structured sparsity "
     "(NVFP4, mma.sp m16n8k128).",
     32, 16 * 8, Elem::Fp32, &Info::fp4MmaSparseSupported,
     "NVFP4 mma.sp 2:4 sparsity requires Blackwell sm_120a or newer! Skipped"},
    {&cuda_kernels::wmma_int8, "wmma_int8",
     {{Dim::Dtype, DType::Int8}, {Dim::Tile, "16x16x16"}},
     "int8 inputs, int32 accumulator (WMMA 16x16x16).",
     4, 16 * 16, Elem::Int32, &Info::wmmaInt8Supported,
     "INT8 WMMA requires sm_72 or newer (Turing+)! Skipped"},
    // NVIDIA's native int8 tile.  Only its tile tells it from the WMMA row
    // above, so its id has it.
    {&cuda_kernels::wmma_int8_k32, "wmma_int8_k32",
     {{Dim::Dtype, DType::Int8}, {Dim::Tile, "16x8x32"}},
     "int8 inputs, int32 accumulator (mma.sync m16n8k32).",
     4, 16 * 8, Elem::Int32, &Info::wmmaInt8Supported,
     "INT8 mma.sync K=32 requires sm_72 or newer (Turing+)! Skipped", true},
    // k64 is the doubled-K counterpart of the dense m16n8k32 row above, which
    // is what turns 2:4 into throughput; see the shape note in the kernel.
    {&cuda_kernels::wmma_int8_sparse, "wmma_int8_sparse",
     {{Dim::Dtype, DType::Int8}, {Dim::Sparsity, dim::Sparsity::S2_4}, {Dim::Tile, "16x8x64"}},
     "int8 inputs, int32 accumulator, 2:4 structured sparsity (mma.sp "
     "m16n8k64).",
     16, 16 * 8, Elem::Int32, &Info::int8MmaSparseSupported,
     "INT8 mma.sp 2:4 sparsity requires sm_80 or newer (Ampere+)! Skipped"},
    {&cuda_kernels::wmma_int4, "wmma_int4",
     {{Dim::Dtype, DType::Int4}, {Dim::Tile, "8x8x32"}},
     "int4 inputs, int32 accumulator (mma.sync m8n8k32).  Turing through Ada "
     "only (later parts emulate it).",
     2, 8 * 8, Elem::Int32, &Info::int4MmaSupported,
     "INT4 mma.sync requires sm_75..sm_89 (Turing/Ampere/Ada)! Skipped"},
  };

  // One scope for the whole family -- all data types in one test.
  // The integer readings carry their own unit (ops) so they share the
  // test with the floating-point ones.
  logger::TestSpec spec{"flops",
                        "Peak matrix-multiply rate of the tensor cores.",
                        TestShape::Heterogeneous, "data type"};
  spec.variant = "WMMA / mma.sync";
  // 2: the fp16, bf16, tf32, int8 and fp64 kernels once folded their four
  // accumulator chains through mma_sync's destination, which dead-coded three
  // of them while the host counted all four -- up to 4x high (fp16 165.9
  // TFLOPS on an RTX 5060, against 42.7 since).  tf32 also moved from the
  // fragment's 16x16x8 to mma.sync's native 16x8x8 then.
  spec.revision = 2;
  auto test = currentDeviceScope->beginTest(spec);

  const float fp32Arg = 1.3f;
  const double fp64Arg = 1.3;
  const int int32Arg = 3;

  for (const WmmaRow &row : rows)
  {
    cuda_compute_desc_t d = {};
    d.scope = &test;
    d.metricDescription = row.description;
    d.metricDims = row.dims;
    d.metricNamesTile = row.namesTile;
    d.kernelName = row.kernelName;
    d.blob = row.blob;
    d.workPerWI = COOPMAT_WORK_PER_WI * row.work;
    d.blockSize = 32;   // one warp, which a fragment is spread over
    d.outElemsPerBlock = row.outElems;
    switch (row.elem)
    {
    case Elem::Fp32:
      d.scalarArg = &fp32Arg;
      d.scalarSize = sizeof(fp32Arg);
      break;
    case Elem::Fp64:
      d.scalarArg = &fp64Arg;
      d.scalarSize = sizeof(fp64Arg);
      break;
    case Elem::Int32:
      d.scalarArg = &int32Arg;
      d.scalarSize = sizeof(int32Arg);
      d.metricUnit = "ops";
      break;
    }
    d.elemSize = d.scalarSize;
    d.skip = !dev.info.wmmaSupported || !(dev.info.*row.supported);
    d.skipMsg = row.skipMsg;
    runComputeKernel(dev, cfg, d);
  }

  return 0;
}

#endif // ENABLE_CUDA
