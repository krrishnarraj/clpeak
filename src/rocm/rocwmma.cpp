#ifdef ENABLE_ROCM

#include "rocm_peak.h"
#include <common/common.h>
#include <common/reading_id.h>

using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;

int RocmPeak::runRocwmma(RocmDevice &dev, benchmark_config_t &cfg)
{
  // One test for all data types -- integer reading carries its own unit.
  logger::TestSpec spec{"flops",
                        "Peak matrix-core rate through AMD's rocWMMA library instead of the raw "
                        "WMMA or MFMA instructions.",
                        TestShape::Heterogeneous, "data type"};
  // The library is a variant of the matrix-compute measurement, not a family
  // of its own: its rows compare with WMMA's and MFMA's.
  spec.variant = "rocWMMA";
  spec.dims = {{Dim::Impl, dim::Impl::Rocwmma}};
  auto test = currentDeviceScope->beginTest(spec);

  // Each row's text and coordinates, on every emit and skip path, and its id,
  // which is its data type.
  logger::EmitOptions fp16Opts, int8Opts;
  fp16Opts.description = "fp16 inputs, fp32 accumulator (rocWMMA 16x16x16).";
  fp16Opts.dims = {{Dim::Dtype, DType::Fp16}, {Dim::Tile, "16x16x16"}};
  int8Opts.description = "int8 inputs, int32 accumulator (rocWMMA 16x16x32).";
  int8Opts.unit = "ops";
  int8Opts.dims = {{Dim::Dtype, DType::Int8}, {Dim::Tile, "16x16x32"}};
  const std::string fp16Id = xpupeak::readingId(fp16Opts.dims, {Dim::Dtype});
  const std::string int8Id = xpupeak::readingId(int8Opts.dims, {Dim::Dtype});

#ifndef XPUPEAK_ROCM_HAS_ROCWMMA
  const char *why = "rocWMMA headers not found at configure time";
  test.skip(fp16Id, ResultStatus::Unsupported, why, fp16Opts);
  test.skip(int8Id, ResultStatus::Unsupported, why, int8Opts);
#else
  // Which archs rocWMMA supports is whatever the installed version's headers
  // accepted at build time (probed in EmbedRocmKernels.cmake), so the kernels'
  // bundles are the list -- a GPU without a slice is one rocWMMA lacks.
  const char *notBuilt = "rocWMMA does not support this GPU architecture";
  // ROCWMMA_ITERS in rocwmma_*.hip, and the tile each block writes.
  constexpr uint32_t perWave = 256, outPerBlock = 16 * 16;
  const uint32_t waveSize = dev.info.warpSize > 0 ? (uint32_t)dev.info.warpSize : 64;
  runMatrixRow(dev, cfg, test,
               {&rocm_kernels::rocwmma_fp16, "rocwmma_fp16", notBuilt, 16, 16, 16, perWave, waveSize, outPerBlock},
               fp16Id, fp16Opts);
  runMatrixRow(dev, cfg, test,
               {&rocm_kernels::rocwmma_int8, "rocwmma_int8", notBuilt, 16, 16, 32, perWave, waveSize, outPerBlock},
               int8Id, int8Opts);
#endif
  return 0;
}

#endif // ENABLE_ROCM
