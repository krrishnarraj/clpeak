# Crash gates

Every place XpuPeak withholds work, or does it differently, because a runtime
**crashes the process** (or corrupts its heap) instead of declining -- and
nothing else.  A refusal the runtime speaks is learned by asking and needs no
list here; so does a format a runtime is too old to have.  These are the
cases where asking is itself the fault: the answer arrives as a signal, and
every row after it is never run.

Each entry is a defect in someone else's release.  **Delete it when that
release is fixed**, re-test with the command given, and let the runtime
answer for itself again.

## ONNX Runtime backend

A fault a *format* provokes anywhere goes in `onnxProviderFenceReason()`
(`src/onnx/onnx_session.cpp`): the gemm probe asks it before building a
variant, so every test that consults the probe cache (gemm, conv,
numeric-error, block) inherits it, and the accuracy row asks again itself.
A fault only one test's graph provokes goes in that test instead --
`variantFence()` in `src/onnx/block.cpp` -- so the rows it does not touch
stay measured.  Lifting either is deleting its `if`.

### TensorRT for RTX: `fp4_e2m1`

- **Gate**: `onnxProviderFenceReason()`, the `NvTensorRTRTXExecutionProvider`
  branch.
- **Withheld**: `gemm` and `numeric-error` row `fp4_e2m1`, the
  per-tensor float4 QDQ matmul.  The block-scaled float4 row (`nvfp4`) is a
  different graph and is still put to the provider.
- **Fault**: `GetCapability` takes the whole graph and the engine build ends
  the process with an access violation (exit 0xC0000005).  Classic TensorRT
  declines the same graph (`CHECK(output_quantize_axis_.has_value())
  failed`: its float4 path wants a block scale); the RTX library does not
  survive its own check.
- **Seen**: NvTensorRTRTX EP 0.3.0 from the Windows ML package 2.30.43, ONNX
  Runtime 1.27.1, RTX 5060, 2026-09-18.  fp32, fp16, bf16 and fp8_e4m3 had
  built and run on the same provider first.
- **To lift**: delete the branch and run `xpupeak --onnx --onnx-winml --gemm
  --verbose`.  The 32-cube probe is the graph that died; a build, or a
  refusal carrying a message, is a fixed runtime.

### TensorRT: blocked int8 weights (`int8_weight`)

- **Gate**: `onnxProviderFenceReason()`, the `TensorrtExecutionProvider`
  branch, keyed on int8 with a block size.
- **Withheld**: the transformer block's `int8_weight` rows
  (`transformer-block.prefill`, `transformer-block.decode`), which take the
  gemm probe's verdict, and the `numeric-error` row `int8_weight`, whose
  check asks the gate itself.  `int4_weight` and `int8_qdq` are other graphs
  and are still put to it.
- **Fault**: `DequantizeLinear` of int8 codes with one fp16 scale per 32 rows
  (opset 21, `block_size=32`, `axis=0`) is not declined, although
  `IDequantizeLayer`'s documentation lists block scales for FP4, FP8 and INT4
  only.  The build folds it as a plain broadcast multiply that reads the
  `[K/32, N]` scales as though they were the `[K, N]` weights, so 31 of every
  32 scale reads land past the end of the buffer.  Every width from 128
  comes back all NaN, and 64 NaN, Inf and garbage that changes from run to
  run; 32, the probe's size, has one scale row, which broadcasts correctly by
  accident.  When the memory past the buffer is unmapped the
  fold segfaults inside `buildSerializedNetwork` (in 11.2.1, a half-float
  load at `libnvinfer.so.11` +0x82de4ed, in a recursive elementwise loop), so
  whether a run dies depends on its memory layout: a Debug build died at the
  8192-wide chain, a Release build ran the same ladder to the end, and both
  had timed NaN at every rung.
- **Seen**: TensorRT 11.2.1 (`trtexec` alone returns the NaNs), ONNX Runtime
  1.30.0 built with the TensorRT provider, RTX 5060, 2026-09-27.
  `int4_weight` on the same provider matches the CPU provider to 0.15%.
  Whether TensorRT for RTX shares the fold is untested.
- **To lift**: delete the branch, then check the numbers rather than the exit
  code -- a build that completes proves nothing here.  A 128-wide blocked
  int8 matmul (int8 `[128,128]` weights, fp16 `[4,128]` scales,
  `block_size=32`, `axis=0`, fp16 activations) through `trtexec
  --exportOutput` must come back finite and agree with the CPU provider;
  11.2.1 returns 128 NaNs.  Then run `xpupeak --onnx --numeric-error
  --transformer-block --verbose` on the TensorRT device: a release that still
  returns NaN fails the accuracy row as an error there instead of publishing
  a figure, but only the comparison above catches an answer that is finite
  and wrong.

### TensorRT: a blocked float4 `QuantizeLinear` (`nvfp4` has no accuracy row)

- **Gate**: the `nvfp4` entry of `kVariants` in `src/onnx/numeric_error.cpp`
  carries no `note`, so `runNumericError` writes no row for it.  There is no
  `if` to delete: the graph that would keep NVFP4's answer in four bits is
  not in the tree.
- **Withheld**: `numeric-error` row `nvfp4`, on every provider.  The
  `gemm` row `nvfp4` and its answer check still run: the check reads the
  rate graph's whole fp32 product (`onnxResidentNvfp4MatMulModel`'s
  `wholeProduct`) and quantizes nothing.
- **Fault**: an accuracy row for a four-bit rate needs the answer kept in
  four bits -- an fp32 answer would read near zero beside int8's and pass for
  four bits beating eight -- which takes a blocked `QuantizeLinear` to float4,
  and TensorRT segfaults building it.  The attribution is by elimination: the
  NVFP4 rate graph, which only dequantizes, builds and runs; `fp4_e2m1`'s
  accuracy graph, which quantizes per tensor, is refused with a message; and
  naming the target type through a zero point instead of `output_dtype`
  changed nothing.
- **Seen**: the TensorRT provider, RTX 5060, Linux, 2026-08-28; the TensorRT
  and ONNX Runtime versions were not recorded.
- **Wider than the fault, and why**: every provider, because the graph was
  removed rather than fenced.  TensorRT was then the only provider seen to
  run float4 at all: ONNX Runtime 1.30's CUDA provider has no float4
  `DequantizeLinear`, and 1.29's CPU provider no float4 kernel.
- **To lift**: restore the accuracy model from before commit 79e3b33b (`git
  show 79e3b33b -- src/onnx`) and give the entry its note, then run `xpupeak
  --onnx --numeric-error --verbose` on a provider that runs NVFP4.  A figure,
  or a refusal carrying a message, is a fixed runtime; a run that ends there
  is not.

### Windows ML Compute Graph: every float4 graph (`fp4_e2m1`, `nvfp4`)

- **Gate**: `onnxProviderFenceReason()`, the `WinMLCGExecutionProvider`
  branch, keyed on float4 alone.
- **Withheld**: `gemm` and `numeric-error` rows `fp4_e2m1` and `nvfp4`.
  The transformer block has no float4 format.
- **Fault**: the provider claims the whole graph and its compile ends the
  process; the log stops at `EPContext fallback`, where the fp8 graphs
  instead print the compiler's error.  That error lists every element type
  its ONNX import takes, and no 8-bit or 4-bit float is among them, so
  `nvfp4`, whose weights are the same float4 initializers, is withheld
  without having been seen to crash.
- **Seen**: WinMLCGEp 0.4.0 (CGC 0.8.0) from Windows ML 2.9.42, ONNX Runtime
  1.30.1, the `fp4_e2m1` 32-cube probe on an Intel UHD 630 and on an Adreno
  X1-45, 2026-12-10.  fp32 and fp16 had built and run on the same provider
  first; bf16 and both fp8s had been declined with a message.
- **To lift**: delete the branch and run `xpupeak --onnx --gemm --verbose`
  with the provider registered (`--onnx-ep
  WinMLCGExecutionProvider=<path>\WinMLCGEp.dll`, and that package's
  `onnxruntime.dll` as `--onnx-lib`).  A build, or a refusal carrying a
  message, for both float4 rows is a fixed runtime.

### DirectML: the transformer block's `int8_weight`

- **Gate**: `variantFence()` in `src/onnx/block.cpp`, asked at the top of
  `validateVariant` -- before the fusion probe, which is the session that
  dies.
- **Withheld**: on a `DmlExecutionProvider` device on an Arc A380 (PCI
  8086:56a5), and on one whose adapter is not known -- registered without a
  `device_id` on a machine where the runtime pairs it with several GPUs, or a
  runtime older than 1.22 -- both `int8_weight` rows of the block test
  (`transformer-block.prefill`, `transformer-block.decode`).  The whole
  variant goes because one probe session gates both and it is prefill-shaped
  whichever row asked.  The `numeric-error` row still measures the format.
- **Fault**: seven `DequantizeLinear`(int8, one fp16 scale per 32 rows: opset
  21, `block_size=32`, `axis=0`) feeding 2048-wide MatMuls ends the process
  with an integer divide by zero (exit 0xC0000094) inside session creation,
  after ORT's own transformers have finished with the graph and before the
  allocation planner speaks: where the DML provider compiles its fused
  partitions.  int4 escapes because ORT's `DQMatMulToMatMulNBits` rewrites it
  first and takes 4-bit weights only (`Is4BitIntType`, `qdq_selectors.cc`);
  the int8 graph reaches DirectML as a raw opset-21 `DequantizeLinear`, which
  the provider registers with no support query (`OperatorRegistration.cpp`)
  and hands to `DML_DEQUANTIZE_OPERATOR_DESC` (`DmlOperatorQuantization21`).
- **Seen**: ONNX Runtime 1.24.4 ("DirectML legacy"), Intel Arc A380, Windows
  11 25H2, 2026-09-21.  Nothing after it ran -- not the rest of the block,
  not the later tests, not the CPU provider's rows.
- **Wider than the fault, and why**: it needs this provider *and* this graph
  *and* that GPU -- the `int8_weight` matmul ladder ran on the same A380,
  and an RTX 4060, a UHD 630, an Adreno X1-45 and the DirectML CPU all run
  this block.  The GPU is keyed on its PCI ids where XpuPeak knows them: a
  DirectML device per adapter (`onnxSplitByAdapter()`, pinned by
  `device_id`), or the one hardware device ORT pairs with it.  Vendor alone
  would not do -- the UHD 630 is Intel and runs the graph.  A device whose
  adapter ORT picks keeps the fence, since a guess that is wrong on a
  two-GPU box takes the run down.
- **To lift**: delete the `if` and run `xpupeak --onnx --transformer-block
  --verbose` on an Arc.  The `int8_weight` fusion probe is the reproducer,
  about 30 s in, after the int4_weight rows.  A newer DirectML may arrive as
  a Windows ML plugin (`--onnx-winml`) rather than another `onnxruntime.dll`;
  same provider key, same gate.

## Core ML backend

### macOS 27: the block's decode form on the CPU and GPU compute units

- **Gate**: `decodeFence` in `src/coreml/block.cpp`, on
  `coremlOsMajorVersion() >= 27` (`src/coreml/coreml_peak.mm`).
- **Withheld**: `transformer-block.decode` -- on the CPU unit for every
  weight format, on the GPU unit for `fp16` (both its forms, fused and
  explicit attention), whose M=1 projections the planner hands to BNNS.
  Prefill of the same block compiles everywhere; the Neural Engine, which
  takes the whole graph, runs every form.
- **Fault**: a segfault inside `bnns::GraphCompile`, reached through
  Espresso's CPU-backend lowering pass (`MILCompilerForBnns`).  A signal in a
  system library; nothing to catch.
- **Seen**: macOS 27.0 (26A428), M1 Pro; 26.6 ran everything.  The gate is
  on the OS major version, so iOS 27 gets it too, untested there.
- **To lift**: on a later release, drop the gate (or narrow it to the range
  of releases known to crash) and run `xpupeak --coreml --transformer-block`
  on the CPU and GPU compute units (`--devices coreml:1,coreml:2`).

## LiteRT backend, GPU accelerator (LiteRT 2.2.0 to 2.4.1)

Each is fenced in `litertPlanFor()`, `litert_session.cpp`,
`litert_peak.cpp` or `block.cpp`, with the fault in the row's reason.
2.3.0 fixed the bfloat16 abort, the Metal residency leak and the
crash without OpenCL; those gates now stand only for an older runtime handed
in with `--litert-lib` (`LitertRuntime::abi11` false: no
`LiteRtCompiledModelIsNonCpuFullyAccelerated`, ABI 1.0.0), and go when
XpuPeak stops running those.  2.4.1 (ABI 1.7.0) fixed the blockwise int4
overrun, whose gate stands likewise for an older ABI.

### int16x8 is never sent to the GPU

- **Gate**: `litertPlanFor()` in `src/litert/litert_model.cpp`, the
  `Int16x8` branch.
- **Withheld**: on the GPU device, `gemm` and `numeric-error`
  row `int16x8`.
- **Fault**: the graph reader `CHECK`s that a tensor is
  fp32/fp16/int8/uint8/int4/int2/bool/int32 (`object_reader.cc`) and glog
  aborts on anything else.  2.3.0's GraphFloat32 pipeline declines a
  FULLY_CONNECTED with an int16 input ("Tensor type(INT16) is not
  supported"), but in the sixteen-layer chain it took one other operator,
  whose input is int16, and aborted reading it; its IrModel pipeline aborts
  on the QUANTIZE that writes int16 in the float-boundary form ("Type
  invalid for quantized tensor", `ir_model_builder_helper.cc`).
- **Seen**: 2.2.0 and 2.3.0 (M1 Pro, 2026-10-11); 2.4.1 the same, both
  ways (M1 Pro, 2026-12-10).
- **To lift**: delete the branch's GPU clause and run `xpupeak --litert
  --gemm --numeric-error` on the GPU device: the chain, not the single
  matmul, is the graph that found it.

### bf16 is never sent to a pre-2.3.0 GPU

- **Gate**: `litertPlanFor()`, the `gpuAborts` branch, on an ABI 1.0.0
  runtime only.
- **Withheld**: on the GPU device, `gemm`, `numeric-error`,
  `transformer-block.prefill` and `transformer-block.decode` rows `bf16`.
- **Fault**: the graph reader's type `CHECK` above, on bfloat16 tensors.
- **Seen**: 2.2.0.  2.3.0 declines it, through both pipelines, in the
  matmul, the chain and the block (M1 Pro, 2026-10-14).
- **To lift**: delete the `gpuAborts` call once pre-2.3.0 runtimes are not
  run.

### Blockwise int4_weight is never sent to a pre-2.4 GPU

- **Gate**: `litertPlanFor()`, the `Int4Weight` branch, on a runtime whose
  ABI is below 1.7.0 (`LitertRuntime::abiAtLeast(1, 7)`).
- **Withheld**: on the GPU device, `numeric-error`,
  `transformer-block.prefill` and `transformer-block.decode` rows
  `int4_weight`.
- **Fault**: the weight conversion transposes the packed nibbles with an
  8-bit 16x16 transpose microkernel
  (`xnn_x8_transposec_ukernel__16x16_reuse_dec_zip_neon`, called from
  `ml_drift::RearrangeWeightsInt8AsUint4`) that runs past the buffer; guard
  malloc catches it on the first model, a normal run dies some rungs later
  (4096-cubed on an M1 Pro).  Per-row int4 takes another path and survives,
  but it is not the format language models ship in, so it is not sent in the
  blocked format's place.
- **Seen**: 2.2.0 and 2.3.0, through both of 2.3.0's graph pipelines.
  2.4.1 runs `numeric-error` and both block points through both pipelines
  under guard malloc without a fault, and answers right (M1 Pro,
  2026-12-10); on the WebGPU accelerator (RTX 5060) it does the same under
  glibc's heap checks (`MALLOC_CHECK_=3`).
- **To lift**: delete the branch once pre-2.4 runtimes are not run.

### The composite attention form's decode is not sent to the GPU

- **Gate**: `decodeFence()` in `src/litert/block.cpp`.
- **Withheld**: a form, not a row: on the GPU device, the composite
  attention form of `transformer-block.decode`'s `fp16 acc_fp16` race.  The
  explicit form runs the row, and the composite still races in prefill.
- **Fault**: the graph reader `CHECK`-fails `CanReadValue(node_input_index)`
  (`object_reader.cc`) on a `STABLEHLO_COMPOSITE` whose operand is a constant
  tensor, which decode's K/V cache is.
- **Seen**: 2.2.0 and 2.3.0.  2.3.0's IrModel pipeline does not abort, but
  its answer is NaN, which the non-finite guard would withhold anyway.
  2.4.1's GraphFloat32 pipeline aborts the same way (M1 Pro, 2026-12-10).
- **To lift**: delete `decodeFence` and run `xpupeak --litert
  --transformer-block --verbose` on the GPU device: the decode race then
  names the composite among its forms.

### Constant tensor sharing is never sent to the WebGPU accelerator

- **Gate**: `LitertSession::create()` in `src/litert/litert_session.cpp`,
  where the GPU options are written: `enable_constant_tensors_sharing` is
  left out when the device's GPU backend is WebGPU.
- **Withheld**: the option, not a row.  `int8_weight`'s form with the
  GPU's 8-bit kernels (`numeric-error`, the transformer block) is sent with
  it to the other accelerators and without it to this one, where the
  kernels run anyway: the accuracy matmul reads 3926 ppm with them allowed,
  against 1212 without.
- **Fault**: `LiteRtCreateCompiledModel` segfaults inside
  `libLiteRtWebGpuAccelerator.so` for any model compiled with sharing on:
  the `int8_weight` matmul, and a one-node fp32 graph alike.  Nothing after
  it runs.  The accelerator carries its own copy of TFLite and reads the
  runtime's `tflite::Subgraph` (`TfLiteContext::impl_`) through it, and the
  two copies disagree on that class's layout: where the accelerator looks
  for a hash table, at offset 0x2f8, the runtime's object holds
  `{0x100000000, a heap pointer}`, and the lookup reads through the first.
  The composite's crash below is the same disagreement.
- **Seen**: the ai-edge-litert 2.3.0 and 2.2.0 Linux x86_64 wheels, RTX
  5060 (NVIDIA 610.57.04, Dawn on Vulkan), 2026-10-17; the 2.4.1 wheel
  segfaults in the same place (driver 615.71.09, 2026-12-10).  The Metal
  (M1 Pro) and OpenCL (Mali-G710) accelerators take the option.
- **To lift**: delete the `!webGpu` and run `xpupeak --litert
  --numeric-error --verbose` on the WebGPU device.  `int8_weight` with
  the 8-bit kernels is the first model compiled with sharing; a reading or
  a refusal is a fixed accelerator, a run that ends there is not.

### The composite attention form is not sent to the WebGPU accelerator

- **Gate**: `variantFence()` in `src/litert/block.cpp`, asked for each form
  before it is built.
- **Withheld**: a form, not a row: on the WebGPU device, the composite
  attention form of `fp16 acc_fp16` in `transformer-block.prefill` and
  `transformer-block.decode`.  The explicit form runs both rows, and each
  says the composite was withheld.  On the other GPU accelerators only its
  decode is withheld (the composite entry above).
- **Fault**: `LiteRtCreateCompiledModel` segfaults inside
  `libLiteRtWebGpuAccelerator.so` on any graph holding the
  `odml.scaled_dot_product_attention` `STABLEHLO_COMPOSITE`, prefill's
  included.  The accelerator marks the composite's decomposition subgraph
  as one to skip with its own copy of TFLite's
  `Subgraph::MarkSubgraphAsDelegationSkippable`, which reads the runtime's
  list of subgraphs at offset 0x230 of its `tflite::Subgraph`; the
  runtime keeps it at 0x248 (the one whose first entry is the subgraph
  itself), and 0x230 holds a null, which it dereferences.
- **Seen**: the ai-edge-litert 2.3.0 Linux x86_64 wheel, RTX 5060 (NVIDIA
  610.57.04, Dawn on Vulkan), 2026-10-17; 2.2.0's dies on the same graph,
  and so does 2.4.1's, at the first composite build (driver 615.71.09,
  2026-12-10).  The Metal accelerator (M1 Pro) runs the prefill rows.
- **To lift**: delete the `variantFence` call and run `xpupeak --litert
  --transformer-block --verbose` on the WebGPU device: the composite's
  64-token scout is the first composite graph built.  A prefill race that
  times the composite, or a refusal, is a fixed accelerator; its decode
  still answers to the composite entry above.

### A pre-2.3.0 GPU device is withheld when no OpenCL library can be loaded

- **Gate**: `litertUsableDevices()` in `src/litert/litert_peak.cpp`: when
  `libLiteRtClGlAccelerator` or `libLiteRtOpenClAccelerator` is loaded
  (`xpupeak::dynIsLoaded`) in an ABI 1.0.0 runtime, an OpenCL library must be
  loadable before any model is sent.
- **Withheld**: the whole GPU device, on a machine with no `libOpenCL` (an
  emulator, a box without a driver).
- **Fault**: `libLiteRtClGlAccelerator` dereferences a null inside `strlen`
  when it compiles its first model, instead of declining.
- **Seen**: 2.2.0.  2.3.0's falls back to OpenGL ES ("OpenCL not supported
  on this platform. Using OpenGL instead.") and answers right (arm64
  emulator, 2026-10-11); the device's `software.native_api` is then
  `opengles`.
- **To lift**: delete the check once pre-2.3.0 runtimes are not run.

### A pre-2.3.0 Metal GPU environment is rebuilt every 24 models

- **Gate**: `kGpuModelsPerEnvironment` (24) in
  `src/litert/litert_session.cpp`, on an ABI 1.0.0 runtime only.  Nothing is
  withheld; it costs ~300 ms of Metal initialisation per rebuild.
- **Fault**: the Metal accelerator leaks a residency set per compiled model
  and `IOGPUMetalCommandQueue` asserts on the 33rd ("command queue residency
  set limit of 32 exceeded").  `enable_metal_residency_set` does not stop it
  and neither does an autorelease pool; only a new command queue does.
- **Seen**: 2.2.0 (asserts at the 33rd model).  2.3.0 compiled 125 in one
  environment without it (M1 Pro, 2026-10-11).
- **To lift**: delete the constant once pre-2.3.0 runtimes are not run.

## Vulkan backend

### Qualcomm's driver: the cooperative matrix with a 16-bit total (`fp16 acc_fp16`)

- **Gate**: `f16AccumulatorFence()` in `src/vulkan/coopmat.cpp`, on
  `VK_DRIVER_ID_QUALCOMM_PROPRIETARY` (`vk_device_info_t::driverID`).
- **Withheld**: the `matrix-compute@cooperative matrix` row `fp16 acc_fp16` (fp16 x fp16 + fp16), at
  every tile -- the smaller ones it advertises (64x32x16, 64x16x16) carry
  the same `OpPhi`, and the coopmat tile fallback moves on from a refusal,
  not a crash.  The other rows are still put to the driver: on the 840 it
  builds and runs `fp32`, and declines `int8`'s 64x64x32 tile, which sends
  that row down to the smaller int8 tiles it advertises.  It advertises no
  fp16 x fp16 + fp32 tile, so `fp16` is unsupported without being asked.
- **Fault**: `vkCreateComputePipelines` ends the process with a SIGSEGV
  (SEGV_MAPERR at 0x8, a null pointer) in the driver's shader compiler,
  `libllvm-qgl.so` +0xcbc240, under `runCoopMatrix`.  The backtrace does
  not name the row; isolating it outside XpuPeak does.  fp16 x fp16 + fp16
  at the 64x64x16 tile the device advertises crashes the compiler only
  when the accumulator reaches `OpCooperativeMatrixMulAddKHR` through an
  `OpPhi`, which is how the loop carries it once `glslc -O`
  (`CompileShaders.cmake`) has run spirv-opt's SSA rewrite; the module is
  valid (`spirv-val --target-env vulkan1.2`).  Left in a Function variable
  (no `--ssa-rewrite`) the same tile is declined with `VK_ERROR_UNKNOWN`;
  fp32 x fp32 + fp32 at 64x64x8 builds with the same two phis; and the
  fp16 x fp16 + fp16 tile through the QCOM register path builds with six.
  So building without `-O` would trade the crash for a refusal, not a
  reading, and change the module every other driver compiles.
- **Seen**: Adreno 840 (SM8850, Xiaomi 17 Pro), Android 17, Adreno Vulkan
  driver 0842.44.1, shader compiler E031.50.19.29, clpeak 3.0.1,
  2026-10-04.  Nothing after it ran.
- **Wider than the fault, and why**: every release of Qualcomm's driver, on
  every Adreno it drives.  One release has been seen and none is known to
  be fixed, and a version bound guessed wrong takes the run down.  Keyed on
  the driver rather than the vendor ID because Mesa's Turnip drives the
  same GPUs with its own compiler.
- **To lift**: delete the `if` and run `xpupeak --vulkan --matrix-compute
  --verbose` on an Adreno (in the app, the same selection with verbose
  logging on).  The dump names the driver build and its compiler version,
  and the line before each pipeline names the row and its tile.  A measured
  `fp16 acc_fp16` row, or one failed as "Pipeline creation failed" -- the
  driver declining -- is a fixed compiler; a run that ends there is not.

### Arm's Mali driver: the cooperative matrix with int8 inputs (`int8`)

- **Gate**: `int8Fence()` in `src/vulkan/coopmat.cpp`, on
  `VK_DRIVER_ID_ARM_PROPRIETARY` (`vk_device_info_t::driverID`).
- **Withheld**: the `matrix-compute@cooperative matrix` row `int8` (int8 x
  int8 + int32), at every tile -- the coopmat tile fallback moves on from a
  refusal, not a crash.  The other rows are still put to the driver: on the
  G720 it builds and runs `fp32` (16x16x16) and `fp16` (16x32x32).
- **Fault**: `vkCreateComputePipelines` ends the process with
  `LLVM ERROR: Do not know how to split this operator's operand!` and a
  SIGABRT from the driver's shader compiler, at the sint8 4x16x16 tile the
  device advertises, subgroup 16.  Not isolated further: which part of the
  module the compiler cannot legalise is not known.
- **Seen**: Mali-G720-Immortalis MC10 (CIX P1), Linux 7.3.6, Arm's driver
  r54p1-11eac0 (Vulkan 1.4.305, driver 54.1.0), clpeak 3.1.1, 2026-12-15.
  Nothing after it ran.
- **Wider than the fault, and why**: every release of Arm's driver, on
  every Mali it drives.  One release has been seen and none is known to be
  fixed.  Keyed on the driver rather than the vendor ID because Mesa's
  PanVK drives the same GPUs with its own compiler.
- **To lift**: delete the `if` and run `xpupeak --vulkan --matrix-compute
  --verbose` on a Mali with Arm's driver.  A measured `int8` row, or one
  failed as "Pipeline creation failed" -- the driver declining -- is a
  fixed compiler; a run that ends there is not.

## WebGPU backend, wgpu-native

All of these hang off `WebgpuRuntime::wgpuNative`, set in `resolveApi()`
(`src/webgpu/webgpu_runtime.cpp`) when the library exports wgpu-native's own
`wgpuGetVersion`.  Every release is gated: the stubs are exported like any
other symbol, so there is nothing to probe.

- **Seen**: wgpu-native 29.0.1.1 (Homebrew), Metal, M1 Pro, macOS 27.2.1,
  2026-11-29: each gate lifted alone, `xpupeak --webgpu` still aborts there.

### Instance feature, WGSL feature and WaitAny entry points are not called

- **Gate**: `resolveApi()` nulls `wgpuHasInstanceFeature`,
  `wgpuInstanceWaitAny` and `wgpuInstanceHasWGSLLanguageFeature`.
- **Withheld**: no row.  Waits poll `wgpuInstanceProcessEvents`, and
  `dot4I8Packed` is taken as supported (`src/webgpu/webgpu_device.cpp`).
- **Fault**: each is a `not implemented` panic that cannot unwind, so the
  process aborts.  `wgpuHasInstanceFeature` is the first call enumeration
  makes: `--list-devices` died.
- **To lift**: delete the three assignments and the `rt->wgpuNative` default
  for `packed4x8DotProductSupported`, then run `xpupeak --webgpu
  --int8-dot-product-compute --verbose`.

### The Internal error scope is not pushed

- **Gate**: `pushErrorScopes()` and `popErrorScopes()` in
  `src/webgpu/webgpu_device.cpp`.
- **Withheld**: no row.  Internal errors reach the uncaptured-error callback
  instead.
- **Fault**: `wgpuDevicePushErrorScope(WGPUErrorFilter_Internal)` panics
  ("invalid error filter") and aborts, at the first buffer or pipeline.
- **To lift**: delete the two conditions and run `xpupeak --webgpu`.
