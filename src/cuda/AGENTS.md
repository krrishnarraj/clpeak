# src/cuda — CUDA Backend Implementation

`CudaPeak` class implementation: driver init, per-benchmark runners, and
CUDA kernels (in `cuda_kernels/`) compiled **ahead-of-time** by nvcc to
multi-arch fatbins at build time and loaded via the CUDA driver at run time.
The shipped binary needs only the NVIDIA driver — no NVRTC, no toolkit headers.
Built as `peak_cuda` static library.

## Quick Lookups

- Looking for the main class / orchestrator? → `cuda_peak.cpp`
- Looking for CudaDevice class (device init, fatbin module load, caching)? → `cuda_device.cpp`
- Looking for driver init / device enumeration? → `cuda_peak.cpp` (`initDriver`)
- Looking for the unified compute kernel runner? → `compute_kernel.cpp` (`runComputeKernel`)
- Looking for kernel timing/calibration? → `cuda_peak.cpp` (`timeOnStream`, for launches through `runKernel` and for copies; -1 where the driver refused a call, which its caller writes as an Error row)
- Looking for FP compute benchmarks? → `compute_float.cpp`
- Looking for int compute benchmarks? → `compute_int.cpp`
- Looking for WMMA/MMA benchmarks? → `wmma.cpp`
- Looking for cuBLAS benchmarks? → `cuda_blas.cpp`
- Looking for bandwidth benchmarks? → `global_bandwidth.cpp`, `local_bandwidth.cpp`, `image_bandwidth.cpp`, `transfer_bandwidth.cpp`
- Looking for kernel latency? → `kernel_latency.cpp`
- Looking for .cu kernel sources? → `cuda_kernels/*.cu`
- Looking for AOT compile + embedding logic? → `cmake/EmbedCudaKernels.cmake` (+ `cmake/EmbedBin.cmake`)

## Key Files

| File | Purpose |
|------|---------|
| `cuda_peak.h` | The backend's declarations: `CudaPeak`, `CudaDevice`, `CudaKernel`, `cuda_device_info_t`, the compute descriptors, `cudaWidthNote()`, the `cuda_kernels` `Blob` externs. The public entry header, `include/cuda/cuda_backend.h`, declares only `cudaBackend()` |
| `cuda_peak.cpp` | `CudaPeak` class: ctor, `initDriver()`, `timeOnStream()`, `runKernel()`, `runAll()`, `enumerate()`; `cudaDescribe()`, each device's description, and `buildSdk()` (*Identity and description*); `cudaBackend()`, the registry's entry |
| `cuda_device.cpp` | `CudaDevice` class: `init()`, `cleanup()`, `getKernel()` (fatbin `cuModuleLoadData` + module caching; returns a `CudaKernel`, whose `status`/`reason` a runner skips with when it did not load: a stub the build never compiled, no code for this sm, or the driver's error) |
| `compute_kernel.cpp` | `CudaPeak::runComputeKernel()` — shared compute-peak driver: buffer allocation, variant dispatch, used by all `runCompute*` wrappers |
| `compute_float.cpp` | `runComputeSP`, `runComputeHP`, `runComputeDP`, `runComputeMP`, `runComputeBF16` |
| `compute_int.cpp` | `runComputeInt32`, `runComputeInt8DP` |
| `wmma.cpp` | `runWmma` — the tensor-core test: a table of rows (`WmmaRow`), one per kernel, and one loop |
| `cuda_blas.cpp` | `runCublas` — cuBLASLt tensor-core GEMM benchmarks; `RowProbe`, each row's answer check (*cuBLASLt's answers*) |
| `global_bandwidth.cpp` | `runGlobalBandwidth` |
| `local_bandwidth.cpp` | `runLocalBandwidth` |
| `image_bandwidth.cpp` | `runImageBandwidth` |
| `transfer_bandwidth.cpp` | `runTransferBandwidth` |
| `kernel_latency.cpp` | `runKernelLatency` |
| `cuda_kernels/` | CUDA kernel sources (`.cu`), AOT-compiled to fatbins and embedded as byte arrays |
| `cuda_kernels/mma_chains.cuh` | The eight chains and their fold, for the tensor-core kernels that accumulate in fp32 over an m16n8 tile (fp8, tf32, the fp4 formats, dense and sparse); each `.cu` brings its instruction, operands and seed |
| `cmake/configure.cmake` | `XPUPEAK_ENABLE_CUDA`, the CUDA Toolkit search (`find_package(CUDAToolkit)`) and the configure-summary line; included by the root |
| `cmake/EmbedCudaKernels.cmake` | `embed_cuda_kernels()` — nvcc `-fatbin` per arch group + byte embed; a kernel is rebuilt when a header it includes from beside it changes |
| `cmake/EmbedBin.cmake` | build-time `-P` script: binary → C++ `Blob` byte array |
| `cmake/nvccw.bat.in` | Windows nvcc wrapper: strips clang resource dirs from `INCLUDE` so nvcc-spawned `cl.exe` survives the ClangCL build env |

## Identity and description

`cudaDescribe()` (`cuda_peak.cpp`) builds each device's `DeviceDescription`
once, for `enumerate()` and the run's `beginDevice()` alike, so the listing
and the result cannot disagree (`include/common/AGENTS.md` § What a backend
describes at `beginDevice()`).  It needs only `cuInit`, no context.

- **Identity** (read by `include/common/hardware_link.h`): its UUID
  (`cuDeviceGetUuid`), its PCI address (the domain, bus and device
  attributes), on Windows its adapter LUID.  NVIDIA's Vulkan and OpenCL
  drivers report the same UUID, which is what links the three; ONNX
  Runtime's CUDA plugin links by the PCI address.
- **Facts**: vendor (NVIDIA), the PCI device id (NVML's, by the PCI
  address), `sm_` arch, SM count, clock, whether it is
  integrated and, if not, its memory.
- **Software**: `api_version` is the CUDA version the driver API speaks
  (`cuDriverGetVersion`, "13.0"); `driver` is NVIDIA's driver version
  ("615.71.09") from NVML, which `readNvml()` opens on demand
  (`libnvidia-ml.so.1`, `nvml.dll`) once per process; it and the
  device id are absent where NVML does not load.
- **Properties**: none.  The toolkit the kernels were built with is a fact
  of the build, `CudaPeak::buildSdk()` ("CUDA 13.4"), which the registry
  writes as `build.backends[].sdk`.

## Test documentation

See `include/common/AGENTS.md` § Test documentation.  CUDA specifics:

- `cuda_compute_desc_t::description` (test) and
  `cuda_compute_variant_t::description` (one reading); `runComputeKernel()`
  forwards both on every path, skips included.
- `cudaWidthNote()` (`cuda_peak.h`) covers fp16's `x1` and the
  `x1`/`x2`/`x4` bandwidth sweeps; fp16's packed `x2` (`half2`) carries its
  own note.
- **The int8 dot product's `x1`/`x2`/`x4`/`x8` are NOT widths** — one, two, four and eight
  *independent chains* (see `compute_int8_dp.cu`).  They carry their own notes,
  and their axis is "chains in flight".
- **Every tensor-core row is one reading of ONE test** (`matrix-compute@WMMA / mma.sync`), not a test
  each.  `runWmma` opens one scope and every row of its table writes
  into it via `cuda_compute_desc_t::scope`; the row's prose is its
  `description`, which the exact instruction ends in parentheses
  (`(mma.sync m16n8k32)`),
  since the reading's id is the data type, its accumulator and sparsity
  alone (`int8 16x8x32`, the second int8 tile, names its `tile` too:
  `namesTile`).  The integer rows (`Elem::Int32`) carry `metricUnit = "ops"` — that override is what makes a
  `wmma_int` twin unnecessary.
- `gemm@cuBLASLt` is likewise one test; `rowOpts()` attaches
  each row's description and dims, and the integer rows' own unit.
- `cuda_blas.cpp` threads a `RowText` next to each row's dims, from which
  `rowId()` spells its id, through `runVariantAB` / `runVariant` /
  `runVariantFp4` to `runMatmul()`.  It names the operands and adds a note;
  what is said of the accumulator comes from the row's check alone, so a
  skipped row names none.

## cuBLASLt's answers

The library picks the kernel, so a GEMM row's data type is checked against
its product (`include/common/arith_proof.h`).  Once the algorithms have
raced, `checkAnswer()` runs the fastest once on the probe's operands, at the
row's own size and in its own buffers, reads the product back, and puts the
timed fill back before the row is timed.

| row | question | if the answer says otherwise |
|---|---|---|
| `fp32`, `fp64`, `tf32` | were the operands held at that width | the next fastest algorithm; none left, skipped as Unsupported |
| `int8`, `int4` | is it the exact integer sum | the same, and also where the check could not be made |
| `fp16`, `bf16`, fp8, `nvfp4`, `mxfp4` | what were the products added up in | `acc` and the text name what it shows |

- A check that could not be made (no host memory, an error) leaves a float row
  as it was asked for, and the run's log says why it is unknown.
- Copy to the device on `dev.stream` and wait: it is non-blocking, so it does
  not wait for a plain `cuMemcpyHtoD` to land.
- The block scales' layout, which cuBLASLt's header does not give, is at
  `RowProbe::scales()`.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  CUDA specifics:

- `cuda_compute_desc_t::dims` and `::revision` (the test it opens),
  `::metricDims` (the single-variant path's reading) and
  `cuda_compute_variant_t::dims` (one reading); `runComputeKernel()`
  forwards them on every path.
- Vector tests carry their data type on the test and `width` per reading;
  `bfloat16-compute` is `{dtype: bf16, acc: fp32}`, and the int8-dot rows are
  `chains`.
- `matrix-compute@WMMA / mma.sync`: each row's `dims` say `dtype`, `acc` where it is fp16 (the
  `acc_fp16` rows), `sparsity`, and `tile`, the instruction's M x N x K
  (mma.sync m16n8k32 is "16x8x32").  `fp4_e2m1` is plain E2M1 with no block
  scale, `mxfp4` and `nvfp4` are block-scaled, and `int8 16x8x32` is int8
  at another `tile`.
- `gemm@cuBLASLt` is `impl` cublaslt, and each row's dims sit beside its note
  at the `runVariant` / `runVariantAB` / `runVariantFp4` call.  fp16 is
  asked for as `{acc: fp16}` (CUBLAS_COMPUTE_16F), and every `acc` published
  is the one the answer shows (*cuBLASLt's answers*); `fp8_e5m2` is E5M2 x E4M3, so
  `{dtype: fp8_e5m2, weights: fp8_e4m3}`.
- Bandwidth: global `{op: read}` and `width`, local `width`, image
  `pixel_format: rgba32f`, transfer `{memory: pinned}` and `direction`.
  Latency: `op`.
- `revision` is 2 where a test's method changed, in a release after the test
  first shipped (its history before a 3.0 rename included), in a way that
  moved its numbers; the reason is beside the line that sets it.  1
  otherwise.  The Vulkan and OpenCL backends count the same way.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate category file + update `CMakeLists.txt` + this file.
- If you add a tensor-core row → a `WmmaRow` in `wmma.cpp`; its kernel includes `mma_chains.cuh` if it accumulates in fp32 over an m16n8 tile.
- If you add a new `.cu` kernel → add it to the appropriate `embed_cuda_kernels()` arch group in `CMakeLists.txt`, and declare its `Blob` extern in `cuda_peak.h`.
- If a kernel uses an instruction valid only on certain compute capabilities → put it in (or create) the matching `MIN_ARCH`/`MAX_ARCH` group so nvcc never targets an unsupported arch (ptxas would fail the build).
- If you change `CudaPeak` interface → update `cuda_peak.h`.
