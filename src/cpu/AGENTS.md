# src/cpu — Native CPU Backend Implementation

`CpuPeak`: a plain-C++ / `std::thread` backend that benchmarks the host CPU.
No external dependencies (only a threading library). Built as the `peak_cpu`
static library with aggressive flags (`-O3 -ffast-math`; `/O2 /fp:fast` on
MSVC) so the kernels reach CPU peak. The compute/read kernels are compiled once
**per feature TU** (each with its own `-m`/`-arch` flags) and selected at
runtime — see the ISA strategy below.

The CPU is modelled as a single device (index 0). The GPU mental model maps
across: SIMD lane ↔ work-item, thread/core ↔ work-group, cache hierarchy ↔
local memory, DRAM ↔ global memory.

## Quick Lookups

- Main class / orchestrator / `runAll()` / `runWorkload()`? → `cpu_peak.cpp`
- CPU detection (name, cores, cache sizes, ISA flags), which core is fastest? → `cpu_device.cpp`
- The processor's facts in the file (clusters, caches, CPUID / MIDR, features, engines)? → `cpu_device.cpp` (`info.facts`), see *Dims and facts* below
- A cache size the OS lists a level without? → measured by `cache_probe.cpp` (`probeCacheSizes`, run by `runAll()` once the pool is pinned)
- Pinned barrier thread pool? → `thread_pool.cpp`
- SIMD abstraction (per-ISA vector wrappers, `NACC`, unroll macros)? → `cpu_simd.h`
- Run-all-ISA-variants list / per-ISA labels? → `cpu_dispatch.cpp` (`kernelMenu()`)
- Shared 1T/NT compute runner, per-ISA emit (`emitVariants`) and merged families (`emitFamily`)? → `compute_common.h`
- FP compute (fp32/fp64/fp16/bf16/mixed/fp8 dot, divide/sqrt)? → `compute_float.cpp`
- INT compute (int32, int8 dot, int16 dot, u64 divide)? → `compute_int.cpp`
- CPU matrix engine (AMX / SMMLA / BFMMLA / SME)? → `cpu_matrix.cpp`
- Apple Accelerate GEMM / BNNS matmul (AMX/SME via library)? → `apple_blas.cpp`
- Crypto throughput (AES / SHA-256 / SHA-512 / CRC32-C)? → `crypto.cpp`
- String throughput (memchr-style scan / UTF-8 validate)? → `string.cpp`
- DRAM / cache bandwidth? → `bandwidth.cpp`
- Memory (pointer-chase) latency / MLP / TLB page-walk? → `latency.cpp`
- Atomics / branch-mispredict / store-to-load forwarding / SMT scaling? → `microarch.cpp`
- **Kernel bodies**? → the `kernels/` sub-headers (see Key Files)
- **The list of feature TUs** (single source of truth)? → `cpu_tu_registry.h`

## Key Files

| File | Purpose |
|------|---------|
| `cpu_peak.cpp` | `CpuPeak`: ctor, `applyOptions`, `runAll` (category-ordered dispatch), `cpuDescribe()` (the device, for the listing and the run), `runWorkload` (ST: warmup → probe → `pickIters` timed batch; MT: warmup → deadline settle that doubles as the probe → work claimed from a shared counter, timed until it runs dry; returns a rate), `enumerate` |
| `cpu_device.cpp` | `detectCpuInfo()` — brand/vendor (CPUID / sysctl / `/proc/cpuinfo`, MIDR_EL1 decode on brand-string-less ARM hosts), core counts incl. P/E split, ISA flags from the `cpu_dispatch.cpp` probe, and the per-CPU topology: `info.cores` ranked fastest first (Linux `cpu_capacity` then `cpuinfo_max_freq`, Windows `EfficiencyClass`), each CPU's own cache instances (sysfs per CPU, the device tree where sysfs has no size, Windows GLPI masks, Apple perf levels), the ST core's per-instance sizes and clock, and every instance for the aggregates. Also the processor's facts (`info.facts`, *Dims and facts*), and the `--verbose` topology lines they were drawn from (`info.topologyLines`) |
| `cache_probe.cpp` | `probeCacheSizes()` — the sizes of cache levels the OS lists without one, from where a dependent-load walk slows down (two walks, the faster kept; timed against a 4 KB walk for the clock), one core of each rank, matched in order to the listed levels, a private L2 checked against a neighbour streaming beside it; `cache_probe.h` has the walker and the step finder on their own |
| `thread_pool.cpp` | `CpuThreadPool`: persistent workers parked on a CV, `run(n, body)` barrier dispatch, pinning worker i to the i-th id it is given (the main pool: `info.cores`, fastest first), re-applied at every job |
| `cpu_simd.h` | Per-ISA `f32v`/`f64v`/`i32v` wrappers (AVX-512 / AVX2+FMA / AVX / SSE2 / NEON / scalar), selected by the *build flags of the TU they compile in*, plus the per-ISA accumulator counts (`*_NACC`) and `CPU_UNROLL_*` |
| `cpu_kernels.h` | Dispatch API: `CpuFeatures`, `CpuKernelTable`, `cpuFeatures()`, `isaName()`, `kernels()` (widest variant per kernel — bandwidth only) and `kernelMenu()` (**every** supported ISA variant + its canonical label — the compute tests — one `MenuSlot` per kernel, which also lists the `MissingKernel`s whose feature the CPU has but this binary cannot run). A `ChainVariant` can carry other spellings of its work (`alts`), which `emitCompute()` races. An `IsaVariant` carries its label's dims beside it (`isaDim`, `simdBits`) |
| `cpu_kernels_impl.h` | Per-TU aggregator: includes the `kernels/` sub-headers and emits this TU's `tuTable()` from whatever its build flags enabled |
| `kernels/base_compute.h` | fp32 / fp64 / int32 FMA chains (plus `fp32lat`, the one-accumulator fp32 chain only the SMT test runs), fp divide/sqrt, the scalar u64 integer divide, and the streaming read + vector write/copy kernels. Present in every TU |
| `kernels/crypto_compute.h` | AES-128, SHA-256, SHA-512, CRC32-C. `opsPerIter` counts BYTES so `emitCompute()` lands in GB/s. SHA-512 is ARM-only: x86 SHA512 is *detected* but has no kernel, so that row is Unsupported there |
| `kernels/lowp_compute.h` | fp16 FMA, bf16 dot, mixed-precision FMLAL, int8 dot (NEON SDOT in four raced spellings), int16 dot, NEON fp8 dot, AVX10.2 bf16 vector FMA |
| `kernels/matrix_compute.h` | x86 AMX (int8/bf16/fp16/fp8, sharing `amxConfig16x64()`) + ARM NEON SMMLA/BFMMLA |
| `kernels/string_compute.h` | memchr-style byte scan (incl. the historical SSE4.2 PCMPISTRI row) + Keiser-Lemire UTF-8 validation, over L1-resident buffers. `opsPerIter` counts BYTES |
| `kernels/sve_compute.h` | SVE/SVE2 compute, bf16/i8mm matrix, fp8 dot, and the SVE `strscan`. Gated on `__ARM_FEATURE_SVE && !__ARM_FEATURE_SME`; owns the one `#include <arm_sve.h>` |
| `kernels/sme_compute.h` | SME ZA outer products (fp32/fp64/bf16/fp16/int8) + streaming-SVE vector chains. Gated on `__ARM_FEATURE_SME`; owns the one `#include <arm_sme.h>` |
| `cpu_tu_registry.h` | `XPUPEAK_TU_REGISTRY(X)` X-macro: the single list of feature-TU tags, driving the accessor declarations in `cpu_dispatch.cpp` |
| `cpu_kernels_tu.cpp` | Thin TU (`#include cpu_kernels_impl.h` + export `xpupeak_table_<tag>()`), compiled once per ISA by `CMakeLists.txt` |
| `cpu_dispatch.cpp` | Runtime feature probe (x86 CPUID+XGETBV / ARM HWCAP / Apple sysctl / Windows-ARM64 registry), the `kernels()` merge, and `kernelMenu()` with its canonical per-slot ISA labels -- each push names its ISA as an `IsaTag`, label plus `isa` and `simd_bits` -- reaching each TU through `TU(tag)` (an empty table when CMake didn't build it) |
| `compute_common.h` | `emitCompute()` — runs a chain `ST` and `MT`, emits both, racing a variant's spellings in each reading when it has several and naming the winner in the note; `emitVariants()` — every ISA variant of one `kernelMenu()` slot as its own test, told apart by `variant`; `emitFamily()` — several slots as one test per ISA; `unsupportedReason()` — a skip blames the CPU only when the CPU lacks the feature, else names the build, OS or XpuPeak gap. The `ST`/`MT` reading notes are authored ONCE here — never repeat them at a call site. `emitVariants` also sets the shape (homogeneous: the MT reading is the chip's real peak for that kernel), so call sites do not. The runners author the dims every compute test shares: the ISA's on each test (`setIsaDims`), `scope: core` on each ST reading, `form` on a race's winner; a family row adds its own (`FamilyRow::dims`), and `withDims()` puts a test's on its spec |
| `compute_float.cpp` | `runComputeSP/DP/HP/BF16/MP/FP8DP/DivSqrt` (fp8 dot is arm64-only) |
| `compute_int.cpp` | `runComputeInt32`/`Int8DP`/`Int16DP` (int16 is x86-only) + `runComputeIntDiv` (scalar u64, single un-suffixed test) |
| `crypto.cpp` | `runCryptoAes/Sha256/Sha512/Crc32c` — `Category::Crypto` in GB/s, own `--crypto` flag |
| `string.cpp` | `runStringScan/Utf8Validate` — `Category::String` in GB/s, own `--string` flag |
| `cpu_matrix.cpp` | `runCpuMatrix` — AMX / SMMLA / BFMMLA / SME under `Benchmark::MatrixCompute` (`--matrix-compute`) |
| `apple_blas.cpp` | `runAppleBlas` (`--gemm`, Apple-only) — Accelerate `cblas_?gemm` over a size sweep + `BNNSMatMul` fp16/bf16. **Library calls, not feature TUs**, and the only sanctioned route to Apple's AMX on M1–M3 (where the `matrix_*` ISA rows are correctly Unsupported). Single rows, no ST/MT split: Accelerate threads internally |
| `bandwidth.cpp` | `runDramBandwidth` (STREAM read/copy/triad) + `runCacheBandwidth` (per-level read, ST+MT, plus the L1 write/copy rows that expose the store-port width; `mtSlices` sizes each MT thread for its own core) |
| `latency.cpp` | `runMemoryLatency` — random pointer-chase per cache level, plus the `DRAM linear`, MLP (`DRAM x8`/`x32`) and TLB-miss rows |
| `microarch.cpp` | `runAtomics`, `runBranchPenalty`, `runStoreForward` (seconds-per-op cost probes) and `runSmtScaling` (flops at 1 thread/core vs all logical threads, for the full fp32 chain and its one-accumulator `fp32lat` twin, paired by ISA label) |

## Build

- Built by default (`XPUPEAK_ENABLE_CPU=ON`); the one backend with no external
  dependency, so it is always enabled.
- Optimization flags are scoped to `peak_cpu` only (see `CMakeLists.txt`).
- `peak_common` is compiled with `ENABLE_CPU` too: `options.cpp` reads the
  `ENABLE_*` macros to know which backends this binary carries (every flag
  parses everywhere; the macro only feeds `BackendInfo::builtIn`).
- **The ISA feature TUs never take part in LTO** (`xpupeak_add_isa_tu` appends
  `-fno-lto` / `/GL-`). A TU's `-m`/`-march` flags don't survive GCC's LTRANS
  re-compile, so the assembler stops accepting its instructions: gcc 16.2 +
  binutils 2.47 + Arch's `-flto=auto` failed an AMX TU at link time (#193) while
  that same TU had just assembled cleanly at compile time. LTO could also inline ISA code into the
  baseline dispatcher (SIGILL on older CPUs). The GCC CI job builds with
  `-flto=auto` to keep this covered.
- **Build with clang, not GCC.** `NACC=24` assumes the compiler can schedule 24
  independent FMA chains; GCC ≤ 14 serialises them into one register and skips
  the k-loop unroll, roughly halving fp32/fp64. The root `CMakeLists.txt`
  therefore prefers clang (and clang-cl over cl.exe, which additionally cannot
  build the advanced-dtype TUs). Don't reintroduce per-compiler `NACC`
  constants — fix the toolchain instead.

## ISA strategy — per-TU build + runtime dispatch

One **portable** build mode, no `-march=native`: every ISA is covered by a
feature TU plus runtime dispatch, so one binary is safe on any CPU and still
uses the best ISA the *running* CPU has. `cpu_kernels_tu.cpp` is compiled once
per feature TU with that TU's flags; the non-kernel code stays at the safe
baseline. `cpu_dispatch.cpp` probes the CPU and enters a TU only when *every*
feature it was compiled with is present. The rationale for each TU's flags and
platform gating lives in `CMakeLists.txt`.

**Compute tests run EVERY supported ISA variant, not just the best.** The
compute methods iterate `kernelMenu()` and emit one test per ISA so users can
compare instruction sets. The ISA goes in `logger::TestSpec::variant`, **never
into the tag**: the tag is the test's identity and must be the same string on
every machine, or `--compare` cannot match a run against one taken elsewhere.
The GUI shows the variant beside the title, and the CLI in brackets —
`Single-precision compute [AVX-512]`. Bandwidth still uses the single best
kernel via `kernels()`, and the device-header `ISA:` property is the widest
active ISA (`isaName()`).

**Families share a test.** `emitFamily()` runs several related kernels as one
test per ISA rather than one test per kernel — the matrix engine's data types,
the divider's four operations, the two integer dot-product widths. It groups by ISA because the ISA is what
makes two readings incomparable (bf16 on AMX vs on SME is different hardware;
bf16 vs fp16 on one AMX is not), and a row this host cannot run still appears
as a skip, so the reader sees which formats the engine lacks. A row measured in
another unit carries it (`FamilyRow::unit`) — that is how `cpu_matrix`'s int8
row shares the test with its floating-point rows. Rows of two Benchmarks in
one test are emitted each under its own `admit()`, the second reopening the
test: the integer dot product's int8 rows under `ComputeInt8DP` and its int16
rows under `ComputeInt16DP`, so each reading names its family in the file.

TU tags (`cpu_tu_registry.h`):

- **x86**: `generic` (SSE2 floor), `sse42`, `avx`, `avx2`, `avxvnni`,
  `avxvnniint8`, `avxvnniint16`, `avx512`, `avx512vnni`, `avx512bf16`,
  `avx512fp16`, `avx10bf16`, `amx`, `amxfp16`, `amxfp8`; crypto `aes`, `vaes`,
  `sha` — CRC32-C has no TU of its own here, it rides in `sse42` (the CRC32
  instruction is part of SSE4.2).
- **ARM**: `generic` (NEON floor, pinned to `apple-m1` on macOS), `fp16`,
  `fp16fml`, `dotprod`, `bf16`, `i8mm`, `fp8dot`; crypto `aes`, `sha`,
  `sha512`, `crc`; SVE `sve`, `svebf16`, `svei8mm`, `svefp8dot`; SME `sme`,
  `smef64`.
- The `aes`/`sha` tags are **shared** between the x86 and ARM branches — only
  one arch ever builds each.
- The **SVE** TUs are not built on Apple — Apple Silicon has no non-streaming
  SVE. The **SME** TUs *are* built on Apple (M4+; streaming mode is Apple's
  only scalable-vector path, runtime-gated so M1–M3 show Unsupported) as well
  as on Linux/Android.
- Both families are **disabled on Windows** behind the single
  `XPUPEAK_CPU_ENABLE_WIN_SVE` toggle (clang-cl cannot yet mangle the sizeless
  types). Windows SVE *detection* is disabled to match, so it never claims an
  ISA it can't run.
- Real cl.exe gets core tiers only (`XPUPEAK_CORE_ONLY`) on x86 and the `generic`
  TU alone on ARM64; clang-cl takes the GNU-flag path via `/clang:` and has full
  dtype parity with Linux.

**Adding a TU — four edits, one per concern:**

1. **Kernel body** — into the matching `kernels/` sub-header, `#if`-gated on the
   TU's compile-feature macro, plus a `CPU_HAS_<X>` / `CPU_MAT_<X>` define and a
   table slot in `cpu_kernels_impl.h`'s `tuTable()`.
2. **Registry** — add `XPUPEAK_TU(<tag>)` to `cpu_tu_registry.h`.
3. **CMake** — add a `xpupeak_add_isa_tu(<tag> <flags>)` call, guarded by
   `check_cxx_compiler_flag`.
4. **Dispatch** — a `#if XPUPEAK_TU_<tag>` merge in `kernels()` (bandwidth) *and*
   a push in `kernelMenu()` so the ISA shows up as its own compute test:
   `if (<predicate>) add(m.<slot>, TU(<tag>)-><slot>, "<label>", "<feature>")`,
   **not** `#if`-guarded. The predicate has to run in every build, so a build
   whose compiler could not make the TU names the feature in the skip instead
   of reporting that the CPU lacks it.

## Dims and facts (format v4)

Every reading says what it measured in the vocabulary's words
(`include/common/AGENTS.md` § `dims`), and the device carries the processor's
spec. All of it is authored where it is measured:

- **ISA dims** are authored with the label, at the `kernelMenu()` push
  (`IsaTag`). `isa` is the instruction set the kernel is written in, never the
  CPU's features: AVX-VNNI is an `avx2` kernel, AES-NI an `sse2` one, SSVE an
  `sme` one, and the "SVE2" label runs the `+sve` TU's `sve` kernel.
  `simd_bits` is the registers it works on: 128/256/512, the SVE or streaming
  vector length, a tile row for AMX (512) as for SME (its SVL), and a general
  register for the scalar floor, the u64 divide and CRC32.
- **`scope: core`** is on every single-thread reading: `emitCompute()` adds it
  to ST rows, and the latency tests, which run on one thread only, carry it on
  the `TestSpec`. All-thread readings keep the default.
- **Each test's own dims** go on its `TestSpec`, its `emit()`/`skip()` calls or
  the table its loop walks (`FamilyRow::dims`, the `Level` tables): a data type
  on every compute test (multi-type families need it; the rest carry it
  anyway), `acc: fp32` on the bf16 dot (its family accumulates in bf16), `op`
  on divide/sqrt and the bandwidth rows, `level`, `pattern` and `in_flight` on
  the memory rows, `contention` on atomics, `threads_per_core` and `bound` on
  SMT scaling, `impl` and `problem_size` on Accelerate and BNNS. A skip carries
  the dims of the reading that is missing.
- **Families**: every test opens under its own `admit()`, so the logger stamps
  its family -- `bfloat16_fma_compute` under `ComputeBF16`,
  `l1_write_bandwidth` under `CacheBandwidth`, the integer dot product's int8
  and int16 rows each under their own.

**The description** (`cpuDescribe()` in `cpu_peak.cpp`, called by both
`enumerate()` and `runAll()`, so `--list-devices` prints the clusters a run
records; include/common/AGENTS.md § What a backend describes at
`beginDevice()`): type cpu, `identity.host`, `facts.cpu`, and
`facts.vendor_name` -- CPUID's vendor, the MIDR implementer's name, Apple's.
No `software`: the CPU backend runs on no API. The memory and an x86
binary's translation are the system's (`system.memory_bytes`,
`system.translated`). Its properties are what explains a number and only
this backend knows: `Usable` (the CPUs this process may run on, where fewer
than all), `ST core` (where the cores differ) and `Measured L1d` / `L2` /
`L3` (a size the OS withheld that `probeCacheSizes()` measured -- a run's
only, since a listing does not probe).

**The facts** (`cpu_device_info_t::facts`, the device's `facts.cpu`): the
OS's and CPUID's word only, built in `detectCpuInfo()` before
`probeCacheSizes()` runs, so a measured size never reaches them.

- A cluster is one kind of core. Linux and Windows draw them from every online
  CPU (`buildClusters()`): on Arm a kind is a MIDR plus the OS's capacity and
  clock (a faster bin of one core is a cluster of its own), on x86 the PMU
  that claims the CPU (Intel's P/E), and on Windows the efficiency class; the
  caches each CPU reads tell the rest apart. Apple gives its performance
  levels already grouped. Kinds go by rank: `performance` down to
  `efficiency`, `prime` above on Arm, `low_power` below on x86.
- A cache instance is its cluster's own unless more than one kind of core, or
  every CPU, reads it; then it is the processor's.
- `features` come from the dispatch probe, in the vocabulary's order
  (`xpupeak::CpuFeature`); engines are Intel's AMX (per core, instructions),
  SME (per cluster, instructions) and Apple's AMX (per cluster, library). x86
  gets no `microarch`: its CPUID family, model and stepping are stored as they
  are, and naming them is a reader's table.
- `--verbose` logs the topology each was drawn from (`[cpu] topology:` lines:
  per CPU, or per performance level), then the clusters drawn.

## Gotchas

The per-kernel rationale lives in the kernel headers themselves — this section
carries only the rules that span files. Read the target file's comments before
changing a kernel.

- **Every compute kernel must carry a real loop-carried dependency**, or `-O3
  -ffast-math` deletes the work and reports a fabricated peak while `opsPerIter`
  still counts it. Each dtype dodges collapse differently, and the reasoning for
  each is at the kernel: affine chains need `volatile`-seeded coefficients and
  NEON needs the self-quadratic shape (`base_compute.h`); fp16/bf16 constants
  must survive narrowing, and the FMLAL `mp` and int16-dot chains need
  accumulator feedback to be nonlinear (`lowp_compute.h`); divide/sqrt must dodge
  reciprocal hoisting *and* estimate substitution, which is why the operations
  live inside a `float_control(precise)` region in `cpu_simd.h`; crypto messages
  must be state-derived or LICM hoists the schedule (`crypto_compute.h`); string
  passes need a per-pass memory barrier, since a pure function of a read-only
  buffer is otherwise hoisted wholesale (`string_compute.h`). AMX/SME/FDOT
  intrinsics are opaque and need no barrier — verify that stays true on new
  compiler majors.
  **Diagnostic**: a collapsed kernel reports a NOISY, run-to-run-varying number;
  a real one is rock-steady.
- **Reduce EVERY accumulator, not just `acc[0]`.** Otherwise `-O3` dead-codes the
  other `NACC-1` chains, leaving one latency-bound chain while the op count still
  assumes all of them ran. This lands *near* plausible peak (when
  `NACC ≈ pipes × latency`), so it does not look like a bug.
- **Codegen verification is the acceptance test for a new kernel.** `otool -tv` /
  `llvm-objdump --mattr=…`: the hot loop must be `NACC × CPU_UNROLL_K`
  back-to-back FMA/dot/tile ops with no loads, stores, conversions or vector movs. This is how
  every collapse above was caught, and the only check available for an ISA with
  no silicon to hand.
- **Race the spellings of a kernel whose rate depends on the core; never pick
  one per core.** Give the `ChainVariant` the others in `alts`: `emitCompute`
  warms up, probes every form for a quarter of the budget in each reading,
  times the fastest (the earlier on a tie) over the whole of it, and names it
  in the note — a little over (forms / 4 + 1)x the test's time. NEON SDOT is
  the example: a Cortex-X4 read half the rate its optimization guide lists
  with a loop of nothing but SDOTs, and 28 accumulators cost an M1 Pro 18%.
- **Bandwidth kernels reached through a function pointer must be timed with a
  runtime size, and must not share an induction variable with their tail.**
  Compute `nblk` once and walk a single pointer — all three (`readBufferChecksum`,
  `writeBufferFill`, `copyBufferVec`) use that form; keep it when adding another.
  A fixed-size microbenchmark never reproduces the problem, which is why it went
  unnoticed. Detail in `base_compute.h`.
- **Never use libc memset/memcpy for cache-resident bandwidth.** Apple's and
  glibc's switch to non-temporal stores above a size threshold, bypassing the
  cache under test — the first "L1 write" landed exactly at DRAM bandwidth. The
  DRAM STREAM copy keeps libc memcpy on purpose.
- **Size DRAM working sets off the SUM of every cache level, and first-touch
  them in parallel.** Not "the LLC": that name fails twice over. On
  multi-CCX/CCD AMD `cpu0`'s L3 is one slice, and on a chip whose last level
  *is* the L2 (Apple Silicon, Snapdragon X, most phone SoCs) there is no L3 to
  size off at all — a Snapdragon X Elite has 36 MB of aggregate L2 and reports
  none. `l1dTotalBytes + l2TotalBytes + l3Total` at the classic STREAM 4x
  margin covers both; `pickStreamFloats` (`bandwidth.cpp`) and the DRAM
  pointer-chase (`latency.cpp`) both use it. A level without a size makes
  that sum a floor, so the STREAM arrays then take the cap instead (the
  pointer-chase's 256 MB floor already clears any phone's caches).
  Single-threaded init puts every
  page on one NUMA node and collapses the number.
- **An MT cache row sizes each thread for the core it is pinned to**: half its
  share of the instance that core reads (the instance over the workers reading
  it, an SMT sibling included), and never below twice its share of the level
  under it. One size for every thread cannot fit a chip whose cores differ —
  sized for the fastest core a little core's L1/L2 overflows, sized for the
  little one a big core's "L2" slice sits in its L1 — and dividing a
  *per-instance* size by every thread shrinks the slice by the instance count
  twice over (on a 4-CCX Threadripper "L3 MT" read 1758 GB/s against "L2 MT"
  at 1744: two levels reporting the same bandwidth is the tell). Unpinned
  (macOS) or without per-core sizes, the uniform split of the AGGREGATE
  stands, with `mtFloor` as its backstop; whether a level is shared is then a
  question for the topology (`l2Total < l2PerInstance × cores`), not the
  vendor string — Qualcomm's Oryon and Intel's E-core modules share an L2 as
  Apple's clusters do. `mtSlices` in `bandwidth.cpp`.
- **No L3 is a real answer — never fabricate one.** `detectCpuInfo` leaves
  `l3CacheBytes` at 0 when the OS reports no L3, and the L3 cache-bandwidth and
  latency rows skip as Unsupported rather than measure a made-up working set
  that still fits in L2. An invented 8 MB there put an "L3" in the device
  header of every Apple part, reported an L3 *faster* than the L2 next to it,
  and undersized the STREAM arrays. Apple additionally needs its L2 total
  summed over `hw.perflevel*.cpusperl2` — one sysctl reports one cluster.
  "No L3" is concluded only after every CPU's sysfs and the device tree have
  none, and never from a listing with nothing past the L1d, which is one the
  OS cut short; an L3 listed without a size (`l3Unsized`) is measured.
- **A cache size the OS never gave is measured, never assumed.** arm64
  kernels list cache levels without a `size` file when their device tree
  carries none — Android does, and the emulator reproduces it; a tree with
  no cache nodes leaves an L1d alone (CMF Phone 1). `probeCacheSizes()`
  measures the sizes of the levels listed, marks them `measured` (the header
  says so), and matches its steps only to listed levels: a level the OS does
  not list is not made up. A size it cannot measure stays 0 (`l1dUnsized` /
  `l2Unsized` / `l3Unsized` say it was listed), the header omits the level,
  and every cache-bandwidth, L1-write and latency row for it skips as
  Unsupported with `cacheSizeGap()`'s reason: a level runs only when its own
  size and every smaller one's are known, since its working set must also
  clear the cache beneath. A fallback size once stood in, and measured a
  working set sized for a cache that was not the phone's.
- **Single-thread rows run on the fastest core, not on cpu0.** `info.cores`
  lists the CPUs the process may run on (its affinity: an Android cpuset,
  taskset, a container) fastest first, ties to the lowest id so a homogeneous
  machine keeps cpu0; the pool pins worker i to `cores[i]`, and every
  single-thread row — compute, cache, latency, branch, store-forward, atomics —
  runs on worker 0. The header's Clock and per-core cache sizes are that
  core's, with an `ST core` line where the cores differ. On Android cpu0 is a
  little core: pinned there, a Galaxy S24's ST rows measure an A520 (fp32 31
  GFLOPS against the X4's ~100). Windows uses processor group 0, like the
  pinning, and keeps the plain order on a machine with several groups.
- **macOS has no hard thread affinity.** Its scheduler gives a lone busy
  thread a P-core (fp32 ST reads a P-core's rate run after run), which is why
  the per-core sizes are perf level 0's. Pinning is real on Linux/Windows. No
  affinity is also why SMT scaling reports Unsupported on macOS — it needs
  one-thread-per-physical-core placement.
- **MSVC does not define the GCC/Clang ISA macros**, and its architecture macros
  are its own (`_M_X64`, `_M_ARM64` — never `__aarch64__` or `__SSE*`). A new
  `cpu_simd.h` branch without an MSVC alias silently degrades to scalar; a bare
  `_MSC_VER` alias instead selects x86 types on Windows ARM64. Gate on the
  architecture macro, and note that clang-cl defines `_MSC_VER` too but enforces
  target features, so it must enter intrinsic branches via the GNU macros only.
- **The NEON kernels are AArch64-only** (fused FMA, horizontal reduce and fp16
  store have no ARMv7 equivalent), so armeabi-v7a uses the scalar `generic` TU.
- **x86 binaries translated on ARM64** (Windows Prism, Apple Rosetta 2, Linux
  qemu-user) run every x86 row, and the device header gains an `Emulation`
  property (`CpuFeatures::emulatedX86OnArm`). No row is suppressed: a wider
  guest row reading above the native NEON row means the native kernel is
  latency-bound, not that the guest row is inflated -- that is how the
  divide/sqrt `DIV_NACC` shortfall on AArch64 was found.

## Reference points

Numbers to sanity-check a change against; anything far off is a bug, not a win.

- **M1 Pro**: fp32 ~796 GFLOPS MT (~90% of theoretical), fp64 ~388, mixed
  precision (FMLAL) ~98 ST / ~760 MT — the fp32 rate, as on the Cortex-X4,
  whose guide lists FMLAL beside FMLA; well below it means uncounted work in
  the chain. L1 read
  47.6 B/cycle (99% of the 3×16B load-port ceiling), L1 write ST ~95 GB/s
  (~93% of the 2×16B store bound), AES ~14.6 GB/s ST, SHA-256 ~3.1, SHA-512
  ~2.1, CRC32-C ~25.5 (= exactly 1 `crc32cx`/cycle), string scan 85 GB/s ST,
  UTF-8 validate 12, Accelerate sgemm 1.8–2.5 TFLOPS (wide turbo variance —
  don't chase a single number), dgemm ~0.6, BNNS fp16 ~2.0.
- **Store-forward** splits into three groups, which is what makes the row worth
  keeping: AMD/Apple ~1 cycle, Neoverse ~6, Intel ~7.5. See `microarch.cpp` for
  why ~1 cycle is *not* proof of memory renaming.
- **`NACC` must hide the FMA latency** (`min(pipes, NACC/latency)`), so it needs
  to be ≥ `pipes × latency`. NACC=16 left M1 Pro fp32 at ~62% of peak. Re-sweep
  when validating on a new x86 host or on real SVE silicon.
- Expect write MT to scale far worse than read MT on Apple (~3–4× vs ~8× on
  an M1 Pro): the store path has a shared ceiling, reproduced outside XpuPeak.
- **DRAM `read` above the memory's rated peak is always a sizing bug**, never a
  win — the arrays are partly cache-resident. `--verbose` prints the array size
  and the total cache it has to clear. `copy`/`triad` landing well *below*
  `read` is not the mirror-image bug: they count only the bytes asked for while
  most CPUs also fetch each line before overwriting it, so ~1.5x of copy's
  traffic and ~1.33x of triad's goes uncounted. Apple is the outlier that makes
  `copy` come out *above* `read` (M1 Pro: read ~119, copy ~158, triad ~132).
- The STREAM triad row **is** vectorised on both arm64 and x86 — do not
  re-investigate that. It reads below copy everywhere, but collapses
  specifically on Windows (triad/copy 0.32–0.38 vs 0.60–0.92
  elsewhere), which tracks page-size/TLB pressure over three concurrent 256 MB
  streams, not codegen.

## Metrics

Compute and cache-bandwidth tests emit an `ST` (one thread, pinned to the
fastest core) and an `MT` (one thread per usable logical core) variant —
labelled `ST`/`MT` rather than literal thread counts, so results compare across
machines with different core counts. `MT` is what the cores do together: the
threads claim work about a millisecond of their own at a time from a shared
counter, so a fast core does more of it, and the clock stops when the counter
runs dry (`runWorkload`). An equal share per thread would read the slowest
core times the thread count, and let one thread the OS holds up drag down the
whole row. DRAM bandwidth emits `read`/`copy`/`triad`; memory latency is `ST`
only.

Crypto and string tests report B/s with unit `bps` **and the category passed
explicitly** in the `TestSpec` — `categoryFromUnit("bps")` would otherwise file
them under Bandwidth. The divide/sqrt rows are flops counting one op per lane
(far below the FMA rows by design). Atomics, branch-mispredict and
store-forward report seconds per op — cost probes, not throughput peaks.

Two tests were considered and deliberately dropped: **core-to-core latency**
(macOS has no hard pinning, so pair attribution is unreliable; the contended
atomics row covers fabric serialization instead) and **taken-branch throughput**
(needs a JIT'd jump chain; portable C++ only measures loop overhead). A
carry-less-multiply (PMULL/PCLMUL) crypto row was removed because its "GB/s of
multiplied operands" was a made-up convention that dwarfed the real bandwidth
rows — if it returns, frame it as GHASH GB/s or Gops.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate file, the `runAll()`
  dispatch (an `admit()` gate), the `CpuPeak` interface (`include/cpu/cpu_peak.h`), `CMakeLists.txt`,
  and this file. A measurement no other backend makes also needs a `Benchmark`
  enum value + `categoryOf()` entry in `include/common/benchmark_enums.h` and
  a flag row in `src/common/options.cpp`, named for what it measures (never
  `--cpu-…`: the backend flag already says where).
- If you add a new ISA capability gate → set it in `cpu_device.cpp::detectIsa()`
  and document it under `cpu_device_info_t`.
- If you validate a codegen-only path on real silicon → move it out of the
  Validation status table.
- If you add a menu push → give it an `IsaTag` (label, `isa`, width); a test
  or a reading → author its dims, and `scope: core` where one thread ran it.
- If the probe gains a feature bit → append its word to `xpupeak::CpuFeature`
  (`include/common/vocabulary.h`, `src/common/vocabulary.cpp` and the spec's
  table, in a commit of its own) and to `commonFacts()`'s list.
