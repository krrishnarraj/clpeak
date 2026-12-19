# src/cpu — Native CPU Backend Implementation

`CpuPeak`: a plain-C++ / `std::thread` backend that benchmarks the host CPU.
No external dependencies (only a threading library). Built as the `peak_cpu`
static library at `-O3` (`/O2` on MSVC). The compute/read kernels are compiled
once **per feature TU** (each with its own `-m`/`-arch` flags, and with
`-ffast-math` / `/fp:fast` so they reach CPU peak -- only the TUs, never the
rest of the library, whose `std::isfinite()` checks it would fold away) and
selected at runtime — see the ISA strategy below.

The CPU is modelled as a single device (index 0). The GPU mental model maps
across: SIMD lane ↔ work-item, thread/core ↔ work-group, cache hierarchy ↔
local memory, DRAM ↔ global memory.

## Quick Lookups

- Main class / orchestrator / `runAll()` / `runWorkload()`? → `cpu_peak.cpp`
- Which CPUs the pool may use, which is fastest, and the cache sizes the rows size by? → `cpu_device.cpp`
- The CPU's name, topology and facts in the file (clusters, caches, CPUID / MIDR, features, engines)? → the host's, `src/common/host_cpu.cpp` (`probeHostCpu()`), see *Dims and facts* below
- Feature detection (CPUID / HWCAP)? → `src/common/cpu_features.cpp`
- A cache size the OS lists a level without? → measured by `cache_probe.cpp` (`probeCacheSizes`, run by `runAll()` once the pool is pinned)
- Pinned barrier thread pool? → `thread_pool.cpp`
- SIMD abstraction (per-ISA vector wrappers, `NACC`, unroll macros)? → `cpu_simd.h`
- Run-all-ISA-variants list / per-ISA labels? → `cpu_dispatch.cpp` (`kernelMenu()`)
- Shared 1T/NT compute runner, per-ISA emit (`emitVariants`) and merged families (`emitFamily`)? → `compute_common.h`
- FP compute (fp32/fp64/fp16/bf16/mixed/fp8 dot, divide/sqrt)? → `compute_float.cpp`
- INT compute (int32, int16/int8 lanes, int8 dot, int16 dot, u64 divide)? → `compute_int.cpp`
- CPU matrix engine (AMX / SMMLA / BFMMLA / SME)? → `cpu_matrix.cpp`
- Apple Accelerate GEMM / BNNS matmul (AMX/SME via library)? → `apple_blas.cpp`
- Crypto throughput (AES / SHA-256 / SHA-512 / CRC32-C)? → `crypto.cpp`
- DRAM / cache bandwidth? → `bandwidth.cpp`
- Memory (pointer-chase) latency / MLP / TLB page-walk? → `latency.cpp`
- Atomics / branch-mispredict / store-to-load forwarding / SMT scaling? → `microarch.cpp`
- **Kernel bodies**? → the `kernels/` sub-headers (see Key Files)
- **The list of feature TUs** (single source of truth)? → `cpu_tu_registry.h`

## Key Files

| File | Purpose |
|------|---------|
| `cpu_peak.h` | The backend's declarations: `CpuPeak`, `CpuThreadPool`, `cpu_device_info_t` with its cores and cache instances, `detectCpuInfo()`, `probeCacheSizes()`, `cacheSizeGap()`. The public entry header, `include/cpu/cpu_backend.h`, declares only `cpuBackend()` |
| `cpu_peak.cpp` | `CpuPeak`: ctor, `applyOptions`, `runAll` (category-ordered dispatch), `cpuDescribe()` (the device, for the listing and the run), `runWorkload` (ST: warmup → probe → `pickIters` timed batch; MT: warmup → deadline settle that doubles as the probe → work claimed from a shared counter, timed until it runs dry; returns a rate), `enumerate`; `cpuBackend()`, the registry's entry |
| `cpu_device.cpp` | `detectCpuInfo()` — the host's CPU (`probeHostCpu()`, `include/common/host_cpu.h`: name, core counts, topology, facts) and what the rows need beyond it: ISA flags, `info.cores`, the CPUs this process may use ranked fastest first, the ST core with its per-instance cache sizes and clock, and every cache instance for the aggregates. Also `cacheSizeGap()` |
| `cache_probe.cpp` | `probeCacheSizes()` — the sizes of cache levels the OS lists without one, from where a dependent-load walk slows down (two walks, the faster kept; timed against a 4 KB walk for the clock), one core of each rank, matched in order to the listed levels, a private L2 checked against a neighbour streaming beside it; `cache_probe.h` has the walker and the step finder on their own |
| `thread_pool.cpp` | `CpuThreadPool`: persistent workers parked on a CV, `run(n, body)` barrier dispatch, pinning worker i to the i-th id it is given (the main pool: `info.cores`, fastest first), re-applied at every job |
| `cpu_simd.h` | Per-ISA `f32v`/`f64v`/`i32v` wrappers (AVX-512 / AVX2+FMA / AVX / SSE2 / NEON / scalar), selected by the *build flags of the TU they compile in*, plus the per-ISA accumulator counts (`*_NACC`), `CPU_UNROLL_*`, and the `float_control(precise)` divide/sqrt ops |
| `cpu_kernels.h` | Dispatch API: `CpuKernelTable`, `isaName()`, `kernels()` (widest variant per kernel — bandwidth only) and `kernelMenu()` (**every** supported ISA variant + its canonical label — the compute tests — one `MenuSlot` per kernel, which also lists the `MissingKernel`s whose feature the CPU has but this binary cannot run). A `ChainVariant` can carry other spellings of its work (`alts`), which `emitCompute()` races. An `IsaVariant` carries its label's dims beside it (`isaDim`, `simdBits`) |
| `cpu_kernels_impl.h` | Per-TU aggregator: includes the `kernels/` sub-headers and emits this TU's `tuTable()` from whatever its build flags enabled |
| `kernels/base_compute.h` | fp32 / fp64 / int32 FMA chains (plus `fp32lat`, the one-accumulator fp32 chain only the SMT test runs), the int16/int8 lane multiply-adds (x86 PMULLW+PADDW for int16 only; NEON MLA for both, in a neighbour-squaring chain clang cannot factor), fp divide/sqrt, the scalar u64 integer divide, and the streaming read + vector write/copy kernels. Present in every TU |
| `kernels/crypto_compute.h` | AES-128, SHA-256, SHA-512, CRC32-C. `opsPerIter` counts BYTES so `emitCompute()` lands in GB/s. SHA-512 is ARM-only: x86 SHA512 is *detected* (for the processor's features) but has no kernel, so x86 runs no `sha512` test |
| `kernels/lowp_compute.h` | fp16 FMA, bf16 dot, mixed-precision FMLAL, int8 dot (NEON SDOT in four raced spellings), int16 dot, NEON fp8 dot, AVX10.2 bf16 vector FMA; and, outside the `XPUPEAK_CORE_ONLY` guard, the x86 int8/int16 dots as the core-instruction sequences VNNI replaced (PMADDUBSW + PMADDWD + PADDD, PMADDWD + PADDD), which the tier TUs push as their own ISA rows |
| `kernels/matrix_compute.h` | x86 AMX (int8/bf16/fp16/fp8, sharing `amxConfig16x64()`) + ARM NEON SMMLA/BFMMLA |
| `kernels/sve_compute.h` | SVE/SVE2 compute (incl. the int16/int8 lane MADs and the int8 and int16 SDOT dots), bf16/i8mm matrix and fp8 dot. Gated on `__ARM_FEATURE_SVE && !__ARM_FEATURE_SME`; owns the one `#include <arm_sve.h>` |
| `kernels/sme_compute.h` | SME ZA outer products (fp32/fp64/bf16/fp16/int8, and int16 two ways: FEAT_SME_I16I64's into int64 tiles, SME2's 2-way into int32 tiles) + streaming-SVE vector chains (fp32/fp64/int16/int8 MAD, int8/int16 SDOT). Gated on `__ARM_FEATURE_SME`; owns the one `#include <arm_sme.h>`; the optional-feature kernels build in their own TUs (`smef64`, `smei16`, `sme2`) |
| `cpu_tu_registry.h` | `XPUPEAK_TU_REGISTRY(X)` X-macro: the single list of feature-TU tags, driving the accessor declarations in `cpu_dispatch.cpp` |
| `cpu_kernels_tu.cpp` | Thin TU (`#include cpu_kernels_impl.h` + export `xpupeak_table_<tag>()`), compiled once per ISA by `CMakeLists.txt` |
| `cpu_dispatch.cpp` | Runtime dispatch by `cpuFeatures()` (`include/common/cpu_features.h`): the `kernels()` merge, and `kernelMenu()` with its canonical per-slot ISA labels -- each push names its ISA as an `IsaTag`, label plus `isa` and `simd_bits` -- reaching each TU through `TU(tag)` (an empty table when CMake didn't build it) |
| `compute_common.h` | `cpuReadingId()` — a reading's id, spelled by `readingId()` (see *Metrics*); `emitCompute()` — runs a chain `ST` and `MT`, emits both, racing a variant's spellings in each reading when it has several and naming the winner in the note; `emitVariants()` — every ISA variant of one `kernelMenu()` slot as its own test, told apart by `variant`; `emitFamily()` — several slots as one test per ISA; `unsupportedReason()` — a skip blames the CPU only when the CPU lacks the feature, else names the build, OS or XpuPeak gap. The `ST`/`MT` reading notes are authored ONCE here — never repeat them at a call site. `emitVariants` also sets the shape (homogeneous: the MT reading is the chip's real peak for that kernel), so call sites do not. The runners author the dims every compute test shares: the ISA's on each test (`setIsaDims`), `scope: core` on each ST reading, `form` on a race's winner; a family row adds its own (`FamilyRow::dims`), and `withDims()` puts a test's on its spec |
| `compute_float.cpp` | `runComputeSP/DP/HP/BF16/MP/FP8DP/DivSqrt` (fp8 dot is arm64-only) |
| `compute_int.cpp` | `runComputeInt32`, `runComputeInt16`/`Int8` (the same multiply-add on 16- and 8-bit lanes, under the GPUs' `integer-compute-short` / `-char` families so their readings meet; no int8 test on x86, which has no byte multiply, so `runAll()` does not open one there), `runComputeInt8DP`/`Int16DP` (int16 on x86 and Arm; Arm's is SVE SDOT into int64, so a NEON-only core holds a skip) + `runComputeIntDiv` (scalar u64, single un-suffixed test) |
| `crypto.cpp` | `runCryptoAes/Sha256/Sha512/Crc32c` (sha512 is Arm-only) — `Category::Crypto` in GB/s, own `--crypto` flag |
| `cpu_matrix.cpp` | `runCpuMatrix` — AMX / SMMLA / BFMMLA / SME under `Benchmark::MatrixCompute` (`--matrix-compute`) |
| `apple_blas.cpp` | `runAppleBlas` (`--gemm`, Apple-only) — Accelerate `cblas_?gemm` over a size sweep, `BNNSMatMul` fp16/bf16, BNNS's fully connected layer for int8 (int32 sums, in ops), and BNNSGraph fp16 (macOS 15 / iOS 18), whose model is MIL text written to a temporary file. Each row's answer is checked (*Apple's libraries' answers*). **Library calls, not feature TUs**, and the only sanctioned route to Apple's AMX on M1–M3 (where the `matrix_*` ISA rows are correctly Unsupported). Single rows, no ST/MT split: Accelerate threads internally, and the int8 layer, which does not, is driven from the pool |
| `bandwidth.cpp` | `runDramBandwidth` (STREAM read/copy/triad) + `runCacheBandwidth` (one `cache-bandwidth` test: per-level read, ST+MT, and the L1 write/copy rows that expose the store-port width, each reading naming its `op` and `level` (`read L2 MT`, `write L1 ST`); `mtSlices` sizes each MT thread for its own core) |
| `latency.cpp` | `runMemoryLatency` — random pointer-chase per cache level, plus the `DRAM linear`, MLP (`DRAM x8`/`x32`) and TLB-miss (`page_stride`) rows |
| `microarch.cpp` | `runAtomics`, `runBranchPenalty`, `runStoreForward` (seconds-per-op cost probes) and `runSmtScaling` (flops at 1 thread/core vs all logical threads on the one-accumulator `fp32lat` chain, found through the widest fp32 chain's ISA label; the full chain is not run, since its all-thread reading is the fp32 test's MT and SMT adds nothing to it) |

## Build

- On by default (`XPUPEAK_ENABLE_CPU`); the one backend with no external
  dependency. Optimization flags are scoped to `peak_cpu` only.
- **The ISA feature TUs never take part in LTO**: `xpupeak_add_isa_tu` appends
  `XPUPEAK_CPU_NO_LTO` (`-fno-lto` / `/GL-`); why is beside it in
  `CMakeLists.txt`. The GCC CI job (`.github/workflows/linux-gcc.yml`) builds
  with `-flto=auto` to keep this covered.
- **Build with clang, not GCC.** The `NACC` counts assume a compiler that
  schedules that many independent FMA chains; the root `CMakeLists.txt`
  prefers clang (and clang-cl over cl.exe) and says why. Don't reintroduce
  per-compiler `NACC` constants — fix the toolchain instead.

## ISA strategy — per-TU build + runtime dispatch

One **portable** build mode, no `-march=native`: every ISA is covered by a
feature TU plus runtime dispatch, so one binary is safe on any CPU and still
uses the best ISA the *running* CPU has. `cpu_kernels_tu.cpp` is compiled once
per feature TU with that TU's flags; the non-kernel code stays at the safe
baseline. `cpu_dispatch.cpp` reads the CPU's features and enters a TU only when *every*
feature it was compiled with is present. The tags are in `cpu_tu_registry.h`;
each TU's flags and platform gating, with the reasons, are in `CMakeLists.txt`.
In short:

- The `aes`/`sha` tags are shared between the x86 and ARM branches (only one
  arch builds each); x86 CRC32-C rides in `sse42`.
- The **SVE** TUs are not built on Apple (no non-streaming SVE). The **SME**
  TUs are, runtime-gated, so M1–M3 show Unsupported.
- Both are off on Windows behind `XPUPEAK_CPU_ENABLE_WIN_SVE`, and Windows SVE
  *detection* is off to match: a TU a platform does not build is never
  detected there, so the probe never claims an ISA it can't run.
- Real cl.exe gets core tiers only (`XPUPEAK_CORE_ONLY`) on x86 and the
  `generic` TU alone on ARM64; clang-cl takes the GNU-flag path via `/clang:`
  and has full dtype parity with Linux.

**Compute tests run EVERY supported ISA variant, not just the best.** The
compute methods iterate `kernelMenu()` and emit one test per ISA so users can
compare instruction sets, the ISA in `TestSpec::variant`
(`include/common/AGENTS.md` § `variant`). Bandwidth uses the single best kernel
via `kernels()`, and the device-header `ISA:` property is the widest active ISA
(`isaName()`).

**Families share a test.** `emitFamily()` runs several related kernels as one
test per ISA — the matrix engine's data types, the divider's four
operations. It groups by ISA because the ISA is what
makes two readings incomparable (bf16 on AMX vs on SME is different hardware;
bf16 vs fp16 on one AMX is not), and a row this host cannot run still appears
as a skip, so the reader sees which formats the engine lacks. A row in another
unit carries it (`FamilyRow::unit`), as `matrix-compute`'s integer rows do. The
int8 and int16 dot products are a test each, as each family's `admit()`
(`ComputeInt8DP`, `ComputeInt16DP`) opens it.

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
  on every compute test, `acc: fp32` on the bf16 dot (its family accumulates in
  bf16) and `acc: int64` on Arm's int16 dot (SVE's SDOT widens to 64 bits, the
  family's usual is int32) as on `matrix-compute`'s I16I64 int16 row (its
  SME2 twin accumulates in int32, the default), `op` on divide/sqrt and the bandwidth rows, `level`, `pattern` and
  `in_flight` on the memory rows, `contention` on atomics, `threads_per_core`
  and `bound` on SMT scaling, `impl` and `problem_size` on Accelerate and BNNS.
  A skip carries the dims of the reading that is missing.

**The description** (`cpuDescribe()` in `cpu_peak.cpp`, called by both
`enumerate()` and `runAll()`, so `--list-devices` prints the clusters a run
records): type cpu, `identity.host`, `facts.cpu`, and `facts.vendor_name` --
CPUID's vendor, the MIDR implementer's name, Apple's. No `software`: the CPU
backend runs on no API. The memory and an x86 binary's translation on ARM64
are the system's (`system.memory_bytes`, `system.translated`). Its properties
are what explains a number and only this backend knows: `Usable` (the CPUs
this process may run on, where fewer than all), `ST core` (where the cores
differ) and `Measured L1d` / `L2` / `L3` (a size the OS withheld that
`probeCacheSizes()` measured -- a run's only, since a listing does not probe).

**The facts** (`cpu_device_info_t::facts`, the device's `facts.cpu`) are the
host's, built in `src/common/host_cpu.cpp`, and the ones the linker writes on
`cpu0` in every run, this backend's or not: the OS's and CPUID's word only, so
a size `probeCacheSizes()` measured never reaches them.

- A cluster is one kind of core (`buildClusters()` on Linux and Windows, from
  every online CPU; Apple's performance levels as the OS groups them). Kinds go
  by rank: `performance` down to `efficiency`, `prime` above on Arm,
  `low_power` below on x86.
- A cache instance is its cluster's own unless more than one kind of core, or
  every CPU, reads it; then it is the processor's.
- `features` come from `cpuFeatures()`, in the vocabulary's order
  (`xpupeak::CpuFeature`); engines are Intel's AMX (per core, instructions),
  SME (per cluster, instructions) and Apple's AMX (per cluster, library). x86
  gets no `microarch`: its CPUID family, model and stepping are stored as they
  are, and naming them is a reader's table.

## Apple's libraries' answers

The library picks the kernel, so a row's data type is checked against a
product (`include/common/arith_proof.h`). Once the sizes of a sweep have been
timed, the fastest runs once more on a probe's operands, in buffers of its own.

| row | question | if the answer says otherwise |
|---|---|---|
| `fp32`, `fp64` | were the operands held at that width | the next fastest size; none left, skipped as Unsupported. `fp32 n8192` is asked at its own size |
| `int8` | is it the exact integer sum | the same, and a probe that could not tell refuses too, so the sweep starts where one can: at 2048 |
| `fp16`, `bf16` | what were the products added up in | `acc` and the text name what it shows |

- A CPU with no arithmetic in a 16-bit type skips its rows
  (`cpuLacksArithmetic()`): BNNS takes bf16 on an M1 and multiplies it in
  another type.
- A total of 16 bits and an answer of zeros look alike to the third probe, so
  the 16-bit rows' timed answers are compared with a double-precision sum too
  (`common/answer_check.h`).

## Rules that span files

The per-kernel rationale lives in the kernel headers themselves. Read the
target file's comments before changing a kernel.

- **Every compute kernel carries a real loop-carried dependency and reduces
  EVERY accumulator**, or `-O3 -ffast-math` deletes work that `opsPerIter`
  still counts. A one-chain survivor of a skipped reduction lands *near* a
  plausible peak, so it does not look like a bug. Each kernel header says how
  its chain dodges collapse; divide/sqrt live in `cpu_simd.h`'s
  `float_control(precise)` region so fast-math cannot substitute estimates.
  A collapsed kernel reads noisy, varying run to run; a real one is steady.
- **Codegen is the acceptance test for a new kernel.** `otool -tv` /
  `llvm-objdump --mattr=…`: the hot loop must be `NACC × CPU_UNROLL_K`
  back-to-back FMA/dot/tile ops with no loads, stores, conversions or vector
  movs. It is the only check for an ISA with no silicon to hand.
- **Race the spellings of a kernel whose rate depends on the core; never pick
  one per core.** Give the `ChainVariant` the others in `alts`; `emitCompute()`
  races them in each reading and names the winner (`compute_common.h`).
- **Cache-resident bandwidth never uses libc memset/memcpy**, and bandwidth
  kernels reached through a function pointer keep one loop shape; both
  reasons are in `kernels/base_compute.h`.
- **DRAM working sets are sized off the SUM of every cache level**, never "the
  LLC", and first-touched in parallel (`pickStreamFloats` in `bandwidth.cpp`,
  the DRAM walk in `latency.cpp`). A DRAM `read` above the memory's rated peak
  is a sizing bug, never a win: `--verbose` prints the STREAM array size and
  the cache it has to clear.
- **A cache size is the OS's or measured, never assumed.** No L3 is a real
  answer (`l3CacheBytes` stays 0); a level listed without a size
  (`l1dUnsized` / `l2Unsized` / `l3Unsized`) is measured by
  `probeCacheSizes()`; a size neither gives stays 0, and every row that needs
  it skips as Unsupported with `cacheSizeGap()`'s reason. A level runs only
  when its own size and every smaller one's are known.
- **Single-thread rows run on the fastest core, not on cpu0.** `info.cores`
  lists the CPUs the process may run on, fastest first; the pool pins worker i
  to `cores[i]`, and every single-thread row runs on worker 0. The header's
  clock and per-core cache sizes are that core's.
- **macOS has no hard thread affinity.** Its scheduler gives a lone busy
  thread a P-core, so the per-core sizes there are perf level 0's; MT cache
  rows fall back to the uniform split, and SMT scaling is Unsupported.
- **MSVC defines none of the GCC/Clang ISA macros**, and its architecture
  macros are its own (`_M_X64`, `_M_ARM64`). Gate on the architecture macro,
  never a bare `_MSC_VER` (which also matches Windows ARM64); clang-cl defines
  `_MSC_VER` too but enforces target features, so it enters intrinsic
  branches via the GNU macros only. `cpu_simd.h` shows each case.

## Metrics

Compute and cache-bandwidth tests emit an `ST` (one thread, pinned to the
fastest core) and an `MT` (one thread per usable logical core) variant —
named `ST`/`MT` rather than literal thread counts, so results compare across
machines with different core counts. `MT` is what the cores do together: the
threads claim work from a shared counter, so a fast core does more of it, and
the clock stops when the counter runs dry (`runWorkload`). DRAM bandwidth emits
`read`/`copy`/`triad`; memory latency is `ST` only.

A reading's id is spelled from its dims, never typed beside them:
`cpuReadingId()` (`compute_common.h`) hands `readingId()`
(`include/common/reading_id.h`) the keys that tell a test's readings apart,
the same on every machine, and the scope at both its values. One kernel's
pair is `ST` and `MT`; divide/sqrt names `{dtype, op}` (`fp64 fdiv MT`), the
matrix engine `{dtype, acc}` (`bf16 ST`, `int16 acc_int64 ST`), the
libraries `{dtype, acc}` (`fp32`, BNNSGraph's `fp16 acc_fp16`, and
Accelerate's large-N `fp32 n8192`), cache bandwidth `{op, level}` (`read L1
ST`), memory latency `{level, pattern, in_flight}` (`DRAM x8`,
`page_stride`). A test whose kernel the host lacks holds one skip, named by
its format (`bf16`) or, with none, its family (`aes`). The
micro-architecture rows keep their words, which no dim spells
(`uncontended ST`, `predicted`, `st->ld ST`, `1T/core 1 chain`).

Crypto tests report B/s with unit `bps` and their category passed
explicitly in the `TestSpec`. The divide/sqrt rows are flops counting one op
per lane (far below the FMA rows by design). Atomics, branch-mispredict and
store-forward report seconds per op — cost probes, not throughput peaks.

Not measured, on purpose: **core-to-core latency** (macOS has no hard pinning,
so pair attribution is unreliable; the contended atomics row covers fabric
serialization instead), **taken-branch throughput** (needs a JIT'd jump chain;
portable C++ only measures loop overhead) and a **carry-less multiply**
(PMULL/PCLMUL) row, which has no honest unit short of GHASH GB/s or Gops.

## When You Change This Directory

- If you add a new benchmark → add it to the appropriate file, the `runAll()`
  dispatch (an `admit()` gate), the `CpuPeak` interface (`cpu_peak.h`), `CMakeLists.txt`,
  and this file. A measurement no other backend makes also needs a `Benchmark`
  enum value + `categoryOf()` entry in `include/common/benchmark_enums.h` and
  a flag row in `src/common/options.cpp`, named for what it measures (never
  `--cpu-…`: the backend flag already says where).
- If you add a new ISA capability gate → set it in `cpu_device.cpp::detectIsa()`
  and document it under `cpu_device_info_t`.
- If you add a menu push → give it an `IsaTag` (label, `isa`, width); a test
  or a reading → author its dims, and `scope: core` where one thread ran it,
  and spell its id from them (`cpuReadingId()`).
- If the probe gains a feature bit → append its word to `xpupeak::CpuFeature`
  (`include/common/vocabulary.h`, `src/common/vocabulary.cpp` and the spec's
  table, in a commit of its own) and to `commonFacts()`'s list
  (`src/common/host_cpu.cpp`).
