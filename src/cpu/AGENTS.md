# src/cpu — Native CPU backend

`CpuPeak`, built as `peak_cpu`: plain C++ and `std::thread`, with no
dependency.  The CPU is one device.  A SIMD lane stands for a work-item, a
thread for a work-group, a cache for local memory and DRAM for global memory.

Each instruction set's kernels are compiled in a translation unit (TU) of their
own and picked at run time, so one binary is safe on any CPU and uses what the
running one has.  There is no `-march=native`.

## Key Files

| File | Purpose |
|------|---------|
| `cpu_peak.h` | Every declaration: `CpuPeak`, `CpuThreadPool`, `cpu_device_info_t`, `cacheSizeGap()` |
| `cpu_peak.cpp` | `runAll()`, `enumerate()`, `cpuDescribe()`, and `runWorkload()`, the timing behind every one-thread and all-thread reading |
| `cpu_device.cpp` | `detectCpuInfo()`: which CPUs this process may use, fastest first, and the cache sizes the rows size by.  The name, topology and facts are `src/common/host_cpu.cpp`'s |
| `cache_probe.{h,cpp}` | `probeCacheSizes()`: the size of a cache level the OS lists without one, measured |
| `thread_pool.cpp` | The pinned worker pool |
| `compute_common.h` | The runners behind every compute test (below), and `cpuReadingId()` |
| `compute_float.cpp`, `compute_int.cpp` | The vector compute tests |
| `cpu_matrix.cpp` | `matrix-compute`: AMX, SMMLA, BFMMLA, SME |
| `apple_blas.cpp` | `gemm` through Accelerate and BNNS, the one sanctioned route to Apple's AMX |
| `bandwidth.cpp` | DRAM (`read`, `copy`, `triad`) and cache bandwidth |
| `latency.cpp` | Memory latency: each level, several loads in flight, page walks |
| `microarch.cpp` | Atomics and branch misprediction |

The kernels and how one is picked:

| File | Purpose |
|------|---------|
| `cpu_simd.h` | The vector types of each instruction set, by the TU's own flags, and how many accumulators each chain keeps (`*_NACC`) |
| `kernels/` | The kernel bodies: `base_compute.h` (in every TU), `lowp_compute.h` (16-bit, 8-bit, dots), `matrix_compute.h`, `sve_compute.h`, `sme_compute.h` |
| `cpu_kernels_impl.h`, `cpu_kernels_tu.cpp` | One TU: the kernels its flags enable, as a table |
| `cpu_tu_registry.h` | The list of TUs |
| `cmake/isa_tus.cmake` | Each TU's flags, its compiler probe, and the platforms it is left out on, with the reasons |
| `cpu_kernels.h`, `cpu_dispatch.cpp` | `kernels()`, the widest variant of each kernel, for bandwidth; `kernelMenu()`, every variant with its label, for the compute tests |

## How a compute test runs

- **Every instruction set the CPU has is a test**, told apart by its
  `variant`, so a reader can compare them.  `emitVariants()` runs one kernel's;
  `emitFamily()` runs several related kernels as one test, as the matrix
  engine's data types.  Two readings share a test when the instruction set is
  the same.
- **Each kernel is read twice**: `ST`, one thread on the fastest core, and
  `MT`, one per usable CPU.  The names hold no count, so machines compare.  In
  `MT` the threads claim work from a shared counter, so a fast core does more.
- **`emitCompute()` authors what all of them share**: the notes for `ST` and
  `MT`, the instruction set's dims, `scope: core` on an `ST` reading with the
  `cluster` it ran on, and a race's `form`.  A call site never repeats them.
- **A row of its own takes its one-core dims from `onOneCore()`**, on each
  reading after its worker finishes. A failed pin prevents further cluster
  attribution for that worker, even if the next attempt succeeds.
- **A kernel this host cannot run is a skip**, whose reason names the CPU only
  when the CPU lacks the feature, and otherwise the build, the OS or XpuPeak
  (`unsupportedReason()`).
- **`isa` is what the kernel is written in**, not what the CPU has: AVX-VNNI is
  an `avx2` kernel, streaming SVE an `sme` one.  The label, `isa` and
  `simd_bits` are given together, at the `kernelMenu()` push.

## Adding a TU

1. **The kernel** goes in its `kernels/` header, under the TU's own feature
   macro, with a `CPU_HAS_<X>` or `CPU_MAT_<X>` define and a slot in
   `tuTable()` (`cpu_kernels_impl.h`).
2. **The tag** goes in `cpu_tu_registry.h`.
3. **The build**: an `xpupeak_add_isa_tu(<tag> FLAGS <flags>)` line in
   `cmake/isa_tus.cmake`, flags in GNU spelling.  Where a compiler can accept
   the flag and still not build the kernel, a `PROBE` holds the kernel's own
   constructs.
4. **The dispatch**, in `cpu_dispatch.cpp`: a merge in `kernels()` under
   `#if XPUPEAK_TU_<tag>`, and a push in `kernelMenu()` that is not under one,
   so that a build without the TU says so in its skip.
5. **A new feature bit**: its probe in `src/common/cpu_features.cpp`, its word
   in `xpupeak::CpuFeature` (a vocabulary change of its own), and the list in
   `commonFacts()` (`src/common/host_cpu.cpp`).

A TU a platform does not build is not detected there either, so the probe never
claims what cannot run.

The `generic` TU, the floor, runs before any check, so its flags are the oldest
chip the binary installs on: Armv8.0 on iOS, an M1 on a Mac.  fp16, fp16fml and
dotprod are in a Mac's floor, and TUs of their own on every other Arm platform.

## Rules for a kernel

- **It carries a real dependency through its loop, and reduces every
  accumulator.**  Otherwise the optimiser deletes work that is still counted,
  and what is left can land near a plausible peak.  A collapsed kernel reads
  unsteadily; a real one is steady.
- **Its machine code is the test.**  With `otool -tv` or `llvm-objdump`, the hot
  loop is `NACC * CPU_UNROLL_K` back-to-back operations with no load, store,
  conversion or move.  It is the only check for an instruction set with no
  machine at hand.
- **Where the best spelling depends on the core, race them**: the others go in
  the `ChainVariant`'s `alts`.  Never pick one per core.
- **Build with clang.**  The accumulator counts assume its scheduling, and the
  root `CMakeLists.txt` prefers it.  Do not add counts per compiler.
- **Fast math is for the TUs alone**: the rest of the library tests for NaN and
  infinity.  Division and square root sit in a precise region of
  `cpu_simd.h`.
- **The TUs stay out of LTO.**  The GCC job (`.github/workflows/linux-gcc.yml`)
  builds with it on to keep that true.
- **Gate on an architecture macro, never on `_MSC_VER` alone**, which clang-cl
  and Windows on ARM define too.  cl.exe defines none of the GNU feature
  macros.
- **Cache bandwidth never uses `memset` or `memcpy`**, which bypass the cache
  at size.

## Rules for sizes and threads

- **A cache size is the OS's or measured, never assumed.**  No L3 is a real
  answer.  A size neither gives stays 0, and each row that needs it is skipped
  with `cacheSizeGap()`'s reason.
- **A DRAM working set clears the sum of every cache level**, not the last
  one, and is first touched in parallel.  A DRAM `read` above the memory's
  rated peak is a sizing bug: `--verbose` prints the size.
- **One-thread rows run on the fastest core**, which is `info.cores[0]` and not
  always cpu0.  The sizes and the clock a row uses are that core's.
- **macOS cannot pin a thread.**  Its scheduler gives a lone busy one a fast
  core; the all-thread cache rows split evenly there.

## Identity and description

By `cpuDescribe()`.  The device is the host CPU, and its facts are the host's:
the linker writes the same ones on `cpu0` whether or not this backend ran, so
only what the OS and CPUID say goes in them.  A cache size measured here is a
property, as are the CPUs this process may use and the core the `ST` rows ran
on, where those need saying.  There is no `software`.

## Ids and answers

- **An id is spelled from the dims that tell a test's readings apart**
  (`cpuReadingId()`): `ST`, `fp64 fdiv MT`, `read L1 ST`, `DRAM x8`.  The
  microarchitecture rows keep words no dim spells.
- **A test with no kernel for this host holds one skip**, named by its data
  type or its family.
- **Accelerate's and BNNS's rows are checked** by the table of
  `include/common/AGENTS.md` § What a row's data type claims.  A refused size
  hands over to the next fastest.  The int8 sweep starts at 2048, below which
  its probe cannot tell.  The 16-bit rows' timed answers are also compared
  with a double-precision sum, since that probe reads a 16-bit total and an
  answer of zeros alike.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark.
- An instruction set → *Adding a TU*.
