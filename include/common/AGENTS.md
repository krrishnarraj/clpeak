# include/common — Shared headers, and what every backend authors

The types and interfaces all backends share.  No backend's header and no SDK's
is included here.  A header's own comment is its documentation; *Files*, at the
end, says which one to open, with the source in `src/common/` behind it.

## Quick Lookups

- Adding a benchmark? → *Adding a benchmark*
- What a device's name, facts, software and properties hold? → *What a backend
  describes at `beginDevice()`*
- A test's shape, variant, dims, unit or revision? → *What a backend authors at
  `beginTest()`*
- The words a test or a row explains itself with? → *Test documentation*
- A new data type, or a row whose kernel a library or a runtime picks? → *What
  a row's data type claims*
- How a kernel has to be shaped, and why? → `kernel-rules.md`
- ONNX Runtime, Core ML or LiteRT? → `ml/AGENTS.md`, after this file
- Adding a backend, or changing the shared code itself? →
  `src/common/AGENTS.md`

## The gates a backend runs its tests under

`Peak` (`peak.h`, which has the contract of each):

- **`admit(Benchmark)` is the one gate per Benchmark per device**:
  `if (auto run = admit(Benchmark::X)) runX(...)`.  Its guard names the family
  of every test opened under it and marks the Benchmark finished for the run's
  checkpoint.  A Benchmark measured by several runners takes one guard around
  all of them.
- **`isAllowed()` only asks**, starting nothing: which kernels to build.
- **`riskyStep()`** guards work outside every Benchmark that a runtime may
  answer by ending the process, a probe as a device opens among them.
- **`isDeviceSelected()`** is asked once of every device found, and
  `return unavailable(BackendStatus::NoDevice, why)` ends a `runAll()` with
  nothing to run on.  `enumerate()` gives the listing the same two.

## Adding a benchmark

1. **The `Benchmark`** (`benchmark_enums.h`) names what is measured, never the
   backend, so reuse the value another backend has.  A new one also needs its
   row in `kFamilies` (`src/common/vocabulary.cpp`: flag, title, category,
   defaults), its help line in `src/common/options.cpp`, its row in the spec's
   family table, and the app's copies: `app/lib/src/model/vocabulary.dart`, and
   its title in `app/lib/src/ui/compare/compare_words.dart`.
2. **The runner** goes in the backend's file for its category, declared on the
   backend class.  A new `.cpp` joins the backend's `CMakeLists.txt` and the
   Key Files of its `AGENTS.md`.
3. **`runAll()` calls it** under its `admit()`, in its category's phase.
4. **Its test** says its unit, shape, axis, dims and description, and records a
   skip, with the same dims, for each reading it could not take.
5. **Its kernel** follows `kernel-rules.md`, and a work budget the host and the
   kernel both know is a constant in `kernel_constants.h`.

## What a backend describes at `beginDevice()`

One function per backend, its `*Describe()`, builds one `DeviceDescription`
(`device_info.h`, which documents each field).  Both `enumerate()` and
`runAll()`'s `beginDevice()` take it whole, so the listing, the app's catalog,
the live device card and the saved device cannot disagree.  What goes where:

| field | holds |
|---|---|
| `name`, `index` | What the API calls the hardware, and the backend's own numbering, which `--devices` takes.  Never a runtime's, a provider's or an accelerator's word.  Where the API names nothing, `npuUnitOf()` or `kindName()` (`hardware_names.h`) |
| `platform` | OpenCL's alone |
| `facts` | What the API reports of the hardware.  The processor's facts are merged from these |
| `software` | How the backend reaches it: API version, implementation, provider, accelerator, driver |
| `properties` | What only this backend has, and what explains one of its numbers.  Never a key a typed field holds, a path or an identifier |
| `identity` | What links the device to its processor (`hardware_link.h`), each identifier in the one form `uuidText()`, `luidText()`, `pciBusText()` and `registryText()` write.  Raw identifiers never leave the process |

- **A name is not unique, and nothing keys on one.**  Two devices are told
  apart by `describedAs()` (`run_compare.h`) and the index.
- **Hardware is shown once, on the processor.**  A device's own line is its
  software path.  The presenter (`device_text.h`) words every view, by
  `docs/format-v4.md` § Showing a device.

## What a backend authors at `beginTest()`

A `TestSpec` (`logger.h`, which documents each field), written where the
measurement lives.  Nothing here is collected into a table somewhere else: what
a row measured is often known only at run time.

The test's id, title and category are not authored.  They are its family's, the
Benchmark whose `admit()` is open.  Two tests of one family on one device are
told apart by their `variant`, or by a facet (the transformer block's `prefill`
and `decode` alone).

### `shape`

`Homogeneous` where the readings are variants of one measurement and the best
is the answer: vector widths, chain counts, one kernel's ST and MT.
`Heterogeneous`, the default, where each is its own: a GEMM's data types, cache
levels, h2d and d2h.  It cannot be inferred, and the same family can differ by
backend (`TestShape`, `run_document.h`).

### `variant`

The mechanism the family was reached through: the CPU's ISA, a matrix interface
(`WMMA / mma.sync`, `MFMA`, `WMMA`, `rocWMMA`, `cooperative matrix`,
`simdgroup_matrix`, `joint_matrix`), a library (`cuBLASLt`, `rocBLAS`,
`hipBLASLt`, `oneMKL`, `MPS`, `MPSGraph`, `Accelerate`, `BNNS`).  Never in the
id, which has to be the same on every machine for `--compare` to work.  A GPU's
vector families and the ML runtimes have none.  A skip names its variant too,
or it reopens the other test.

### `dims` — what a reading measured

The coordinates of `docs/format-v4.md`, in the words of `vocabulary.h`: what
all readings share on the `TestSpec`, each reading's own at `emit()` or
`skip()`.  A file that authors them starts

```cpp
using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;
```

and writes `{{Dim::Dtype, DType::Fp16}, {Dim::Acc, DType::Fp16}}`.

- **The id is spelled from the dims** (`readingId()`), never typed beside them.
- **Give every identity dim that is not at its default.**  A missing
  `acc: fp16` merges an fp16-accumulate reading into the fp32 one.  A family of
  several data types always carries `dtype`.
- **Variant dims are free** (`quant`, `width`, `chains`, `isa`, `simd_bits`,
  `impl`, `form`, `tile`, `problem_size`): they say how a number was reached,
  and the best is taken over them.
- **A dim at its default may be written**; the saved result drops it.
- **`skipAll()` records no dims**, so it is only for readings that differ in a
  variant dim alone.
- **A missing word** is appended to its list in `vocabulary.h` and
  `src/common/vocabulary.cpp`, to the spec's tables, and to
  `app/lib/src/model/vocabulary.dart` where that mirrors the list, in a commit
  of its own.

What the GPU backends' shared tests carry:

| test | on the test | per reading |
|---|---|---|
| vector compute | `dtype` | `width` |
| `bfloat16-compute` | `dtype: bf16`, `acc: fp32` | `width` |
| `int8-dot-product-compute` | `dtype: int8` | `chains`: independent chains, not vector widths |
| `matrix-compute` | | `dtype`, `acc` off its default, `tile` |
| `gemm` | `impl` | `dtype`, `acc` as the answer shows it |
| `global-memory-bandwidth` | `op: read` | `width` |
| `local-memory-bandwidth` | | `width` |
| `image-memory-bandwidth` | | `pixel_format` |
| `transfer-bandwidth` | | `direction`, `memory` |
| `kernel-launch-latency` | | `op` |

### `revision`

Every test's is 1 in 4.0.0, the default, so none sets it.  Raise it on the
`TestSpec`, with the commit saying why, when a change after a release moves the
numbers for a reason other than the hardware: a kernel fix, a counting rule, a
problem size, a new identity dim.  It rises once between two releases, however
many such changes there are.

### Units, reopening and diagnostics

- **A reading in another unit than its test's gives its own**
  (`EmitOptions::unit`), skips included.  An int8 row without one claims flops.
- **`beginTest()` on a key already recorded reopens that test** and keeps the
  first open's header; the second spec's is dropped without a word.
- **Open one scope and pass it down** where each data type runs in a block of
  its own, as the tensor-core and cooperative-matrix runners do.
- **A test's `XPUPEAK_VLOG` lines come after its `beginTest()`**, or they are
  filed under the test before.  Device-scope ones (a failed build) come before
  every test.
- **Never `fprintf(stderr)` or `NSLog` a diagnostic.**  `diagnostics.h` has the
  levels; on a phone only the log reaches anyone.

## Test documentation

A test's `description` says what it measures, at `beginTest()`.  A reading's
says what this row is, at its `emit()` or `skip()`.  The app shows them behind
an info glyph, the CLI under `--describe`.  `src/cpu/latency.cpp` is the worked
example of both.

- **Two sentences each** (three at most for a test), counting what is appended
  at run time: the best size, the race's winner, the kernel that ran.  Why the
  method is shaped so belongs in a comment beside the code.
- **Terse and technical.**  Name formats as the labels do and do not gloss
  them.  No "higher is better", nothing the axis already says, and a row never
  repeats its test.
- **Say "the device" and "the host"**, not "the GPU" and "the CPU".  OpenCL,
  Vulkan and oneAPI list CPU devices too, so a claim that holds only for GPUs
  stays out of their text.
- **A counting convention a reader could not guess is said here**, such as a
  sparse row's dense-equivalent work.
- **A shared runner forwards the strings on every path, skips included.**  They
  ride on its descriptor, its entry table or a parameter.
- **A phrase several readings share is one helper per backend**
  (`vkWidthNote()`), never a table across backends: the same id means different
  things in different tests.
- `emit()`'s third argument is a `const char *`: pass `.c_str()`.

## What a row's data type claims

A kernel of XpuPeak's own is named for the type it is written in.  Where a
vendor library or an ML runtime picks the kernel, the type is a claim, and the
row is published by what its answer shows.  `arith_proof.h` has the probes, the
verdicts, the words and why each is built as it is.  `docs/format-v4.md` § Data
types is what a reader is told.

| row | probe | if the answer says otherwise | if it could not be asked |
|---|---|---|---|
| library, `int8` and `int4` | `ExactSumProbe` | the next fastest algorithm, form or size, where there are several; none left, `Unsupported` | `Unsupported` |
| library, `fp32`, `fp64`, `tf32` | `OperandWidthProbe` | the same | published |
| `fp16`, `bf16`; a library's fp8 and block-scaled fp4 | `AbsorbProbe` | `acc` is the type the total was kept in | published with the `acc` asked for; its text says the total is not established |
| ML runtime, quantized on both sides | `CancelProbe` | the form leaves its race; none left, `Unsupported` | the same |
| ML runtime, `fp32` | the answer check (`ml/AGENTS.md`) | `precision: reduced` | published |

- **Ask the form that is timed**, at the row's own size.  A probe that borrows
  the timed buffers puts their fill back.
- **An integer row takes its reason from `unprovenReason()`**, which refuses an
  unknown verdict too; a float row from `refutedReason()`, which does not.
- **fp16 and bf16 are skipped on a host CPU without that arithmetic**
  (`cpuLacksArithmetic()`), and where a runtime's profile says the multiply ran
  wider (`ranWiderReason()`).
- **A verdict has no threshold**, and nothing stands in for one: not a kernel's
  name, a speed ratio or a list of chips.
- **Text claims the operands and the total** (`totalClause()`), never an
  instruction, a unit or an accumulator the check did not show.
- **A composite no probe fits** (MPSGraph's attention) claims its operands
  alone.
- **An integer kernel that saturates 16-bit pair sums** is exact on 7-bit
  values, and that is integer arithmetic: its row stays and says so.

## Files

The source is in `src/common/` under the header's name, unless the row names
another or says there is none.

### What a backend reaches for

| Header | For |
|------|---------|
| `peak.h` | The `Peak` base class every backend implements, and its gates |
| `logger.h` | The scopes a backend records through, `TestSpec` and `EmitOptions`, and the one `LogEvent` stream behind them |
| `common.h` | The umbrella `peak.h` brings: OS headers, `kernel_constants.h`, `calibration.h`, `host_resources.h`, `diagnostics.h`, `run_cancel.h`.  Shared code includes the header it needs instead |
| `benchmark_enums.h` | `Benchmark`, `Backend` (the one order), `Category`, `DeviceType`.  Source: `vocabulary.cpp` |
| `vocabulary.h` | The format's words: data types, dims, families, vendors, kinds |
| `reading_id.h` | `readingId()`, a reading's id from its dims.  No source |
| `units.h` | A unit token's symbol, quantity and direction, and the SI ladder |
| `device_info.h` | `DeviceDescription`: one device as its backend describes it.  No source |
| `hardware_facts.h` | The hardware structs a device, a processor and a listing share.  Source: `run_document.cpp` |
| `hardware_names.h` | NPU unit names, and a device's name where its API has none |
| `hardware_link.h` | The linker of devices to processors, the identifiers' written form, evidence tokens, processor ids.  Source: `hardware_link.cpp`, the linker, qualified PCI pairs and the ids it gives; `hardware_link_identity.cpp`, the identifiers and their tokens |
| `kernel_constants.h` | The budgets kernels hard-code, `targetGlobalThreads()`, `populate()` |
| `calibration.h` | Time budgets, `pickIters()`, and the per-device knobs (`benchmark_config_t::forDevice()`) |
| `host_resources.h` | `memoryBudget()`, every byte ceiling a test sizes to |
| `diagnostics.h` | `XPUPEAK_LOG` / `XPUPEAK_VLOG`, the levels, the log sink |
| `run_cancel.h` | Cooperative cancellation |
| `form_race.h` | Two or more spellings of the same work raced, the faster reported.  No source |
| `arith_proof.h` | The probes that show what arithmetic an answer came from.  No source |
| `gemm_proof.h` | The answer check and the problem size the vendor GEMM tests share |
| `float_formats.h` | fp16, bf16 and fp8 to and from fp32, bit for bit.  No source |
| `ml/` | What the ONNX Runtime, Core ML and LiteRT backends share: `ml/AGENTS.md` |
| `dynlib.h` | Vendor libraries loaded at run time, never closed |
| `runtime_library.h` | The library a person can choose for ONNX Runtime, LiteRT and WebGPU, fixed by the first that loads |
| `console_mute.h` | A vendor runtime's console output silenced, or captured onto the log |
| `coreml_cache.h` | Core ML's compile cache, which never evicts, purged.  Source: `coreml_cache.mm`, a stub elsewhere |
| `host_cpu.h` | The one probe of the host CPU: name, facts, topology |
| `cpu_features.h` | The running CPU's instruction-set features |
| `system_read.h` | How the probes ask the machine: a file, sysctl, the registry, CPUID, the firmware's SMBIOS table |
| `text.h` | What several files do to a piece of text: trim, join, count, pad, hex |
| `host_gpus.h` | The GPUs the OS lists, and which one this process uses |
| `host_memory.h` | `system.memory`: the kind of DRAM, its rate, modules and channels |
| `nvml.h` | What only NVIDIA's management library says: driver version, PCI ids, power limits |
| `backend_registry.h` | `BackendEntry`, `backendEntry<P>()` and the one list of backends.  Source: `src/registry/backend_registry.cpp` |
| `json_writer.h` | `JsonWriter`, the one JSON emitter.  Source: `json.cpp` |

### What a run and its views are made of

| Header | For |
|------|---------|
| `run_host.h` | `runBenchmarks()`, the one run the CLI and the app both drive |
| `run_workers.h` | One process per backend on desktop: the argv, the frames, both sides.  Source: `run_workers.cpp`, the supervisor; `run_workers_worker.cpp`, the worker; `run_workers_wire.cpp`, what the two send; `run_workers_posix.cpp` and `run_workers_win.cpp`, the process on each system |
| `run_document.h` | The result tree, and its one JSON writer and reader.  Source: `run_document.cpp`, the tree; `run_document_writer.cpp`; `run_document_reader.cpp` |
| `run_log.h` | The run's diagnostic stream and its `<output>.log` sidecar |
| `run_checkpoint.h` | `<output>.partial.json`: what a run has finished |
| `run_resume.h` | `--resume`: continuing a run from its checkpoint |
| `options.h` | `CliOptions`, the parsers, `programName()`.  The source has the backend table and `--help` |
| `inventory.h` | A listing: linked, printed (`--list-devices`), and as the app's catalog |
| `device_text.h` | The words every view of a processor or a device uses |
| `logger_text.h` | The CLI's text channel, `--summary` and `--compare`'s reports |
| `measures.h` | Measure keys, the best of each, the headline catalog |
| `run_compare.h` | Two runs side by side |
| `model_key.h` | System, package and processor matching keys |
| `host_info.h` | The document's `system` and `conditions`, never the owner's.  Also `host_info_apple.mm` |
| `path_scrub.h` | Paths without the person in them |
| `json.h` | The JSON parser |
| `keep_awake.h` | The machine held out of idle sleep |
| `screen_hold.h` | A run that waits while the app is off screen or paused |
| `thermal.h` | A run that waits while a phone is too hot.  Also `thermal_ios.mm` |

## When You Change This Directory

- A header added or removed → *Files* here, and `src/common/CMakeLists.txt`.
- The `Peak` interface → every backend implements it.
- The result format → `docs/format-v4.md` first, by its *Compatibility* rules:
  add, never rename or repurpose.  After the 4.0.0 release an addition raises
  `RESULT_FORMAT_MINOR` (`run_document.h`).  A new `RESULT_FORMAT_VERSION`
  makes every saved file unreadable, the app's history included, whose
  `formatVersion` (`app/lib/src/services/run_history_store.dart`) then moves
  with it.
