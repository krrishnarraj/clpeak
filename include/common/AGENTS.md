# include/common — Shared Neutral Headers

Public headers for types, enums, and interfaces shared by every backend.
No backend-specific includes live here.

## Quick Lookups

- Looking for the Peak base class? → `peak.h`
- Looking for benchmark enums? → `benchmark_enums.h`
- Looking for the constants kernels share (per-work-item budgets, the MAD chain and image-walk rules)? → `kernel_constants.h`
- Looking for calibration (time budgets, `pickIters()`, `benchmark_config_t`)? → `calibration.h`
- Looking for CLI options struct? → `options.h`
- Looking for result output format? → `run_document.h` (model) / `docs/format-v4.md` (schema)
- Looking for the format's words — data types, dim keys, vendors, processor and package kinds, families? → `vocabulary.h`
- Looking for logger interface? → `logger.h` (base) / `logger_text.h` (shared text formatter)
- Emitting a diagnostic? → `XPUPEAK_LOG(Error|Warning|Info|Debug, fmt, …)` and `XPUPEAK_VLOG(…)` (= Debug, gated) in `diagnostics.h`; a backend with its logger in hand can call `log->note()` / `log->log()` instead. The run-level store and sidecar are `run_log.h`
- Looking for device inventory structs? → `inventory.h` (and the listing's hardware: `linkInventory()`, `resolveProcessorSelectors()` for `--devices gpu0`)
- A processor's peaks, headlines, measure keys -- or two runs side by side? → `measures.h` (the measure engine and the headline catalog, embedded from `app/assets/measures.json`) and `run_compare.h` (pairing, verdicts, method changed, reading by reading); which part a processor is, `model_key.h`; the app's Dart engine and compare (`app/lib/src/model/measures.dart`, `model_key.dart`, `compare.dart`) answer alike, rule for rule
- Linking devices to processors, or asking which processor a device is a view of? → `hardware_link.h`: what a backend fills at `beginDevice()` is its `DeviceDescription`'s `identity` (in the one form `uuidText()` / `luidText()` / `pciBusText()` / `registryText()` write) and `facts`
- Naming a device whose API does not? → `hardware_names.h`: the one table of NPU unit names, and `nameWorth()`, by which the linker never names a processor with a placeholder while a view of it has a name, and `hardwareName()`, which drops the codename a Mesa driver appends
- The host CPU's name, facts or topology? → `host_cpu.h` (`probeHostCpu()`), the one probe, which the linker and the CPU backend share; its instruction-set features, `cpu_features.h`
- The machine's GPUs, whichever backends ran? → `host_gpus.h` (`probeHostGpus()`), what the OS lists without any GPU API, which the linker reads; which of them a runtime that will not say took → `probeHostGpuUse()`, there too
- Describing a device, or showing one? → see *What a backend describes at beginDevice()* below; `device_info.h` (the description), `device_text.h` (the presenter)
- Looking for gating? → `peak.h` (gating is part of Peak): a backend's one gate per Benchmark per device is `admit()`, whose guard marks the Benchmark finished for the run's checkpoint; `isAllowed()` is for asking without starting anything; work outside every Benchmark that a runtime may answer by ending the process (a probe as a device opens) goes under `riskyStep()`, so a worker that dies there costs that step, not the backend
- Classifying or documenting a test? → see *What a backend authors at beginTest()* below
- Changing the ONNX Runtime, Core ML or LiteRT backend? → see *ML runtimes* below: the rules the three share, beside `answer_check.h`, `arith_proof.h`, `float_formats.h`, `form_race.h`, `ml_block.h`, `ml_build.h`, `ml_ladder.h` and `ml_stream.h`
- Adding a data type, or a row whose kernel a library or a runtime picks? → see *What a row's data type claims* below, and `arith_proof.h`

## What a backend describes at `beginDevice()`

One `DeviceDescription` per device (`device_info.h`), built by one function
per backend (its `*Describe()`) and handed whole to both its `enumerate()`
(as an `InventoryDevice`, which adds what linking answers) and its run
(`beginDevice()`: `logger::DeviceSpec` is the same type). So the listing, the
app's catalog, the live device card and the saved device cannot disagree.
One writer writes every device (`writeDeviceJson()`, `run_document.h`): a
result's, a checkpoint's and the listing's.

| field | says |
|---|---|
| `name`, `index` | identity: what the API calls the hardware, and the backend's own numbering (what `--devices` takes). Never a runtime's, a provider's or an accelerator's word: those are `software`. Where the API names nothing, an NPU's unit name by its vendor (`npuUnitOf()`), else the kind's plain word (`kindName()`, `hardware_names.h`) -- so a name is not unique, and nothing may key on one: two devices are told apart by `describedAs()` (`run_compare.h`) and the index |
| `platform`, `platformIndex` | identity, for a backend with platforms (OpenCL) only; empty for every other, which the file writes as no `platform` |
| `type` | `DeviceType`: what the device is |
| `facts` | `HardwareFacts`: what the API reports of the hardware -- the processor's facts are merged from these |
| `software` | `SoftwareInfo`: how the backend reaches it -- `apiVersion`, `implementation`, `version`, `nativeApi` (a `NativeApi` word), `provider`, `accelerator`, `driver` (the vendor software's version; empty where the OS is the driver) |
| `properties` | the backend's own extras: what only it has and what explains one of its numbers. Never a key a typed field holds, a path or an identifier; sentence-case key, the unit in the value |
| `identity` | `DeviceIdentity` (`logger::Identity`): who it is, which becomes `evidence` as tokens and is never written as it is |

The hardware belongs to the processor and is shown once, by the presenter
(`device_text.h`, and its Dart twin `app/lib/src/model/device_text.dart`,
which give the same words): a device's line is its software path, never its
hardware. docs/format-v4.md § Device says what each field means, § Showing a
device how it is shown. Every CLI view of a device is the presenter's:
`--list-devices` (`printInventory()`), a run's device header (`LoggerText`,
the device card's rows with no processor yet) and the processors of
`--summary` and `--compare`.

## What a backend authors at `beginTest()`

Eight things, all authored where the measurement lives — never collected into a
table somewhere else, because none of them can be recovered from anywhere else.

| field | says |
|---|---|
| `shape` | whether the readings are comparable to one another (below) |
| `axis` | what varies across them: `"vector width"`, `"data type"`, `"cache level"`, `"direction"`, `"threads"` |
| `direction` | which way is better, when the unit table's default is wrong |
| `variant` | how the family was reached, where it is reached through a mechanism: the CPU's ISA, a matrix interface (`MFMA`, `cooperative matrix`), a library (`cuBLASLt`, `MPS`) (below) |
| `description` | what the test measures (below) |
| `unit` | the token the unit table resolves (`src/common/units.cpp`) |
| `dims` | the coordinates every reading shares, from `vocabulary.h` (below) |
| `revision` | the method's version, 1 until it changes (below) |

The test's family — the document's `benchmark` — is not authored at all, and
neither are its id, title and category, which are the family's:
`Peak::admit()`'s guard tells the logger which Benchmark is open, and
`beginTest()` builds them from the family table (`kFamilies`,
`src/common/vocabulary.cpp`) — the id `gemm`, the title "GEMM", the category
`compute`. So a test must open under the `admit()` of the Benchmark it
measures; a debug build stops at one opened under none. A test holds one
family's readings. Two tests of one family on one device are told apart by
their `variant` (`gemm@rocBLAS`, `gemm@hipBLASLt`), or, where they measure
different quantities, by a facet (`TestSpec::facet`): the transformer
block's `transformer-block.prefill` and `.decode`, the only family that
has one.

### `dims` — what a reading measured

A reading's coordinates, in the vocabulary's words (`vocabulary.h`, and the
tables in `docs/format-v4.md`): what all readings share on the `TestSpec`,
each reading's own on `EmitOptions::dims` or the dims overloads of `emit()` and
`skip()`. A skipped reading carries them too. A file that authors them starts

```cpp
using xpupeak::Dim; using xpupeak::DType; namespace dim = xpupeak::dim;
```

and writes the compact form — `{{Dim::Dtype, DType::Fp16}, {Dim::Acc,
DType::Fp16}}`, `{{Dim::Level, dim::Level::L1}, {Dim::Scope,
dim::Scope::Core}}`, `{{Dim::Width, 4}}`, `{{Dim::Form, winner}}`. A value of
the wrong kind for its key (a data type for `level`, a word of another key's
list, text for a number) stops a debug build where the dims are built; a table that
holds a data type or a word as a string may pass the string.

Rules that span every backend:

- **Authored where measured.** On the `TestSpec`, the `emit()` / `skip()`
  call, or the table the loop walks — the variant tables of the ML backends,
  a runner's descriptor — never in a mapping table somewhere else. A
  reading's id is spelled from them (`readingId()`), never they from it:
  OpenCL's integer-compute `x8` is `{width: 8}` on an int32 test, Vulkan's
  cooperative-matrix `int8` is `{dtype: int8}`.
- **Every identity dim that is not at its default.** Two readings compare
  when their family, quantity and non-default identity dims match, so a
  missing `acc: fp16` merges an fp16-accumulate reading into the fp32 one. A
  multi-type family's readings always carry `dtype`.
- **Variant dims are free.** `quant`, `width`, `chains`, `isa`, `simd_bits`,
  `impl`, `form`, `tile`, `problem_size` say how a number was reached; the
  best is taken over them.
- **Author freely; the result is written canonical.** A dim at its default
  may be authored (`{Dim::Dtype, DType::Fp32}` on an fp32 test): a result
  drops it, holds on the test what every reading shares, and declares each
  key's class in `dim_keys`, so a reader builds the measure key from the file
  alone (`canonicalDims()`, `src/common/run_document.cpp`).  A checkpoint
  keeps the dims as authored.
- **A missing word goes at the end of its list** in `vocabulary.h` and
  `src/common/vocabulary.cpp`, in a commit of its own, and in the spec's
  tables. A key's class and default never change: a correction is a new key.
- **Every test's `revision` is 1 in 4.0.0**, the default, so none sets it.
  Raise it on the `TestSpec`, with the commit saying why, when a change after
  a release moves the test's numbers for a reason other than the hardware: a
  kernel fix, a counting rule, a problem size, a new identity dim on its
  readings. Count from the last release: more changes before the next one
  raise it no further, and a test no release has had stays at 1.

### `shape` — homogeneous or heterogeneous

`TestShape::Homogeneous` means the readings are interchangeable variants of one
measurement — vector widths `x1` / `x2` / `x4`, int8 dot-product chain depths — so the
best of them is the test's answer and the GUI shows that one number.
`TestShape::Heterogeneous` means each reading is its own measurement — nine
GEMM datatypes, L1/L2/L3/DRAM, h2d vs d2h, ST vs MT — so the GUI shows them all
and no headline.

It cannot be inferred from anything. `attention@MPSGraph` has one reading and
is homogeneous; `gemm@MPS` has three and is not; both are flops. The same id
even differs by backend: a GPU's `global-memory-bandwidth` is a vector-width
sweep, the CPU's is read/copy/triad.

Heterogeneous is the default, so an unclassified test is verbose, never wrong.
Classifying one is what turns the collapsed row on.

### `variant` — the mechanism, never in the id

How the family was reached belongs in `TestSpec::variant`: the CPU's ISA
(`NEON`, `AVX2+FMA`), a matrix interface (`WMMA / mma.sync`, `MFMA`, `WMMA`,
`rocWMMA`, `cooperative matrix`, `simdgroup_matrix`, `joint_matrix`), a
library (`cuBLASLt`, `rocBLAS`, `hipBLASLt`, `oneMKL`, `MPS`, `Accelerate`,
`BNNS`), `MPSGraph` for attention. A GPU's vector families have none (the
ALU is the family), and neither do the ML runtimes (the runtime is the
backend, the provider the device's `software`). The id is the family's on
every backend and machine, which is what keeps `--compare` working across
them; `variant` participates in the test's key (`id@variant`), so two ISAs
or two libraries of one family on one device stay two tests, and both
presenters show it beside the title ("GEMM · cuBLASLt", "GEMM [cuBLASLt]").
A library test keeps its `impl` dim: the variant qualifies the test, the dim
is each reading's fact. A variant that tells a test apart from another of its
family is named even where the mechanism is missing — the CPU's
`bfloat16-compute@AVX10.2` — or its skip would reopen the other test.

### A reading in another unit

`EmitOptions::unit` overrides the test's for one reading. That is what lets a
single heterogeneous GEMM test hold both flops and ops readings. 
`DeviceScope::beginTest()` on a key (`id@variant`) already recorded for the
device *reopens* it and appends.

Two things are easy to get wrong here:

- **Skips need the unit as much as measurements do.** `skip()` has an
  `EmitOptions` overload for exactly this. An unsupported int8 row with no unit
  inherits its test's, and then claims to be flops.
- **A reopen takes only the key from its `TestSpec`.** The test keeps its first
  open's unit, dims, shape, revision and description, and the second spec's are
  dropped without a word. So a reading in another unit than the first open's
  gives its own in `EmitOptions::unit`, whichever open it comes from: an `ops`
  reading that gives none, in a test first opened in `flops`, is recorded as
  flops. Both presenters print the unit per row.

**A test's `XPUPEAK_VLOG` lines belong after its `beginTest()`.** The table
streams per metric, and the run log stamps every diagnostic with the *open*
scope; a line emitted during the *setup* that precedes `beginTest()` therefore
prints under the previous test's readings and is filed under that test in the
document, where it reads as belonging to it. Open the scope first — it needs
nothing from the setup — and let the diagnostic land under its own header. The
global-bandwidth working-set line is the worked example, in all seven GPU
backends. Device-scope diagnostics (a failed program build, an enumeration
dump) are the exception and correctly precede every test.

**Pick the level by who needs the line.** `Error` for something that was
expected to work and did not (a driver init, a kernel build — put the build
log in the message), `Warning` for why something is absent (`note()` is this),
`Debug` for what a maintainer reads when a number looks wrong. Errors and
warnings reach every dump; debug lines only a `--verbose` one. Never
`fprintf(stderr)` or `NSLog` a diagnostic: on a phone that reaches nobody,
while the log reaches the exported file.

**Reopen across scopes, not within one.** A family whose data types are each
measured in their own block should open ONE scope and pass it down, not open
the test per block — see the tensor-core and cooperative-matrix runners, whose
descriptors take a `logger::TestScope *`. Reopening per reading works, but
each metric flushes immediately so the label column widens down the page
(via `mergedPad`).

## Test documentation

Two levels, each authored where its own code lives — never collected into a
table somewhere else:

- **The test**: `logger::TestSpec::description`, one or two sentences on what
  the test measures, at the `beginTest()` call site.
- **One reading**: `logger::EmitOptions::description`, at the `emit()` /
  `skip()` call that produces it. The three-argument sugar is the usual form:
  `test.emit("DRAM x8", ns, "Eight reads in flight at once.")`, and
  `skip(metric, status, reason, description)` documents a reading that didn't
  happen. For a loop over variants, hang the note on the table the loop walks
  (see the `Level` struct in `src/cpu/latency.cpp`) so name and note stay
  adjacent.

Both stay short: a test's in two sentences (three at most), a reading's in
two counting everything appended at run time — fastest size, race winner,
kernel that ran — and a sentence strung together with dashes and semicolons
does not count as one. Say what is measured and what this row is; why the
method is shaped that way belongs in a comment beside the code, not in the
row, and a row never repeats its test's description.

Authoring natively, next to the measurement, is what makes this work at all:
what a row measured is often known only at run time (which ISA's kernel ran,
which form won a race), so no static table could cover it, and the same test
means different things across backends.

The strings travel on the document (`TestResult::description`,
`MetricResult::description`), so the dump round-trips them and a reopened file
explains itself.  Whitespace is collapsed to single spaces on the way in, so a
literal wrapped across source lines stays one line in the output.

Two consumers render them: the GUI behind an info glyph, and the CLI under
`--describe` (off by default — the plain output stays a table).  Undocumented
tests and readings carry empty strings and neither shows anything for them, so
documenting is purely additive.

Where a backend runs its tests through a shared runner, the strings ride
alongside the rest of the per-test data — a field on the descriptor struct
(`mtl_compute_desc_t::description`), on the entry table (ROCm's `WmmaEntry`),
or a parameter (`clPeak::runComputeTest`) — so the runner forwards them on
every path, skips included.  A phrase shared by several readings gets one
helper per backend (`mtlWidthNote()`, `vkWidthNote()`, …), never a
cross-backend table: the same id means different things in different
tests.  OpenCL's integer-compute `x8` is an 8-wide int32 vector; the int8
dot product's `x2` is a second *chain*, not a wider vector.

Where a test reports a value by a non-obvious convention, the description is
the place to say so — ROCm's `matrix-compute@MFMA` counts its sparse
readings' work as dense-equivalent, and its test description says that.

`src/cpu/latency.cpp` (`memory-latency`) is the worked example of both levels.

Style: technical and terse — name formats as the metric labels do (fp16,
int8, fp8 E4M3) instead of glossing them, and keep only a caveat the reader
needs to read the number ("needs M3 or newer"); no "lower/higher is better"
(the GUI already orders and scales the readings), and nothing the axis line
already says ("one row per data type").  Say "the device", not "the GPU":
OpenCL, Vulkan and oneAPI enumerate CPU devices too and show the same string
for them -- and "the host" for the side submitting the work, since "the CPU"
is ambiguous once the device is one.  In those three backends a claim that
holds only for GPUs (consumer parts' fp64 rate, texture units, PCIe cards)
stays out of the description.

Trap: the sugar overload takes `const char *`, not `std::string` — a
std::string parameter makes existing braced calls (`emit(m, v, {true})`)
ambiguous, since a braced bool also matches std::string's `initializer_list`
constructor. Pass `.c_str()` for a composed description, or use `EmitOptions`.

See also: `app/AGENTS.md` (the GUI affordance), `src/ffi/AGENTS.md` (the
`desc` / `minfo` event fields) and `logger_text.h` (`--describe` rendering).

## What a row's data type claims

A kernel of XpuPeak's own is named for the type it is written in.  Where a
vendor library or an ML runtime picks the kernel, the type is a claim about
the answer, and the row is published by what its answer shows.  The probes,
the verdicts and the words are `arith_proof.h`'s, which says why each is
built as it is; `docs/format-v4.md` § Data types is what a reader is told.

| row | asked | if the answer says otherwise | if it could not be asked |
|---|---|---|---|
| ML runtime, quantized on both sides | `CancelProbe` | the form leaves its race; none left, skipped | the same |
| library, `int8` and `int4` | `ExactSumProbe` | the next fastest candidate, where the library offers several; none left, skipped | skipped |
| library, `fp32`, `fp64`, `tf32` | `OperandWidthProbe` | the same | published |
| `fp16`, `bf16`; a library's fp8 and block-scaled fp4 | `AbsorbProbe` | `acc` is the type the total was kept in | published with the `acc` asked for, its text saying the total is not established |
| ML runtime, `fp32` | the answer check (*ML runtimes*) | `precision: reduced` | published |

- **Every vendor library's integer row is shown exact, or it is skipped**: it
  takes its reason from `unprovenReason()`, which refuses an Unknown verdict
  too.  A float row takes `refutedReason()`, which does not, and the run's
  log says why the verdict is unknown.  An x86 kernel that saturates 16-bit
  pair sums is exact on 7-bit values (`ExactSumSpec::weightMax`), and that is
  integer arithmetic: its row stays and says so.
- **fp16 and bf16 are skipped on a host CPU with no arithmetic in them**
  (`cpuLacksArithmetic()`), and where a runtime's profile says the multiply
  ran wider (`ranWiderReason()`, ONNX Runtime's).
- **Ask the form that is timed**: a library at the row's own size, an ML
  runtime in the row's own operator.
- **An ML matmul is asked at more than one depth** (`kProofDepths`), since a
  unit may cut a deep sum into parts and round each: `proveByDepth()` falls
  back to shallower sums, and a proof found there holds up to that width
  alone (`ArithProof::upTo`) -- gemm's ladder stops at it, the block needs its
  own width, the row says so (`depthClause()`); `totalByDepth()` tells such a
  total from a 16-bit one.  Core ML's integer claims have the one depth: its
  fp16 scales leave the shallower probes blind.
- **A verdict has no threshold**, and nothing else stands in for one: not a
  kernel's name, a speed ratio, an error's size or a list of chips.  The
  error's size decides in two places only: an ML runtime's fp32, and a
  weight-only kernel no probe settles (*ML runtimes*).
- **A skip is `Unsupported`**, in the header's words.
- **Text claims the operands and the total** (`totalClause()`), never an
  instruction or a unit, and no accumulator the check did not show
  (`ExactSumProbe::pastFp32()` is false for int4).
- **A composite no probe fits** (MPSGraph's attention, a softmax between its
  matmuls) claims its operands alone.

## ML runtimes

The ONNX Runtime (`src/onnx`), Core ML (`src/coreml`) and LiteRT
(`src/litert`) backends reach their hardware through a vendor runtime that
compiles whole graphs, and they measure it one way.  These rules hold in all
three; each backend's `AGENTS.md` says only how it differs, and the reasons
sit beside the code named here.

- **The same tests on every unit, one row per peak.** An execution
  provider, a compute unit or an accelerator is one device, and the three
  run the same micro-graphs under the same `Benchmark` values, so the same
  test ids: `gemm` and `convolution` (one row per arithmetic type),
  `numeric-error` (one per format a rate row reports),
  `transformer-block.prefill` at a 512-token prompt and `.decode` at a
  2048-token context (one row per format each), `global-memory-bandwidth`
  (one `read` row), `kernel-launch-latency` (one `roundtrip` row) and
  `transfer-bandwidth`.  Every test is heterogeneous, and a format the
  three share has one word (`fp16`, `int8_qdq`, `int8_weight`,
  `int4_weight`), so a block reading on one divides by a gemm reading on
  another.  A ladder's sizes, a race's losers and a duration that restates
  a rate are never rows: the peak is the row, and its description names the
  size it was reached at.  A reading's id is spelled from its dims
  (`readingId()`, `reading_id.h`): the format's word, then the keys that
  tell it apart in its test, which the call site names -- `fp16`,
  `fp16 acc_fp16`, `int8_qdq`, `read`, `roundtrip`.  gemm is a chain of
  sixteen distinct square layers fed by a 64-wide live seed, and the block
  one fixed decoder layer (2048 wide, 16 heads, SwiGLU 5504), in every
  backend: a change to one is made to all three.
- **Models are bytes, written by hand.**  ONNX protobuf (`onnx_model.cpp`), an
  ML Program and its weight blob (`coreml_model.cpp`), a `.tflite` FlatBuffer
  (`tflite_model.cpp`): no converter, no shipped asset, the same bytes on
  every platform.  Operands are deterministic values in a small range, and
  every narrow format is rounded by `float_formats.h`, so a value lands on
  the same fp16, bf16 or fp8 code in all three.
- **Throughput graphs keep their operands resident.**  Weights and
  activations are constants, a runtime scalar keeps a compiler from
  evaluating the graph while it builds, and the result is reduced to one row
  with a max -- never a sum, which an optimiser may distribute over the
  product.  Nothing large crosses the host boundary per run; the transfer
  tests measure that crossing on purpose.
- **A timed rung has three phases** (`coremlMeasure()`, `litertMeasure()`,
  inline in each ONNX test): an untimed warm-up of one run plus `--warmup`
  (`warmAndProbe()`, `ml_ladder.h`: runtimes compile on the first run, and a run
  of a second or more is its own warm-up), one timed probe that sizes the
  batch, then `pickIters(probe, budget, forced, …)` runs capped at 500
  (`kMlMaxIters`, `ml_ladder.h`).  When the budget affords one run, the
  probe is the measurement.  The dispatch-latency tests pass a far larger
  cap: there the per-run overhead is what is measured.
- **A ladder searches for the asymptote, bounded by what it measured.**  gemm
  and conv double their size while each beats the best so far
  (`kOnnxPlateauGain`; `kImproveFactor` in Core ML and LiteRT), stop after two
  sizes that do not or one that fell where the next would cost seconds a run
  (`ladderDropEnds()`), and report the peak with its size.  A size that was
  cheap to run and build is not one of the two (`LadderPlateau`): that line is
  set by what the next size costs, never by where one machine's readings
  settle.  Each bound is a
  pair, a prediction before the session is built and the measurement after:
  one multiply (`kMaxIterUs`), one run on a GPU (`gpuRunCapUs()`,
  `--max-time-ml-gpu`), and the compile (`ml_ladder.h`: `kMlMaxChainCreateUs`
  for gemm, `kMlMaxCreateUs` / `kMlMaxBlockCreateUs` for Core ML's and
  LiteRT's other graphs, with `mlPredictCreateUs()`; their conv ladders also
  end on a compile cliff, `kMlCreateGrowthFactor`, and the main-memory
  ladder on its own, `kMlStreamCreateGrowthMax`), which the build guard
  below holds.  On a GPU or a CPU a
  gemm ladder's first size is predicted from a 512-wide scout chain
  (`kScoutDim`, `mlLadderScouts()`), which is never a rung, and on a GPU the
  block predicts a format's 512-token prompt from a 64-token scout, never a
  row, unless another format's rate already leaves room.  There is
  no wall-clock deadline: a sweep cut short by an invented number is not
  comparable.  A test counts its sessions as well as its iterations, since an
  NPU compile can take minutes.
- **Every session is built through one guard** (`xpupeak::MlBuild`,
  `ml_build.h`): rung, fixed point, scout and probe alike, since an NPU
  compile cannot be stopped once it starts.  A build names its plan --
  predicted by an earlier build (`MlBuildPlan::predicted()`,
  `doubling()`, `mlPlanFrom()`) or declared a first build
  (`MlBuildPlan::first()`), with no third way -- and each backend's one
  session constructor refuses to build outside a guard.  A build predicted
  past its cap is refused unbuilt, `Unsupported` with the guard's words in
  all three; one that overran anyway ends a ladder, keeping that size's
  reading, and refuses a fixed point.  The first rung of a ladder is
  predicted from its scout where it has one; the block's 512-token prompt
  from the format's 64-token build at eight times it (rows grow, weights do
  not: `mlPredictRowsCreateUs()`) and its token at that build's own time;
  anything with no related build on the device is a first build.  A point
  capped this way says nothing of the format, so it never marks the format
  refused at the token.  Every build is recorded in the device's
  `MlBuildHistory` (`MlBuildDevice`, around each device's run), which a rule
  reads by test, form and key or any predicate, and which totals build time
  per test.  The logger stamps a test's `sessions` from it as the test closes
  (the builds made while it was open), so no test writes it.  An overrun counts against what comes after it in the
  same test, across its formats: every gemm, conv, block, memory and transfer build states its
  graph's size (`MlGraphSize`, from `mlChainSize()`, `mlConvSize()`,
  `mlBlockSize()`, `mlStreamSize()`, `mlTransferSize()`) -- its largest
  tensor, its constants and its multiply-accumulates, in elements, in an
  arithmetic (every plain float width is one; every other format, and every
  spelling a test races at the same size -- a layout, a 1x1-convolution
  matmul, an attention form, a GPU pipeline, a direction -- only itself)
  -- and the guard predicts it at no less than the
  slowest overrun of its test on the device of a graph it covers in all
  three -- never another test's, whose graphs a compiler takes otherwise.  So a
  first build of the same or a larger graph is refused unbuilt, naming that
  build, and a graph smaller in any measure builds as it did.
- **Memory is gated on what a session holds, not on the tensor.**  Every byte
  ceiling is `xpupeak::memoryBudget()`, a fraction of physical RAM: these
  backends run on phones, where the OS kills the process instead of failing
  an allocation.  What is checked against it is the backend's count:
  `onnxHeldBytes()` and `litertHeldBytes()` count three copies of the
  constants, `coremlHeldBytes()` two, each plus every intermediate tensor;
  on LiteRT's GPU accelerator, which unpacks constants to fp32,
  `litertHeldBytes()` counts by value rather than by stored type.
  A discrete GPU's own memory is a second ceiling where the runtime reports
  it (ONNX Runtime: `onnxDeviceMemoryShortfall()`).
  The main-memory ladder asks it of each rung before the rung is built, and
  the block, whose geometry cannot shrink, checks each variant up front.
- **Main memory is the slope of a plateau, not a floor subtracted**
  (`mlStreamPlateau()`, `ml_stream.h`, called by each backend's
  `memory_bandwidth.cpp`).  A resident matrix-vector product doubles its
  weight from 64 MB at one reduction depth (`mlStreamRungShape()`), so
  every rung runs the same kernel on the same threads, each rung timed
  whole; the reading is the slope over
  the first three rungs in a row whose two marginal rates agree, so a cost
  every run pays cancels and a cache cannot inflate it, and a ladder that
  ends with no plateau is a skip.  Its spellings race (element width, a
  matmul against a 1x1 convolution, Core ML's layouts), bytes are the
  weight's at its stored width, and the row is `{op: read}` -- the key the
  native backends' and the CPU's `read` rows have, so an NPU's main memory
  reaches `peak-memory-bandwidth`.
- **A number from another unit is never published under this one's name.**
  Each runtime keeps the CPU as a silent fallback, so every session on an
  accelerator proves where its work ran, by the runtime's own evidence,
  before it is timed: ONNX Runtime with its CPU fallback disabled (and the
  CoreML provider's compute plan), Core ML with its compute plan, LiteRT with
  `LiteRtCompiledModelIsFullyAccelerated`.  A session that fails is refused
  as `Unsupported`, naming where the work went.  A planner that keeps small
  work on the CPU is not a unit that cannot take it, so a ladder climbs past
  a placement refusal below its first measured size and stops at one above.
- **A ladder reads back what it timed.**  A runtime that miscompiles a graph
  times it like a correct one, so once a rung's timed runs are over, gemm,
  conv and the block read the reduced row the last run returned
  (`nonFiniteReason()`, `answer_check.h`, through each backend's
  `*NonFiniteReason()`, which reads its row and names its unit).  A NaN or
  an infinity withholds the timing as an `Error`: the whole gemm or conv
  row, or the block's one point.  It rests on nothing in these graphs being
  able to overflow -- the chains keep each layer's magnitude and the block's
  largest value sits some 30x under fp16's maximum -- so a new graph keeps
  that margin.  It sees only the reduced row: a tripwire, not an accuracy
  test.
- **A fast kernel can be a wrong one.**  Each backend's accuracy matmul
  (`numeric_error.cpp`) is also the check every rate row asks before it
  publishes (`answerCheck()` / `wrongAnswer()`; the line, the figure and the
  reasons are `answer_check.h`).  It is memoised per device and format, and
  per form where a backend races forms, and measured by whichever test asks
  first -- gemm, before each ladder, since the rate tests run before the
  accuracy one; a block format with no gemm row (the weight-only ones) asks
  it itself.  A conv row asks its precision's product written as a 1x1
  convolution -- the 1x1 form's operator and the nearest there is to the
  3x3's, whose own kernel goes unchecked -- and a block variant asks its
  projections' format.  An answer at or past `kWrongAnswerPpm`, or with
  NaN or infinity anywhere, withholds every rate row of its format as an
  `Error` naming the figure, and the accuracy row is an `Error` carrying it;
  a form that answers wrong leaves its race instead.  A check that could not
  be measured gates nothing.
- **A rate stands on the arithmetic its answer shows** (*What a row's data
  type claims*).  Each backend's `proof.cpp` asks, beside `wrongAnswer()` and
  memoised like it per device, format and form: `unprovenAnswer()` says why a
  form has no rate, `runningTotal()` what its products are added up in, which
  a 16-bit float row takes as `acc`.  A probe is the row's own operator over
  other operands with the whole product handed back, so a change to a timed
  operator is made to the probe's too.  A running total is asked up to 2048,
  a sixteenth of a library's, since a unit may hold intermediates in a
  limited range.
- **The accuracy rows read the arithmetic, not the format.**  One accuracy
  row per format the rate rows ask for -- every gemm type (ONNX's `nvfp4`
  alone has none, `NOTES.md`) and every block weight format -- with that
  row's label and dims, its `acc` among them, and it stays where the rate was
  refused as unproven; where the format's spellings race, the row reads the
  winner's answer and names it (`form`, or Core ML's `quant`).  Its
  reference multiplies the values the device was handed, already rounded,
  so the operands' rounding cancels: a row reads what the kernel and the
  width of its answer cost.
- **A weight-only row counts the arithmetic its kernel ran.**  Its graph is
  float arithmetic over narrow weights, and a kernel may widen the weights
  (flops) or quantize the activations as it goes and multiply integers
  (`ops`): XNNPACK's QD8 kernels, LiteRT's GPU 8-bit kernels, ONNX Runtime's
  CPU MatMulNBits.  The answer decides, never a kernel's name
  (`weightOnlyKernel()` in each backend): a check product that comes back as
  integers is ops and one that does not is flops (`multiplyByProof()`,
  `ml_block.h`).  Where that is Unknown, or cannot be asked, as of
  MatMulNBits, which scales the activations block by block, the size of the
  error decides (`multiplyByError()`, over
  `weightOnlyMultiply()`, which has the lines and their evidence); where that
  cannot be read either, the row counts flops and says so.  The prompt and
  the accuracy row say which, and a kernel not shown to multiply integers
  takes the `acc` of its own graph, not fp16's (`nameWeightOnly()`).
- **An ops row of the block counts its projections alone**
  (`projectionFlops()` in each `block.cpp`): attention is floating point in
  every format.  A flops row counts every matmul (`blockFlops()`).
- **The decode row counts the bytes the model stores**: the projection
  weights in their stored format plus the cache at the width it is held in
  (`weightBytes()` + `kvBytes()` in each `block.cpp`), never fp16-equivalent
  bytes.  It claims that storage and no arithmetic (`Variant::stored` is its
  wording), so it stands whether or not the prompt's arithmetic was proven.
  A narrow format reading fp16's GB/s moved its weights faster; a presenter
  that wants the token's duration divides the bytes the test states by the
  rate.
- **fp32 held at half width is counted at two bytes.**  An accelerator that
  runs an fp32 graph in 16 bits and stores it so (QNN's HTP, OpenVINO's GPU
  and NPU, MediaTek's APU) moves half the bytes an fp32 row credits, so a
  bytes-per-second row would read twice the memory's rate.  Whether it does
  is one rule (`fp32HeldNarrow()`, `answer_check.h`): the fp32 answer
  carries 16-bit rounding *and* the fp32 graph moved half its bytes --
  never either alone.  Each backend measures the two findings on its own
  graphs: ONNX Runtime's streaming probe (`onnxFp32Narrowed()`), and in
  Core ML's and LiteRT's blocks the fp32 decode time against fp16's over
  as many elements, with the accuracy matmul's fp32 answer.  The row keeps
  `dtype: fp32` and names the figures (`fp32HeldNarrowEvidence()`); a
  bandwidth race drops fp32 there instead.
- **fp32 multiplied in something narrower is not an fp32 reading.**  Every
  fp32 row -- gemm, convolution, both block tests and the accuracy row --
  asks the fp32 answer of the form it ran, and past `kFp32ExactPpm` takes
  `precision: reduced` (`markFp32Reduced()`, `answer_check.h`): a measure key
  of its own, an id that says so (`fp32 reduced`), and a description with
  the figure.  The rounding alone decides it, where the byte count above
  needs both findings: NVIDIA's TF32 is marked and still credited four bytes.
- **Race the spellings and name the winner; key nothing on a name.**  Where
  a runtime takes two ways of writing the same work and which runs faster
  depends on the unit, the test times both point by point and reports the
  faster, naming it in the row's `form` (`xpupeak::FormRace` /
  `MultiFormRace`, `form_race.h`, close a race once its readings settle it):
  the 3x3 stride-2 convolution against the 1x1, the block's attention
  (fused, explicit, LiteRT's composite) in fp16 and Core ML's int4 table
  against its blocked int4, the memory probe's spellings, launch latency's
  trivial graph against a small matmul, Core ML's weight layouts, LiteRT's
  int8 forms, GPU kernels and graph pipelines, ONNX's int8 MatMul against
  1x1 convolution, its reduction view and the block's `int8_qdq` float
  width.  Everything that
  moves a number is measured; a table that names a provider, a unit or a
  vendor says only how to register it, what to call it, or which graph
  crashes it (`NOTES.md`).
- **`Unsupported` is a claim about the format; `Error` about the run.**  A
  runtime that declines a graph -- no kernel, a refused placement, a
  quantized matmul it did not fuse -- is `Unsupported`, with the runtime's
  own words as the reason and never an empty one, and so is a format whose
  arithmetic its answer did not show; a graph it took and then
  got wrong -- a non-finite read-back, a wrong answer, a lost device -- is
  `Error`.
- **What a runtime prints reaches the run log, not the console.**  The calls
  that print (session creation, compilation, the first run) are wrapped in
  `xpupeak::ScopedConsoleMute` (`console_mute.h`), which discards vendor
  console output and, under `--verbose`, captures it into the run log.

## Key Files

| File | Purpose |
|------|---------|
| `peak.h` | `Peak` abstract base class + gating — every backend implements this; `admit()`, and `riskyStep()` for work outside every Benchmark that may end the process; `unavailable()`, why a backend has nothing to run on, and `recordOutcome()`, what became of it in a run |
| `benchmark_enums.h` | `Benchmark`, `Category`, `DeviceType` enums; `benchmarkFlag()`, `benchmarkFromFlag()`, `categoryOf()`, which read the family table |
| `common.h` | The umbrella every backend includes (through `peak.h`): the OS and standard headers, and `kernel_constants.h`, `calibration.h`, `ml_ladder.h`, `host_resources.h`, `json_writer.h`, `diagnostics.h`, `run_cancel.h`. In this directory and `src/common/` only `peak.h` includes it; every other file includes the header it needs |
| `kernel_constants.h` | What every backend's kernels share: the per-work-item op and byte budgets kernel sources hard-code (`FETCH_PER_WI`, `COMPUTE_*_WORK_PER_WI`, `COOPMAT_*`), the image-walk and MAD chain rules with their measurements, `MAX_ALT_CHAIN_RATIO`, `MAX_WG_SIZE`, `targetGlobalThreads()`, and `populate()` (incompressible buffer content) |
| `calibration.h` | The default time budgets (`DEFAULT_TARGET_TIME_US`, `DEFAULT_ML_GPU_TARGET_TIME_US`, `DEFAULT_CPU_TARGET_TIME_US`), `pickIters()` (a timed batch sized to a budget), and `benchmark_config_t` with `forDevice()` (the per-device knobs, the global-bandwidth working set among them) |
| `host_resources.h` | `xpupeak::systemMemoryBytes()`, `memoryBudget()` -- every byte ceiling a test sizes to -- and `openFileDescriptors()` |
| `diagnostics.h` | The diagnostics route: `LogLevel`, `logMessage()` / `logf()`, `XPUPEAK_LOG` / `XPUPEAK_VLOG`, `LogSink`, the verbose flag, `stderrWrite()` |
| `run_cancel.h` | `xpupeak::requestCancel()` / `cancelRequested()` / `resetCancel()` -- cooperative cancellation, observed in `Peak::isAllowed()` and the backends' device loops |
| `options.h` | `CliOptions` struct + `parseCliOptions()` / `parseCliOptionsNoExit()` declarations -- `--devices` processor ids kept apart in `deviceProcessors` until the run resolves them, `--summary`, `--annotate`'s `annotations`; `setProgramName()` / `programName()`, the name messages give the program (the one the CLI was started as, `xpupeak` when embedded) |
| `run_document.h` | `RunDocument`/`DeviceResult`/`TestResult`/`MetricResult` + `TestShape` + JSON save/load. The one dump format: the run's `system`, `conditions` and `annotations`, its `packages` and `processors` (with `HardwareFacts`), what became of each backend (`backends`, `backendOutcome()`), and per device its `processor`, `link`, `software`, `facts`, `evidence` and `properties`, written by the one device writer (`writeDeviceJson()`, `deviceFromDescription()`) a listing shares; per test `benchmark`, `dims` and `revision`, per reading `dims`; `ext` kept whole on the contract objects |
| `device_info.h` | `DeviceDescription` -- one device as its backend describes it, for its listing and its run alike -- with `SoftwareInfo`, `DeviceProp` and `DeviceIdentity` |
| `device_text.h` | The presenter of docs/format-v4.md § Showing a device: `processorLabel()`, `processorLine()`, `deviceLine()` / `deviceLines()` (twins get `#<index>`), `deviceTitles()` (names, with the line where two share one), `deviceRows()`, `backendTitle()`. Its Dart twin is `app/lib/src/model/device_text.dart`, word for word |
| `hardware_facts.h` | The hardware structs a device and a listing share: `HardwareFacts` (with `CpuFacts`, `CpuCluster`, `CacheInfo`, `CpuEngine`), `DeviceEvidence`, `PackageInfo`, `ProcessorInfo`. Included by `run_document.h`, and by `inventory.h` without it |
| `measures.h` | The measure engine of docs/format-v4.md § Comparing runs: `MeasureKey` / `identityDims()` / `measureReading()`, `readingOrder()` / `isBetter()`, `RunMeasures::of(doc)` (per processor, the host package's one GPU or NPU once however many times a file lists it, the best of every key overall and per backend), `HeadlineCatalog` (`bundled()` is `app/assets/measures.json`, embedded at build time) and `ProcessorMeasures::headline()`, `describeReading()`; `asSaved()`, a run's document as its file holds it, which is what a host keys its own run through |
| `model_key.h` | The model keys of docs/format-v4.md § Model keys: `modelKey()`, `systemModelKey()`, and `sameModelKey()`, by which a processor with no key matches none. Its Dart twin is `app/lib/src/model/model_key.dart`, byte for byte |
| `run_compare.h` | Two runs side by side: `CompareRun`, `pairProcessors()`, `describedAs()`, `RunCompare::of()` (`PairCompare`: headlines, keys both have, one side's alone, devices reading by reading), `Verdict` / `judge()`, `measureKeyOrder()`; `ReadingBaseline` and `loadCompareBaseline()`, the `--compare` baseline every backend's logger shares |
| `hardware_names.h` | What hardware is called where no API says: the NPU unit table (`npuUnitOf()`), `kindName()`, `nameWorth()` -- an API's name, a unit's, or a kind's word -- and `hardwareName()`, a device's name less the codename a Mesa driver appends |
| `host_cpu.h` | `probeHostCpu()` -- the host CPU as the OS, CPUID and MIDR say it: its one name, its `CpuFacts`, and the per-CPU topology both are drawn from; `hostCpuBrand()`, the OS's own string. The linker's `cpu0` in every run and listing, and what the CPU backend starts from |
| `cpu_features.h` | `CpuFeatures`, `cpuFeatures()` -- the running CPU's instruction-set features, for its facts and for the CPU backend's kernel dispatch |
| `host_gpus.h` | `probeHostGpus()` -- each GPU the OS lists: its identifiers, PCI ids and revision, `integrated` where the OS is sure, its name where it has one, Apple's core count. It orders the GPUs' ids, is evidence for the linker's rules, and gives every run the GPUs no device reached. `probeHostGpuUse()` (Windows) is the same list with the memory this process holds on each, and `gpuThatTook()` the one that took weights of a known size: how a runtime that names no adapter is told which GPU it is on |
| `hardware_link.h` | The linker: `linkHardware()` (the run, before the save), `linkDevices()` (any list of device views, a listing's included), the identifiers' one written form, `evidenceFrom()` / `evidenceToken()` (HMAC tokens under the run's key; `listingEvidence()`, a listed device's, under the process's), `scrubIdentifiers()` (a library's relayed words, identifiers as tokens), `vendorOf()` / `computeUnitName()` for facts, and a processor's id, `processorIdFor()` and back, `parseProcessorId()` |
| `vocabulary.h` | The format's words, each list append-only: `DType`, `Dim` with each key's class, kind and default (`dimInfo()`, `dimDefaultFor()`) and the `dim::` value enums, the family table (`familyInfo()`: flag, title, category, data type, accumulator rule) and `TestFacet`, processor / package / cluster / cache / engine kinds, `LinkEvidence`, `Vendor` with the PCI, CPUID, MIDR and brand-word tables, form factors, `BackendKind` and `backendPortable()`, `NativeApi` (`software.native_api`). In `namespace xpupeak` |
| `reading_id.h` | `readingId()` -- a reading's id, spelled from its dims in one fixed order, the keys that tell it apart in its test named by the call site (`fp16 acc_fp16`, `L1 ST`, `DRAM x8`); an accumulator at its family's default names nothing -- and `formatWord()`, a data type's word, or the word the ML backends share for a mixed format (`int8_weight`, `int4_weight` whatever its `quant`, `int8_qdq`, `int16x8`) |
| `units.h` | `Quantity`, `Direction`, `UnitInfo` — resolves a unit token into symbol, quantity, and which way is better; `formatScaledValue()` picks the display SI prefix |
| `json.h` | Minimal JSON DOM parser (the writers stream text), and `jsonSerialize()`, which writes a parsed value back: what keeps an `ext` whole |
| `path_scrub.h` | `scrubPaths()` / `scrubArgv()`: a path without the user's or the install's name in it, for every log entry, a reading's `reason` and a shared file's argv; `fileNamesOnly()`, a path cut to its file name, for a backend's `reason` (docs/format-v4.md § Never recorded) |
| `host_info.h` | The machine a run happened on, never its owner: the document's `SystemInfo` (`probeSystem()`), whether it is an SoC (`systemIsSoc()`, `deviceTreeSoc()`) and `RunConditions` (`probeConditions()` as a run starts, `finishConditions()` as it ends, `setHostFacts()` for what only the app reads) |
| `logger.h` | `LogEvent` + `logger` abstract base — result-scope API, `log()`/`note()` diagnostics, single `onEvent()` hook, accumulated `doc` |
| `run_log.h` | `RunLog` — one run's diagnostic stream: the process's `LogSink`, the document's `log`, the `<output>.log` sidecar, the size cap; in a `run` worker it relays every entry to the supervisor (`relayTo()`), whose RunLog records it unrendered (`relayed()`) |
| `run_checkpoint.h` | `RunCheckpoint` — what a run has finished, kept as `<output>.partial.json` (an `xpupeak/run-partial` document + `progress`, with the part in flight's `resumed` record) and rewritten as each Benchmark, device and backend finishes, and before the run waits at a boundary between readings, so a run that dies, or is cancelled, can be continued; in a `run` worker it relays its writes and each Benchmark admitted instead (`relayTo()`), and the supervisor's writes the run with the worker's part (`relayed()`) |
| `run_resume.h` | `--resume`: `loadResumePlan` / `resumeOptions` / `seedResume`, which the run (`run_host.h`) calls in that order to continue a run from its checkpoint (named by its own path or the result's) into the same document, then `RunCheckpoint::partRecord` for the part's `resumed` record |
| `json_writer.h` | `JsonWriter` — the one streaming JSON emitter (pretty / one-line records / compact) behind the document, the inventory and the sidecar; `jsonEscape()` |
| `logger_text.h` | `LoggerText` — indented/aligned text rendering to an injectable `std::ostream`, each device's header its card's rows (`deviceRows()`), + the `--compare` note beside each row (CLI); `printRunSummary()` (`--summary`) and `printRunCompare()` (`--compare`'s report), the run's text reports once it is saved |
| `inventory.h` | `InventoryDevice` (a `DeviceDescription`, and once linked its `processor` and `link`), `BackendInventory` (its devices flat, `warnings`, `notes`, and `unavailable()`, why it has none), `inventoryDeviceResult()` (a listed device as a run's), `InventoryHardware` and `linkInventory()` (a listing linked as a run links), `resolveProcessorSelectors()` (`--devices gpu0`), `inventoryToJson()` (the GUI catalog, its hardware beside it), `writeInventoryBackends()` (the same array inside a verbose run document) and `printInventory()` (`--list-devices`, by processor, in the presenter's words) |
| `form_race.h` | `xpupeak::FormRace` — two spellings of the same work timed point by point, the faster reported; the rule that settles a race early (Core ML's weight layouts, the Vulkan, OpenCL and oneAPI compute peaks' sub-group widths, where only a clear loser drops out). `xpupeak::MultiFormRace` — the same rule over more forms, for work with more than one choice (LiteRT's int8 operators and GPU kernel policy) |
| `answer_check.h` | `xpupeak::AnswerCheck` — whether an ML runtime's answer is right: the line the ONNX Runtime, Core ML and LiteRT backends share (`kWrongAnswerPpm`, 50% RMS, and why it sits there), the figure (`judgeAnswer`), and the reasons a refused rate row (`wrongAnswerReason`) and a wrong answer's accuracy row (`wrongAnswerRowReason`) give. What a weight-only kernel multiplied in, by the size of its answer's error (`weightOnlyMultiply()`, `kActivationRoundingPpm`, `kWiderTotalPpm`), for one no check product settles. Whether a device holds fp32 at half width, from its fp32 answer and its timings (`Fp32Width`, `fp32HeldNarrow()`, `fp32HeldNarrowEvidence()`), and whether an fp32 row was multiplied in a narrower type, which marks it `precision: reduced` (`markFp32Reduced()`). Each backend measures and memoises its own checks in its `numeric_error.cpp`. Also the read-back of a rate row's own reduced row: `nonFiniteReason()`, the bit test for NaN and infinity and the reason it withholds a timing with, each backend naming its unit |
| `arith_proof.h` | Whether an answer shows the arithmetic its row is named for (*What a row's data type claims*): the probes `CancelProbe`, `AbsorbProbe`, `OperandWidthProbe` and `ExactSumProbe`, each writing its operands in the caller's types and layout and judging the product handed back (`ProductView`); their verdicts `ArithProof` and `TotalProof`; `totalAcc()`, the `acc` a total gives; `cpuLacksArithmetic()`; and the words every backend shares (`unprovenReason()`, `refutedReason()`, `cpuLacksReason()`, `ranWiderReason()`, `totalClause()`, `proofSummary()` for the log) |
| `ml_block.h` | What the transformer block's prompt rows, and the weight-only accuracy rows, say of their kernel, in one wording for the three ML runtimes: `MultiplyShown` by a check product (`multiplyByProof()`) or by the error's size (`multiplyByError()`), `nameWeightOnly()`, `provenKernel()`, `floatKernel()` |
| `float_formats.h` | The narrow formats the ONNX Runtime, Core ML and LiteRT models store, to and from fp32 bit for bit: fp16 (`floatToHalf()` / `halfToFloat()`, the hardware's on AArch64, with `floatToHalfBits()` / `halfBitsToFloat()` the definition and `halfConversionsAgree()` the check), bfloat16, float8 E4M3FN and E5M2. One rounding everywhere: nearest-even, subnormals kept, float8 saturating at its largest finite value. Also `hash32()`, the integer mix the operand values come from |
| `ml_ladder.h` | The bounds the ONNX Runtime, Core ML and LiteRT ladders share, with the evidence for each: `kMlMaxIters` (a timed batch's iteration cap), `kMlMaxChainCreateUs` (gemm's compile cap, and ONNX's for every graph), Core ML's and LiteRT's `kMlMaxCreateUs` / `kMlMaxBlockCreateUs` / `kMlCreateGrowthFactor`, and `mlPredictCreateUs()` with `kMlCreateGrowthFloor` (the next size's compile, predicted from the last two), `mlPredictRowsCreateUs()` (a graph that grows only in its rows); `warmAndProbe()` (a rung's warm-up and probe), `ladderDropEnds()`, `LadderPlateau`, `gpuRunCapUs()` and `mlLadderScouts()` |
| `ml_stream.h` | `mlStreamPlateau()` -- the ML runtimes' main-memory rule: the 64 MB-doubling rungs and their one depth (`mlStreamRungShape()`), the marginal rate, the plateau test (`kMlStreamPlateauTie`), the compile cliff that ends a form's ladder (`kMlStreamCreateGrowthMax`), the race over a backend's probe spellings, the skip when no plateau is found; `mlStreamNote()`, the row's description. A backend passes "build and time one run of S weight bytes in form f under this build plan" and "does S fit" |
| `ml_build.h` | The ML runtimes' build guard: `MlBuildPlan` (`predicted()`, `first()`, `doubling()`), `MlBuild` (refuses a build predicted past its cap, times and records the one it makes, the uniform skip status and reason), `mlBuildUnguarded()` (each session constructor's check), the per-device `MlBuildHistory` (`MlBuildDevice`, `mlBuildHistory()`, `latest()`, `latestBuilt()`, `slowestOverrunCoveredBy()`, `buildUs()`, `mlPlanFrom()`), and the graph sizes the overrun rule compares (`MlGraphSize`, `mlGraphArith()`, `mlChainSize()`, `mlConvSize()`, `mlBlockSize()`, `mlStreamSize()`, `mlTransferSize()`) |
| `dynlib.h` | `dynOpen()`/`dynSym()` — load-on-demand vendor libraries, so the shipped binary needs only the GPU driver; `dynIsLoaded()` asks whether a library is already mapped, loading nothing (on POSIX it drops only the reference its own query took). No close: a handle stays mapped for the life of the process, even one that turned out to be the wrong file (the header has the exit crash that proved it). `dynBind()` resolves one entry point of a loader's X-macro list into its function pointer, collecting the required ones it lacks |
| `runtime_library.h` | `xpupeak::RuntimeLibrary` -- the library a runtime a person can choose is loaded from (ONNX Runtime, LiteRT, WebGPU): the choice, fixed by the first library that loads, with a later one `pending()` until the next start; a chosen file opened by its absolute path alone, else the backend's default search (`open()`), and why an attempt failed. `macLibrarySearch()`, the macOS places a library name is tried in. Each backend keeps its own search list, symbol table, version probe and mutex |
| `backend_registry.h` | `BackendEntry` and `backendRegistry()`: every backend in this build, sorted by `Backend` -- the one list both hosts iterate; an entry's `configure` sets the run's options for the runtime the backend loads, its `runtimeStatus` writes that runtime's state for the app's settings. `backendEntry<P>()` fills an entry from a backend class, for the function its public entry header declares (`vulkanBackend()`, `include/vulkan/vulkan_backend.h`), so the registry sees no backend class or SDK header |
| `run_host.h` | `runBenchmarks()` and `RunHost`: the one run both hosts drive, from `--resume` to the save, and what a host gives it (its logger per backend, how an entry between backends is shown, where a refusal goes, an optional `ready` step, and `relayEvent` for the events a backend's worker sends of the host's own -- the app's); `runBackendHere()`, one backend in this process, which the run and a `run` worker share; `configureBackends()`, `enumerateBackends()` (each backend in a `list` worker when a launcher is set) |
| `run_workers.h` | One process per backend on desktop: `setWorkerLauncher()` (the CLI sets itself, unless `--in-process`; the app's bridge its `xpupeak-engine` host, `src/ffi/engine.cpp`; Android and iOS have none, `workersInThisBuild()`), a worker's hidden argv (`--worker list|run <backend> … --channel <n> -- <the run's options>`), a `run` worker's seed on its stdin (a checkpoint document: the run's evidence key and clock, the backend's progress, an armed crash) and its frames (`L` a diagnostic, `I` the inventory with its raw identity, `R` the runtime status, `A` a Benchmark admitted, `B` / `C` a risky step begun and over, `P` the backend's part in checkpoint form, `D` done, `E` an event of the host's own -- `sendWorkerEvent()`, the app's), control lines on its stdin; `runWorker()`, the worker's side, given the host's `RunHost`; `listInWorker()` and `runInWorker()`, the supervisor's, where a `list` worker that ends without `D` leaves its backend unavailable, and a `run` worker's keeps the readings of its last `P`, and is started again with its crash armed when it died in a Benchmark (a `crashed` row in its place) or with its step armed when it died in a risky step outside one (`armed_steps`: the step passed over, its answer refused), else leaves an Error on the log, the backend `failed` in `backends`, and the run going on; `workerRuntimeStatus()` |
| `console_mute.h` | `xpupeak::ScopedConsoleMute` -- a vendor runtime's console output silenced for a scope, or captured onto the run's log under `--verbose` |
| `coreml_cache.h` | `xpupeak::purgeCoreMLCompileCache()` -- this process's Core ML compile cache, which never evicts, removed by the backends that fill it |
| `keep_awake.h` | `xpupeak::KeepAwake` -- the machine held out of idle sleep for one run, per platform |
| `screen_hold.h` | `setHostOnScreen()` / `setRunPaused()` / `holdGate()` -- a run waits at its boundaries while the app is off screen or paused |
| `thermal.h` | `xpupeak::ThermalWatch` and `thermalGate()` -- a run waits while the OS says a phone is too hot |

## When You Change This Directory

- If you change the `Peak` interface → update all backend `AGENTS.md` files.
- If you add/remove a header → update this file's Key Files table.
- If you change result format → update `docs/format-v4.md`, marking the new
  key's class, and follow its *Compatibility* rules: add, never rename or
  repurpose. From the 4.0.0 release an addition raises
  `RESULT_FORMAT_MINOR` (`run_document.h`); `RESULT_FORMAT_VERSION` changes
  only for a break, which the rules exist to prevent. The loader ignores keys
  it doesn't know, and absent-means-default is the format's own convention. A
  major bump makes every file already saved unreadable, the GUI's whole run
  history included, so it also means bumping `formatVersion` in
  `app/lib/src/services/run_history_store.dart`, whose schema strings mirror
  `run_document.cpp`'s too.
- If you change benchmark enums → make sure all backends handle the new enum values.
