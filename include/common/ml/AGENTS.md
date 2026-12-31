# include/common/ml — What the three ML backends share

The ONNX Runtime (`src/onnx`), Core ML (`src/coreml`) and LiteRT
(`src/litert`) backends reach their hardware through a vendor runtime that
compiles whole graphs, and they measure it one way.  The rules below hold in
all three.  What a test asks for, counts, says and refuses is written here
once; a backend's file builds the graph, times it and says what its runtime
did.  Each backend's `AGENTS.md` says only how it differs, and each header here
has the reasons and the measurements behind its numbers.

| File | What it holds |
|------|---------|
| `ml_ladder.h` | A rung's warm-up and probe (`warmAndProbe()`), its time budget, the caps on iterations, compiles, one pass and one GPU run, the prediction of the next compile, the best of a climb and when it ends (`LadderPeak`), and the reason it gives for having no reading (`LadderFailure`) |
| `ml_build.h` | The guard every session is built through: plans, caps, the per-device build history, graph sizes |
| `ml_gemm.h` | The chain gemm times, the widths its ladder climbs, the most a rung may hold, what the scout says of the first size, the prediction of a size's build (`ChainBuilds`), and whether a compiler folded the chain away (`FoldCheck`) |
| `ml_conv.h` | The convolution's two shapes, what they count and hold, one form's climb (`Climb`), the test's words |
| `ml_block.h` | The transformer block's layer, counts and points, when one is too slow or too large, its build plans and its rows' words; and what a weight-only or a prompt row says its kernel multiplied in |
| `ml_stream.h` | The main-memory `read` test: its rungs, its plateau, its race (`mlStreamPlateau()`), its row (`mlStreamRow()`) |
| `ml_transfer.h` | The transfer sweep: its sizes, its build plans, a direction's best |
| `ml_launch.h` | The launch-latency race of two smallest graphs, and its row (`mlLaunchRow()`) |
| `protobuf_writer.h` | The protobuf writer behind the ONNX and Core ML models (`Pb`) |
| `coreml_plan.h` | How a Core ML compute plan is read: the share that may run off the device, an operation's bare name |
| `answer_check.h` | Whether an answer is right (`wrongAnswerReason()`), finite (`nonFiniteReason()`), or fp32 in name only (`markFp32Reduced()`, `fp32HeldNarrow()`).  The CPU backend's Apple library rows use its figure too |

Also theirs, one directory up: `arith_proof.h` (the probes), `form_race.h`
(races), `float_formats.h` (fp16, bf16 and fp8 to and from fp32).

## Tests and rows

- **One device per unit, the same tests on each.**  An execution provider, a
  compute unit or an accelerator is a device.  All three backends run the same
  micro-graphs under the same `Benchmark` values: `gemm`, `convolution`,
  `numeric-error`, `transformer-block` (`.prefill` at a 512-token prompt,
  `.decode` at a 2048-token context), `global-memory-bandwidth`,
  `kernel-launch-latency`, `transfer-bandwidth`.  Every test is heterogeneous.
- **The peak is the row.**  A ladder's sizes, a race's losers and a duration
  that restates a rate are never rows; the description names the size.
- **A shared format has one word** (`fp16`, `int8_qdq`, `int8_weight`,
  `int4_weight`: `formatWord()`), so a block reading on one backend divides by
  a gemm reading on another.
- **The graphs are fixed.**  gemm is sixteen distinct square layers fed by a
  64-wide live seed (`ml_gemm.h`).  The block is one decoder layer: 2048 wide,
  16 heads, SwiGLU 5504 (`ml_block.h`).  Their sizes are changed there; a change
  to their operators is made in all three backends' models.

## Models

- **A model is bytes written by hand** (`onnx_model.cpp`, `coreml_model.cpp`,
  `tflite_model.cpp`): no converter, no shipped asset.  Operands are
  deterministic values in a small range, and every narrow format is rounded by
  `float_formats.h`.
- **Throughput graphs keep their operands resident.**  Weights and activations
  are constants, a runtime scalar keeps the compiler from evaluating the graph,
  and the result is reduced to one row with a max -- never a sum, which an
  optimiser may distribute over the product.  Only the transfer tests move
  anything large across the host boundary.
- **No value may come near its type's maximum**: the read-back below takes a
  NaN or an infinity as proof of a wrong graph.  A new graph keeps the margin.

## Timing and ladders

- **A test's file is a row and its steps.**  gemm and convolution have one
  struct per row and one per form's climb, the block one for all its rows; each
  struct's declaration lists the steps in the order they run.  The same step has
  the same name in all three backends (`mayRun`, `timeScout`, `climb`,
  `quickEnough`, `buildRung`, `timeRung`, `goesOn`, `fileRow`; the block's
  `validateVariant`, `timeForm`, `raceForms`, `filePrefill`, `fileDecode`), so a
  change to one is looked for in the others under that name.
- **A rung has three phases** (`coremlMeasure()`, `litertMeasure()`, and ONNX's
  `probeRuns()` and `batchRuns()`): an untimed
  warm-up, one timed probe, then `pickIters()` runs capped at `kMlMaxIters`.
  Where the budget affords one run, the probe is the measurement.  Launch
  latency passes a larger cap: there the per-run overhead is what is measured.
- **gemm and convolution double their size while each beats the best so far**
  (`kOnnxPlateauGain`; `kLadderGain` in Core ML and LiteRT).  They stop after
  two sizes that do not (`LadderPlateau`, which forgives cheap ones) or one that
  fell where the next would cost seconds a run (`ladderDropEnds()`).
- **Every bound is a pair**: a prediction before the session is built, and the
  measurement after.  There are three: one pass, which is a convolution or one
  multiply of a chain (`kLadderMaxPassUs`), one run on a GPU (`gpuRunCapUs()`,
  `--max-time-ml-gpu`), and the compile.
- **The first size is predicted from a scout** on a GPU or a CPU (a 512-wide
  chain, `mlLadderScouts()`), and on a GPU the block predicts its 512-token
  prompt from a 64-token one.  A scout is never a row.
- **No wall-clock deadline.**  A sweep cut short by an invented number is not
  comparable.  A line is set by what the next size costs, never by where one
  machine's readings settle.
- **Main memory is the slope of a plateau**, not a floor subtracted.  Every
  rung keeps one reduction depth, the bytes have to be most of the run
  (`kMlStreamMinByteShare`), and a ladder that ends with no plateau is a skip.
  Bytes are the weight's at its stored width.  The row is `{op: read}`, the key
  the native backends use.

## Building a session

- **Every build goes through `xpupeak::MlBuild`**: rung, fixed point, scout and
  probe.  Each backend's one session constructor refuses to build outside a
  guard.  An NPU compile cannot be stopped once it starts.
- **A build states its plan**: predicted from an earlier build
  (`MlBuildPlan::predicted()`, `doubling()`, `mlPlanFrom()`) or declared a
  first build (`MlBuildPlan::first()`).  One predicted past its cap is refused
  unbuilt, as `Skipped`.  One that overran ends a ladder, keeping that
  size's reading, and refuses a fixed point.
- **A build states its graph's size** (`MlGraphSize`), so an overrun counts
  against every later graph of the same test and arithmetic that is at least as
  large.
- **A point refused for its cap says nothing of the format**: it never marks
  the format refused elsewhere.
- **The logger writes a test's `sessions`** from the build history as the test
  closes.  No test writes it.

## Memory

**Gate on what a session holds, not on the tensor.**  The ceiling is
`memoryBudget()`; what is checked against it is the backend's own count
(`onnxHeldBytes()`, `litertHeldBytes()`, `coremlHeldBytes()`): every copy of
the constants plus every intermediate tensor.  A phone's OS kills the process
instead of failing an allocation.  A discrete GPU's own memory is a second
ceiling where the runtime reports it (`onnxDeviceMemoryShortfall()`).

## What may be published

Four checks stand between a timing and a row.

1. **Placement: it ran on this unit.**  Each runtime falls back to the CPU in
   silence, so every session on an accelerator proves where its work ran, by
   the runtime's own evidence, before it is timed.  One that fails is
   `Unsupported`, naming where the work went.  A ladder climbs past such a
   refusal below its first measured size (a planner keeps small work on the
   CPU) and stops at one above.
2. **Read-back: it computed something finite.**  gemm, convolution and the
   block read the reduced row the last timed run returned.  A NaN or an
   infinity withholds the timing as an `Error`.
3. **Answer check: it computed the right thing** (`answerCheck()`,
   `wrongAnswer()`).  Each backend's accuracy matmul, memoised per device,
   format and form, and asked by whichever test comes first.  A convolution row
   asks the product written as a 1x1 convolution, a block variant its
   projections' format.  A wrong answer withholds every rate row of the format
   as an `Error`, or drops the form from its race.  A check that could not be
   measured gates nothing.
4. **Arithmetic: it is the row's own type** (each backend's `proof.cpp`, over
   *What a row's data type claims* in `../AGENTS.md`), memoised the same way:
   - **A quantized row stands only in a form whose answer is exact**
     (`unprovenAnswer()`).  A form that fails leaves the race; with none left,
     or none that could be asked, the row is `Unsupported`.  Its accuracy row
     stays.
   - **fp16 and bf16 have no rate on a host CPU without that arithmetic.**
   - **An fp16 or bf16 row's `acc` is the total its answer shows**
     (`runningTotal()`).  A total that could not be read publishes the row,
     which says so.
   - **A matmul is asked at more than one depth** (`kProofDepths`), since a
     unit may round a deep sum in parts.  A proof found at a shallower one
     holds up to that width: gemm's ladder stops there, the block needs its own
     width, and the row says so (`depthClause()`).
   - **The block's prompt follows the same rules.**  Its token row claims
     storage and no arithmetic (`Variant::stored`), so it stands either way.
   - **A probe is the row's own operator over other operands**, the product
     handed back whole.  A change to a timed operator is made to the probe's
     too.

`Unsupported` is a claim about the format, in the runtime's own words and never
with an empty reason.  `Error` is about the run: a graph the runtime took and
got wrong, or a lost device.  `Skipped` is XpuPeak's own choice: a run or a
build past a bound it sets.

## What a row counts

- **An integer row counts `ops`, a float one, fp8 and fp4 included, `flops`.**
  A weight-only row's graph is float arithmetic over narrow weights, and its
  kernel may multiply either, so the answer decides, never a kernel's name
  (`weightOnlyKernel()`,
  then `multiplyByProof()`, or `multiplyByError()` where no check product can
  be asked).  Unreadable counts as flops and says so.  The text and `acc` come
  from `nameWeightOnly()`.
- **An `ops` row of the block counts its projections alone**
  (`projectionFlops()`); a `flops` row counts every matmul (`blockFlops()`).
- **The decode row counts the bytes the model stores**: weights in their stored
  format plus the cache at the width it is held in (`weightBytes()` +
  `kvBytes()`), never fp16-equivalent bytes.
- **fp32 held at half width is counted at two bytes.**  It takes both findings,
  16-bit rounding and half the bytes moved (`fp32HeldNarrow()`), never either
  alone.  A bandwidth race drops fp32 there instead.
- **fp32 multiplied in something narrower takes `precision: reduced`**
  (`markFp32Reduced()`), on the rounding alone.
- **An accuracy row reads the arithmetic, not the format.**  Its reference
  multiplies the values the device was handed, already rounded.  There is one
  per format the rate rows ask for, with that row's label and dims, and it
  stays where the rate was refused as unproven.

## Races

**Race the spellings and name the winner; key nothing on a name.**  Where a
runtime takes two ways of writing the same work, the test times both and the
row's `form` names the faster (`FormRace`, `MultiFormRace`).  Everything that
moves a number is measured.  A table that names a provider, a unit or a vendor
says only how to register it, what to call it, or which graph crashes it
(`NOTES.md`).

## Reading dims

A format's dims are written once per backend (`onnxgemm::Variant::dims`,
`coremlWeightDims()`, `litertFormatDims()`), so its tests cannot drift apart.
What each test adds:

| test | dims |
|---|---|
| `gemm` | the format's, `problem_size` (the layer width it peaked at), `form` where spellings raced |
| `convolution` | the format's, `form`: `conv3x3s2` or `conv1x1`.  The file's own `DType` is a table row, so qualify `xpupeak::DType` |
| `transformer-block` | the format's, `phase`, `context` (512 or 2048), `form`: `explicit` or `sdpa` (`pointDims()`) |
| `numeric-error` | its rate row's |
| `global-memory-bandwidth` | `op: read`, `form` |
| `transfer-bandwidth` | `direction` |
| `kernel-launch-latency` | `op: roundtrip`, `form`: `trivial_op` or `small_matmul` |

`acc` goes on the fp16 and bf16 rows of gemm, convolution, the prompt and
numeric-error, and on weight-only rows not shown to multiply integers.

## Console output

The calls that print (session creation, compilation, the first run) are wrapped
in `xpupeak::ScopedConsoleMute`, so a runtime's words reach the run log and not
the results table.  A timed loop is never inside one.
