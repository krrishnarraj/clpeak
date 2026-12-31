# src/onnx — ONNX Runtime backend

`OnnxPeak`, built as `peak_onnx`.  ONNX Runtime fronts the vendors' AI
runtimes on every OS, so an execution provider is a device here.  It is the
route to the NPUs of Qualcomm, Intel, AMD and Apple.

Read `include/common/ml/AGENTS.md` first: the rules it shares with Core ML and
LiteRT.  This file is how ONNX Runtime differs.  The reasons, and what was
measured, are in comments beside the code.

## Quick Lookups

- Why a provider is missing from the list? → *Which devices are listed*
- A provider refuses a graph? → *Sessions*, then *Writing a graph*
- A provider crashes on a graph? → *Failures and fences*, and `NOTES.md`
- A runtime or a provider library someone chose? → *The runtime*, *Plugin
  providers*
- No row of a data type, or an `acc` that surprises? → `proof.cpp`

## Key Files

| File | Purpose |
|------|---------|
| `onnx_peak.h` | Every declaration: `OnnxPeak`, `onnx_ep_info_t` (one device), the ladder constants, the runtime's status |
| `onnx_peak.cpp` | `runAll()`, `enumerate()`, `onnxDescribe()`, and `kEpTable`, each provider's name and kind |
| `onnx_runtime.{h,cpp}` | Finding and loading the library, and the runtime setup |
| `onnx_plugin.{h,cpp}` | Providers shipped as libraries of their own |
| `onnx_winml.{h,cpp}` | Windows ML's catalog, which installs providers from the Store |
| `onnx_session.{h,cpp}` | `onnxCreateSession()`, each provider's options, the placement guards, the crash fences, device loss, `onnxHeldBytes()`, and which kernels ran.  The header documents every flag |
| `onnx_coreml_plan.{h,cpp}` | The Core ML provider's compute plan, read from its log |
| `onnx_threads.{h,cpp}` | `OnnxCallerPin`: where the thread that calls a CPU provider runs |
| `onnx_model.{h,cpp}` | `OnnxGraph`, which writes ONNX protobuf, and every model recipe |
| `onnx_probe.{h,cpp}` | The small probes asked as a device opens: which quantization scheme fuses, which live shape builds, which float width streams faster |
| `gemm_setup.{h,cpp}` | The table of formats (`onnxgemm::Variant`, with their dims) and the session builder that `gemm.cpp`, `conv.cpp`, the probes and the proofs share, with its probe and its timed batch (`probeRuns()`, `batchRuns()`) and the one operand generator (`fillTensor()`) |
| `proof.cpp` | What a provider's answer shows of its arithmetic |
| `gemm.cpp`, `conv.cpp`, `block.cpp`, `numeric_error.cpp`, `memory_bandwidth.cpp`, `transfer.cpp`, `dispatch_latency.cpp` | One test each.  `numeric_error.cpp` also has the answer check |
| `cmake/configure.cmake` | The option |

`include/onnx/onnx_backend.h` also declares the setters the app's settings
call.

## Identity and description

By `onnxDescribe()`.

- **Identity**: a CPU provider is the host CPU, an NPU provider the SoC's NPU,
  and a GPU the hardware device the runtime pairs with it, by its PCI ids and
  the identifiers in its metadata.  DirectML is one device per adapter
  (`onnxSplitByAdapter()`).  WebGPU picks an adapter by itself, so it is
  attached only where there is one discrete GPU.
- **Name**: the hardware device's own, else the NPU's unit name or the plain
  word.  `onnx_ep_info_t::displayName` is the provider, for the log alone.
- **Software**: the provider and ONNX Runtime's version, OpenVINO's
  `device_type` as `accelerator`, and a plugin's own version as `driver`.
- **Properties**: a plugin device's metadata, less `kHidden`.

## Which devices are listed

`onnxAvailableEps()` is what the runtime contains, and `onnxUsableEps()` what
can run here: each provider is asked, cheapest question first
(`onnxEpViable()`), and one that refuses is a verbose note.  The listing and
the run take the second.  OpenVINO is up to three devices: NPU, GPU, CPU.  An
NPU whose vendor library computes on the CPU is not listed
(`onnxEmulatedNpuReason()`).

## The runtime

- **It is loaded, never linked**, and never closed.  Only `OrtGetApiBase` is
  found by name.  iOS alone links it (`XPUPEAK_ONNX_STATIC`), since it loads no
  library from outside the app.
- **A library someone named is the only one tried.**  If it does not load, the
  backend is unavailable and says why.

**One runtime setup per process.**  The library, the Windows ML switch and its
folder are one setup, fixed by the first runtime that loads.  A later choice
waits for the next start (`onnxPendingSetup()`), or on desktop for the next
worker.  Two runtimes in one process crash, so there is one environment, made
once and never released.  LiteRT and WebGPU follow the same rule, through the
same `xpupeak::RuntimeLibrary`.

## Plugin providers

ONNX Runtime 1.22 takes a provider as a library registered on the environment,
the only form Qualcomm's now has.  `--onnx-ep NAME=PATH` names one, and
`--onnx-winml` adds what Windows ML's catalog offers.

- **The set may change between runs**, while no session is alive
  (`onnxSyncEpLibraries()`).
- **The devices come from the runtime**, one per provider and hardware device,
  not from `kEpTable`.
- **A provider XpuPeak has no options for runs with its defaults**: a person
  named that library.
- **A library added by hand replaces the catalog's copy** of its provider.
- **The catalog is a download**, so it is asked for and never on by default,
  and no status query opens it.  Its DLL is not shipped:
  `tools/fetch_winml.ps1`.

## Sessions

- **Every session comes from `onnxCreateSession()`.**
- **No fallback to the CPU**: every session on another provider sets
  `session.disable_cpu_ep_fallback`, so a graph it cannot take whole fails to
  build.  A provider that falls back inside itself is invisible to that.
- **The Core ML provider does exactly that**, so its compute plan is read from
  its log and judged by the Core ML backend's rule.  Its compile cache is
  purged after its tests.
- **A provider's options are in one place**, `appendProvider()`: they are part
  of what is measured.  A built-in provider with none there is refused, never
  run with defaults.
- **When a provider refuses a graph, look at what ONNX Runtime rewrote it into**
  before concluding that it lacks the operator.  `--verbose` shows which
  provider took each node.
- **A CPU provider's `Run()` calls all come from one pinned thread**
  (`OnnxCallerPin`), and no session sets thread options of its own: the pin is
  worked out from the pool the defaults build.

## Failures and fences

- **`onnxFailureStatus()` alone turns a runtime's reason into a status.**
- **A lost device ends its provider's tests** with one error
  (`onnxDeviceLost()`), and a ladder drops a size timed as it happened: such a
  run can still return success.
- **A graph a provider crashes on is never built.**  A fault of a format is
  fenced in `onnxProviderFenceReason()`, which every test inherits.  A fault of
  one test's graph is fenced in that test (`variantFence()` in `block.cpp`).
  `NOTES.md` lists each.
- **Every probe made as a device opens is a `riskyStep()`** per format, so an
  unknown crash costs that format and not the device.

## Writing a graph

- **An opset belongs to its model.**  The default is 17, which the oldest
  runtime takes.  A new data type raises its own model's
  (`onnxOpsetForDtype()`), so that an old runtime loses that row alone.
- **Use `OnnxGraph::reduceMax()`**, never `ReduceMax` directly: its axes moved
  in opset 18.
- **No optional operator behaviour**, broadcasting above all: one node a
  provider declines fails the whole session.  Where a graph runs on one
  provider and not on another, suspect this before the operator.
- **A model stays under protobuf's 2 GiB** (`kProtobufCeiling`).
- **The runtime scalar enters before the work**, because a vendor's compiler may
  evaluate a graph of constants whatever ONNX Runtime was told.  The forms are
  `OnnxLiveShape` (`onnx_model.h`), and the probe keeps those that build.  A
  rung that took no longer than an empty graph was evaluated, and is refused
  (`FoldCheck`, `ml_gemm.h`).
- **In a QDQ graph** every scale is a build-time constant, nothing stands
  between a dequantize and its matmul, and the output is quantized and
  dequantized again.
- **The block's weights have half the range of gemm's** (`blockWeights`), which
  keeps its feed-forward layer inside fp16.

## What ran

- **A quantized row profiles one run and looks for the failure**: a bare
  floating-point `MatMul` beside the dequantize nodes.  No int8 scheme fuses on
  every provider, so the probe tries signed, then unsigned.  This is a first
  filter, and the proof decides: where no signed answer is int8's, gemm tries
  unsigned (`OnnxPeak::gemmProbe()`).
- **A 16-bit float row needs its multiply at that width**
  (`onnxWidenedReason()`), by the host CPU's features and by the profile's
  input types, since neither covers the other.
- **An integer kernel can be proven and still saturate** on full-range weights,
  as on an x86 CPU without VNNI.  The `int8_qdq` accuracy row shows it.

## Tests

- **gemm** climbs, and where its square ladder fell off tries tall layers
  (`kTallCliffShare`).  `nvfp4` is a single multiply, and has no accuracy row.
  int8 races MatMul layers against 1x1 convolutions, and the accuracy row reads
  the winner.
- **numeric-error is fixed at 1024**: the depth is part of what its error means.
  Its reference is the CPU provider's fp32, and `widen()` must know every data
  type the rows use.  A format gemm saw evaluated early loses this row too.
- **The block** has three forms of projection: plain, weight-only and QDQ.
  Attention and the cache keep the arithmetic width in every row, so two rows
  differ by the projections alone.  Its fusion probe and its scout run at 64
  tokens and are never rows.
- **The dispatch and memory tests pick the float width the provider streams
  faster** (`onnxStreamDtype()`).
- **Transfer tensors are `[rows, kOnnxTransferCols]`**, never flat.

## When You Change This Directory

- A benchmark → `include/common/AGENTS.md` § Adding a benchmark, as a `phase()`
  in `runAll()`.
- A data type → its `Variant` in `gemm_setup.cpp`, its accuracy row and its
  `widen()` case in `numeric_error.cpp`, and its opset in
  `onnxOpsetForDtype()`.
- A provider → `kEpTable`, and its options in `appendProvider()`
  (`genericEpOptions()` for one named by strings).  With the first alone it is
  listed and refuses to run.
- The runtime's version → `tools/update_runtimes.sh`, never by hand, and a look
  at whether `kMinApiVersion` is still the oldest worth supporting.
