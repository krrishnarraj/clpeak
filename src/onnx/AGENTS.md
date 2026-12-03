# src/onnx — ONNX Runtime Backend Implementation

`OnnxPeak` class implementation: benchmarks run through ONNX Runtime
execution providers.  Built as `peak_onnx` static library.

This backend exists to reach **NPUs**.  Vendor neural accelerators (Qualcomm
Hexagon, Intel AI Boost, AMD XDNA, Apple Neural Engine) expose no ISA, no
kernel language, and no dispatch API — the vendor's AI runtime *is* the
lowest reachable level.  ONNX Runtime is the one layer that fronts all of
them on all five OSes XpuPeak targets, so an execution provider (EP) is
treated as a device here, exactly as a `cl_device_id` is in the OpenCL
backend.

## Quick Lookups

- Looking for the main class (`OnnxPeak` ctor, `runAll`, inventory, EP table)? → `onnx_peak.cpp`
- Looking for how the runtime library is found/loaded, or how `--onnx-lib` picks one? → `onnx_runtime.cpp` + `onnx_runtime.h`
- Looking for plugin providers (`--onnx-ep`), their registration on the environment and the OrtEpDevice enumeration? → `onnx_plugin.cpp` + `onnx_plugin.h`
- Looking for the Windows ML catalog (`--onnx-winml`), which installs vendor providers from the Store? → `onnx_winml.cpp` + `onnx_winml.h`
- Looking for session creation / per-EP options / the CPU-fallback guard / the crash fence? → `onnx_session.cpp`
- Looking for where the thread that runs a CPU provider's graphs is placed? → `onnx_threads.cpp`
- Looking for how models are built without protobuf? → `onnx_model.cpp` + `onnx_model.h`
- Looking for the MatMul benchmark? → `gemm.cpp`
- Looking for the convolution benchmark? → `conv.cpp`
- Looking for the softmax / norm / gate benchmark? → `activation.cpp`
- Looking for the host-transfer benchmark? → `transfer.cpp`
- Looking for the dtype-accuracy benchmark? → `numeric_error.cpp`
- Looking for the transformer-block benchmark? → `block.cpp`
- Looking for the bandwidth / dispatch-overhead benchmarks? → `tensor_bandwidth.cpp`, `dispatch_latency.cpp`
- Looking for the vendored C API header? → `third_party/onnxruntime/`

## Key Files

| File | Purpose |
|------|---------|
| `onnx_peak.cpp` | `OnnxPeak` class: `applyOptions()` (takes `--max-time-ml-gpu`), `runAll()`, `enumerate()`, plus `kEpTable` — the EP → display-name/type map and `onnxAvailableEps()`; `onnxDescribe()`, each device's description (*Identity and description*) |
| `onnx_runtime.cpp` | `ortRuntime()` — dlopens the runtime and resolves the `OrtApi` table; the runtime setup, fixed for the process by the first runtime that loads: `onnxSetLibraryOverride()` (`--onnx-lib` / the FFI setter), `onnxSetWinml()` and its accessors, `onnxPendingSetup()` (a choice waiting for the next start); `onnxLoadDiagnostic()`; `XPUPEAK_ONNX_STATIC` swaps the dlopen for a direct `OrtGetApiBase()` call on iOS |
| `onnx_session.cpp` | `onnxEnv()`, `onnxCreateSession()`, `onnxStatusText()` — per-EP registration options, the CPU-fallback guard and the placement guard; `onnxDeviceLost()` / `onnxFailureStatus()` — the device-loss latch and the one place that decides whether a refusal is a capability fact (`Unsupported`) or a dead device (`Error`); `onnxProviderFenceReason()` — the graphs a provider crashes on rather than declines, never built; `onnxNonFiniteReason()` — the read-back every ladder makes of the row its timed runs returned; `onnxHeldBytes()` — what a session holds, every memory gate's count |
| `onnx_threads.{h,cpp}` | `OnnxCallerPin` -- on a CPU provider, the thread that calls `Run()` pinned to the CPUs ONNX Runtime's intra-op pool leaves free, read from one trivial session, for that provider's tests (see "On a CPU provider, the calling thread takes the core the pool leaves it") |
| `onnx_coreml_plan.{h,cpp}` | The CoreML provider's compute plan, parsed from the lines it logs under `ProfileComputePlan=1`, and the 5%-of-cost judgement that refuses a session Core ML ran on the CPU under the Neural Engine's name; pure string handling, no Apple headers |
| `onnx_plugin.{h,cpp}` | Plugin execution providers (ORT 1.22+): the configured library set (`onnxSetEpLibraries`), `onnxSyncEpLibraries()` (called by `onnxEnv()`: brings the environment's registrations in line with the set, the Windows ML providers included), `onnxPluginDevices()` (one device per `OrtEpDevice` a plugin serves) and `onnxAppendPluginDevice()` (the `_V2` append) |
| `onnx_winml.{h,cpp}` | Windows ML's execution-provider catalog through the flat C API of `Microsoft.Windows.AI.MachineLearning.dll`, dlopen'd: enumerate, install from the Store, read each provider's library path — which then registers like any `--onnx-ep` library |
| `onnx_model.cpp` | `OnnxGraph` — emits ONNX protobuf wire format directly, and `reduceRows()`, the one-row reduction every resident graph ends in, in any `OnnxReduceView` (2-D, a rank-4 view for a provider that refuses the 2-D form, or `TwoStep` — each row's maximum, then theirs, one value, which only `onnx-gemm` takes, only where the probe timed it faster and only on a live shape, since TensorRT evaluates a constant product reduced to one value at build time; `onnxReducedDims()` is the output's shape); `onnxMatMulModel()` / `onnxQdqMatMulModel()` recipes (either spelled as a 1x1 convolution) and `onnxWeightOnlyMatMulModel()`, and the resident-GEMM ones, which take an optional chain of further layers; fp16/bf16 scalar conversions; `onnxOpsetForDtype()` / `onnxMinOrtApiForOpset()` |
| `onnx_probe.{h,cpp}` | `onnxProbeGemmCache()` — the 32³ probe every matmul-shaped test consults: per variant, which quantization scheme fuses and which live shapes build; `onnxPrefersRank4Reduce()` — the providers that refused a 2-D row reduction and took the rank-4 view, learned by whichever test met it first; `onnxGemmReduceView()` — the view `onnx-gemm` reduces in, raced once per provider and product dtype on the activation test's reference graph (OpenVINO's GPU runs the column maxima on a reference kernel, 10.7 ms of a 52 ms request on an Arc A380, and the row maxima in 0.74); the streaming-width probe, `onnxStreamDtype()` / `onnxStreamBps()` / `onnxFp32Narrowed()` (fp32 is a candidate width only where its GEMV result is fp32-accurate or it moves all four bytes — neither streaming 1.5x fp16's rate per credited byte nor taking fp16's own time at its shape — so a provider holding fp32 at half width gets fp16, and the block's fp32 decode row is credited the two bytes an element it moves); the fold record; `onnxEpViable()` |
| `gemm_setup.{h,cpp}` | The variant table, operand generator and resident-session builder shared by `gemm.cpp` and `onnx_probe.cpp`, plus `liveShapesFor()` — which `OnnxLiveShape`s a row may be built in, most preferred first |
| `gemm.cpp` | `runGemm` (`--gemm`) — MatMul peak, measured as sixteen distinct square layers chained in one dispatch and swept over layer width (NVFP4 alone is a single multiply), then — only where the square ladder fell more than 10% short of its best at a wider rung (`kTallCliffShare`) — tall rungs: half-width layers fed four times the rows, doubling while they gain. One test, `onnx_gemm`: fp32 + fp16 + bf16 + fp8 e4m3/e5m2 + fp4 e2m1 + fp4/int4/int8 weight-only in flops (the int8 row is the Core ML and LiteRT ladders' `int8_weight`, so the three line up), int8 QDQ carrying its own `ops` unit, twice: as MatMul layers and as 1x1 convolutions (`int8_qdq_conv1x1` — an NPU compiler's convolution path can be the faster int8 one; `kIntVariants` has the numbers).  A size refused with the 2-D reduction is rebuilt with the rank-4 one |
| `transfer.cpp` | `runTransferBandwidth` (`--transfer-bandwidth`) — host→device bandwidth, swept, plus the full offload round trip |
| `activation.cpp` | `runActivation` (`--activation`) — SiLU, softmax and LayerNorm throughput in GB/s at `onnx-tensor-bw`'s three working-set sizes, each net of a reference graph that scales, reads and reduces the same tensor with no operation applied; the reference is measured once per size and shared by all three.  Element width from `onnxStreamDtype()` |
| `conv.cpp` | `runConv` (`--convolution`) — convolution peak, fp32/fp16 (bf16 is unexpressible: Conv-11 admits only fp16/fp32/fp64, and that schema check fails before any provider sees the graph) × the 3×3-at-stride-2/1×1/depthwise3×3 shape trio (`dtype_label_shape_label` rows; `kShapes` says why the 3×3's stride is 2), each swept over feature-map size |
| `numeric_error.cpp` | `runNumericError` (`--numeric-error`) — relative RMS error per dtype vs an fp32 CPU-EP reference, in ppm, one row per gemm row but `nvfp4`; and the answer checks behind every rate row (`OnnxPeak::answerCheck` / `wrongAnswer`: per provider and gemm label, `nvfp4` included, and `fp32_conv1x1` / `fp16_conv1x1` for the convolution rows) |
| `block.cpp` | `runBlock` (`--transformer-block`) — one fixed transformer decoder block in both regimes, at each precision a model ships in (`kVariants`: fp16, bf16, fp32, int4/fp4/int8 weight-only, int8 and float8 QDQ, int8 KV cache). Three scopes, one unit each: `onnx-block-prefill` (flops, int8_qdq `ops` per-reading), prompt ladder; `onnx-block-decode` (bps), `onnx-block-latency` (s, prefill pass + context ladder).  `variantFence` — the graphs only this test provokes a crash with, never built.  The `int8_qdq` prompt runs its float parts at whichever of fp16 and fp32 the provider takes faster |
| `tensor_bandwidth.cpp` | `runTensorBandwidth` (`--tensor-bandwidth`) — GEMV against a resident fp16 weight matrix at three sizes (bps) |
| `dispatch_latency.cpp` | `runDispatchLatency` (`--kernel-launch-latency`) — per-submission overhead and session-creation cost (s) |

## Identity and description

Each provider's device is described once, by `onnxDescribe()` in
`onnx_peak.cpp`, called by both `enumerate()` and `runAll()`'s
`beginDevice()`, so the listing, the catalog and a run say the same
(include/common/AGENTS.md § What a backend describes at `beginDevice()`).

**Who it is** (read by `include/common/hardware_link.h`): a CPU-class
provider is the host, an NPU-class one -- QNN's HTP, Vitis AI, CoreML,
OpenVINO's NPU, a plugin's NPU, all typed `npu` (`classRank()` ranks them
with the accelerators) -- the SoC's NPU, and NNAPI the SoC, on no one unit it
names.  A GPU is linked by the hardware device the runtime pairs with it: a
plugin device's own, and a built-in provider's where the environment pairs
exactly one (`onnxAttachBuiltinHardware()` in `onnx_plugin.cpp`) -- its PCI
ids and vendor (`facts.vendor_name`), and from its metadata the CUDA
plugin's `pci_bus_id`, DXGI's `LUID` and OpenVINO's `DEVICE_PCI_INFO`,
`DEVICE_UUID` and `DEVICE_LUID`.

**How it is reached** (`software`): `provider` and ONNX Runtime's `version`;
a built-in OpenVINO's `device_type` as its `accelerator`; a plugin
provider's own version (its `version` metadata) as its `driver`, and no
driver for a provider the runtime has built in.

**Properties**: a plugin device's metadata, the only inventory an NPU
offers, less `onnxDescribe()`'s `kHidden` -- what identity and facts read,
the provider's version and path, and bus and batch trivia.  A built-in
provider has none.

## The runtime is dlopen'd, never linked (except on iOS)

Only `OrtGetApiBase` is resolved by name; everything else comes through the
`OrtApi` function-pointer table it returns.  A machine without ONNX Runtime
gets a one-line "library not found" note and no rows — the same shape as a
missing GPU driver.

**Choosing a runtime.** `--onnx-lib PATH`, `xpupeak_set_onnx_library()` on the
C ABI (what the GUI's settings screen calls, since
`xpupeak_copy_backend_catalog_json()` takes no arguments and enumeration is
what loads the runtime), then the platform's conventional names.  **A named library is authoritative**: if it will not
load, the backend reports itself unavailable rather than falling through to
whatever else is installed — a run labelled with one runtime and measured on
another is the mistake the setting exists to prevent.  `onnxLoadDiagnostic()`
carries the reason, and `onnxRuntimeStatus()` packages it for a UI.

**One runtime setup per process.**  The library, the Windows ML switch and
the Windows ML folder are one setup (`onnx_runtime.cpp`): the catalog's
folder can choose the runtime (the `onnxruntime.dll` beside it, when no
library is named) and decides which providers join it.  The first runtime
that loads fixes the setup for the process.  Until then a choice applies at
the next `ortRuntime()`, however many attempts that takes -- a library that
fails to load has set nothing up.  From then on `onnxSetLibraryOverride()`
and `onnxSetWinml()` record a choice without applying it, and
`onnxPendingSetup()` reports it: the status's `pendingRuntime`, a listing's
info line and a run's notes, and the GUI settings panel's inactive "Next
launch" block.  The desktop GUI enumerates and runs in a new engine
process each time (`src/ffi/engine.cpp`), so there a change applies to the
next enumeration; in the mobile GUI the saved runtime loads at startup, so a
change waits for the next launch unless nothing could be loaded.  The CLI
sets its options once, before anything loads, and never notices.

Two runtimes in one process is what went wrong before this rule, each time
somewhere else:

- **Handing a provider library to a second runtime.**  On Windows with the
  catalog on (a tester, 2026-09-24), 1.30 → DirectML's 1.24.4 left the
  enumeration that followed running forever, so every later choice queued
  behind it.  A provider library is the first runtime's for good: it is
  loaded by full path but resolves its own imports by module name, so one
  built on ORT's provider bridge binds to whichever
  `onnxruntime_providers_shared.dll` the process mapped first (and through
  it to that runtime's internals), and one still mapped after its
  environment unregistered it keeps whatever it set up against the runtime
  that loaded it.
- **Releasing the old runtime's environment**, which a switch had to do.
  Runtimes crash on their own teardown: the built-in WebGPU provider before
  1.25 aborts `ReleaseEnv` once it has made a device (ORT 1.24.4 for macOS,
  reproduced through the C ABI), and before 1.29 a plugin provider's
  teardown could read freed memory -- the likeliest reading of the GUI
  dying as it left DirectML's 1.24.4 for 1.30 with the catalog's providers
  registered.  `onnx_session.cpp` has the mechanics.

So `onnxEnv()` creates the process's one environment and never releases it;
a change of plugin libraries -- which stay live, being registered on the
runtime rather than chosen instead of it -- is synced onto it
(`onnxSyncEpLibraries()`: unregister what went, register what came).  Every
switch had worked with the catalog off, and so had turning it on under
either runtime.  Neither Windows failure has been re-tested since the rule.

**iOS is the exception** (`XPUPEAK_ONNX_STATIC`): Apple's official pod ships
`onnxruntime.xcframework` as a *static* framework, and iOS will not dlopen a
library that was not built into the app.  There the runtime is linked in,
`OrtGetApiBase` is called directly, and the override does nothing because
there is no second runtime to choose.

The build needs only the vendored header (`third_party/onnxruntime/`,
pinned to the ORT release in its `ORT_API_VERSION`), so no ONNX Runtime
installation is required to compile the backend.  `onnx_runtime.cpp` requests
`ORT_API_VERSION` and walks *down* to `kMinApiVersion` so a binary built
against a new header still runs on an older installed runtime.

**Never `dlclose` the runtime.** ONNX Runtime keeps worker threads alive; the
handle is deliberately leaked at exit.  Nor is a file that turned out not to
be an ONNX Runtime closed: `include/common/dynlib.h` has the exit crash a
dlclose of the wrong library produced.

**Ask for the right API version in one call.** ORT numbers its API after its
own minor version (1.23.x serves API 23), so `onnx_runtime.cpp` parses
`GetVersionString()` and requests that directly. Counting down from
`ORT_API_VERSION` instead makes ORT print `The requested API version [N] is
not available` once per failed attempt, straight to the console and below any
log level — six lines of it against a 1.23 runtime, before any test runs.

## Plugin providers: a library registered on the environment

**What a plugin holds on the environment is replaced after its run.**
Registering a plugin library makes ORT create a shared allocator on the
OrtEnv for each device the library serves (1.23+, `CreateSharedAllocatorImpl`
at registration), from the factory's own implementation -- for a GPU
provider, a device-memory pool -- and that allocator outlives every session.
On the RTX 5060 (ORT 1.30 with the CUDA provider built as a plugin and
passed through `--onnx-ep`) a run over plugin CUDA, then the built-in
TensorRT, then the built-in CUDA provider had every TensorRT graph with a
matmul or a convolution fail to build (its elementwise graphs, transfer
rows and trivial dispatch ran) and the built-in CUDA provider lose its
largest points, where each provider runs clean on its own: the signature
of device memory spoken for by something that had finished.  `runAll()`
therefore calls `CreateSharedAllocator` again for each of a plugin
device's memory types once its tests are done -- the API's own
create/replace, so the allocator registration made is destroyed, returning
what it held, and the device is left as registration left it for a later
run.  Whether that is the whole story is still to be confirmed on that box
with `--verbose -o`: the log carries the session errors TensorRT gave, and
the open-descriptor count after every provider, which is the other thing
a dead provider can have run out of (see the LiteRT backend's WebGPU loss).

A provider no longer has to be compiled into the runtime.  Since ONNX
Runtime 1.22 a separately shipped shared library exporting
`CreateEpFactories` can be registered on the environment by path
(`RegisterExecutionProviderLibrary`), after which the runtime enumerates
every hardware device the plugin can serve (`GetEpDevices`, one
`OrtEpDevice` per provider × device) and a session is attached to one of
them with `SessionOptionsAppendExecutionProvider_V2`.  This is not a
convenience: **Qualcomm's QNN provider only exists in this shape now**
(`onnxruntime-qnn` 2.x, a 60 MB zip with `onnxruntime_providers_qnn.dll`
and the whole QAIRT set beside it; Microsoft's built-in QNN packages end
at ORT 1.24.4), and it is how Windows ML hands out the vendor providers it
installs from the Store.  A stock runtime on a Snapdragon laptop reaches
the CPU and DirectML, and without this nothing else.

`--onnx-ep NAME=PATH` (repeatable; the FFI's
`xpupeak_set_onnx_ep_libraries`) names the libraries; `--onnx-winml
[PATH]` adds whatever the catalog resolves (below).  Three things differ
from a built-in provider, and `onnx_plugin.cpp` keeps all three in one
place:

- **Registration is on the environment, and stays live.**  The runtime
  setup is fixed per process, but the configured libraries are not:
  `onnxEnv()` syncs the set onto the process's one environment when it
  creates it and again whenever a change between runs (the GUI's Settings)
  bumps `onnxEpConfigGeneration()` -- `onnxSyncEpLibraries()` unregisters
  (and so unloads) what went and registers what came, and a library that
  stays keeps its answer, registered or refused.  The environment itself is
  never rebuilt (above).  The configured libraries register ahead of the
  Windows ML providers, so a library newly added between runs sends the
  catalog's registrations out first and they come back after it, minus any
  it stands for (below).  Every session must be gone by then: a library a
  session uses cannot be unregistered.  The status a settings screen reads
  (`onnxEpLibraryStatus()`) is what the environment registered and is empty
  after a change until the next enumeration; and a set that became empty is
  synced on the next enumeration even though nothing else would ask, or the
  old registrations would stand behind a status that no longer names them.
- **The devices come from the runtime, not from a table.**  A plugin's
  devices are the `OrtEpDevice`s registering its library added -- pointers,
  which the registration owns until it is unregistered, so each device's
  `library` is exact.  The provider name a device reports does not say
  which library serves it: a library registers under whatever name it is
  given (OpenVINO's ignores it), can serve more than one provider name, and
  two libraries can serve the same one.
  Each becomes one `onnx_ep_info_t` with `epDevicePtr` set, the hardware
  type from `HardwareDevice_Type` (NPU → Accelerator, GPU, CPU), the vendor
  and metadata the runtime reports, and `epDevice` a label ("NPU", "GPU#2")
  that keys the probe memos as OpenVINO's target does -- together with the
  library (its name and path), because a plugin can serve the very device
  a built-in provider of the same name does, and they are different builds
  (`epIdentity()` in `onnx_probe.cpp`).  The
  display name is `kEpTable`'s when the provider is known *and* the device
  is the one the table means -- QNN's HTP row is "Hexagon NPU", its GPU
  backend is not -- else built from what the runtime said ("QNN (Qualcomm
  GPU)").  A registered library that offers no device on this machine is
  reported as such: a plugin enumerates the hardware it can serve, and on
  the wrong machine that is nothing, which is the answer rather than a
  fault.  Plugin devices list first (accelerators, then GPUs), their
  CPU-class devices after the built-in accelerators.
- **The append is the V2 one.**  `appendProvider()` sends a device with
  `epDevicePtr` through `onnxAppendPluginDevice()`; the string-keyed append
  knows the built-in names only and answers "QNN execution provider is not
  supported in this build" for a plugin, whatever was registered.  The
  options are the same table (`genericEpOptions`): a plugin QNN takes the
  HTP options a built-in one does, with the backend chosen by the device's
  type (`backend_type` htp/gpu/cpu) -- or `backend_path` naming the
  `QnnHtp.dll` beside the plugin outright when it is there, so nothing is
  left to a loader search.  A plugin XpuPeak has no wiring for runs with
  the provider's own defaults: the person naming the library asked for
  exactly that, and the fallback guard still fails any session the
  provider does not take whole.

The API is gated on `rt.apiVersion >= 22`: an older runtime hands out a
shorter `OrtApi` table, so the slots must not even be read.  Registration
paths are UTF-8 at the C ABI and `ORTCHAR_T` (wide) on Windows; the
conversion happens once, at registration.  Verified on macOS against
Homebrew's 1.29 for the refusal paths (a runtime named as a plugin exports
no `CreateEpFactories`; a missing file; the built-in device set staying
untouched); a real plugin is a Windows or Android matter.

### The Windows ML catalog

On Windows 11 24H2 the vendor providers -- Qualcomm QNN, Intel OpenVINO,
AMD Vitis AI, NVIDIA TensorRT for RTX -- are Store packages that Windows
ML installs and updates, and the flat C API of
`Microsoft.Windows.AI.MachineLearning.dll` (`WinMLEpCatalog.h`:
`WinMLEpCatalogCreate` → `WinMLEpCatalogEnumProviders` →
`WinMLEpEnsureReady` → `WinMLEpGetLibraryPath`) says which fit this
machine, installs them, and returns each one's plugin library path.
`onnx_winml.cpp` dlopens that DLL -- named by `--onnx-winml PATH` (the
file or its directory), else found beside the loaded runtime or the
executable -- and every certified provider it makes ready joins the
plugin set under the catalog's own name (which is the registration name
Qualcomm's plugin requires, "QNNExecutionProvider").  Uncertified
providers are listed in the status and not registered, as Windows ML
itself does.  **A library added by hand stands for the catalog's copy of
its provider**: a catalog provider is left out when a configured library
took its name or serves a provider of that name, whatever name it was
registered under -- so the CLI and the GUI, whose registration dialog
suggests the catalog's names, list the same devices (`onnxSyncEpLibraries`
says why one copy).  The replacing library's status carries `replaces`;
the listing's info line and a run's notes say it, and the GUI shows it on
that library's row.  The DLL is not shipped with XpuPeak:
`tools/fetch_winml.ps1` downloads Microsoft's NuGet package and stages its
`runtimes/win-<arch>/native/` DLLs under `build/winml/<arch>/`, and with a
directory given to `--onnx-winml` and no `--onnx-lib`, the `onnxruntime.dll`
beside the catalog becomes the runtime (`winmlDefaultRuntime()` in
`onnx_runtime.cpp`) -- which is why the catalog is part of the runtime
setup.  `DirectML.dll` is staged too: that runtime delay-loads
it the moment its DirectML provider is attached, which the viability probe
does, and a delay-load with nothing to find is a structured exception,
not a refusal -- which is also why a runtime loaded by path gets its
directory put on the DLL search (`SetDllDirectory`, `searchBesideRuntime`).

Installing is a download of tens to hundreds of megabytes, so the catalog
is opt-in, the run says out loud when it is installing, and a status query
(`onnxRuntimeStatus`) never resolves the catalog -- it reads the memo the
last enumeration left (`onnxWinmlResolved`) or says nothing has.  The
resolution is memoized per Windows ML setup (`onnxWinmlGeneration()`) and
per runtime (the DLL search starts beside the runtime) -- one resolution
per process, since the catalog is part of the runtime setup and fixed with
it: switching it on after a runtime has loaded waits for the next launch.  The whole thing is a no-op off
Windows, where `--onnx-winml` still parses and the status says why it did
nothing.  Unverified on Windows at the time of writing: the flat C API was
transcribed from the 2.3.42 package's header and the DLL's export table,
and the first Windows 11 run is the proof.

## Verifying a row measured what its name says

The CPU-fallback guard proves the work ran on the right device. It cannot
prove it ran as the right *operation* — ONNX Runtime rewrites graphs before
executing them, and a provider that will not fuse
DequantizeLinear/MatMul/QuantizeLinear into a quantized kernel will instead
dequantize the operands and multiply in floating point. That produces a
perfectly good number which is not an int8 number at all, and publishing it
as one would flatter or penalise the wrong hardware in any comparison.

**A guard that is too tight is as bad as no guard.** Three of them shipped
too tight and each destroyed or invented a number on first contact with a new
provider: the folding check threw away a correct 124 TOPS int8 reading because
TensorRT's rate improves 9.4x across the ladder and it only allowed 8x; the
activation floor accepted a one-microsecond difference between two ~248 µs
measurements and published 17 TB/s; the transfer check called a real copy no
copy. Set the threshold against what the failure looks like — folding leaves
the time flat, an absent copy leaves it identical — not against what success
is assumed to look like.

`onnxCollectExecutedOps()` answers it directly: one profiled run, then the
kernel names ONNX Runtime recorded. The judgement is **inverted** — it looks
for the failure, not the success. A provider that executes ONNX operators one
at a time names each kernel and a fused quantized matmul appears as something
like `QLinearMatMul`, but a provider that compiles whole subgraphs reports one
opaque kernel of its own: TensorRT builds a working int8 engine and calls it
`TRTKernel_graph_xpupeak_7216741020808563463_0`. Matching known good names
rejected that. What a *failed* fusion leaves behind is unmistakable, though —
a bare floating-point `MatMul` beside the dequantize nodes — so that is what
is tested for. Anything else ran as the provider's own quantized kernel, and
the fallback guard rules out its having run on the CPU.

That kernel name carries a hash of the graph, so it never reaches a result
row; the description says "a kernel it compiled itself" instead. `gemm.cpp` runs it once for the
quantized variant at the smallest size (the fusion decision does not depend
on size) and reports the row as unsupported, naming what actually ran, when
no integer matmul kernel appears. When one does, the row's description names
it — the M1 Pro CPU EP reports `QLinearMatMul`, so its 1.6 TOPS is real.

**No single quantization scheme fuses everywhere**, which is why the check
also chooses one. A Threadripper reported no fusion where an M1 running the
same code fused to `QLinearMatMul`: the graph used signed activations, and
while ARM's MLAS does S8S8 natively via SDOT, x86 without VNNI implements
only U8S8 and declines the signed form. Switching to U8S8 then broke
TensorRT, which rejects unsigned activations outright (`Found unsupported
input type of UINT8`) and requires a zero point of zero.

So the probe tries signed first, then unsigned, and keeps whichever actually
fuses — the fusion check is the selector, and the row names the scheme it
settled on. Probing happens *before* the sweep, so a provider that fuses
neither costs two small sessions instead of a full ladder. The activation
scale arrives as a runtime input in both, which keeps the dequantize out of
reach of constant folding.

Two details cost time to find and are easy to get wrong again:

- The profile is JSON with `"op_name" : "QLinearMatMul"` — **spaces around
  the colon**. Searching for `"op_name":"` matches nothing, silently, and the
  check then passes everything.
- The profile is written to a file, so the prefix points at the system
  temp directory. A benchmark should not leave files where it was run from.

## TensorRT will hunt for a subgraph it can claim; stop it

When TensorRT cannot parse a graph it does not give up — it splits it and
retries, up to `trt_max_partition_iterations` (**1000** by default), looking for
the largest subgraph it can take. Every attempt logs the same import failure,
which is where a flood of `ONNX initializer A_q cannot be imported into
TensorRT` comes from: dozens of identical errors and four seconds of wall time
for one float8 E5M2 graph it was never going to accept.

None of that search can help here. Every session in this backend disables CPU
fallback, so a partition TensorRT only partly claims fails the session exactly
as a rejected one does. `onnx_session.cpp` sets the limit to **1**, which
answers the only question XpuPeak asks — all of it, or none. Measured on the
same E5M2 graph that produced the flood: **four seconds and dozens of identical
errors became one millisecond and two lines.**

## The CoreML provider fills Core ML's compile cache; runAll purges it

Every model the CoreML execution provider compiles is cached by Core ML's
runtime under `~/Library/Caches/<process>/com.apple.e5rt.e5bundlecache`
with its weights, and never evicted -- 292 GB had accumulated on the
development Mac before it was noticed.  `OnnxPeak::runAll` calls
`xpupeak::purgeCoreMLCompileCache()` (`include/common/coreml_cache.h`, a
no-op off Apple) after each provider; the Core ML backend does the same per
session, and the header says why.

## Vendor console spam is muted, not tolerated

Registering a provider can pull in a second copy of the ONNX schema registry:
the XNNPACK EP emits hundreds of `Schema error: ... already registered` lines
from the bundled ONNX library, direct to the console, below any ORT log
level. Session creation therefore runs inside `xpupeak::ScopedConsoleMute`
(`common/console_mute.h`, shared with the ROCm backend's hipBLASLt query).
Under `--verbose` the mute captures into the run log instead of discarding.

ORT's own logger is a different channel and is not muted: the Env is created
with `CreateEnvWithCustomLogger` (`onnx_session.cpp`, `ortLogMessage`), so a
provider explaining why it declined a graph, or which nodes fell back to the
CPU, lands on the run log at ORT's own severity — errors and warnings in
every dump, INFO as debug under `--verbose` (minus the per-pass
`GraphTransformer` narration, and the TensorRT for RTX plugin's per-run
`CudaMempoolAllocator::DoAlloc`/`DoFree` pair, which it logs at INFO on
every `Run()`). The Env is opened at INFO once per runtime
and the callback applies the current run's verbosity, because the GUI can
toggle `--verbose` between runs of one process.

## Models are emitted as protobuf bytes, not files

`onnx_model.cpp` writes the ONNX wire format by hand (varint + length-
delimited fields are all a single-op `ModelProto` needs).  This keeps XpuPeak
free of a protobuf dependency and of any `.onnx` asset to ship or embed, and
guarantees byte-identical models on every platform — which is what makes the
cross-vendor comparison meaningful.  Weights are embedded as an initializer
so the EP sees them as constant model weights it may pre-pack, matching how
real inference runs.

Weight/input values are small deterministic floats in `[-0.5, 0.5)` -- fine
for a single GEMM, which is all the GEMM and numeric-error recipes do -- but
a chained layer re-derives its own range.  `onnx-block` halves that to
`[-0.25, 0.25)` (`blockWeights` in `onnx_model.cpp`) because the SwiGLU
feed-forward squares the magnitudes and the down projection over 5504 terms
overflowed fp16 at the original range.  Raw random bits are never used: NaN
and denormal slow paths would understate the hardware.

## Opsets are per model, and never bumped globally

Every recipe declares its own opset, defaulting to **17**. That is not a
historical accident: 17 is what ONNX Runtime 1.17 understands, and
`kMinApiVersion` says 1.17 is the oldest runtime this backend loads at all. A
model declaring a newer opset fails to *load* on an older runtime, so a global
bump would take down every row on a machine whose runtime is merely old,
rather than the one row whose datatype is genuinely newer than the install.

Datatypes arrived in the standard in waves, and the newer ones cannot be named
below their opset: float8 needs 19, int4/uint4 and the blocked quantization
scales need 21, float4e2m1 and the MX scale types need 23. `onnxOpsetForDtype()`
holds that mapping and `onnxMinOrtApiForOpset()` turns an opset into the oldest
ORT that parses it — comparable directly against `OrtRuntime::apiVersion`,
since ORT numbers its API after its own minor version. A recipe taking a
datatype parameter calls `setOpset(onnxOpsetForDtype(dtype))` before adding
anything, and the IR version follows the opset in `build()`: the IR version is
what actually gates which `TensorProto` datatypes may appear.

**Never emit `ReduceMax` directly — call `OnnxGraph::reduceMax()`.** Opset 18
moved its `axes` from an attribute to an input. Both spellings mean the same
thing and which one is legal depends only on the declared opset, so a recipe
that raised its opset to reach a new datatype would otherwise break on a
reduction node that has nothing to do with that datatype. Putting the choice
in one helper is what makes raising an opset a one-line change. `setOpset()`
must be called before any node is added, because `reduceMax()` reads the opset
at the moment it emits.

## Test shape and ids

Test ids are lower_snake and keep the `onnx_` prefix (`onnx_gemm`,
`onnx_tensor_bw`): the id is the record, and it stays stable so a saved
baseline still compares.  The CLI flags that gate them are backend-neutral
(`--gemm`, `--tensor-bandwidth`, …) and apply to every backend that runs;
the `Benchmark` values behind them are shared with Core ML, and the transfer
and dispatch rows share `TransferBW` / `KernelLatency` with the GPUs.

Every ONNX test here is heterogeneous: each reading is a different data type,
operation, working-set size or context length, and for several of them the
*shape of the curve* is the finding — where `onnx_tensor_bw` drops is where a
model stopped fitting in fast memory, and the fastest rung alone would hide it.
`onnx_block_decode` was the one homogeneous test while it had a single fp16
reading; a precision per reading is not a variant of one measurement, so it is
heterogeneous like the rest now.

The three `onnx_block_*` tests stay separate from each other on purpose: they
report a rate, a bandwidth and a time, so there is no axis along which their
readings could sit in one table.

## What the datatype rows cover

`onnx_gemm` measures fp32, fp16, bf16, both float8 formats and int8 QDQ in one test — the
int8 reading carries its own `ops` unit. float8 is a floating-point format and reports flops, so it
belongs beside fp16 even though its graph is the QDQ shape. Every one of them
also has an `onnx-numeric-error` row, and they are meant to stay in step: a
rate without its accuracy is half a number here.

bf16 is the row that separates hardware with a real bf16 path from hardware
emulating one. It is expressible at opset 17, so it needs no version gate; what
it does need is a provider with the kernel, and there are three distinct ways
that goes wrong, all of them findings rather than defects in the graph:

- **No matmul at all.** The ARM and x86 CPU EPs answer `Could not find an
  implementation for MatMul(13)`.
- **No matmul the provider will own.** The CoreML EP fails the CPU-fallback
  guard: it would have handed the node back to the CPU.
- **A matmul but no reduction.** The CUDA EP, which is why `gemm.cpp` retries
  with the product cast to fp32 (see above).

**`widen()` in `numeric_error.cpp` must know every dtype the rows use.** Its
switch used to treat the integer path as `default:`, so the first float type it
had not been taught — bf16 — would have been reinterpreted as int8 and scaled,
yielding a confident error figure for a tensor that was never widened at all.
It is exhaustive now and returns empty for anything unknown, which the caller
reports. Any new dtype needs a case there in the same change that adds its row.

## The CPU-fallback guard

The failure mode that makes most NPU benchmarks worthless is silent
fallback: ORT partitions the graph, the EP declines a node, the node runs on
the CPU, and a CPU number gets reported under an NPU heading.  Every non-CPU
session is therefore created with `session.disable_cpu_ep_fallback=1`, so a
graph the EP cannot take **fails session creation** and the row reports
`Unsupported` with the runtime's own message instead of a wrong number.

Limits worth knowing: the guard is enforced at the ORT partitioning level.
An EP that accepts a node and then falls back *internally* (QNN dropping
from HTP to the DSP) is invisible to ORT and to XpuPeak.  Two cross-checks
narrow that gap: the CPU EP row — always enumerated, always last — should
be far below any accelerator row, and the `onnx-numeric-error` fp32 row
exposes an EP that took an fp32 graph and computed it at lower precision
(see below).

**They did not close it for Core ML, and the placement guard exists because
of what they let through.**  Core ML has no Neural-Engine-only mode
(`CPUAndNeuralEngine` is the strictest request) and moves an operation the
ANE cannot take, or one its planner judges too small to send, onto the CPU
without a word — and on Apple silicon that CPU path (BNNS on the AMX units)
is *faster* than ORT's CPU EP at everything, so "accelerator row ≫ CPU-EP
row" held for numbers that were CPU numbers.  Compared against the native
Core ML backend, whose `MLComputePlan` guard refuses exactly these, the M1
Pro run of 2026-09-19 had published under "Apple CoreML (Neural Engine)":
the fp32 matmul at 2.37 TFLOPS (the Core ML CPU unit's 2.36), every fp32
convolution and block row, the 8 and 32 MB resident-tensor rungs (the ANE
is never given a GEMV that small), the dispatch rows (a 64-value multiply
never leaves the CPU), and the fp16 64-token prefill at 190 GFLOPS — a
plan of 26 operations, all `MLCPUComputeDevice`, all costed 0.000000.
Worse, `onnxStreamDtype` had chosen fp32 for the provider because fp32
"streamed faster" — it did, on the CPU — and so every activation and
resident-tensor row had moved to the CPU with it (softmax 152 GB/s where
the ANE does 18).

The guard (`onnx_coreml_plan.{h,cpp}`, applied in `onnxCreateSession`):
the CoreML provider is registered with `ProfileComputePlan=1` (ORT 1.20+),
under which it loads `MLComputePlan` for the compiled model — synchronously,
before the session initialises, at the cost of loading the model a second
time — and NSLogs one line per operation:

```
Operation: ios18.matmul, Device Usage: <MLNeuralEngineComputeDevice: 0x…>, Estimated Cost: 0.049300
```

NSLog writes to stderr, so session creation on that provider runs under
`ScopedConsoleMute(Capture::Always)` and the capture is parsed.  The
judgement is the native backend's: the operations placed off the unit the
`MLComputeUnits` request names must carry under 5% of the estimated cost,
or the session is released and the row reports where Core ML sent the work
("Core ML's compute plan sends matmul, softmax (97% of the estimated cost)
to the CPU rather than the Neural Engine, so this would not be a Neural
Engine number").  A plan costed at zero everywhere is judged by operation
count, since weighing it would pass a session whose every operation moved.
The plan names only the preferred device, not the capable ones, so a
refusal cannot say whether the unit *could* have taken the work.

Three consequences shape the callers:

- **The probes do not verify placement** (`verifyPlacement=false`): the
  viability check's 64-value multiply and the 32-cube fusion probes ask
  whether a graph builds and fuses, not where a real size runs, and Core ML
  keeps everything that small on the CPU — verified, the provider would be
  declared dead on a machine whose ANE takes every 2048-cube.  The block's
  profiled fusion probe at 64 tokens is the same case.
- **A ladder climbs past a placement refusal below its first measured
  rung** (`OnnxSessionResult::offDevice`, `kOnnxOffDevicePatience` = 4
  sizes): too small for the planner is not too big for the unit — the ANE
  declines a 1024-cube and takes the 2048, refused the 8 and 32 MB GEMVs
  and took 128 — while a refusal above a measured rung ends the sweep.  The
  row says which sizes were sent elsewhere.  The patience bounds what an
  fp32 graph, which the ANE never takes, costs in compiles before its row
  says so.
- **The stream-width probe now lands on fp16 for the provider**, because
  its fp32 GEMV is refused, and the activation, resident-tensor and
  dispatch rows follow it back to the ANE.

A plan that never arrives — an OS before macOS 14.4 / iOS 17.4, where
`MLComputePlan` does not exist and the provider says so through its logger
— leaves the session unverified rather than refused, which is what every
other provider gets; the verbose log says which it was.

## `Unsupported` is a claim about the format, not about the device

Every refusal in this backend defaults to `Unsupported`, and that is right
for almost all of them: a provider declining nodes under the fallback guard,
a missing bf16 kernel, the empty `OrtStatus` ORT returns for a float4 graph.
They are capability facts, and they stay true on a healthy machine.

A **device loss** is not one of those, and must never be reported as one.  A
GPU reset out from under the provider -- a Mali driver timing out a hung
shader and answering `vkWaitForFences` with `VK_ERROR_DEVICE_LOST`, which is
what a Pixel 7a does to the WebGPU EP on the first non-trivial graph -- makes
every later session fail for a reason that has nothing to do with the format
being asked for.  Labelling that `Unsupported` tells a reader the provider
cannot do fp32 matmul, and a reader has no way to tell it from a real
refusal.  `onnxFailureStatus()` (`onnx_session.h`) therefore promotes exactly
those to `Error` and leaves everything else alone; use it wherever a
runtime-produced reason becomes a row's status.

**And a lost device does not come back.**  Every later session still builds
and every later inference still fails, so a run that keeps asking spends its
whole budget proving it: the report that prompted this guard had 52 of 83
rows and 53 of its 58 seconds against a GPU that had been dead since t=4.1 s,
and was still dispatching `MatMul` programs to it at t=57.7 s.  So the loss is
latched the moment the runtime mentions it -- `onnxDeviceLost()`, set from
`onnxStatusText()` and from the ORT logger *above its verbosity filter*,
since the WebGPU EP announces the loss at INFO and a non-verbose run would
otherwise never see the earliest signal.  `runAll()` clears the latch per
provider, and the first test that trips it skips the rest of that provider's
tests and files one `Error` line instead.

Only a provider with a device of its own is subject to it (`deviceType !=
Cpu`): the latch is process-wide, and ORT's device-lost callback can still
fire for the GPU that just died while the CPU provider is running.

Note what this guard does *not* do.  It does not rescue the run -- there is
nothing to rescue, the device is gone -- it makes the report say so once,
honestly, instead of 52 times in the wrong vocabulary.  What was measured
before the loss stands: the S24's fp32 gemm row came from rungs timed before
its 4096 rung was reset.  The run a reset cuts short can still return success,
though -- the S24's did, and only the run after it failed -- so the ladders
(gemm, conv, the block) drop a size or point timed while the latch went up.

## What the numeric-error rows are for

A TOPS figure without an accuracy figure is half a number: int8 is fast
because it discarded precision, and the speed row cannot say how much. Each
dtype is therefore also measured as relative RMS error against an fp32
reference built from *the same values the reduced-precision run saw* —
widened, not re-generated — and computed on the CPU EP.

**That choice decides what the number means, so it is worth stating plainly.**
Because the reference multiplies the operands the device was actually handed,
already rounded, the operand rounding is identical on both sides and cancels.
What each row reports is therefore the *arithmetic* plus the width the answer
is kept in — the part that belongs to the hardware — and not the cost of
quantizing the inputs, which is a property of the format, the same on every
device, and would swamp the comparison this test exists for. It is why fp16
reads 207 ppm rather than something far larger, and why the ratios below fall
on exact powers of two: they are ratios of how many mantissa bits the *result*
was stored in.

The fp32 row doubles as a precision-downgrade detector, and on Apple silicon
it resolves which engine actually ran the work. Reference readings, M1 Pro:

Float8, M1 Pro CPU EP (quantized correctly, multiplied in float): e4m3
26546 ppm, e5m2 52824 ppm.

| Row | fp32 | fp16 | bf16 | int8 QDQ |
|-----|------|------|------|----------|
| CPU EP (M1 Pro) | 0.0 ppm | 207 ppm | (no kernel) | 9443 ppm |
| CoreML EP | 0.4 ppm | 214 ppm | (unsupported) | (unsupported) |
| CUDA EP (RTX 5060) | **261 ppm** | 207 ppm | 1659 ppm | 9447 ppm |
| TensorRT EP (RTX 5060) | 261 ppm | **1185 ppm** | 1659 ppm | 9463 ppm |
| TensorRT float8 (RTX 5060) | — | — | e4m3 **26546 ppm** | — |
| CPU EP (Zen 2) | 0.0 ppm | 207 ppm | (no kernel) | **178926 ppm** |
| DirectML (RTX 5060) | **0.6 ppm** | 1185 ppm | — | 9443 ppm |

**bf16 is the row that validates the arithmetic of the whole test.** It reads
1659.32 ppm on both NVIDIA providers, and 1659.32 / 207.39 = **8.000**. bf16
has exactly three fewer mantissa bits than fp16, so if what is being measured
is input rounding and nothing else, the ratio has to be 2³ — and it is, to four
figures, across two providers that agree on nothing else. Alongside CPU-EP fp32
reading exactly 0.0, that is the second place this test proves itself rather
than merely reporting.

The CUDA EP makes the same point from the other direction, and more
usefully. There bf16 and fp16 run at **the same speed** — 40.14 against
40.01 TFLOPS, once the cast fallback lets the bf16 row report at all — while
bf16's error is 1659 ppm against fp16's 207. Identical throughput, eight times
the error: on that provider there is no reason to prefer bf16 unless the values
need its exponent range, and only the pair of rows says so.

TensorRT's float8 accuracy settles the last question about it. It reads
**26545.94 ppm**, the same figure the CUDA and CPU providers report from a
float multiply, so TensorRT accumulates float8 in fp32 — unlike fp16, which it
accumulates in fp16 for the extra rate. Its 75.5 TFLOPS is therefore roughly
1.9x its own fp32-accumulated fp16 rate, which is exactly what a doubled-rate
float8 path should look like. Rate and accuracy agreeing on the same
explanation is the strongest form this test's evidence takes.

The float8 pair says it a third time. On the M1 Pro CPU EP, which quantizes
correctly and then multiplies in floating point (the fusion check says so), the
two formats read 26546 and 52824 ppm — a ratio of **1.990**, and E5M2 has
exactly one fewer mantissa bit than E4M3FN. Three independent confirmations
now, on three different pairs of formats, that what this test measures is
rounding and nothing else.

That same pair carries the finding worth reading twice: **int8 beats both float8
formats on this data**, 9443 ppm against 26546. That is not a defect in float8,
it is what the operands are. `fillTensor` draws uniformly over a fixed range,
which is int8's best case and float8's worst — float8 buys dynamic range, and
uniform data has none to spend. A model's real activations do, which is why
float8 wins in practice and loses here. The row descriptions say so, and anyone
quoting these numbers as "int8 is more accurate than fp8" is quoting the data
distribution rather than the formats.

It also settles what TensorRT does with each format. Its fp16 error is 1185 and
its bf16 error is 1659 — the same as the CUDA EP's bf16 — so it accumulates
fp16 in fp16 and bf16 in fp32, two different choices for two formats of the
same width. The throughput rows agree without being asked: TensorRT reaches
66.5 TFLOPS in fp16 and 38.1 in bf16, and that 38.1 sits beside the CUDA EP's
40.0 for fp32-accumulated fp16. What looks like bf16 being a second-class
format on this card is the well-known half-rate fp32 accumulate of a consumer
GeForce part, and it took a rate row and an accuracy row together to say so.

DirectML is the control that shows the fp32 rows are reading something real:
0.6 ppm on the same card where CUDA and TensorRT both report 261. It computes
fp32 in fp32 where they substitute TF32, and it accumulates fp16 in fp16 like
TensorRT does. Three providers, one GPU, three different arithmetic choices —
none of them stated anywhere but here.

The CUDA fp32 row is the design paying off on a second vendor: 261 ppm is
worse than fp16's, which is not what fp32 arithmetic looks like. It is TF32 —
ten mantissa bits, the same as fp16 — which cuBLAS selects by default. The
"fp32" throughput row on NVIDIA is therefore a TF32 number, and only the
error row says so.

The clearest single demonstration is one card, one graph, two operating
systems. TensorRT reaches 66.4 TFLOPS in fp16 on Linux and 20.4 on Windows —
a threefold gap that looks like a broken installation until the error rows are
read beside it: **1185 ppm on Linux, 207 on Windows**. The fast one
accumulates in fp16; the slow one accumulates in fp32, exactly as the CUDA
provider does, and lands at its fp32 rate of 19.8. The throughput difference
is not a defect, it is an arithmetic choice, and nothing but the accuracy row
distinguishes the two. Their int8 rates match to within 1% (125.1 against
124.0), which is what makes the fp16 gap interpretable rather than mysterious.

TensorRT is also the clearest case of the row earning its place. It runs fp16 at
66.2 TFLOPS against the CUDA EP's 40.2 on the same card — and its fp16 error
is 1185 ppm against 207. It is 65% faster and nearly six times less accurate,
because it accumulates in fp16 where cuBLAS accumulates in fp32. Neither
number alone is the story; the pair is.

The same two providers on int8 make the other half of the argument. TensorRT
reaches **125 TOPS**, 1.9x its own fp16 rate, which is what int8 tensor cores
are for. The CUDA EP reports nothing at all, because it never fuses a
quantized matmul — it dequantizes and multiplies in floating point. One card,
one graph, and a five-fold difference that depends entirely on which runtime
was asked.

Both tests gate on the same fusion check, and both report `[unsupported]`
when the provider dequantized and multiplied in floating point. `gemm.cpp`
and `numeric_error.cpp` profile the quantized run the same way, try the same
`signed → unsigned` schemes, and keep only the one that fused into a
quantized kernel. An unfused run is not a quantized rate and not a quantized
error, so it is not published as either.

The Zen 2 int8 row is the other half of the argument for measuring accuracy
at all. That CPU fuses the quantized matmul happily and runs it at 1.3 TOPS —
a perfectly respectable throughput row — while losing **18%** of the answer,
twenty times the quantization noise the same recipe costs everywhere else.
The cause is the x86 U8S8 kernel: without VNNI, MLAS multiplies uint8 by int8
into int16 accumulators, which saturate when the weights use the full int8
range. It is the reason ONNX Runtime's quantizer offers `reduce_range` for
pre-VNNI x86. XpuPeak deliberately does **not** reduce the range — the point
is to report what full-range int8 actually costs on that hardware, and a
throughput row alone would have called it a win.

CPU-EP fp32 reads exactly 0.0, and that is a plumbing check rather than a
validation of the arithmetic: the reference *is* the CPU EP's own fp32
matmul, so that row compares a kernel with itself and could not read anything
else. What the row is worth is on the other providers, where it is a
downgrade detector. CoreML's
fp16 error matching the CPU's says both accumulate in fp16 — combined with
6.2 TFLOPS (1.5x this machine's MPS GEMM fp16 peak) that row is the ANE.
CoreML's fp32 row is the interesting one: 0.4 ppm rules out fp16 arithmetic,
and its 2.3 TFLOPS sits in the Accelerate sgemm band (2.18 best over a size
sweep, the Metal reference run in `results/Apple/`) — so CoreML serves fp32 from the CPU
matrix coprocessor, not the Neural Engine, an internal routing decision ORT
never reports. The size curves above agree: the fp32 row behaves like AMX
(faster the bigger it gets) and the fp16 row like the ANE (a cliff once it
outgrows on-chip memory).

## Float4, and the two shapes it is worth trying in

E2M1 is one sign bit, two of exponent and one of mantissa: **eight magnitudes
in total** — 0, 0.5, 1, 1.5, 2, 3, 4, 6 — no infinity and no NaN, every bit
pattern a number. Opset 23, packed two to a byte exactly like int4.

Two rows, because there are two questions:

- **`fp4_e2m1`** puts four bits on *both* operands with a per-tensor scale.
  Unlike int4, which ONNX can never express as a multiply, this one has a real
  chance of fusing: current tensor cores implement E2M1 and a provider that
  builds engines from QDQ patterns may reach them. The fusion check says which
  happened.
- **`fp4_weight`** is the blocked weight-only form, identical to `int4_weight`
  in every respect — same geometry, same block of 32, same fp16 activations —
  except whether the four bits are spent on a float or an integer. That is the
  comparison worth having, and it is only fair because nothing else differs.

**The output scale has to know the format's largest magnitude.** `qdqOutputScale`
maps four sigma of a K-deep dot product onto the widest code the output type
has. For the 8-bit types that is 127; float8 reaches further, but its precision
is scale-invariant so the choice does not matter and the established figures
stay comparable. Float4 tops out at **6**, and dividing by 127 there would
saturate nearly every value it was handed — a row measuring a badly chosen
scale rather than a format.

For the same reason the operands are stored spending float4's whole range:
`onnxQuantScaleFor` returns 1/6, so [-1, 1] uses all eight magnitudes rather
than the five a scale of one would reach.

Measured, RTX 5060 and M1 Pro:

| provider | `fp4_e2m1` | `fp4_weight` | `int4_weight` | fp16 |
|---|---|---|---|---|
| TensorRT | engine build fails | **65.75** | 65.61 | 66.24 |
| CUDA EP | no fp4 dequantize | no fp4 kernel | 39.66 | 39.99 |
| CPU EP | no fp4 kernel | no fp4 kernel | 1.19 | 0.03 |

**The two weight-only rows land on top of each other and on fp16.** 65.75
against 65.61 against 66.24 — whether the four bits are a float or an integer
makes no difference at all, because neither is doing four-bit arithmetic and
the shape is compute-bound either way. That is the clearest confirmation
available that these rows measure the unpack and not the format, and it is why
the pair only earns its place on providers where the two *disagree*: the CUDA
EP fuses int4 into `MatMulNBits` and refuses float4 outright, because
`MatMulNBits` is an integer kernel.

**`fp4_e2m1`'s failure on TensorRT is the most useful result of the phase.**
The graph parses; the engine will not build:

```
MyelinCheckException: cask_op.h:1926: CHECK(output_quantize_axis_.has_value()) failed.
Could not find any implementation for node {ForeignNode[...]}
```

TensorRT is asking for a quantization **axis** that a per-tensor scale does not
have. Its float4 path wants block scaling, not one scale for the whole tensor —
which is to say it wants NVFP4, and a symmetric per-tensor E2M1 graph is not a
shape it implements. That is worth knowing before attempting NVFP4 rather than
after.

**TensorRT for RTX does not decline that graph; it crashes on it.** The same
32³ per-tensor E2M1 QDQ probe through the NvTensorRTRTX plugin (EP 0.3.0 from
the Windows ML package 2.30.43, ONNX Runtime 1.27.1, RTX 5060, 2026-09-18)
passes `GetCapability` whole — "Whole graph will run on TensorRT execution
provider" — and the engine build that follows ends the process with an access
violation (`ERRORLEVEL` -1073741819, 0xC0000005), after fp32, fp16, bf16 and
fp8_e4m3 had built and run on the same provider. Nothing after it ran: not
nvfp4, not the block, not the other two providers' rows. The RTX library is
the same Myelin float4 path without the check that made classic TensorRT
refuse. A crash inside a vendor JIT cannot be caught, so `fp4_e2m1` is never
built for that provider: `onnxProviderFenceReason()` in `onnx_session.cpp`,
asked by the gemm probe before it builds a variant (and every test consults
that cache) and again by the accuracy row, which builds the same graph in its
input/output shape. The row reports the fence as its reason. It is kept to
the one graph proven fatal; the block-scaled float4 rows (`nvfp4`,
`fp4_weight`) are the shape TensorRT's check asks for and are still put to
the RTX provider — the next Windows run decides them.

**DirectML's fence is the second, and it lives in the block, not here.** The
transformer block's `int8_weight` session — seven blocked int8
`DequantizeLinear`s (opset 21, `block_size=32`, `axis=0`) into 2048-wide
MatMuls — ends the process with an integer divide by zero (0xC0000094) inside
session creation on ONNX Runtime 1.24.4's DirectML provider, in the window
where that provider compiles its fused partitions. int4 escapes because ORT's
`DQMatMulToMatMulNBits` rewrites it first and that transformer takes 4-bit
weights only, so the int8 graph reaches DirectML as a raw `DequantizeLinear`,
which the provider registers with no support query.

**Three things have to be true together for it to fire, and only two can be
keyed on.** The `int8_weight` matmul ladder runs on the same Arc A380 that
dies on the block, so the format is fatal only in this graph; and an RTX
4060, a UHD 630, an Adreno X1-45 and the DirectML CPU all run this graph, so
it wants that GPU too. But XpuPeak registers DirectML with no device id, ORT
picks the adapter, and nothing in `onnx_ep_info_t` says which GPU answered —
so `variantFence` in `block.cpp` withholds the row on every DirectML device
and says why, while gemm, conv and the accuracy rows go on measuring the
format where it runs. Guessing the adapter would be worse than withholding:
a guess that is wrong on a two-GPU box takes the whole run down. `NOTES.md`
at the root records what identifying it would take.

**TensorRT's fence is a wrong answer before it is a crash.** Handed blocked
int8 weights — a block format its documentation does not list — classic
TensorRT builds anyway and folds the scales in as a plain broadcast, reading
past their buffer: every width from 64 computes garbage, NaN from 128, and a
build whose read runs into unmapped memory segfaults. The ladders' read-back
turns the NaN rows into errors (see "A ladder reads back what it timed") but
cannot stop the segfault, and the 32³ probe cannot see this one either — a
single scale row broadcasts correctly. `onnxProviderFenceReason()` withholds
the format on that provider.

**And NVFP4 is closer than MXFP4 for a reason worth recording.** Its block scale
is `FLOAT8E4M3FN`, which is opset 19 and already implemented here, so the graph
needs nothing newer than float4's own opset 23. MXFP4's scale is `FLOAT8E8M0`,
which the vendored header dates to ONNX **1.21** — a later opset than anything
this backend emits. The two are not one step, and NVFP4 is the near one.

ONNX Runtime 1.30's CUDA EP has no float4 `DequantizeLinear` and 1.29's CPU EP
has no float4 kernel at all — `Could not find an implementation for
DequantizeLinear(23)`. Both are the correct answer. Float4 is very new.

**NVFP4 is here; MXFP4 is not**, and the difference is the scale type. NVFP4's
block scale is `FLOAT8E4M3FN` — opset 19, already implemented — so an NVFP4
graph needs nothing newer than float4's own opset 23. MXFP4's is `FLOAT8E8M0`,
which the vendored header dates to ONNX **1.21**, a later opset than anything
this backend emits. Park MXFP4 until a runtime carries that type.

The second, global scale turned out not to be the obstacle it looked like.
NVFP4 scales twice — an E4M3 scale per block of 16 along the reduction axis,
and one fp32 scale for the whole tensor — and the worry was that the second
would have to become a `Mul` sitting exactly where nothing may sit. It does not.
ONNX expresses it as **a dequantize feeding a dequantize**: the block scales are
themselves dequantized by the global one *before* they scale the data. That puts
the second level on the scale path, leaving the data's dequantize adjacent to
the matmul, which is what ORT needs in order to keep recognising a quantized
matmul at all.

`onnxResidentNvfp4MatMulModel` builds it, on **both** operands — blocked along
the reduction axis, which is axis 1 for the activations and axis 0 for the
weights, the same axis under two different numbers. Both narrow is the point:
every other four-bit row here unpacks into something wider, and this is the only
shape in which a number would be genuine four-bit arithmetic.

The block scale is rounded to E4M3 *before* the data is quantized against it,
not after. Recovering a slightly different scale than the one intended is part
of what the format costs, and quantizing against the value that will actually
come back is what keeps the row measuring NVFP4 rather than an idealisation of
it. The global scale is a power of two so that factoring it out is exact.

**There is no NVFP4 accuracy row, and the reason is a TensorRT crash.**

Pricing the four-bit rate needs the result kept in four bits — without that the
row would measure accumulation alone, land near zero beside int8's 9443, and
read as though four bits were more accurate than eight. The weight-only rows
escape that because their answer is fp16, the width their arithmetic is;
NVFP4's would be fp32, and the objection is decisive.

Keeping the result in four bits needs a **blocked `QuantizeLinear`**, and
TensorRT segfaults on one. Not an error, not a refused engine: the process dies
and takes every remaining device with it.

The attribution is by elimination, and one hypothesis was tested and wrong.
Three graphs here carry float4 to TensorRT — the NVFP4 throughput model, which
only ever *dequantizes* and builds an engine at 238 TFLOPS; `fp4_e2m1`'s
accuracy model, which quantizes **per-tensor** and fails cleanly; and the NVFP4
accuracy model, which quantizes **blocked** and crashes. The first suspect was
the `output_dtype` attribute, since only the crashing graph used it; naming the
target type with a zero point instead changed nothing. What remains unique to it
is the blocked quantize. TensorRT consumes NVFP4 weights that arrive already
quantized, and nothing else here asks it to *produce* NVFP4 with block scales
inside a graph.

So `onnx_gemm`'s `nvfp4` row publishes a rate with no accuracy figure beside
it, which this backend otherwise refuses to do. Its answer is still checked:
the check reads the rate row's own product whole and quantizes nothing, so a
wrong NVFP4 kernel is caught without the crash. That is the honest outcome
rather than a preferred one: a number nobody can trust would be worse, and a
crash that ends the run is worse still. It becomes buildable the moment any
provider can quantize to blocked float4 without dying — the git history holds
the model that would do it.

NVFP4 is also the first variant narrow enough to reach 32768 on the size ladder:
its operands come to 1.125 bytes per element against fp16's four, so a size the
wider rows cannot afford is within both the memory budget and the protobuf
ceiling.

## What four bits are worth, measured

TensorRT fuses NVFP4 into an engine of its own and reads **238.66 TFLOPS** on an
RTX 5060. The whole card, in one place:

| row | rate | what actually ran |
|---|---|---|
| fp32 | 19.18 | TF32, per the 261 ppm error row |
| bf16 | 38.08 | fp32 accumulate |
| fp16 | 66.20 | fp16 accumulate |
| fp8_e4m3 | 75.40 | fused, 8-bit |
| int8_qdq | 124.77 TOPS | fused, 8-bit |
| **nvfp4** | **238.66** | **fused, 4-bit** |
| fp4_weight | 65.88 | fp16 arithmetic, 4-bit storage |
| int4_weight | 65.87 | fp16 arithmetic, 4-bit storage |

**The last three rows are the argument for having built all of them.** `nvfp4`
and `fp4_weight` use the same element type on the same card and are **3.6x
apart**, because one is four-bit arithmetic and the other is four bits unpacked
into something wider. No single "fp4" row could have said that, and either one
alone would have been quoted as though it were the format's rate.

Against the eight-bit rows, `nvfp4` is **1.91x** int8 and 3.17x float8 — close
enough to the doubling a four-bit tensor core is supposed to deliver over an
eight-bit one that the number needs no defending.

**It is a floor, not a peak.** The ladder was still climbing 10.5% at 32768 and
stopped because the next rung exceeds the operand budget, not because the rate
flattened. Every other row on this card reaches its asymptote; this one runs out
of memory first, which is the size search behaving exactly as designed and worth
knowing when the figure is compared against a vendor's.

**And the per-tensor row stays refused**, with the same
`CHECK(output_quantize_axis_.has_value())` it gave before. That is the pair
working: TensorRT wanted a quantization axis, `nvfp4` has one, `fp4_e2m1` does
not, and the two rows together say what the hardware requires rather than
leaving it to be guessed.

## int4 is a memory format here, not a compute one

**ONNX has no 4-bit matmul.** `MatMulInteger` and `QLinearMatMul` are both
8-bit, and opset 21 added int4 to `DequantizeLinear` and nowhere else. A
symmetric int4 graph — both operands narrow — could therefore only ever
dequantize into a floating-point multiply, which the fusion check would refuse
on every provider forever. There would be no row, only a permanent refusal.

What ONNX *can* express is the form quantized language models actually ship in,
and which AWQ, GPTQ and ORT's own `MatMulNBits` all have: **16-bit activations
against blocked-quantized weights**, one scale per 32 weights along the
reduction axis, no zero point. `onnxResidentWeightOnlyMatMulModel` builds it and
`int4_weight` reports it.

**Its unit is TFLOPS, not TOPS, and that is the whole point.** The weights are
unpacked on the way into the multiply, so the arithmetic is 16-bit and four bits
buys a quarter of the weight traffic rather than a faster multiply. Reporting it
in TOPS beside `int8_qdq` would invite a comparison between a compute rate and a
memory saving. On a square problem it mostly reads near the fp16 row; a provider
well below it is unpacking badly, and a provider well above it — as the M1 Pro
CPU EP is, at 0.52 against fp16's 0.09 — has a fused narrow-weight kernel where
its plain fp16 matmul has nothing.

The fusion check runs here for the same reason it runs on int8, and matters
more: a provider without a fused kernel dequantizes the entire weight matrix
into floats on **every run**, which is a real measurement of a shape nobody
deploys. `MatMulNBits` joins the recognised kernel names.

Measured, RTX 5060 and M1 Pro, ONNX Runtime 1.29/1.30:

| provider | fp16 | `int4_weight` | fused as |
|---|---|---|---|
| TensorRT | 66.4 | **65.9** | `TRTKernel_...` |
| CUDA EP | 40.0 | **39.7** | `MatMulNBits` |
| CPU EP (x86) | 0.03 | **1.25** | `MatMulNBits` + `Cast` |
| CPU EP (M1 Pro) | 0.09 | **0.52** | `MatMulNBits` + `Cast` |

**On hardware with a real fp16 path the two rows agree to within 1%, and that
is the finding.** Unpacking four-bit weights on the way into a 16-bit multiply
costs nothing measurable on either NVIDIA provider — but it also gains nothing
here, because a square GEMM at this size is thoroughly compute-bound: 16384
cubed is 8.8 TFLOP against 128 MB of weights, so the 384 MB of traffic that
four bits saves is lost in the noise. **The row proves the unpack is free; it
does not and cannot show what four-bit weights are for.** That lives in a
decode-shaped workload, where one token reads every weight and nothing else
happens — `onnx-tensor-bw` and `onnx-block-decode` are where a four-bit model
would actually pull ahead, and neither measures a narrow weight type yet.

The CPU providers invert it. Their fp16 matmul has no optimised kernel at all,
so `MatMulNBits` beats it by 42x on x86 and 5.7x on the M1 — and beats plain
fp32 as well. A narrow-weight row above its own fp16 row is not a paradox, it
is a provider that tuned one path and not the other.

**Watch for an inserted `Cast`.** Both CPU providers fuse to `MatMulNBits` and
also cast the fp16 activations to fp32 first, because that is the width their
kernel wants — neither NVIDIA provider does — a full pass over the activations on every run, inside the
figure. The row says so when it happens, which is the same discipline the
throughput models already needed: adding anything to a half-precision graph
risks a silent conversion, so read the executed kernels before believing a
number.

**The weight-only accuracy rows read the provider's kernel, not the bits.**
Under this test's methodology the reference multiplies the operands the device
was handed, already rounded — so the weights' rounding cancels, and what four or
eight bits cost a model, a property of the format identical on every device, is
outside what these rows measure. Their notes say so, so an `int4_weight` row
near fp16's 207 ppm is not read as four bits beating int8's 9443. What they do
measure is the kernel, and it is not always a 16-bit multiply: on an M1 Pro
ONNX Runtime's CPU provider reads 3761 ppm for both `int4_weight` and
`int8_weight`, because it rewrites both into `MatMulNBits`, whose default
accuracy level multiplies in int8 and quantizes the activations to do it — the
same cost at either width, and what LiteRT's XNNPACK, which does the same, reads
too (3918 and 4377). A kernel that unpacks into a 16-bit multiply reads near
its fp16 row instead (Core ML's GPU: 272 and 279). `int8_qdq_conv1x1` reads 9362
against `int8_qdq`'s 9463, QLinearConv against QLinearMatMul.

**TensorRT reaches float8 and XpuPeak's own numbers say what it costs.** RTX 5060,
ONNX Runtime 1.30: fp8_e4m3 fuses into a `TRTKernel_...` at **75.4 TFLOPS**,
against 66.5 for fp16, 38.1 for bf16, 19.2 for fp32 and 124.6 TOPS for int8.
Read against the accuracy rows that is a coherent picture of one card: fp16 at
66.5 accumulates in fp16, everything accumulating in fp32 sits near 40, and
fp8 at 75.4 is the doubled-rate path. The row worth pausing on is int8, which
beats fp8 by **1.65x** on the same silicon — narrower is not automatically
faster, and on this part the integer tensor cores are simply wider than the
float8 ones.

Two TensorRT limits came out of the same run, both reported as unsupported
rather than guessed at:

- **E5M2 weights are refused outright** — *"ONNX initializer A_q cannot be
  imported into TensorRT"*. It implements E4M3 and not the range-favouring
  format, so the pair of rows is doing exactly its job: one number, one
  refusal, and the refusal is the finding.
- **A float8 tensor cannot cross the EP boundary** — *"TensorRT EP input onnx
  tensor data type: 17 not supported"*. Initializers are fine, which is why
  `onnx-gemm` works: both its operands are baked into the model.
  That is why `onnxQdqMatMulModel` takes `floatIo`: the accuracy model hands
  its input over as the fp32 values it dequantizes to and quantizes them on
  device, then dequantizes the result before it leaves, so the quantized type
  never touches the boundary. It costs nothing in accuracy — every value passed
  in is already exactly representable in the target type, so the added
  `QuantizeLinear` round-trips it rather than rounding twice — and the numbers
  prove it: int8 still reads 9443.09 ppm and float8 26545.94 / 52823.74, to the
  last decimal, before and after the change.

**A float8 QDQ graph must not be fused into `QLinearMatMul`.** ORT's QDQ
selector rewrites DequantizeLinear/MatMul/QuantizeLinear into `QLinearMatMul`,
which is what makes an int8 row an int8 row — but `QLinearMatMul` is an integer
operator with no float8 type constraint, so on a float8 graph the rewrite turns
a valid model into one that fails its own type check: *"Type
'tensor(float8e4m3fn)' of input parameter (A_q) of operator (QLinearMatMul) in
node (n2) is invalid"*. The message reads like XpuPeak emitted a broken graph and
it did not; the graph was correct until ORT changed it. `onnxCreateSession`
takes `keepQdqUnfused` for exactly this, adding
`QDQSelectorActionTransformer` to the disabled list, and only float8 graphs ask
for it — int8 still fuses and still reports 1.50 TOPS on the M1 Pro CPU EP.
Hardware with real float8 matmul consumes the QDQ nodes itself and never wanted
the rewrite. This is the general lesson again: check what ORT rewrote the graph
into before believing the provider lacks the operator.

**A provider can have a matmul for a datatype and no reduction for it.** The
CUDA EP multiplies bf16 perfectly well — the error row above was measured on it
— but has no bf16 `ReduceMax`, which is the node `onnx-gemm` uses to keep the
result on the device. ORT does not refuse that cleanly: it throws out of
`transformer_memcpy.cc` saying the ReduceMax node has no provider set, rather
than reporting the node as unassigned. `gemm.cpp` retries once with the product
cast to fp32 before the reduction, lazily, so a provider that needs nothing
pays nothing, and the row's description says when the cast was used. The cast
sits after the multiply and cannot change the arithmetic being timed; the
numeric-error row is the independent check, since a matmul quietly promoted to
fp32 would report fp32's rate *and* fp32's error. The quantized form never
needs this — its reduction already runs on a dequantized fp32 result.

**int8 QDQ is unsupported on the CoreML EP** — it declines the
DequantizeLinear/MatMul/QuantizeLinear graph outright, which is what makes
the guard fire. The graph shape is not the problem: the CPU EP runs the same
bytes at 1.7 TOPS, 3.7x its own fp32.

## The AI scope: what `Category::Ai` is for

`onnx-block` is the rung above a raw GEMM peak and below tokens/second: one
fixed decoder block, run in the two regimes that bound all LLM inference, at
each precision a model actually ships in. Prefill (a prompt in one pass) is
compute-bound and reports effective TFLOPS; decode (one token against a
context) is memory-bound and reports the GB/s of weights plus KV cache that
must move per token. Both come out of the whole stack — attention, softmax,
SwiGLU, the layout shuffles between them — so they are what a device delivers,
not what its silicon could do in principle. The latency scope carries both
ladders in microseconds, so any of them can be multiplied by a model's layer
count to check a tokens/second claim.

Geometry is fixed in `block.cpp` (2048-wide, 16 heads, SwiGLU 5504, 50.6M
parameters) and deliberately *not* 7B-shaped: the weights must overflow every
cache while still compiling in seconds on NPU toolchains, which build graphs
ahead of time. A 7B block is 4x the size for no extra insight and minutes of
AOT compile. Nothing large crosses the host boundary — the activations are an
initializer scaled by a runtime scalar and the result leaves as one reduced
row, the arrangement `onnx-gemm` uses and for the same reason. A prompt longer
than 64 tokens scales a 64-wide seed instead and one uncounted multiply widens
it, as `onnx-gemm`'s chains do: over the whole input the scaling was the
largest node in QNN's fp16 layer, a quarter of its cycles.

### Precision is a pair, not a datatype

A GEMM has one operand pair, so "dtype" is one word. A layer has weights *and*
an arithmetic width, and real deployments vary them independently — which is
exactly why the fp16-only version of this test could not say what its TFLOPS
figure was a figure *of*. What models ship as are pairs, and those are the rows:
W16A16 in both 16-bit floats, W4A16, W8A16, W8A8 in int8 and in float8, and
full precision as a control. The KV cache is a third axis on top of those, and
has its own row.

**Only the seven projection matmuls change.** Attention, the softmax, the
SwiGLU and the KV cache stay at the arithmetic width in every variant, which is
both what quantized inference does in practice — nobody quantizes a softmax —
and what makes the rows comparable: whatever separates two of them is the
projection format, because nothing else moved. One exception, measured rather
than assumed: the `int8_qdq` prompt is also timed with its floating-point parts
in fp32 and reports whichever width the provider runs faster, naming it --
fp16 on TensorRT, fp32 on ONNX Runtime's CPU provider, which is how W8A8
models ship for a CPU. Attention stays floating point in both, because every
block session holds ORT's QDQ propagation off (`keepQdqInPlace`): in the fp32
form only a Reshape and a Transpose separate a projection's closing dequantize
from attention, and propagating across them let the CPU provider run the
scores as `MatMulIntegerToFloat`. Its decode row stays fp16, because it counts
the bytes the cache declares.

Labels are `onnx-gemm`'s on purpose. `int4_weight` there and `int4_weight` here
are the same format under the same name, so a block reading divides by a GEMM
reading and the quotient is how much of the raw matmul rate a whole layer keeps.

Three graph forms, in `onnxBlockModel`'s `projection` lambda: a plain MatMul, a
blocked weight-only dequantize (one fp16 scale per 32 weights along the
reduction axis, the AWQ/GPTQ/`MatMulNBits` shape), and canonical QDQ.

**Which rows sweep is a cost decision.** Every point is a session and a session
is where an ahead-of-time provider spends its minute, so the full cross product
would be 36 of them. `fp16` sweeps because it is the reference; `int4_weight`
sweeps because its prompt ladder is a measurement rather than a repetition —
at 64 tokens the layer is not yet compute-bound and narrow weights still help,
by 2048 it is and they do not, and where that crossover falls is the finding.
Everything else takes the headline rung of each regime. The affordability gate
seeds each variant from the last measured rate, so a provider that has already
proved slow is not asked to prove it six more times.

### The W8A8 scales are fp32, and cannot be otherwise

`QuantizeLinear` has accepted half-precision scales since opset 19, so spelling
them fp16 in a half-precision block is the obvious move and it produces a model
that is valid — right up until ORT rewrites it. The QDQ selector fuses
DequantizeLinear/MatMul/QuantizeLinear into `QLinearMatMul`, which carries fp32
scales and nothing else, and the rewritten graph then fails its own type check:
*"Type 'tensor(float16)' of input parameter (U_cs) of operator (QLinearMatMul)
is invalid"*. The message reads as though XpuPeak emitted a broken graph. It did
not. This is the float8 trap from the opposite direction, and the same lesson:
**check what ORT rewrote the graph into before believing anything.**

`keepQdqUnfused` is the wrong answer here — fusing *is* the int8 row, and an
unfused graph is refused by the fusion check anyway. So the scales are fp32 and
`projection` casts fp16 in and out around each one. The casts sit *outside* the
Q/DQ pattern, leaving the DequantizeLinear-to-MatMul adjacency ORT matches on
untouched, and they cost two passes over an activation tensor per projection:
2 MB against 54 GFLOP at the 512-token prompt, 4 KB while decoding. A GPU or
CPU does not notice them, and the prompt's fp32 form has none.

### The single-op fusion check does not work on a block

`onnxOpsRanQuantizedMatMul` reads a failed fusion as "a bare floating-point
MatMul beside the dequantize nodes". A transformer block has two plain MatMuls
that are *supposed* to be there — attention is not quantized in any variant —
so that test rejects every block unconditionally. `quantizedMatmulsFused` in
`block.cpp` counts instead: a provider that fused names a quantized kernel for
each of the seven projections (two attention matmuls for the quantized cache)
or swallowed the subgraph whole, in which case no `DequantizeLinear` kernel
runs at all; a matmul it did not fuse has no choice but to execute one, a full
pass over its weights on every run. Anything short of all of them is refused,
and the scheme race moves on: x86 MLAS without VNNI fuses two of seven with
signed activations and all seven with unsigned ones.

### Two more things the dtype axis forced

**Constant folding is off for every variant now.** A weight `DequantizeLinear`
has nothing but constants on its inputs, so folding it bakes fp16 weights into
the model at load time and every quantized row silently becomes the fp16 row.
The floating-point variants have nothing foldable — the runtime scalar makes
everything downstream non-constant — so disabling it uniformly costs them
nothing and keeps all the rows under one optimizer setting. Verified: the fp16
readings are unchanged by it.

**The block's operand range is not the GEMM range.** A single projection of
`[-0.5, 0.5)` operands is comfortably inside fp16, so that is what the GEMM
recipes use; a full block is not.  Downstream of attention the SwiGLU squares
the magnitudes (`G * sigmoid(G) * U`) and the 5504-deep down projection raised
the walk to infinity in fp16 at the original range, so every fp16-arithmetic
variant (`fp16`, `int4_weight`, `int8_weight`, `fp4_weight`) ReduceMax'd `inf`.
`onnx_model.cpp` halves the weight range to `[-0.25, 0.25)` and folds the same
constant into the quantized-cache, QDQ and blocked-weight recovery scales,
which brings the worst stage well below fp16 max and keeps every row
multiplying the same matrix.  Timings were verified unchanged on the CPU EP -- infinity propagates
at full speed, unlike denormals -- so this is a cross-row comparability fix,
not a performance fix.

**The memory gate is per variant**, not once for the whole test. The weights
are the bulk of it and they are four times smaller in the four-bit rows, so a
device that cannot hold the fp16 block can still measure the one a quantized
model would actually run — which is the more interesting row on a small device
anyway.

### The decode row counts bytes that moved, and that is the whole point

The numerator is what the precision actually streams, not what fp16 would have.
A narrow-weight row reading the *same* GB/s as fp16 means the weights arrived
four times faster and the unpack cost nothing; the win itself is a duration and
lives in the latency scope. Reporting fp16-equivalent bytes would inflate the
four-bit row four-fold and hide the failure the row exists to catch.

Measured, M1 Pro, ONNX Runtime 1.29 — prefill at 512 tokens, decode at 2048 of
context. The CPU-EP figures are from a `--devices onnx:1` run: measured straight
after Core ML's session compiles they come out about 30% lower across the board,
with every ordering below intact, so only same-run comparisons mean anything.

| CPU EP | prefill | decode | per token | ran as |
|---|---|---|---|---|
| fp16 | 0.18 | 11.15 GB/s | 10582 µs | no fp16 kernel — cast to fp32 |
| int4_weight | 0.43 | 12.32 GB/s | **3672 µs** | `MatMulNBits` + `Cast` |
| int8_weight | 0.55 | 17.46 GB/s | 4040 µs | `MatMulNBits` + `Cast` |
| int8_qdq | **0.78 TOPS** | 17.78 GB/s | 3790 µs | `QLinearMatMul`, signed |
| fp32 | 0.41 | **78.73 GB/s** | **2997 µs** | — |
| fp4_weight | — | — | — | no float4 `DequantizeLinear` |
| bf16 | — | — | — | no bf16 `Mul` — fails at node 0 |
| fp8_e4m3 | — | — | — | no float8 matmul; dequantized instead |
| int8_kv | — | — | — | cache dequantized to full width |

`MatMulNBits` covering the 8-bit row as well as the 4-bit one is worth knowing:
ORT's narrow-weight kernel is not 4-bit-only, so `int8_weight` measures a real
fused path rather than a dequantize.

**The finding is that the quantized rows on this CPU are not memory-bound at
all.** fp32 moves 235 MB in 2997 µs while `int8_qdq` moves 67 MB in 3790 µs —
full precision is faster in wall time while moving 3.5x the bytes. The narrower
the weights, the *worse* the achieved bandwidth, because unpacking costs more
per byte than the byte saved. Only the byte accounting above makes that legible:
with fp16-equivalent bytes `int4_weight` would read about 49 GB/s and look
competitive with fp32's 78.73 rather than revealing that it is arithmetic-bound.

It also warns against reading the flat `fp16`/`int4_weight` pair (11.15 against
12.32) as "the unpack is free". On this provider it is not — those two numbers
are different bottlenecks landing near each other, and it takes the fp32 control
to say so. The latency column still shows what four-bit weights buy a user:
10582 µs down to 3672. Both readings are true and they answer different
questions, which is why the two scopes stay separate.

| CoreML EP | prefill | decode | per token |
|---|---|---|---|
| fp16 | **4.83** | 48.20 GB/s | 2448 µs |
| fp32 | 1.74 | 46.41 GB/s | 5084 µs |
| every other row | refused by the fallback guard | | |

fp16 at 4.83 TFLOPS against an 8.8 TFLOPS raw fp16 MatMul peak means a complete
layer retains ~55% of the pure-matmul rate. The fp32 row behaves as the GEMM
rows say it should — 1.60 TFLOPS is the AMX band, not the ANE, and it is 2.6x
slower per token than fp16 despite the same graph.

### bf16, float8 and the cache: what the harder rows found

All three are refused on both providers of the reference machine, and each
refusal says something a working number could not.

**bf16 fails at node zero.** Not at a matmul — at `Mul(14)`, the scalar that
scales the activations, before the layer has multiplied anything. A block needs
bf16 kernels for every operation in it, and ORT's CPU EP has not got the
elementwise multiply, never mind the softmax. This is the row's whole argument:
`onnx-gemm`'s bf16 row asks only for a matmul, and hardware can advertise bf16,
pass that row, and still be unable to run a layer in it.

**float8 needs `keepQdqUnfused`, and only float8 does.** `QLinearMatMul` is an
8-bit *integer* operator, so letting the QDQ selector fire on a float8 graph
rewrites a valid model into one that fails its own type check — the trap
`onnx-gemm` documents. `makeRun` asks for it whenever either quantized type is
one `QLinearMatMul` cannot carry, which is `onnxQdqFusionIsLegal`'s job, and
int8 still fuses and still reports. On the CPU EP the row is then refused for
the honest reason: there is no float8 matmul, so it dequantized and multiplied
in float.

**The cache row can only ever come from a whole-subgraph compiler.** ONNX has a
quantized matrix multiply (`QLinearMatMul`) and a quantized narrow-weight one
(`MatMulNBits`); it has nothing at all for a *batched* matmul with one
quantized operand, which is what attention against a quantized cache is. So a
provider that executes ONNX operators one at a time has no choice but to
dequantize the whole cache to full width on every token — slower than not
quantizing it, and refused. A provider that compiles subgraphs (TensorRT, QNN,
Core ML, OpenVINO) can implement it internally, and then the row is real.

That distinction is why the row exists rather than being dropped the way a
symmetric int4 GEMM was. That one is refused *by the standard*, permanently and
on every provider, so it could never be anything but a refusal. This one is
refused by a provider's architecture, and whether a given AOT compiler
implements int8-KV attention is an unpublished fact worth asking for. The probe
costs one session and no ladder is built when it fails.

**A half-precision dequantize scale is opset 19.** int8 is expressible at 17 and
`onnxOpsetForDtype` correctly says so, but `DequantizeLinear` accepted only an
fp32 scale until 19, so the cache graph declared 17 and was refused with *"Type
'tensor(float16)' of input parameter (kv_scale) of operator (DequantizeLinear)
is invalid"* — a message about the scale, in a graph whose entire point is the
cache. The weight-only rows never hit it because `block_size` already forces
them to 21. `onnxBlockModel` raises the opset for the scale's sake, separately
from the datatype's.

**Core ML's refusals are the guard working, not a defect.** ORT 1.29's Core ML
EP has no `DequantizeLinear`, so every quantized variant would have handed
nodes back to the CPU and the session fails instead. An NPU that cannot run the
format its vendor quotes TOPS for is the single most useful thing this table
can report, and it only reports it because the guard refuses to measure the CPU
under an NPU heading.

## Throughput graphs keep both operands resident

`onnx-gemm` makes **A and B both initializers** and reduces the result to one
row (one value, in the `TwoStep` view), so nothing large crosses the host
boundary per run. The obvious shape —
A as a graph input, C returned to the host — measures a discrete GPU through
its PCIe bus. On an RTX 5060 it reported 15 TFLOPS for fp16 while
`onnx-block`, whose weights are resident, reached 28 on the same device: a
composite layer beating the peak of the operation it is built from, which is
impossible and was the tell. Even on the ANE, where memory is unified, going
resident moved fp16 from 6.0 to 8.8 TFLOPS.

Three details are load-bearing:

- **Constant folding must be off** (`keepConstantsUnfolded` on
  `onnxCreateSession`). Two constant operands are otherwise multiplied once at
  load time and every timed run measures an empty graph. The flag only stops
  ORT's own folder -- a vendor AOT backend folds in its own compiler instead,
  which is what `OnnxLiveShape` and the timing guards below are for.
- **Reduce with `ReduceMax`, never `ReduceSum`.** Summing the rows of `A*B`
  equals multiplying the summed rows of `A` — a rewrite an optimiser is free
  to make, and it would quietly turn the matrix multiply into a matrix-vector
  one. Max does not distribute over the product. (At opset 17 `ReduceMax`
  takes its axes as an attribute while `ReduceSum` takes them as an input.)
- **Where the runtime scalar enters is per provider, and the probe decides.**
  See "Four shapes, and why no one of them wins" below. Scaling the *result*
  is fastest and foldable; scaling an *operand* cannot be folded and costs a
  pass. Neither is right everywhere, so `liveShapesFor()` lists both in
  preference order and the ladder falls through on a detected fold.
- **Every quantization scale is a build-time constant.** Supplying the
  activation scale as a runtime input is tidier — it keeps the dequantize out
  of constant folding's reach with no optimizer disabled — and ONNX Runtime
  accepts it, since `QLinearMatMul` takes scales as inputs. TensorRT does not:
  it bakes quantization into the engine when it builds, and a scale it cannot
  see until the run leaves it unable to commit to integer arithmetic. It
  compiles, reports an opaque kernel, and quietly delivers 20 TOPS —
  indistinguishable from the same card's fp32 and a third of its fp16.
- **Nothing may sit between the dequantize and the matmul** in the QDQ form,
  or ORT stops recognising a quantized matmul and silently measures float
  arithmetic. The scaling input therefore hangs off the far end.
- **The output quantize must be followed by a dequantize.** Reducing the
  quantized result directly saves a full-width pass and ORT accepts it, but
  TensorRT refuses to build: *"Node n4 cannot be quantized by n3. You might
  want to add a DQ node before n4."* The standard Q-then-DQ shape costs about
  a fifth of the measured rate and is what a real quantized layer does, so it
  is what the model uses.

`onnx-block` is built the same way — activations are a constant scaled by a
runtime scalar, result reduced to one row. Scaling by a runtime value keeps
every node downstream non-constant, so unlike the GEMM graphs the block does
not depend on constant folding being disabled.

`numeric_error.cpp` keeps using the plain, non-resident models: it compares
actual output values, so it needs the real result rather than a reduction.

## Three phases per rung, and only one of them is the measurement

Every timed test here follows the shape the GPU backends use
(`src/opencl/cl_peak.cpp`), and it is worth stating because this backend spent
a long time not following it:

1. **warmup** — `1 + warmupCount` runs, untimed. The extra `1` is not a spare:
   several providers compile lazily on first inference, so run one is a
   different event from run two. A run of a second or more is its own
   warm-up: `warmAndProbe()` (`include/common/common.h`) probes straight after
   a first run that long, and keeps the probe if it lasted as long.
2. **probe** — exactly **one** timed run. It exists to size the next batch and
   nothing else, so one is enough, and on a provider where a run costs seconds
   the difference between one and three is most of the test. Probing with three
   is how the fp16 matmul row came to spend 20 of its 24 seconds at 8192³
   before any budget had a say.
3. **timed** — `pickIters(probe, budget, forced, kOnnxMaxIters)` runs.

Two consequences fall out of that shape and both are load-bearing:

**When the budget affords one iteration, the probe already is the
measurement.** `iters == 1` means the timed phase would re-run exactly what the
probe just ran, at the most expensive rung of the ladder, for a second sample
of the same thing. Every test here uses the probe's own timing instead.

**A rung is capped in iterations as well as in time** — `kOnnxMaxIters` in
`include/onnx/onnx_peak.h`, with the reasoning there. The time budget alone
sizes a batch from the *device's* speed, which at the bottom of a ladder asks
for thousands of repetitions of something that took microseconds. The faster
the provider, the more of its ladder lands in that regime.

`onnx-dispatch-latency` is the one deliberate exception, and its own comment
says why: there the per-submission overhead is the measurement rather than a
thing to divide out, so it probes with five and carries a far larger cap.

## A ladder reads back what it timed

A timing says nothing about what was computed, and a provider that
miscompiles a graph times it like a correct one: TensorRT's blocked-int8 fold
timed all-NaN chains at 47-75 TFLOPS. So once a rung's timed phase is over,
`gemm.cpp`, `conv.cpp` and `block.cpp` hand the reduced row the last run
returned (gemm's single value, in the `TwoStep` view) to
`onnxNonFiniteReason()` (`onnx_session.cpp`), and a NaN or an infinity in it
withholds the timing as `Error`. In gemm and conv that is the whole row, not
the rungs above it -- a tall rung's included -- and the ladder does not drop to
another live shape; in the block it is the one point, which is its own row.

The check rests on a property every graph here keeps: **nothing in it can
overflow.** The chains keep each layer's magnitude: on ONNX Runtime's CPU
provider the reduced row's largest value measured 13 at 1024-wide fp16 layers
and 22 at 2048, growing less than 2x a doubling, which leaves about a
thousandfold at the widest fp16 rung (8192, the weight-only rows). The
convolutions stay under 21, and the block's largest value sits 33x under
fp16's (see "The block's operand range is not the GEMM range"). A graph that
could reach infinity legitimately would make the check a false alarm, so a
new one has to keep that margin. The check is also a tripwire rather than an
accuracy test: it sees only the reduced row, so an answer that is wrong but
finite passes, and its comment says what survives the reduction.  The answer
check below is what catches that.

## A fast kernel can be a wrong one

The accuracy matmul sees the whole answer, so it doubles as the check every
rate row asks before it publishes (`OnnxPeak::answerCheck` / `wrongAnswer` in
`numeric_error.cpp`; the line and the words are the three ML backends',
`include/common/answer_check.h`, and LiteRT's AGENTS.md has the S24 whose int8
kernel ran at a TOPS and answered 2.5 million ppm):

- **One check per provider and gemm label**, memoised for the run and
  measured by whichever test asks first -- gemm, before each ladder, since the
  rate tests run before the accuracy one.  The block's variants ask their
  projections' format (the gemm label they share; fp16's for `int8_kv`), and
  the convolution rows `fp32_conv1x1` / `fp16_conv1x1`: the precision's
  product written as a 1x1 Conv, the conv1x1 row's operator and the nearest
  there is to the other shapes'.  `nvfp4` has a check and no row: its graph is
  the rate row's own two resident operands with the whole fp32 product read
  back, quantizing nothing (see "There is no NVFP4 accuracy row").
- **Wrong is at or past 50% RMS, or NaN or infinity anywhere**
  (`xpupeak::kWrongAnswerPpm`).  A right answer can cost a tenth: `fp4_e2m1`
  rounds its answer to eight magnitudes at the four-sigma output scale, about
  12% (simulated -- no provider has run it), and the Zen 2's int8 saturates
  its 16-bit sums and loses 18% beside a 1.32 TOPS rate this backend publishes
  on purpose (see "What the numeric-error rows are for").  A wrong one reads
  far higher: exactly 1,000,000 ppm for an answer zero everywhere, 1,414,000
  or more for one unrelated to the product.
- **A wrong answer withholds every rate row of its format** as an `Error`
  naming the figure, the accuracy row files as an `Error` carrying it, and an
  answer zero everywhere says so in place of the figure.  A check that could
  not be measured -- the probe's refusal, a fence, an unfused quantized
  matmul, a refused session -- gates nothing.
- **It costs a 1024-cube session per check**, up to fourteen per provider
  (most answered by the probe's refusal for nothing) and whether or not
  `--numeric-error` runs; on QNN's HTP each one that builds is a compile of
  tens of seconds.

## The decode rows declare bytes; two providers do not move them

`onnx-block-decode`'s numerator is what the *model declares* -- that is all
XpuPeak can know, and a provider is free to store the weights narrower than
asked.  Two of them do, from opposite directions, and both land in the same
place: a row reading twice its neighbour off the same wall clock.

| provider | fp16 | fp32 | same block, same context |
|---|---|---|---|
| OpenVINO GPU | 52.6 GB/s @ 2.24 ms | 104 GB/s @ 2.28 ms | serves fp32 at 16 bits |
| ORT x86 CPU EP | 31.0 GB/s @ 3.80 ms | 62.6 GB/s @ 3.77 ms | converts fp16 *up* |

**The absolute check misses both.**  Comparing the row against what the
device was measured streaming only fires when the implied traffic is
impossible, and 104 GB/s on a part that streams 191 is not.  What gives it
away is the pair: the two rows run the identical layer and differ only in
the width each declares, so if one declares half again as many bytes as the
other and takes the same time, the byte count is not describing the traffic.

The rule is therefore a comparison against the fp16 row -- declared bytes
1.5x or more, wall time within a quarter -- and the row says that one of the
two is not moving what it declares rather than guessing which, because that
differs by provider and the fp32 numeric-error row already answers it (261
ppm on the OpenVINO GPU, 0.00 on the CPU EP).  The window's lower bound
matters as much as its upper: ONNX Runtime's CPU EP runs fp32 decode in a
quarter of fp16's time because its fp16 path has no kernel at all, and that
is a different fault which this row must not claim.

Where the stream probe has proved fp32 held at half width
(`onnxFp32Narrowed()`), the fp32 row is credited the two bytes an element it
moves and this comparison has nothing left to flag.  It stays for what the
probe cannot prove -- fp16 converted up, as on the CPU EP -- and for any
provider the probe misses.

## Nothing about a device may be hardcoded by its name

The provider tables that map a registration name to its options
(`genericEpOptions()` and the typed paths of `appendProvider()`) and to a
display name (`kEpTable`) are the one legitimate place a provider is named:
registration genuinely differs per provider and there is no way to discover
it. **Everything that affects a number has to be
measured**, because the providers this backend exists to reach are the ones
nobody has run yet, and a table of known vendors is exactly what such a
device falls off the end of.

Two rules were written the wrong way round first, and both are worth
remembering as shapes:

- **A behaviour asserted by provider name.** Several accelerators serve an
  fp32 graph at 16 bits by default -- QNN's HTP and OpenVINO's GPU and NPU
  targets do -- and the decode row's byte count was corrected for them from a
  hardcoded list. It gave the right answer on the two providers in the list
  and no answer at all anywhere else. What replaced it is a measurement: the
  decode rows count the bytes the model *declares*, and a row implying more
  traffic than `onnxStreamBps()` saw the device move says so. A provider that
  stores an fp32 graph narrower than asked is caught by arithmetic that never
  needed to know whose it was.

- **A capability assumed universal.** The shape probe rejects a graph shape
  that widens the multiply, which is right when another shape keeps the width
  and wrong when none does. ONNX Runtime 1.17's x86 CPU EP has no fp16 MatMul
  at all and casts in every shape, so a veto deleted its fp16 row -- and
  through the shared probe cache, every fp16 row in conv and the transformer
  block. The width check is a preference now: a widening shape is a second
  choice, and where it is the only choice the row is measured and reports the
  width it ran at.

The same discipline is why the int8 scheme is chosen by trying both spellings
and reading the profile rather than by asking which vendor this is, and why
the fold and resolvability guards are ratios against a measured submission
cost rather than absolute times. The constants that remain are workload
shapes (the block's geometry, the conv channel count), search bounds
(`kOnnxPlateauGain`, `kOnnxPlateauStrikes`), time caps, and dimensionless thresholds
calibrated across every provider available -- never a rate any particular
device is expected to reach.

## Four shapes, and why no one of them wins

A throughput graph holds both operands as constants so nothing large crosses
the host boundary per run -- and a graph of constants is a constant
expression, which a vendor compiler is entitled to evaluate while it builds.
QNN and OpenVINO both do. ORT's `ConstantFolding` switch cannot reach them:
it stops ORT's own folder and nothing else. So the graph has to carry a
runtime dependency *in front of the work*, and `OnnxLiveShape`
(`onnx_model.h`) names the four ways of doing that:

| shape | where the runtime value enters | cost | foldable |
|---|---|---|---|
| `ResultScaled` | scales the reduced result | none | **yes** |
| `OperandScaled` | scales A before the multiply | one elementwise pass | no |
| `Add0` | adds a runtime zero to the int8 codes | one 1-byte pass | no |
| `QdqAdd0` | the same as a quantized node unit (DQ/Add/Q) | one 1-byte pass | no |

**No single choice is right, which is the whole reason there is a list.**
`ResultScaled` is the fastest and the only one a compiler can fold;
`OperandScaled` costs ~20% on the ANE, where a dynamic operand compiles to a
different program (8.7 -> 7.0 TFLOPS fp16), and on the CPU EP it makes ORT
insert a precision-free `Cast` and run the whole fp16 matmul in fp32 -- 416
GFLOPS against 87 for the real thing. `Add0` is cheapest for int8 but QNN's
HTP refuses a bare `ElementWiseAdd` on quantized codes, which is what
`QdqAdd0` exists for.

So `liveShapesFor()` (`gemm_setup.cpp`) returns them most-preferred-first,
`ResultScaled` always leading, and the 32^3 probe keeps every one that
**builds**, **fuses** where the row requires fusion, and **runs the multiply
at the row's own width**. A single multiply (NVFP4, now) walks the kept list
in that order and drops to the next only when it catches one folding: a
provider that does not fold never leaves the head of the list and pays
nothing. A chain walks it live-first instead -- a folding compiler would
grind through sixteen constant multiplies before the check could catch it --
with `ResultScaled` as the last resort, and applies the live shape to a
64-wide seed that one uncounted multiply widens into the first layer
(`OnnxLiveSeed`), so the cost column above is paid on 1/64 of a 4096-wide
layer's activations. Over the whole width that pass was 13% of QNN's int8
chain.

**The width check is the part that is easy to get wrong.** A cast *count*
cannot see the widening: the widened graph carries *fewer* `Cast` nodes than
the narrow one, because a fp16 matmul whose result is reduced in fp32 needs a
cast the all-fp32 version does not. The signal is the kernel's own input
type, which `onnxCollectExecutedOps()` reads out of the profile
(`onnxProfileTypeName()` names the expected one). `conv.cpp` asks the same
question of `Conv` and says so in the row: the CPU EP's fp16 convolutions
land on its fp32 ones to three figures because that is literally what ran.

**Folding is detected on work, and work is time less the cost of asking.**
Every raw-time or raw-rate test tried here failed on a provider with
expensive dispatch, because on those the rungs are mostly dispatch and any
ratio drawn from them is a ratio of dispatch:

- `>4x rate in one doubling` failed OpenVINO's int8 row for working
  correctly, and failed Windows TensorRT's nvfp4 at 4.02x.
- `t(2D) < 2*t(D)` failed the same nvfp4 row at 1.99x -- 163.5 us against
  325.9 us on a provider charging 114 us a submission. Net of that the rungs
  are 49.5 and 211.9 us: 4.3x for 8x the work, a card climbing toward the
  215 TFLOPS Linux measures on the same silicon.

So the 32^3 probe records what one run of that row's own graph costs
(`OnnxProbeResult::probeUs`) -- at that size the multiply is 65 kFLOP, so it
is very nearly the submission charge -- and the ladder asks two questions of
`t - probeUs`:

- **Did this rung compute anything?** Work below a quarter of the submission
  charge did not: DirectML spent 153.6 us on a 1024-cube it charges 156 us
  merely to accept. One rung answers this, which is what lets a provider
  whose compile budget affords a single size still be judged.
- **Did the work grow with the size?** Eight times the arithmetic must cost
  at least twice the time however much the rate improves, because a folded
  graph's residue is the reduction and that grows with D rather than D cubed.

The whole-ladder 64x check and the single-rung-on-a-compile-gate rule remain
as backstops.

**The block and conv graphs never needed any of this**: they have scaled the
resident activations before the work all along, which is the `OperandScaled`
shape under another name, and it is why QNN's block rows were real while its
gemm rows were dispatch.

## Bound a ladder on what it measured, not on what it predicts

Each sweep gates the next rung on a per-iteration time predicted from the
previous rung's rate. That gate is worth keeping — it is free, and it stops a
hopeless size before a session is built for it — but it cannot do the job on
its own, because the failure it is watching for is exactly the one an
extrapolation cannot see. Core ML runs fp16 at 6.1 TFLOPS at 4096³ and 0.34 at
8192³; the prediction for 8192³ came out nineteen times short.

So `gemm.cpp` and `conv.cpp` also stop **after** a rung whose measured
per-iteration time exceeded `kMaxIterUs`. That one is not a forecast: the rung
has been timed, it took longer than an iteration is allowed to take, and the
next size is four or eight times the work. Anything new that sweeps sizes here
needs the same pair — a cheap predicted gate before the session, and a measured
one after the timing. `gemm.cpp` holds both to one multiply rather than one
dispatch: a chain's sixteen summed stopped CPU providers at a quarter of the
width their kernels peak at.

**On a GPU, one run is bounded as well** — the same pair again, at
`--max-time-ml-gpu` (`gpuRunCapUs()`, `include/common/common.h`), in `gemm.cpp`,
`conv.cpp` and the block's affordability gate. A runtime can hand a GPU a whole
graph as one submission, and a driver resets a GPU one submission holds too
long: ONNX Runtime's WebGPU provider submits every sixteen dispatches, so a
Galaxy S24 got a 4096-wide fp32 chain as 7.4 s of work, which the per-multiply
cap had allowed, and lost the device. Only a GPU: those watchdogs guard a
device that also drives a display, and an NPU drives none. A ladder's first rung has no rate to predict
from, so on a GPU or a CPU (`mlLadderScouts()`) `gemm.cpp` first times one run
of a 512-wide chain (`kScoutDim`) and predicts from that; the scout is not a
rung, and a row it says is too slow for 1024 climbs from 512 instead.  The
block's prompts on a GPU are predicted from the precision's own points, never
another's alone: precisions run several times apart, and WebGPU on a
Mali-G615 ran fp32 for 4.57 s a pass on fp16's prediction under a 1 s cap.
Here a first prompt past 64 tokens borrows the last precision's rate only
with eight times the room under the cap and otherwise times its own 64-token
prompt first (`firstPromptRate`); the LiteRT and Core ML blocks, which time
every precision's first prompt to validate it, predict from that, at the
slowest form or layout still racing.

## Report asymptotes, not readings at a size someone picked

A number tied to a fixed problem size has an expiry date. Whatever size looks
generous today will one day be too small to saturate anything, it gets raised,
and every result recorded before that day silently becomes a different
measurement under the same name. Three tests here would have hit that. Two
search for the asymptote; the third publishes its whole ladder and names each
rung for its working set, which does not expire either:

- **`onnx-gemm`** doubles its layer width from 1024 until the rate plateaus —
  each size must beat the best so far by more than 10% (`kOnnxPlateauGain`),
  two sizes in a row that do not end the climb, and so does one that falls
  below 90% of the best where the next size would take 8 s a run
  (`ladderDropEnds()`) — and reports the peak with
  the width that produced it; `onnx-conv` climbs its feature maps the same way.
  "The best this device can do at any size" means the same thing in ten years
  as it does now; "the rate at 4096" does not. The search is bounded by an
  operand-memory ceiling, by a per-iteration time predicted before each rung
  and re-checked against what the rung measured (see above) — on a GPU also
  one run's — and by a session-creation cap (`kOnnxMaxCreateUs`) checked the same two ways —
  `onnxPredictCreateUs()` before the build, the measured compile after. All
  of them scale themselves — hardware fast enough to make a bigger size cheap
  is exactly the hardware that should try it. A slow provider plateaus after
  two or three rungs; the M1 Pro's fp16 curve peaks at 2048 and collapses to
  0.3 TFLOPS by 8192, which the strikes rule catches.

  A square rung grows its weights with its activations, so a ladder can fall
  off a cache rather than a compute limit, and then the asymptote is not on
  the square axis at all: an Arc A380's OpenVINO fp16 read 21 TFLOPS at
  2048-wide layers and 15 at 4096, and 26 with 1024-wide layers fed 32768
  rows. So a chain whose ladder fell more than 10% below its best at a wider
  rung then tries half its best width fed four times the rows -- the same
  multiply-adds as the best rung, so the same run time -- stops there if that
  is slower than the square best, and otherwise doubles the rows the way a
  square ladder climbs (`kOnnxPlateauGain`, one grace).
  A ladder that never fell off skips the phase: there it would cost a rung
  for nothing, and on a CPU provider its best rung is its slowest.
- **`onnx-tensor-bw`** measures three fixed rungs, then climbs while the rate
  is still falling, which is where the working set has left the last level of
  cache. A fixed top rung would have needed raising already: 128 MB fits
  inside a single AMD Infinity Cache. Rungs are named for their working-set
  size, so adding more never invalidates the ones below.

  Its "did anything get copied" test asks only that the time *grew*, not that
  it grew in proportion: a transfer amortises its fixed cost as it gets
  bigger, and TensorRT takes 3437 µs for 16 MB against 11169 µs for 128 MB.
  Demanding proportionality declared that real copy to be no copy at all.

  The base three always run. A flat curve means "main memory reached" only
  when the operation is limited by memory, and a provider limited by its own
  arithmetic is flat from the first rung — ONNX Runtime 1.30's CPU build
  streams this at 2.2 GB/s at every size, where 1.28 gave a clean
  232 / 53 / 20 ladder on the same machine. Stopping on flatness dropped the
  only reading taken at a size no cache could hold.

- **`onnx-activation`** publishes every rung, at `onnx-tensor-bw`'s three
  working-set sizes, and picks nothing. Both single-number rules were tried and
  neither is honest. Its reference graph cannot be made cheap — something has to
  consume the result or the optimiser deletes the operation under test — and on
  TensorRT the reference *scales with the tensor* (175 / 321 / 612 µs at 8 / 16 /
  32 MB), so the **fastest** rung is whichever one the subtraction over-credited
  most: that card's SiLU ladder reads 361 / 202 / 128 GB/s and the 361 comes from
  the rung where 79% of the time was subtracted away. The **largest** rung is no
  better, because the strike rule climbs one rung past the peak on purpose to
  detect the fall, so the last rung measured is usually the collapsed one — and
  whether it is reached at all turns on jitter at the rung before. On an M1 Pro
  that made SiLU alternate between 12.0 and 4.1 GB/s run to run, off a 0.3%
  difference in whether 4096 rows counted as an improvement over 2048.

  A fixed ladder has no selection to be unstable. It also costs less than the
  sweep it replaced (at most nine measurements plus three shared references) and
  it is what makes the comparison this test exists for a division rather than an
  argument: `silu_32mb` over `onnx-tensor-bw`'s `32mb` is one number about one
  working set.

  Fixed is not unconditional. Each graph — the reference and each operation —
  stops climbing after a failure a larger size could only repeat (its run
  failed, it ran out of memory, its compile passed `kOnnxMaxCreateUs`) and
  before a compile `onnxPredictCreateUs()` puts past the cap; a size whose
  reference failed has no rows, since subtracting nothing would publish the
  scaffolding as the operation.

**One ceiling does not come from memory: an ONNX model is a protobuf message,
and protobuf cannot serialize more than 2 GiB.** Both GEMM operands live inside
the model as initializers, so a size the machine has ample memory for can still
be unbuildable — fp32 at 16384 needs exactly 2 GiB of operands and ORT answers
"Model data size exceeds maximum supported size (2GB)". That is a property of
the file format rather than of the device, so it is a hard cap in `gemm.cpp`
alongside the memory budget rather than folded into it.

**Every byte ceiling comes from `xpupeak::memoryBudget()`** (`common.h`), a
fraction of physical RAM rather than a constant. The difference between a
workstation and a cheap phone is two orders of magnitude, and a ceiling that
merely wastes time on one is an out-of-memory kill on the other — Android
kills the process outright rather than failing an allocation. The constants
passed to it are the ceilings for a *large* machine; the fraction is what
protects a small one. **This backend runs on phones, not only on desktops with
an NPU**, which is what makes every one of these checks load-bearing rather
than defensive.

**Count what a session holds, not the tensor** (`onnxHeldBytes()`). A graph's
constants exist three times over at peak — the model's bytes, ORT's parsed
copy and initializers, and the provider's own — and the intermediate tensors
come on top, every one of them, since the runtimes keep each rather than
reusing two; a provider with memory of its own (`onnxProviderHasOwnMemory()`)
keeps those there. A 4096-wide fp32 chain holds 1 GB of weights and peaks
3-4 GB above them on a CPU provider, so a check against the operands alone
admits it on a 16 GB phone that kills the process for it. The writer is part
of the count: `OnnxGraph::build()` assembles the model in its initializers'
storage, so building one holds the caller's operands and the model and nothing
more. It matters most where a rung list is *fixed* rather than swept —
`onnx-activation` and `onnx-tensor-bw` both attempt 8 / 32 / 128 MB rather
than stopping on a rate, so their budget check is the only thing that declines
the large one.

Where a size *is* fixed, it is fixed because it defines the workload rather
than because it was convenient, and it is meant to stay fixed forever:

- **`onnx-block`'s geometry** is a workload definition, in the way a standard
  benchmark names a model. Being fixed, it is the one test that cannot shrink
  to fit, so it checks memory up front and reports every scope as unsupported
  on a device too small — a smaller layer would not be the same test. It is sized to match a real model's layer, not to
  saturate a particular device, and changing it later would break exactly the
  comparability the fixed choice buys. Its output is a rate, which stays
  meaningful as hardware grows; the guard against it becoming *too* small to
  measure is the `onnx-dispatch-latency` row printed beside it, which says
  what a submission costs on the same device.
- **`onnx-numeric-error`'s 1024** is fixed because accumulation depth is part
  of what the error means. Comparing accuracy across devices requires the same
  depth on each.

## Rate and accuracy stay in step

`onnx-gemm` and `onnx-numeric-error` are a pair: every gemm row but `nvfp4`
has an accuracy row of the same label (`nvfp4` has a check and no row; see
"There is no NVFP4 accuracy row"). They gate on the same fusion check and try
the same signed→unsigned int8 schemes, so their supported sets stay symmetric.

When `onnx-gemm`'s ladder proves the provider folded the resident operands at
compile time, the rate row is refused as meaningless. `onnx-numeric-error` uses
a non-resident graph that cannot fold, so it would still produce a number — but
an accuracy without its rate is one half of a pair, and publishing it alone
would look like a contradiction. It is therefore suppressed for the same label,
with the reason noting that the paired gemm row folded. Other failure modes
(session refused, no fused quantized matmul, dtype unsupported) remain
independent: each test reports its own gate faithfully. A wrong answer is
the one that crosses over the other way: the accuracy row is its evidence, so
both halves file as `Error`s (see "A fast kernel can be a wrong one").

## Measuring the cable, and what it cost to try

`onnx-transfer-bw` measures the thing every other test here is built to avoid:
the cost of getting data to the provider and back. It decides whether
offloading is worth doing at all, and no vendor quotes it.

Three rows:

- `h2d` sends a tensor and gathers one row back, so nearly all of it is
  the trip out. Swept, since the rate climbs with size until the link
  saturates.
- `roundtrip` sends a tensor, squares it and returns the result — the real
  cost of offloading a trivial operation. Measured once at the smallest rung,
  never swept: a link saturates rather than improving, and the compile cost
  does not scale gently (see below).  Attempted even when no `h2d` size was
  usable, because a runtime that places per operation treats the two graphs
  differently: Core ML keeps the gather on the CPU (so the placement guard
  refuses `h2d` on the Neural Engine device) and sends the 16 MB elementwise
  pass to the ANE.  The row names its size, since it is not the one `h2d`
  reports at.
- `d2h` is the round trip minus a third graph that does everything the round
  trip does except ship the result back.

**The tensor is `[rows, 4096]`, never a flat vector** (`kOnnxTransferCols`).
The ANE's compiler took 255 s over `Mul` on a flat `[8388608]` fp16 input
(macOS 27.0, ORT 1.29) — the whole test's wall time, spent on one session
that the 30 s budget could only refuse after the fact — where the same bytes
shaped as rows of 4096, the activation graphs' shape, compile in seconds.

**The return trip must be isolated against that third graph, not against
`h2d`.** Subtracting `h2d` leaves the elementwise pass in the answer, and that
pass is not always cheap — the ANE applies a pointwise operation at roughly a
seventh of the rate it reads memory, which made a naive difference read four
times too slow. The third graph is only affordable because it gathers one
element rather than reducing: a reduction reads the whole result on the
device, and that extra pass would be subtracted out along with the journey
home.

**Ahead-of-time compilation is the hidden cost in this backend.** Core ML
compiles a 16 MB elementwise graph in seconds and a 64 MB one in more than
ten minutes. Any new test that builds several large graphs needs to count
sessions, not just iterations, and prefer one measurement at a small size
over a sweep.

TensorRT makes the point at the other extreme: building its engines costs
**454 seconds** of session creation on an RTX 5060, against 7.7 s for the
CUDA EP on the same card and the same graphs. Whatever a provider's
throughput, the compile is a separate cost and can dwarf everything else.

Reference wall times, M1 Pro CoreML EP with a warm compile cache: conv 64 s,
block 62 s, gemm 46 s, activation 32 s, bandwidth 11 s, transfer 2 s,
dispatch 1 s, numeric error under 1 s — 218 s for the provider.  With the
placement guard (every timed session loads its model twice for the plan)
the same provider took 367 s on macOS 27.0 / ORT 1.29, of which 91 s is the
resident-tensor ladder's refused 512 MB rung (72 s to compile) and the rest
the compiles; the transfer test, which had spent 255 s on one flat-tensor
session, takes 3 s.

A wall-clock deadline on the sweeps was tried and removed. It would have had
to be an invented number — there is no measurement that says how long a
provider *ought* to take — and an invented number that silently truncates a
sweep produces a quiet, incomparable result, which is worse than a slow
honest one. The bounds that remain are all derived from something: predicted
iteration time, measured improvement, and available memory. If a provider
ever hangs again, fix the graph that provokes it, as the transfer test's
round trip was fixed, rather than putting a clock on the symptom.

Those figures are warm. Core ML caches compiled models on disk, so the first
run of a new graph shape on a given machine is far slower than the second,
and a timing taken after a session of development flatters itself.

## What the transfer rows can and cannot say

`h2d` reports the **largest** size measured, not the fastest. A provider may
hand small tensors over by pointer and copy only large ones — Core ML costs
nothing up to 64 MB and then copies at 19 GB/s — so a peak across sizes can
be a bandwidth figure for a transfer that never happened.

Whether a transfer happens at all is decided structurally: if the time does
not grow with the tensor, nothing is being copied, and the row says so rather
than reporting a number. The CPU EP returns the same microsecond for 16 MB
and 128 MB, which divided out to 133 TB/s before this check existed. Testing
the *shape* of the curve rather than comparing against some plausible
bandwidth ceiling means nothing needs revising as links get faster.

**Summarising a tensor with a reduction is the recurring trap in this
backend.** A reduction looks free next to a transfer or a matmul and is not:
it reads the whole tensor on the device, and that pass lands in whatever the
test was trying to isolate. It has bitten three times —

- `h2d` measured the CPU EP's fp16 reduction rate, 4 GB/s, and called it a
  transfer that never happens;
- the `d2h` isolation subtracted a read of the result along with the return
  journey, flattering it by about 40% on the ANE;
- the activation reference graph carries the same pass, which is why those
  rows lean on their subtraction.

Where a graph needs a small output and the tensor itself is the measurement,
**`Gather` one element** instead. A graph input is materialised in full before
any kernel sees it, so the transfer still happens; only the reading stops.

## Three scopes, six timings, nothing said twice

`onnx-block` measures two ladders — prompt lengths 64/512/2048 for prefill,
context lengths 512/2048/8192 for decode — and every row comes out of those
six timings. A scope carries one unit, so the split follows the unit and
nothing else:

| scope | unit | rows |
|---|---|---|
| `onnx-block-prefill` | flops | `s64`, `s512`, `s2048` |
| `onnx-block-decode` | bps | `kv2048` |
| `onnx-block-latency` | s | `prefill_s512`, `decode_kv512`, `decode_kv2048`, `decode_kv8192` |

**A ladder's headline rung does not also get a scope of its own.** A scope for
prefill's 512 rung, or for decode's 2048 rung in microseconds, republishes a
row verbatim — same timing, same unit, same value, printed twice per device —
and a reader cannot tell a repetition from an independent confirmation. Where a
second scope is genuinely earned it is because the unit differs and the
conversion carries meaning: `onnx-block-decode` exists in GB/s because that is
what compares against `onnx-tensor-bw`, not because decode deserves a header.

The decode rows are why a long conversation answers more slowly than a short
one. Everything but attention costs the same at every length — the weights are
the weights — so what they add as context grows is attention. M1 Pro CPU EP:
8.3 ms, 10.9 ms, 19.6 ms per layer, so attention goes from roughly a tenth of
the layer to three fifths of it.

The prefill rows are the compute-bound counterpart. A short prompt cannot keep
wide hardware busy, so the rate climbs until the device saturates and then
flattens, and where it flattens says how much text must arrive together before
batching stops helping. A CPU is nearly flat across the ladder — ten cores need
very little work in flight — where wide hardware should climb steeply.

The KV ladder stops at 8192 because each rung is a separate graph with its own
cache baked in and therefore its own session, and the ahead-of-time providers
charge dearly for the larger ones. Rows are named by length, so a longer rung
can be appended later without changing what any existing one means.

## The cheap operations are not cheap

A transformer layer is mostly matmul by arithmetic and mostly everything else
by op count. `onnx-activation` measures those others — softmax,
LayerNorm, the feed-forward gate. None does meaningful arithmetic, so their
ceiling is memory bandwidth and their rate is reported as the bandwidth they
achieve — at `onnx-tensor-bw`'s own three working-set sizes, so the two
ladders divide row for row rather than being compared by eye.

M1 Pro, CoreML EP, each rung beside `onnx-tensor-bw`'s rung of the same name
(GB/s, with the share of streaming in brackets; fp16, on the Neural Engine
-- with the placement guard the 2026-09-19 run reads silu 49.5 / 43.1 /
17.6, softmax 18.7 / 16.5 / 10.9, layernorm 16.4 / 13.1 / 11.6, within a
few percent of the native Core ML backend's ANE rows, and the 8 and 32 MB
resident-tensor rungs are refused as the planner's; between commit c6c8145
and the guard the stream-width probe had chosen fp32, which runs on the CPU,
and the same rows read 152 / 107 / 109 for softmax):

| | 8mb | 32mb | 128mb |
|---|---|---|---|
| `onnx-tensor-bw` | 88.8 | 45.3 | 50.7 |
| softmax | 30.8 (35%) | 12.4 (27%) | 15.2 (30%) |
| LayerNorm | 12.6 (14%) | 10.7 (24%) | 11.7 (23%) |
| SiLU | 11.1 (13%) | 12.3 (27%) | **4.1 (8%)** |

The ANE applies a pointwise function at roughly a quarter of the rate it
streams weights, and at 128 MB SiLU collapses to a twelfth of it. Hardware
shaped for matrix multiplication has no particular path for these, which is why
a layer can spend a surprising share of its time on the parts that look free in
a FLOP count — and why these are the operations a provider most often hands back
to the CPU. The SiLU cliff reproduces run to run — 4.1, 4.1, 3.7, 4.3 GB/s over
four runs — where any single reported number would have either hidden it or,
worse, published it as the operation's rate. The 8 MB and 32 MB rungs hold to
a few percent between runs; the 128 MB one moves by up to a fifth on a 16 GB
machine, since it is a large allocation competing with everything else.

**The reference is no longer nearly free, and that changed what this test can
resolve.**  It used to cost CoreML a flat 44-46 µs at every size -- because it
was foldable, so the provider evaluated it at build time and the "reference"
was dispatch.  Both graphs scale the tensor by a runtime value now, so neither
folds and the reference is a real read: 681 µs at 8 MB there.  That is correct,
and it means the subtraction removes a large number instead of a negligible
one, so a cheap operation is left resting on the difference of two big
measurements.

One guard keeps that honest: the operation has to account for at least a
tenth of the *work*, which is the measurement less the provider's submission
charge (a one-row reference graph measures it).  Taking the share of wall
time instead makes a well-resolved operation look marginal wherever dispatch
is expensive -- DirectML charges 156 us against measurements of a few hundred.

**What that tenth rejects is a remainder of zero or below**, and that is most
of its value.  TensorRT fuses SiLU into a graph that then costs the same as
the reference -- 177 us against 176 -- and its softmax comes out *faster*
than doing nothing at all.  Those are not measurements.

**Two attempts to make the guard do more both cost more than they bought**,
and neither should be tried again without new evidence:

- *Raising the share to a fifth* threw away every CUDA activation row.  All
  eight sit between 15.1% and 17.7% -- three operations across three working
  sets, a band far too tight to be noise -- while the row it was aimed at,
  Core ML's softmax, lands in the same 8-18% band.  The share does not
  separate them.
- *A ceiling against what the provider streams* cannot be calibrated at any
  one size.  Measured on a small working set it is cache-resident and permits
  anything (CUDA read 2511 GB/s from a 3 us net); measured on a large one it
  is the DRAM rate and refuses rows that legitimately ran out of cache, which
  is most 8 MB rows on a GPU.  Between the two it produced false refusals on
  four providers -- every activation row on DirectML, CUDA and TensorRT at
  one point -- and caught one real case.  The reference graph is no better as
  a yardstick: it is dominated by its reduction, so on CUDA it achieves
  166 GB/s on a 430 GB/s card.

What actually distinguishes the bad row is that it does not reproduce, and
one measurement cannot see that.  So the rows near the floor are the least
trustworthy thing this backend publishes, and the ladder is what protects a
reader: three sizes and three operations, where one row disagreeing with its
neighbours is visible.  Core ML's softmax is the known case -- 19 GB/s and
139 GB/s on a device that streams 89 -- and that is a property of that
provider's compiler rather than something the row can outvote.

`onnxStreamBps()` survives for a job it *is* well sized for: the decode rows
read a hundred megabytes of weights from main memory, and a 64 MB probe net
of its dispatch floor is the right reference for whether a provider is
actually moving the bytes a precision declares.

## Why convolution is measured separately

Accelerators were built for convolution before they were asked to do anything
else, and the gap between `onnx-conv` and `onnx-gemm` is an architectural
number in its own right. M1 Pro, CoreML EP (fp16 rows, macOS 27.0.1):

| | rate | vs its own fp16 matmul peak (10.5) |
|---|---|---|
| fp16_conv3x3s2 | 4.2 TFLOPS | 40% |
| fp16_conv1x1 | 4.8 TFLOPS | 46% |
| fp16_depthwise3x3 | 0.17 TFLOPS | 2% |

The dense 3×3 runs at stride 2 so that every multiply it counts is one the
device did (`kShapes` in `conv.cpp` has the case against stride 1, where a
GPU runtime's Winograd kernel read past its hardware's peak). At 256
channels neither dense shape reaches the matmul ladder's rate, whose layers
grow to thousands of channels. Depthwise collapses by **25×** against the
dense 3×3 — it loads the same data for a fraction of the arithmetic, so it
is bandwidth-bound, which is exactly why mobile-efficient networks so often
run slower than their FLOP counts promise. A general-purpose CPU shows far
less of this spread (0.30 / 0.37 / 0.09).

## Sizes are swept, never chosen by a probe

`gemm.cpp` sweeps doubling sizes and reports each datatype's best. Picking one size from a timing probe — the pattern `mps-gemm` uses —
was tried first and is unstable: the estimate comes out of a cube root and
is then bucketed, so a 2% wobble in the probe can push it across a bucket
edge, and the size changes the answer. On the M1 Pro the fp16 row alternated
between 5.8 and 6.2 TFLOPS run to run purely on which side it landed.

No single size is right anyway, which the ladder makes visible:

| CoreML EP | 1024³ | 2048³ | 4096³ | 8192³ |
|-----------|-------|-------|-------|-------|
| fp32 | 2.11 | 2.09 | **2.30** | 1.84 |
| fp16 | 4.53 | **8.56** | 6.04 | 0.33 |

fp32 climbs to 4096 while fp16 peaks at 2048 and *falls* — the two rows are
served by different engines (see the numeric-error section) with different
fast-memory limits, and the fp16 drop is the Neural Engine spilling its
on-chip memory, the same cliff Apple silicon is independently reported to
have between those two sizes. The CPU EP is flat across the ladder, as a
cache-blocked CPU should be.

The per-size budget is 2 s rather than the 5 s a single-size test would use,
since the ladder measures several.

**`mps-gemm` in the Metal backend still uses the probe pattern** and carries
the same latent instability; whether it bites depends on where that device's
estimate lands relative to a bucket edge.

## Measuring bandwidth needs a matmul, not something simpler

`onnx-tensor-bw` streams a resident weight matrix through a GEMV, because
that is the operation generating a token performs and the one every provider
tunes hardest.  **The width is measured, not assumed.**  It used to be fp16
outright, which on a provider with no fp16 kernel measured the conversion
ORT inserts on the way in and nothing else: the CPU EP read a flat 6.2 GB/s
at every size on a machine whose fp32 rows stream 236 / 100 / 92, a real
DRAM curve.  `onnxStreamDtype()` times 64 MB through this same
GEMV in fp16 and in fp32 and the ladder, the activation rows and the
dispatch matmul all take the faster; the rungs are named for their byte
size, so an fp32 matrix simply has half the columns and every reading still
means what it says. An elementwise-plus-reduction graph reads ~22 GB/s
on the M1 Pro against a machine that does roughly ten times that — it
measures the reduction, not memory. Two operations per weight also puts the
arithmetic far enough below the memory cost that only memory is left.

One matmul per dispatch, deliberately. Chaining several against the same
weights would amortise submission overhead, but **the ANE refuses a chained
program outright** (`ANEProgramProcessRequestDirect` fails) while running the
single-op form happily.

Submission cost is subtracted instead: the same graph is timed once with a
256×256 weight matrix, whose 128 KB cannot matter, and that floor comes off
every rung. Without it the ladder reads backwards wherever dispatch is
expensive — an RTX 5060 charges ~17 µs, half of what eight megabytes takes to
move, and reported 219 / 265 / 392 GB/s across a ladder whose small end
should be fastest. The floor probe carries a little transfer of its own on
slow providers, but only ~128 KB worth, so it over-corrects by under 2% of
the smallest rung.

The 128 MB rung reads ~51 GB/s on the M1 Pro and `onnx-block-decode` reads
47 GB/s from a completely different graph. Two independent tests landing
together is the best evidence available here that both measure what they
claim.

## Dispatch overhead is why NPUs lose small work

M1 Pro, CoreML EP vs CPU EP: an empty dispatch costs **53 µs against 2 µs**,
and session creation **64 ms against 0.6 ms** — the Core ML figure is a
compiler run, not bookkeeping. The consequence is visible in the same test:
a 256-cube matmul takes 68 µs on the ANE, of which ~53 µs is the ask, so it
lands at ~0.5 TFLOPS against an 8.5 TFLOPS peak. The CPU EP needs 465 µs for
the same matmul despite its 25x cheaper dispatch. That crossover — cheap to
ask but slow to compute, versus expensive to ask but fast once asked — is
the whole reason a device advertising tens of TOPS can still lose, and no
throughput row in this backend can show it.

**Those Core ML figures were the CPU's.**  The compute plan (see the
CPU-fallback guard) shows a 64-value multiply and a 256-cube matmul never
leave the CPU under the Neural Engine configuration, so on that provider
the three rows now report the placement instead of a number.  The native
Core ML backend answers the question this test cannot: it climbs a size
ladder to the smallest work the planner sends to the unit and times that
(an 8 MB elementwise op at ~0.8 ms, a 1024-cube at ~0.6 ms, a compile at
~210 ms on the M1 Pro's ANE — `src/coreml/dispatch_latency.cpp`).

## ORT's own graph rewrites can cost NPU placement

`MatMulAddFusion` turns `MatMul` + `Add` into `Gemm`, and several NPU
providers implement MatMul but not Gemm. The CoreML EP accepts 20 of the
block's 22 nodes and refuses exactly the two fused ones — which, under the
CPU-fallback guard, fails the entire session. `onnx_session.cpp` therefore
sets `optimization.disable_specified_optimizers=MatMulAddFusion` on every
session, so each provider runs the graph as authored. That is both what
makes the numbers comparable and what an app targeting the NPU would do.

The lesson generalizes: when a provider declines a graph, check what ORT
rewrote it into before assuming the provider lacks the operator. `--verbose`
opens the runtime's own log, which names the unsupported ops.

## Per-EP session options live in one place

`onnx_session.cpp` holds every provider's registration in `appendProvider()`.
These options are part of what gets measured (CoreML's `MLComputeUnits`,
QNN's `backend_path` pointing at HTP rather than the DSP, OpenVINO's
`device_type`), so they belong in one visible place rather than scattered
across benchmarks.

Two registration shapes exist in the ORT C API and both are needed:
`genericEpOptions()` covers the providers taking a name plus string
key/values (CoreML, QNN, OpenVINO, VitisAI, NvTensorRtRtx, XNNPACK, DML,
WebGPU), while CUDA, TensorRT, ROCm and MIGraphX have typed options structs
and dedicated append calls. A provider matching neither is reported as
unsupported rather than run with defaults — silently measuring something
unintended is the thing this backend must not do. The CPU EP is implicit in
every session and is the one provider that registers nothing and keeps its
fallback.  A plugin provider (`epDevicePtr` set) takes the same key/value
table through the OrtEpDevice append, `onnxAppendPluginDevice()`; there
the one exception to "no defaults" applies, since a person named that
library (see "Plugin providers").

## On a CPU provider, the calling thread takes the core the pool leaves it

A CPU provider's kernels split their work between the session's intra-op
pool and the thread that called `Run()`.  On Linux the runtime pins each
pool thread to one core and leaves the first core for the caller, but
never pins the caller.  Left to the scheduler, the caller usually shared a
core with a pinned pool thread, and every split kernel waited for those two.
On a Threadripper PRO 3955WX that halved most matmul rows from run to run,
and changed which rung won.  `onnx_threads.h` has the numbers.

So `runAll()` pins its own thread for each CPU provider's tests, to the CPUs
the pool's threads left free (`OnnxCallerPin`), and restores it afterwards.
Those CPUs are found from one trivial session, not assumed.  It moved the
CPU rows of `onnx_gemm`, `onnx_conv`, the block's three tests and
`onnx_dispatch_latency`, so those tests are at revision 2 (4.0.0).
Activation, resident-tensor bandwidth, transfer and numeric error moved
less than their own noise.  Two rules follow from it:

- **Every `Run()` on a CPU provider comes from that thread.**  A test that
  ran graphs from a thread of its own would bring the shared core back.
- **No session sets its own thread options.**  The pin is computed from the
  pool the defaults build (no `intra_op_num_threads`, no
  `session.intra_op_thread_affinities`).  A session built another way would
  need its own.

## A datatype needs a runtime, not just an opset

`onnxDtypeUnsupportedReason()` gates both `onnx-gemm` and `onnx-numeric-error`,
and it answers two questions rather than one:

- **The opset.** A type cannot be spelled below the version that introduced it,
  and a model declaring a newer opset fails to *load*. ONNX Runtime 1.17 answers
  `Unsupported model IR version: 11, max supported IR version: 9` — true, and it
  names neither the datatype nor what to do about it.
- **The optimizer.** A quantized type `QLinearMatMul` cannot carry additionally
  needs a runtime that honours `disable_specified_optimizers`, or the QDQ
  selector rewrites the graph into one that fails its own type check. **1.18 is
  the first release that honours it** — the same defect the constant-folding
  guard reports, and the reason float8 on 1.17 answers
  `Type 'tensor(float8e4m3fn)' ... of operator (QLinearMatMul) ... is invalid`
  rather than anything about the runtime being old.

Both were found by running against a stock Windows ONNX Runtime 1.17, where the
gate existed in `gemm.cpp` and not in `numeric_error.cpp`, so the same datatype
explained itself in one test and not the other. It lives in one place now.

## The four-bit ratio is architectural; the sixteen-bit one is a choice

Windows and Linux, the same RTX 5060, the same graphs:

| | fp16 | int8 | nvfp4 | nvfp4/fp16 | nvfp4/int8 |
|---|---|---|---|---|---|
| Linux, ORT 1.30 | 66.27 | 124.93 | 238.76 | 3.60x | **1.91x** |
| Windows, ORT 1.29 | 20.35 | 124.50 | 236.99 | 11.65x | **1.90x** |

**The ratio against int8 is identical to two figures; the ratio against fp16
differs by more than threefold.** Nothing about the silicon changed. Windows
TensorRT accumulates fp16 in fp32 and Linux TensorRT accumulates it in fp16 —
the accuracy rows say so, 207 ppm against 1185 — so the fp16 row moves and every
comparison drawn against it moves with it. int8 accumulates the same way on both
and the four-bit-over-eight-bit doubling stays put.

Quote `nvfp4` against `int8` and the number means something on any machine.
Quote it against fp16 and it means whatever that provider decided about
accumulation that day.

Two more differences from the same pair of runs, both correctly reported rather
than papered over: Windows TensorRT refuses the blocked weight-only graphs that
Linux runs at 65.9 TFLOPS, and Windows dispatch costs about four times as much
(115 µs against 30), which is enough to lose the 8 MB rung of both
`onnx-activation` and `onnx-tensor-bw` to their own noise guards.

## Never report a refusal with an empty reason

A skip row's whole value is the message in it, and two paths could hand back an
empty one. `CreateSessionFromArray` is documented to return a status on failure,
and a stock ONNX Runtime 1.23 asked for a float4 graph returns **a status whose
message is the empty string** — and the C API also permits, in practice, a null
status beside a null session. Either way the row read
`[unsupported] no supported quantization scheme`, which names the test's own
fallback rather than anything the runtime said.

`onnxStatusText()` now substitutes a reason when the runtime supplies none, and
`onnxCreateSession()` treats a null session as a failure whatever the status
says. The rule generalises: **a skip is only worth emitting if it carries why**,
so any path that can produce one has to be able to answer that question.

## Runtime version is part of what gets measured

The same machine, the same graphs, two ONNX Runtime builds, and the rows differ
in ways worth reading rather than dismissing as noise:

- **1.23.2's CPU EP does not fuse int4**, running `Cast, DequantizeLinear,
  MatMul` where 1.30's fuses to `MatMulNBits`. The row is refused on 1.23 and
  reports 1.18 TFLOPS on 1.30 — the fusion check discriminating between two
  versions of the *same provider*, which is exactly what it is for.
- **1.23.2's CPU EP runs fp16 at 0.66 TFLOPS; 1.30's manages 0.03.** A
  twentyfold regression in the runtime itself, on identical hardware and an
  identical model. Nothing about the device changed.

Neither is a defect in the backend and both are the sort of thing a
single-runtime benchmark cannot see. The runtime version is reported on every
device row for this reason.

## A stock onnxruntime is CPU-only

The GPU and NPU providers only exist in a runtime built for them. A default
install enumerates something like Dnnl / XNNPACK / CPU and nothing else, even
on a machine with an obvious GPU in it — which makes the backend look broken
when it is the runtime that cannot reach the hardware. `runAll()` emits a
one-line note when no accelerator provider is present; `--onnx-lib` (or the
GUI's settings screen) selects a different runtime library, and `--onnx-ep`
/ `--onnx-winml` add plugin providers to a stock one (see "Plugin providers"
above) — on Windows that is now the only route to a Qualcomm NPU.

The mobile packages are the counter-example, and it is why they are bundled:
`com.microsoft.onnxruntime:onnxruntime-android` carries NNAPI, and the iOS
pod carries CoreML, so on a phone the accelerator is there out of the box.

## Listing shows what can run, not what the build contains

`GetAvailableProviders` reports which EPs the runtime was built with, not
which hardware is in the box — an OpenVINO NPU target on a box with no NPU,
or NNAPI on a phone whose accelerator declines every graph, would otherwise
list as a device that only ever reports Unsupported. `onnxAvailableEps()`
(`onnx_peak.cpp`) is that raw capability list; `onnxUsableEps()` filters it
through `onnxEpViable()` (`onnx_probe.cpp`), one tiny creation-only session
each for fp32, fp16 and int8 QDQ, stopping at the first success. Both
`enumerate()` and `runAll()` consume the filtered list, so listing and runs
agree; skipped entries surface once as a verbose-only note with the refusal
reason.
OpenVINO enumerates as three targets (NPU/GPU/CPU, see `onnx_peak.cpp`) and
each is filtered independently. Answers are memoized per runtime and target.
Plugin providers are the one part of the list that *is* hardware-derived:
`GetEpDevices` reports the devices a plugin can serve, so they enter the
raw list per device already and the probe only confirms them.
The probe tries cheapest first -- provider attach with no model, then the
dispatch-latency trivial Mul, then the matmul legs -- so a live EP never
pays for a matmul session it was only ever going to pass.

## Graphs must avoid optional operator behaviour

Providers implement the common shapes and decline the rest, and under the
CPU-fallback guard one declined node fails the whole session. Two cases found
on real hardware:

- **Broadcasting.** `onnx-dispatch-latency`'s trivial graph multiplied by a
  scalar; the XNNPACK EP implements fixed-shape elementwise ops only and
  refused it, losing the row. Both operands now carry the same shape.
- **Chained ops against one weight.** See the bandwidth section — the ANE
  refuses the program outright.

When a graph works on one provider and not another, suspect the optional
behaviour before the operator.

## Reading dims

See `include/common/AGENTS.md` § `dims`.  ONNX specifics:

- **`onnxgemm::Variant::dims`** (`gemm_setup.cpp`) is each GEMM row's
  format: `dtype` (the activations'), `weights` where they are narrower,
  and `quant` -- `qdq` for every row quantized in and out (int8, both
  float8s, fp4), `block` for the weight-only rows (blocks of 32).  NVFP4 is
  the dtype `nvfp4`: its block scales are the type's own.  `int8_qdq` and
  `int8_qdq_conv1x1` are one measurement spelled two ways, `form: matmul`
  and `form: conv1x1`.  A rate adds `problem_size`, the layer width it
  peaked at.
- **The numeric-error row of a label carries its GEMM row's dims**
  (`gemmDims()` in `numeric_error.cpp`), so a reader pairs the two on
  coordinates, not on the label.
- **Dims say what the graph asks for, not what a provider made of it.** A
  row run wider ("run in fp32 (no fp16 kernel)") keeps its format's dims and
  says so in its description, and `acc` is never authored: a provider picks
  its accumulator, and the numeric-error row shows which (about 200 ppm for
  fp16 is an fp32 running sum, ten times that an fp16 one).
- **conv**: `dtype` and `layer` beside each table row's label.  The file's
  own `DType` is the table row, so `xpupeak::DType` is qualified there.
- **The block**: each `Variant::dims`, plus `phase`, `context` (the
  prompt's tokens or the cache's) and `form: explicit` -- attention is
  MatMul, Softmax and MatMul in every row (`pointDims()`).  `int8_kv` is
  `{dtype: fp16, kv: int8}`.
- **The rest**: activation `{op, working_set}`, tensor_bw `{working_set}`
  (the rung's weight bytes, whichever width streams them), transfer
  `direction`, dispatch `workload` (`matmul_256` is `small_matmul`, and
  `session_create` is `model_create`, as Core ML's creation row is).
- **`revision` is 2** for `onnx_gemm` (the sixteen-layer chain),
  `onnx_conv` (the 3x3 at stride 2), and `onnx_block_prefill` and
  `onnx_block_latency` (the prompt through a seed), all since 3.0.1, and for
  `onnx_block_decode` and `onnx_dispatch_latency` since 4.0.0 (the CPU
  provider's caller on a core of its own, which moved the 3.0.1 ones too);
  1 elsewhere.  The rule is the GPU backends': 2 where a release after the
  test first shipped changed its method in a way that moved its numbers.
  The reason sits beside each line that sets it.

## When You Change This Directory

- Adding a benchmark → new `.cpp` here, entry in `src/onnx/CMakeLists.txt`,
  a `phase()` in `runAll()` on a `Benchmark` value (its `admit()` gate), and a row in Key Files
  above.  Reuse an existing value when the measurement already has a name on
  another backend (`include/common/benchmark_enums.h`); a new one needs a
  flag row in `src/common/options.cpp` -- named for what it measures, never
  for ONNX.
- Adding EP support → `kEpTable` (`onnx_peak.cpp`) **and** its registration in
  `appendProvider()` (`onnx_session.cpp`; `genericEpOptions()` for a
  string-keyed provider). Both, or the EP enumerates but refuses to run.
- Bumping the vendored header → `tools/update_onnx_headers.sh <tag>` (never by
  hand: it refetches all three files from one release tag and rewrites the
  recorded pin). Then check `kMinApiVersion` still names the oldest runtime
  worth supporting.
