---
layout: default
title: XpuPeak — CPU, GPU and NPU peaks
---

**clpeak is now XpuPeak.** Version 4.0 measures peak compute throughput,
memory bandwidth and latency on CPUs, GPUs and NPUs. Eleven backends combine
purpose-built kernels with tuned vendor libraries. Where several APIs support
the same operation, you can compare them on the same processor.
{: .lede }

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/summary-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/summary-light.png' | relative_url }}"
         alt="XpuPeak app showing the summary of a run on a MacBook Pro: the peak floating-point rate, integer rate and memory bandwidth of its CPU, GPU and Neural Engine, each with the backend that reached it.">
  </picture>
  <figcaption>
    One run on an Apple M1 Pro: what its CPU, GPU and Neural Engine each reach
    at most, and through which backend.
  </figcaption>
</figure>

## <a id="what"></a>What it measures

- **Compute:** FP64, FP32, FP16, BF16 and mixed precision, integer arithmetic,
  FP8 and integer dot products, floating-point and integer division, and
  square roots.
- **Matrix engines:** tensor cores and their equivalents, driven directly:
  CUDA `mma.sync`, AMD MFMA and WMMA, Apple `simdgroup_matrix`, Intel XMX
  `joint_matrix`, Vulkan cooperative matrices, and CPU AMX, SME and i8mm.
  Tests include low-precision formats such as FP8 and FP4, with dense and
  2:4 sparse operations where supported.
- **Vendor libraries:** cuBLASLt, hipBLASLt, MPS, oneMKL, Accelerate and BNNS,
  so a hand-written kernel can be checked against the tuned path. On Apple
  GPUs, scaled-dot-product attention too.
- **Bandwidth:** device, local/shared, image and host-transfer bandwidth; CPU
  cache and DRAM bandwidth per level; main-memory and transfer bandwidth
  through the AI runtimes; and the texture sampling rate of Apple GPUs.
- **Latency:** kernel-launch round trip, memory latency per cache level,
  atomics and branch mispredicts; the round trip through the AI runtimes.
- **AI workloads:** matrix multiplication, convolution and a transformer
  decoder block. Prefill measures compute throughput and decode measures
  bandwidth. Tests include quantized weights down to 4 bits. The numeric
  error test compares matrix products against an FP32 reference.


Every test and every reading carries a short description of what it measures
and how to read it: the info glyph beside it in the app, and
`xpupeak --describe` on the command line.

### Backends

<div class="table-scroll" markdown="1">

| Backend | Runs on |
|---|---|
| CUDA | NVIDIA GPUs |
| ROCm/HIP | AMD GPUs |
| Metal | Apple GPUs. The macOS downloads are for Apple silicon; an Intel Mac needs a build from source |
| oneAPI/SYCL | Intel GPUs, or the CPU where there is no GPU |
| Vulkan | any Vulkan 1.2+ GPU, including cooperative-matrix paths |
| OpenCL | any conformant GPU, CPU or accelerator |
| WebGPU | any GPU or CPU through a conformant `webgpu.h` runtime |
| CPU | x86-64 and AArch64, with kernels picked per instruction set at run time |
| ONNX Runtime | NPUs, GPUs and CPUs through its execution providers (Core ML, QNN, OpenVINO, Vitis AI, NNAPI, CUDA, TensorRT, TensorRT RTX, MIGraphX, DirectML, WebGPU, …), each provider as a device |
| Core ML | Apple's Neural Engine, GPU and CPU, through the system framework |
| LiteRT | NPUs through the vendor dispatch libraries (Qualcomm, MediaTek, Google Tensor, Samsung, Intel), its GPU accelerator and XNNPACK on the CPU |

</div>

On desktop, each backend runs in its own process by default, so a driver
crash affects only that backend. Android and iOS run the benchmarks in the
app's process.


### <a id="runtimes"></a>AI runtimes and WebGPU

The WebGPU, ONNX Runtime and LiteRT libraries are loaded when XpuPeak runs
rather than linked, so none needs installing to build. The Android app carries
all three. The desktop downloads carry none, so install the ones you want to
measure:

<div class="table-scroll" markdown="1">

| Runtime | Where to get it | To name a file |
|---|---|---|
| ONNX Runtime | its [releases](https://github.com/microsoft/onnxruntime/releases), or a package manager | `--onnx-lib` |
| LiteRT | the `libLiteRt` library inside the `ai-edge-litert` Python package | `--litert-lib` |
| WebGPU | [wgpu-native](https://github.com/gfx-rs/wgpu-native/releases) or Dawn | `--webgpu-lib` |

</div>

XpuPeak looks for each under its usual name in the system's library paths, and
on macOS in Homebrew's too. A library anywhere else is named by its flag, or in
the app's **Settings**. `xpupeak --list-devices` shows what was found, and why
a backend has no devices.

An ONNX Runtime build has only some of the execution providers. Two flags add
more:

- `--onnx-ep NAME=path` adds a provider that ships as a plugin library, such as
  Qualcomm's QNN.
- `--onnx-winml` uses Windows ML (Windows 11 24H2 and later) to install the
  providers that fit the machine from the Microsoft Store. It needs the
  `Microsoft.Windows.AI.MachineLearning` library, which
  [`tools/fetch_winml.ps1`](https://github.com/{{ site.repo }}/blob/master/tools/fetch_winml.ps1)
  downloads.

LiteRT reaches an NPU through its vendor's dispatch library, looked for beside
LiteRT itself or in `--litert-npu-dir`.

If a device is missing, run `xpupeak --list-devices --verbose` to see which
runtimes loaded and why a provider was skipped. For an NPU, check that the
runtime can find its provider or dispatch library. If **Settings** shows
**Next launch**, quit and reopen the app to use the saved setup.

### What a number means

XpuPeak checks where an AI runtime places the work before timing it.
For example, Core ML can leave small operations on the CPU. XpuPeak accepts
that plan only when work assigned elsewhere accounts for at most 5% of
the estimated cost. If placement fails the check, the row says `unsupported` and gives the
reason.


Saved runs from known hardware live in
[`results/`](https://github.com/{{ site.repo }}/tree/master/results).
They are the baselines to check a surprising number against.

### How XpuPeak measures a peak

For kernels with automatic iteration counts, XpuPeak times a warm-up to
estimate how many iterations fit the measurement window. The CLI defaults
to two warm-up runs. Tests that try several sizes or implementations report
the best eligible reading for the measure. A processor's summary then picks
the best qualifying result for each headline across its backends.

For repeat runs, keep the power mode and cooling consistent and close other
workloads that use the processor. XpuPeak records power and thermal conditions
where the OS reports them. You can add details such as a custom power limit
in **History** under **Details**.

## <a id="app"></a>The app

The app uses the same benchmark engine as the CLI on Windows, macOS, Linux
and Android. You can also build the app for iOS.

### Choose a run

The **Benchmark** screen groups devices by processor. Choose **Full run** to
test everything available, or **Custom run** to select devices, categories
and time budgets. The budgets apply during measurement. A complete run can
take much longer.

<div class="table-scroll" markdown="1">

| Time budget | Default | What it controls |
|---|---|---|
| GPU backends | 500 ms | Target duration of a timed batch. Lower it if the GPU driver times out. |
| ML on GPU | 1,000 ms | Limit for one GPU run as ONNX Runtime, LiteRT or Core ML tries larger workloads. |
| CPU backend | 2,000 ms | Measurement window per native CPU test. |

</div>

### Read the results

Results appear as each test finishes. You can pause and resume during a run.
Open **Summary** to see each processor's peak floating-point rate, integer
rate and memory bandwidth, along with the backend that reached each peak.
Select a device to inspect individual readings and any reasons a test
couldn't run. Completed results also show elapsed time for that device.

### <a id="compare"></a>History and comparisons

Use **History** to search, rename, share or import runs. Pick up to four runs
to check individual readings on the same hardware or compare different
machines by processor or by backend. To compare APIs within one run, choose
**Compare backends** from the results or the run's menu in History.

### Continue an interrupted run

After a cancellation or crash, open **History** and look for **Continue**.
The app needs a checkpoint and checks that the app version, OS release,
devices and runtimes still match. It keeps completed tests and adds the
remaining results to the same run. After a crash it can skip the test that
caused it. The finished entry is marked **Resumed**.

On the command line, use `xpupeak --resume run.xpupeak.json` with the
original output name or supply its `.partial.json` checkpoint. Add
`--skip-crashed` to record the interrupted test without retrying it.


<div class="shots" markdown="1">

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/compare-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/compare-light.png' | relative_url }}"
         alt="The Compare screen: a MacBook Pro against a desktop with an RTX 5060, their processors paired by kind, with each pair's peaks side by side.">
  </picture>
  <figcaption>Two machines compared, processor by processor.</figcaption>
</figure>

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/compare-backends-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/compare-backends-light.png' | relative_url }}"
         alt="The Compare backends screen: an RTX 5060 through CUDA, Vulkan, OpenCL and WebGPU, with the best value of each peak marked.">
  </picture>
  <figcaption>One RTX 5060 through four backends.</figcaption>
</figure>

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/results-npu-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/results-npu-light.png' | relative_url }}"
         alt="Core ML results on the Apple Neural Engine: matrix-multiply rates in fp16 and int8, followed by convolution.">
  </picture>
  <figcaption>The Neural Engine through Core ML.</figcaption>
</figure>

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/results-gpu-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/results-gpu-light.png' | relative_url }}"
         alt="CUDA results on an NVIDIA GeForce RTX 5060: tensor-core rates per data type, from fp64 up to 2:4-sparse fp4, followed by cuBLASLt GEMM rates.">
  </picture>
  <figcaption>Tensor cores on an RTX 5060, one reading per data type.</figcaption>
</figure>

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/results-cpu-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/results-cpu-light.png' | relative_url }}"
         alt="CPU results on an AMD Threadripper PRO 3955WX: its cores, threads, clock and memory, then compute rates per instruction set.">
  </picture>
  <figcaption>The native CPU backend, one row per instruction set.</figcaption>
</figure>

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/dashboard-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/dashboard-light.png' | relative_url }}"
         alt="The Benchmark screen: the Full run and Custom run buttons, and a card each for this machine's CPU, GPU and NPU with the backends that reach it.">
  </picture>
  <figcaption>Every processor in the machine, with the backends that reach it.</figcaption>
</figure>

<figure>
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="{{ '/assets/img/custom-run-dark.png' | relative_url }}">
    <img src="{{ '/assets/img/custom-run-light.png' | relative_url }}"
         alt="The Custom run screen: per-device checkboxes, test-category chips and time budgets for GPU backends, ML on GPU and the CPU backend.">
  </picture>
  <figcaption>A custom run narrows the devices, categories and time budgets.</figcaption>
</figure>

</div>

## Download

Choose the zip for your OS and processor architecture to get both the CLI
and the app. The standard zip works without the vendor-specific backends.
Choose a variant if you want to benchmark a particular vendor API.

<div class="table-scroll" markdown="1">

| Platform | Standard download | Platform options |
|---|---|---|
| Windows or Linux, x86-64 | Desktop zip | `cuda` (NVIDIA), `rocm` (AMD), `oneapi` (Intel) |
| Windows or Linux, Arm64 | Desktop zip | `cuda` (NVIDIA) |
| macOS, Apple silicon | Desktop zip or app-only `.dmg` | Metal and Core ML included |
| Android | Google Play | Runtimes bundled |

</div>

Desktop users install ONNX Runtime, LiteRT and WebGPU [separately](#runtimes).
For first launch on Windows or macOS, see [Running the release binaries](#unsigned).


<div id="release-list">
  <p class="rel-note">
    See the <a href="https://github.com/{{ site.repo }}/releases/latest">latest
    release</a> for downloads.
  </p>
</div>

<p class="rel-note">
  Older versions are on the
  <a href="https://github.com/{{ site.repo }}/releases">releases page</a>.
</p>

<div class="store-links">
  <a href="https://snapcraft.io/xpupeak">
    <svg viewBox="0 0 24 24" aria-hidden="true" width="22" height="22">
      <path d="M12 2.6 21 7v10l-9 4.4L3 17V7z"/>
      <path d="M3 7l9 4.4L21 7M12 11.4v10"/>
    </svg>
    <span class="store-name">Snap Store</span>
    <span class="store-sub">Linux</span>
  </a>
  <a href="https://play.google.com/store/apps/details?id=kr.clpeak">
    <svg viewBox="0 0 24 24" aria-hidden="true" width="22" height="22">
      <rect x="6" y="2.5" width="12" height="19" rx="2.5"/>
      <path d="M10.5 18.5h3"/>
    </svg>
    <span class="store-name">Google Play</span>
    <span class="store-sub">Android</span>
  </a>
</div>

The snap uses classic confinement so it can reach the GPU drivers and device
nodes the benchmarks need:

```console
sudo snap install xpupeak --classic
```

### <a id="unsigned"></a>Running the release binaries

The release binaries aren't signed with a developer certificate, so Windows and
macOS ask before running them the first time.

**Windows:** before extracting the zip, right-click it → **Properties** → tick
**Unblock** → **OK**. Otherwise every file extracted from it carries the
downloaded-from-the-internet mark. If SmartScreen still says "Windows protected
your PC", choose **More info** → **Run anyway**. From PowerShell, this unblocks
a folder that was already extracted:

```powershell
Get-ChildItem -Recurse .\xpupeak-* | Unblock-File
```

**macOS:** open the `.dmg` and drag XpuPeak to Applications. macOS refuses the
first launch; open **System Settings** → **Privacy & Security** and click
**Open Anyway** next to XpuPeak. Right-click → *Open* no longer does this on
macOS 15 and later. Or clear the quarantine flag from a terminal, which is also
the way to run the CLI from the zip:

```console
xattr -dr com.apple.quarantine /Applications/XpuPeak.app
xattr -dr com.apple.quarantine ~/Downloads/xpupeak-*-macos-arm64
```

## <a id="build"></a>Build from source

```console
git clone --recursive https://github.com/krrishnarraj/xpupeak
cd xpupeak
cmake -S . -B build
cmake --build build -j
./build/xpupeak
```

A backend is built when its SDK is found; each can be left out at configure
time. oneAPI needs the DPC++ compiler (`-DCMAKE_CXX_COMPILER=icpx`).

<div class="table-scroll" markdown="1">

| CMake option | Default | When `OFF` |
|---|---|---|
| `XPUPEAK_ENABLE_CUDA` | `ON` | no CUDA backend, even with the toolkit installed |
| `XPUPEAK_ENABLE_ROCM` | `ON` | no ROCm/HIP backend, even with the SDK installed |
| `XPUPEAK_ENABLE_METAL` | `ON` | no Metal backend on Apple platforms |
| `XPUPEAK_ENABLE_ONEAPI` | `ON` | no oneAPI/SYCL backend |
| `XPUPEAK_ENABLE_VULKAN` | `ON` | no Vulkan backend, even with the SDK installed |
| `XPUPEAK_ENABLE_OPENCL` | `ON` | no OpenCL backend |
| `XPUPEAK_ENABLE_WEBGPU` | `ON` | no WebGPU backend (otherwise always built; the runtime is loaded when XpuPeak runs) |
| `XPUPEAK_ENABLE_CPU` | `ON` | no native CPU backend |
| `XPUPEAK_ENABLE_ONNX` | `ON` | no ONNX Runtime backend (otherwise always built; the runtime is loaded when XpuPeak runs) |
| `XPUPEAK_ENABLE_COREML` | `ON` | no Core ML backend (Apple only) |
| `XPUPEAK_ENABLE_LITERT` | `ON` | no LiteRT backend (otherwise always built; the runtime is loaded when XpuPeak runs) |
| `XPUPEAK_ENABLE_GUI` | `ON` | no desktop app (also skipped when no Flutter SDK is found) |

</div>

With the Flutter SDK on `PATH`, the desktop app is built alongside the CLI into
`build/xpupeak-gui/` (`cmake --build build --target xpupeak-gui`). Android and
iOS builds are described in
[`app/AGENTS.md`](https://github.com/{{ site.repo }}/blob/master/app/AGENTS.md).

## <a id="cli"></a>Command line

Backends say *where* a test runs and test flags say *what* runs. A test flag
applies to every backend that has the test, and `--no-<x>` takes anything
away.

```console
xpupeak                            # every test on every device
xpupeak --list-devices             # the hardware and every device, named as --devices takes them
xpupeak --devices cuda:0,vulkan:1  # only these devices
xpupeak --devices coreml:0         # Core ML on the Neural Engine
xpupeak --devices gpu0             # every backend's device on one processor
xpupeak --metal --cpu              # only these backends
xpupeak --no-opencl                # everything except OpenCL
xpupeak --compute                  # one category: --compute, --bandwidth, --latency, --ai, …
xpupeak --single-precision-compute # one test, on every backend that has it
xpupeak --gemm                     # the vendor's tuned matmul, everywhere
xpupeak --onnx --transformer-block # the decoder block on every ONNX provider
xpupeak --describe                 # what each test and each reading measures
xpupeak -o run.xpupeak.json        # save the run as JSON
xpupeak --summary                  # each processor's peaks, once the run is done
xpupeak --annotate cooling=stock   # a fact only you know, saved with the run
xpupeak --compare run.xpupeak.json # run again and compare with a saved run
xpupeak --resume run.xpupeak.json  # finish a run that stopped part-way
xpupeak --max-time-gpu 250         # keep a GPU busy at most 250 ms at a time
xpupeak --max-time-ml-gpu 500      # the same for one ONNX / LiteRT / Core ML run
```

`xpupeak --help` lists the flags available in your build. Backend selection
flags work even when that backend was left out, so a script can use
`--no-cuda` on a Mac. `--onnx-winml` is Windows-only. Runs saved with `-o`
use the
[result format](format-v4.html) that the app's history and `--compare` read
back. `clpeak` still works too: the same command under its 3.x name.

A program that reads saved runs, such as a site that collects results, finds
in the same document how to
[read a run as hardware](format-v4.html#reading-a-run-as-hardware) and
[compare runs](format-v4.html#comparing-runs), and can check a file against
its [JSON Schema](format-v4.schema.json).

## <a id="bugs"></a>Reporting a bug

Numbers that look wrong, missing devices and crashes are all worth reporting.
Attach a verbose run, which records every diagnostic and the device inventory,
so the report can be debugged without access to your machine.

- **CLI:** run `xpupeak --verbose -o report.xpupeak.json` and attach
  `report.xpupeak.json`. If XpuPeak crashed before finishing, attach
  `report.xpupeak.log` from the same folder instead: it is written as the run
  goes, and its last lines are usually where it stopped.
- **App:** turn on **Settings** → **Diagnostics** → **Verbose diagnostics**,
  run again, then use **Share** on the results page. A run the app did not
  survive is in **History**, tagged "did not finish", with **Share log** in its
  menu.

Then [open an issue](https://github.com/{{ site.repo }}/issues/new/choose) and
add the file to it.

## Contributing

Issues and pull requests are welcome. The repository is documented for people
and coding agents alike: `AGENTS.md` files map the tree level by level,
starting at the
[root one](https://github.com/{{ site.repo }}/blob/master/AGENTS.md), with the
architecture, the directory map and the conventions for adding a benchmark or
a backend.
