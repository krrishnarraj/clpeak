---
layout: default
title: XpuPeak — CPU, GPU and NPU peaks
---

XpuPeak measures the **peak compute throughput, memory bandwidth and latency**
that CPUs, GPUs and NPUs actually reach. It uses small, tight kernels alongside
each vendor's own tuned libraries, reaches a device through every API that
exposes it, and runs the same tests on each, so the numbers from one machine
can be compared side by side.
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

- **Compute:** single, half, double, mixed and bf16 precision, integer and
  dot-product throughput, and divide (floating-point and integer) and
  square-root rates.
- **Matrix engines:** tensor cores and their equivalents, driven directly:
  CUDA `mma.sync`, AMD MFMA and WMMA, Apple `simdgroup_matrix`, Intel XMX
  `joint_matrix`, Vulkan cooperative matrices, and CPU AMX, SME and i8mm.
  Dense and 2:4 sparse where the hardware has both.
- **Vendor libraries:** cuBLASLt, hipBLASLt, MPS, oneMKL, Accelerate and BNNS,
  so a hand-written kernel can be checked against the tuned path. On Apple
  GPUs, scaled-dot-product attention too.
- **Bandwidth:** device, local/shared, image and host-transfer bandwidth; CPU
  cache and DRAM bandwidth per level; main-memory and transfer bandwidth
  through the AI runtimes; and the texture sampling rate of Apple GPUs.
- **Latency:** kernel-launch round trip, memory latency per cache level,
  atomics and branch mispredicts; the round trip through the AI runtimes.
- **AI workloads:** matmul and convolution peaks per data type, and one
  transformer decoder block (prefill and decode) across weight formats from
  fp32 down to int4. A numeric-error test measures each format against an
  fp32 reference, so a faster one shows what it costs in accuracy.
- **CPU extras:** fp32 scaling from one thread per core to every SMT thread.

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

On a desktop every backend runs in a process of its own, so a driver or runtime
that crashes costs only that backend's results.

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

### What a number means

A reading is only published for the device it names. When an AI runtime
cannot place a whole graph on the requested NPU or GPU, the row reports
`unsupported` with the reason instead of quietly measuring a CPU fallback. On
Apple hardware XpuPeak reads Core ML's compute plan for each timed model to
check, per operation, which unit ran it. A reading that cannot be taken on a
device is listed with the reason, never left blank.

Saved runs from known hardware live in
[`results/`](https://github.com/{{ site.repo }}/tree/master/results).
They are the baselines to check a surprising number against.

## The app

The app and the CLI are the same benchmark engine. One Flutter app runs on
Windows, macOS, Linux and Android, and it can be built for iOS.

- **Run** everything, or pick the devices, test categories and time budgets.
  Results stream in as they are measured, and a run can be paused.
- **Summary:** each processor's peak floating-point and integer rates and
  memory bandwidth, the best over every backend, with the backend that reached
  it. They are measurements, never scores.
- **Compare** up to four saved runs, from one machine or several: processors
  are paired by kind, with every measure side by side.
- **Compare backends:** one device of one run through up to four of the
  backends that reached it.
- **History:** search, rename, share and import runs, and add what only you
  know, such as the cooling or a power limit. A run that was cancelled or
  crashed can be continued from where it stopped.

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
         alt="The Custom run screen: per-device checkboxes, test-category chips and time-budget sliders for GPU and CPU backends.">
  </picture>
  <figcaption>A custom run narrows the devices, categories and time budgets.</figcaption>
</figure>

</div>

## <a id="download"></a>Download

Each release has a zip per platform with the CLI and the app. The `cuda`,
`rocm` and `oneapi` variants add the backends that need a vendor SDK at build
time. On macOS the `.dmg` holds the app. ONNX Runtime, LiteRT and WebGPU come
[separately](#runtimes). Windows binaries are not signed yet, so
SmartScreen may warn on first run.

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

## Command line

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

`xpupeak --help` lists every flag. Every flag parses in every build, so a
script can say `--no-cuda` on a Mac. `--resume` keeps the options the run
started with, and `--skip-crashed` beside it records the test a run crashed in
instead of trying it again. Runs saved with `-o` use the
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
