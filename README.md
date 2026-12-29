# XpuPeak

**clpeak is now XpuPeak.** The new name in 4.0 reflects how far the project
has grown beyond OpenCL. The `clpeak` command still runs the same program
as `xpupeak`.

<a href="https://play.google.com/store/apps/details?id=kr.clpeak"><img alt="Get it on Google Play" height="48" src="https://upload.wikimedia.org/wikipedia/commons/7/78/Google_Play_Store_badge_EN.svg"></a>

[![Build](https://github.com/krrishnarraj/xpupeak/actions/workflows/build.yml/badge.svg?branch=master)](https://github.com/krrishnarraj/xpupeak/actions/workflows/build.yml)

XpuPeak measures peak compute throughput, memory bandwidth and latency on
CPUs, GPUs and NPUs. It combines small, purpose-built kernels with tuned
vendor libraries across eleven backends. Each backend runs the tests it
supports, so you can compare the same operation across APIs or machines.

- **GPU compute APIs:** CUDA, ROCm/HIP, Metal, oneAPI/SYCL, Vulkan, OpenCL, WebGPU
- **AI runtimes (NPU, GPU and CPU):** ONNX Runtime, Core ML, LiteRT
- **CPU:** native kernels, picked per instruction set at run time (x86-64, AArch64)

The command line and the app share one benchmark engine. The app runs on
Windows, macOS, Linux and Android. You can also build it for iOS.

<a href="https://krrishnarraj.github.io/xpupeak/">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/img/summary-dark.png">
  <img alt="XpuPeak app showing the summary of a run on a MacBook Pro: the peak floating-point rate, integer rate and memory bandwidth of its CPU, GPU and Neural Engine, each with the backend that reached it." src="docs/assets/img/summary-light.png">
</picture>
</a>

## What's new in 4.0

- **Processor summaries.** See each processor once, with its best floating-point
  rate, integer rate and memory bandwidth across backends. Use `--summary`
  on the command line or open **Summary** in the app.
- **Selection by processor.** Use `--list-devices` to see which APIs reach each
  processor. For example, `--devices gpu0` runs all the backends listed for
  that GPU.
- **Run recovery.** Continue an interrupted run from a compatible checkpoint
  with `--resume` or **Continue** in the app.

## The app

Choose **Full run** or use **Custom run** to select devices, test categories
and time budgets. Watch results appear as each test finishes, pause when
needed and open a reading's info icon to see what it measures.

In **History**, search, annotate, import or share runs. Pick up to four runs
to compare machines or check a change on the same machine. To compare APIs
on one processor, open **Compare backends** from a single run's results.

## Sample output

Condensed from the saved runs in [`results/`](results/).

```text
$ xpupeak --cuda
Backend: CUDA
  Device 0: NVIDIA GeForce RTX 5060
    Hardware       : 30 SMs · discrete · sm_120 · 2.5 GHz · 7.6 GB
    API            : CUDA 13.5
    Driver         : 620.73.04

    Matrix engine [WMMA / mma.sync]
      fp16     : 42.4 TFLOPS
      fp8_e4m3 : 85.2 TFLOPS
      nvfp4    : 329 TFLOPS
      int8     : 84.8 TOPS

    Matrix multiply [cuBLASLt]
      fp16 acc_fp16 : 78.9 TFLOPS
      nvfp4         : 300 TFLOPS

    Global memory bandwidth
      x4       : 420 GB/s

    Kernel launch latency
      roundtrip : 6.29 us
```

```text
$ xpupeak --devices coreml:0
Backend: CoreML
  Device 0: Apple Neural Engine
    Hardware       : 16 cores
    Accelerator    : Neural Engine

    Matrix multiply
      fp16     : 10.5 TFLOPS
      int8_qdq : 11.5 TOPS

    Transformer block, prefill
      fp16     : 4.99 TFLOPS
      int4_weight : 8.31 TFLOPS

    Transformer block, decode
      fp16     : 48.3 GB/s

    Kernel launch latency
      roundtrip : 639 us
```

More screenshots are on the [project page](https://krrishnarraj.github.io/xpupeak/).

## Download and install

Each [release](https://github.com/krrishnarraj/xpupeak/releases/latest) has a
zip per desktop platform with the CLI and the app, plus `cuda`, `rocm` and `oneapi`
variants that add those backends, and a `.dmg` of the macOS app. The binaries
aren't signed with a developer certificate, so the OS asks before running them
the first time.

**Windows:** before extracting, right-click the zip → **Properties** → tick
**Unblock** → **OK**. If SmartScreen still says "Windows protected your PC",
choose **More info** → **Run anyway**.

**macOS:** open the `.dmg` and drag XpuPeak to Applications. The first launch
is refused; open **System Settings** → **Privacy & Security** and click
**Open Anyway** next to XpuPeak. Or clear the quarantine flag from a terminal,
which also works for the CLI from the zip:

```sh
xattr -dr com.apple.quarantine /Applications/XpuPeak.app
xattr -dr com.apple.quarantine ~/Downloads/xpupeak-*-macos-arm64
```

**Linux:** `sudo snap install xpupeak --classic`, or use the zip as it is.

**Android:** [Google Play](https://play.google.com/store/apps/details?id=kr.clpeak).

## Build from source

```sh
git clone --recursive https://github.com/krrishnarraj/xpupeak
cd xpupeak
cmake -S . -B build
cmake --build build -j
./build/xpupeak
```

A backend is built when its SDK is found, and `-DXPUPEAK_ENABLE_<BACKEND>=OFF`
leaves it out. The WebGPU, ONNX Runtime and LiteRT backends need no SDK: their
[runtimes](#ai-runtimes-and-webgpu) are loaded when XpuPeak runs. The desktop
app is built alongside the CLI when the Flutter SDK is on `PATH`, into
`build/xpupeak-gui/`. The
[project page](https://krrishnarraj.github.io/xpupeak/#build) lists the
backend and app options. See [app/AGENTS.md](app/AGENTS.md) for Android and
iOS builds.

## Usage

```sh
xpupeak                             # every test on every device
xpupeak --list-devices              # the hardware and its devices, named as --devices takes them
xpupeak --devices cuda:0,vulkan:1   # only these devices
xpupeak --devices gpu0              # every backend's device on one processor
xpupeak --vulkan --opencl           # only these backends
xpupeak --bandwidth                 # one category: --compute, --bandwidth, --latency, --ai, …
xpupeak --gemm                      # one test, on every backend that has it
xpupeak --describe                  # what each test and each reading measures
xpupeak -o run.xpupeak.json         # save the run as JSON
xpupeak --summary                   # each processor's peaks, once the run is done
xpupeak --compare run.xpupeak.json  # run again and compare with a saved run
xpupeak --resume run.xpupeak.json   # finish a run that stopped part-way
```

`xpupeak --help` lists every flag available in your build. On desktop, each
backend runs in its own process by default, so a driver crash affects only
that backend. Android and iOS run the benchmarks in the app's process.

### AI runtimes and WebGPU

The Android app carries these runtimes. The desktop downloads don't, so install
the ones you want to measure:

- **ONNX Runtime:** a [release](https://github.com/microsoft/onnxruntime/releases)
  or your package manager's. Its build decides which providers it has;
  `--onnx-ep` adds one it lacks, and `--onnx-winml` installs the ones Windows
  offers for the machine.
- **LiteRT:** the `libLiteRt` library inside the `ai-edge-litert` Python package.
- **WebGPU:** [wgpu-native](https://github.com/gfx-rs/wgpu-native/releases) or
  Dawn.

XpuPeak looks for each under its usual name in the system's library paths.
`--onnx-lib`, `--litert-lib` and `--webgpu-lib`, or **Settings** in the app,
name a file anywhere else. `xpupeak --list-devices` shows what was found.

## Reporting a bug

Numbers that look wrong, missing devices and crashes are all worth reporting.
Attach a verbose run so the report can be debugged without your machine.

- **CLI:** run `xpupeak --verbose -o report.xpupeak.json` and attach
  `report.xpupeak.json`. If XpuPeak crashed before finishing, attach
  `report.xpupeak.log` from the same folder instead: it is written as the run
  goes.
- **App:** turn on **Settings** → **Diagnostics** → **Verbose diagnostics**,
  run again, then use **Share** on the results page. A run the app did not
  survive is in **History**, tagged "did not finish", with **Share log** in its
  menu.

Then [open an issue](https://github.com/krrishnarraj/xpupeak/issues/new/choose)
and add the file to it.

## Contributing

Issues and pull requests are welcome. Start at the
[root `AGENTS.md`](AGENTS.md) for the architecture, the directory map and the
conventions for adding a benchmark or a backend. For local conventions,
check the relevant subdirectory for its own `AGENTS.md`.
Saved runs in [`results/`](results/) are
the baselines to check a suspicious number against, and [`NOTES.md`](NOTES.md)
lists the workarounds for runtime bugs that are waiting on an upstream fix.
