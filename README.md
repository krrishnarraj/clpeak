# XpuPeak

<a href="https://play.google.com/store/apps/details?id=kr.clpeak"><img alt="Get it on Google Play" height="48" src="https://upload.wikimedia.org/wikipedia/commons/7/78/Google_Play_Store_badge_EN.svg"></a>
<a href="https://snapcraft.io/xpupeak"><img alt="Get it from the Snap Store" height="48" src="https://snapcraft.io/static/images/badges/en/snap-store-black.svg"></a>

[![Latest release](https://img.shields.io/github/v/release/krrishnarraj/xpupeak?label=release)](https://github.com/krrishnarraj/xpupeak/releases/latest)
[![Build](https://github.com/krrishnarraj/xpupeak/actions/workflows/build.yml/badge.svg?branch=master)](https://github.com/krrishnarraj/xpupeak/actions/workflows/build.yml)
[![License](https://img.shields.io/github/license/krrishnarraj/xpupeak)](LICENSE)

**XpuPeak — CPU, GPU and NPU peaks.** It measures the peak compute throughput,
memory bandwidth and latency that CPUs, GPUs and NPUs actually reach, using
small, tight kernels alongside each vendor's own tuned libraries. It reaches a
device through every API that exposes it and runs the same tests on each, so
the numbers from one machine can be compared side by side.

- **GPU compute APIs:** CUDA, ROCm/HIP, Metal, oneAPI/SYCL, Vulkan, OpenCL, WebGPU
- **AI runtimes (NPU, GPU and CPU):** ONNX Runtime, Core ML, LiteRT
- **CPU:** native kernels, picked per instruction set at run time (x86-64, AArch64)

The same engine ships as a command-line tool and as an app for Windows, macOS,
Linux and Android. The app sums up each processor's peaks, compares up to four
saved runs, or one device through each of its backends, and can pause a run or
continue one that stopped.

<a href="https://krrishnarraj.github.io/xpupeak/">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/img/summary-dark.png">
  <img alt="XpuPeak app showing the summary of a run on a MacBook Pro: the peak floating-point rate, integer rate and memory bandwidth of its CPU, GPU and Neural Engine, each with the backend that reached it." src="docs/assets/img/summary-light.png">
</picture>
</a>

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

## Build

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
[project page](https://krrishnarraj.github.io/xpupeak/#build) lists every
option; Android and iOS builds are in [`app/AGENTS.md`](app/AGENTS.md).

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

`xpupeak --help` lists every flag. Each backend runs in a process of its own,
so a driver or runtime that crashes costs only that backend's results.
`clpeak` still works too: the same command under its 3.x name.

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

## Running the release binaries

Each [release](https://github.com/krrishnarraj/xpupeak/releases/latest) has a
zip per platform with the CLI and the app, plus `cuda`, `rocm` and `oneapi`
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

## For AI agents

The tree is documented for coding agents with `AGENTS.md` files. Start at the
[root `AGENTS.md`](AGENTS.md) for the architecture, the directory map and the
conventions for adding a benchmark or a backend; a subdirectory's own
`AGENTS.md` covers the code in it. Saved runs in [`results/`](results/) are
the baselines to check a suspicious number against, and [`NOTES.md`](NOTES.md)
lists the workarounds for runtime bugs that are waiting on an upstream fix.
