# XpuPeak — CPU, GPU and NPU peaks

A benchmark of what processors can do at most: compute, bandwidth and latency.
One program reaches them through eleven backends, as a command line and as an
app.

## How it fits together

```
Peak (include/common/peak.h)          the base class of every backend
├── CudaPeak    src/cuda/             NVIDIA GPUs
├── RocmPeak    src/rocm/             AMD GPUs
├── MetalPeak   src/metal/            Apple GPUs
├── OneapiPeak  src/oneapi/           Intel GPUs, through SYCL
├── vkPeak      src/vulkan/           any GPU
├── clPeak      src/opencl/           any GPU, and CPUs
├── WebgpuPeak  src/webgpu/           any GPU
├── CpuPeak     src/cpu/              the host CPU, in plain C++
├── CoreMLPeak  src/coreml/           Apple's Neural Engine, GPU and CPU
├── LitertPeak  src/litert/           Android's NPUs, GPUs and CPUs
└── OnnxPeak    src/onnx/             NPUs, GPUs and CPUs, by execution provider
```

- Each backend builds one static library.  `src/registry/` lists those in this
  build, in the order of the `Backend` enum, which is the order of everything.
- The command line (`src/cli/`) and the app (`app/`, over `src/ffi/`) run the
  benchmarks through one function, `runBenchmarks()`
  (`include/common/run_host.h`).
- **On desktop each backend's scan and run is a process of its own**
  (`include/common/run_workers.h`), so a crash costs one backend.
  `--in-process` keeps one process, for a debugger.  Android and iOS run
  everything in the app's process.
- A run is saved as one JSON document, `docs/format-v4.md`.

## Where to look

**First, the `AGENTS.md` of the directory you work in.**  A backend also needs
`include/common/AGENTS.md`, and ONNX Runtime, Core ML and LiteRT need
`include/common/ml/AGENTS.md` too.

| To | Read |
|---|---|
| Add a benchmark | `include/common/AGENTS.md` § Adding a benchmark, then the backend's file |
| Add a data type | the backend's file, and `include/common/AGENTS.md` § What a row's data type claims |
| Add a backend | `src/common/AGENTS.md` § Adding a backend |
| Shape a kernel | `include/common/kernel-rules.md` |
| Say what a test or a reading measured | `include/common/AGENTS.md` § What a backend authors at `beginTest()` |
| Describe a device | `include/common/AGENTS.md` § What a backend describes at `beginDevice()` |
| Change the result format, or read a file | `docs/format-v4.md`, whose *Compatibility* rules every change follows, and `docs/format-v4.schema.json` |
| Find which shared file does what | `include/common/AGENTS.md` § Files |
| Add or change a command-line option | `src/cli/AGENTS.md` |
| Change the app | `app/AGENTS.md` |
| Answer "Is this number plausible?" | the saved runs in `results/<vendor>/` |
| Withhold a graph that a runtime crashes on | the narrowest fence in that backend that covers it, the fault in the row's reason, and an entry in `NOTES.md` |
| Size a test to the memory there is | `memoryBudget()` (`include/common/host_resources.h`), against what a session holds and not the tensor |
| Continue a run that died | `--resume`: `include/common/run_resume.h` |
| Start a new file | Its directory's indentation, by `.editorconfig`: 4 spaces in the shared code, `src/cli/`, `src/ffi/`, `src/metal/`, kernels, CMake and scripts, 2 in the other backends and the app |
| Find out why a number looks wrong | a run with `--verbose -o`: every diagnostic is on the document's `log`, and on `<output>.log` as it happens |

## Written twice

Some rules are written in C++ and in Dart, and answer alike.  **Change one, and
change the other in the same commit.**

| Rule | C++ (`include/common/`) | Dart (`app/lib/src/model/`) | Fixed by `docs/format-v4.md` |
|---|---|---|---|
| Measure keys, headlines | `measures.h` | `measures.dart`, `headlines.dart` | § Comparing runs |
| Two runs compared | `run_compare.h` | `compare.dart` | § Comparing runs |
| System, package and processor keys | `model_key.h` | `model_key.dart` | § Model keys |
| How a processor or a device reads | `device_text.h` | `device_text.dart` | § Showing a device |
| The words, and what each family defaults to | `vocabulary.h` | `vocabulary.dart` | § Vocabulary |

The headline catalog is one file, `app/assets/measures.json`, which the build
embeds in the command line.

## Directories

| Path | What is there |
|------|---------|
| `include/common/` | The shared headers, and what every backend authors |
| `include/common/ml/` | What the three ML backends share |
| `include/<backend>/` | The one header a backend shows the registry, with no SDK in it.  The rest of its declarations are in `src/<backend>/` |
| `src/common/` | The shared code |
| `src/common/cmake/` | The version, the list of backends, the warnings, the embedded catalog and kernels |
| `src/<backend>/` | One backend, its kernels included |
| `src/cuda_rocm/` | What the CUDA and ROCm backends share: kernels, and tests compiled into each |
| `src/registry/` | The one list of the backends in this build |
| `src/cli/` | The command line |
| `src/ffi/` | The C bridge the app loads, its worker host, and the mobile build projects |
| `app/` | The Flutter app: Android, iOS, macOS, Linux, Windows |
| `third_party/` | Vendored headers and submodules, and `runtimes.properties`, where each runtime's version is written |
| `tests/console_mute_check.cpp` | Console capture and shutdown checks, including the Windows GUI subsystem |
| `tests/golden/` | Shared v4 fixtures, `validate.py` for schema and semantics, and native checks enabled by `-DXPUPEAK_BUILD_TESTS=ON` for CTest |
| `tools/` | Scripts (below) |
| `results/` | Saved runs, by vendor: the baselines |
| `docs/` | The website, which GitHub Pages builds, and the format's specification and schema |
| `NOTES.md` | Every gate that exists because a runtime crashes, and what lifting it takes.  Nothing else |
| `snap/`, `packaging/flatpak/`, `packaging/homebrew/` | Store and package recipes |
| `packaging/signpath/` | What gets signed in the Windows zips.  The signing job is off until a certificate is issued, and releases ship unsigned (`docs/code-signing.md`) |

| Script in `tools/` | Does |
|------|---------|
| `update_runtimes.sh` | Changes a runtime's version and refetches its headers.  `--check` lists newer ones |
| `fetch_android_libs.sh` | Stages the Android app's WebGPU and NPU libraries |
| `fetch_winml.ps1` | Stages the Windows ML runtime |
| `build_ios_native.sh` | Builds the iOS framework and stages its runtimes |
| `make_dmg.sh` | Makes the macOS disk image |
| `screenshots.sh` | Makes the screenshots in `docs/assets/img/` from `results/`.  They are never edited by hand |
| `icons/generate_icons.py` | Makes every platform's icon from one image.  `docs/assets/img/icon.png` is a copy of the Linux one |

## Build

```console
cmake -B build && cmake --build build
```

- That gives `build/xpupeak`, and `build/clpeak` beside it: the 3.x command,
  the same program under its old name.
- `-DXPUPEAK_ENABLE_VULKAN=OFF` leaves a backend out, and so for each.  One
  whose SDK is not found is left out by itself, and the configure summary says
  so.
- The app is built as `build/xpupeak-gui/` where Flutter is found
  (`-DXPUPEAK_ENABLE_GUI=OFF` skips it).  Mobile builds: `app/AGENTS.md`.
- The backend libraries are position-independent, since they also go into the
  app's shared library.
- `cpack -G ZIP` packs both.  On macOS `--target xpupeak-gui-dmg` makes the
  disk image.

## Keeping these files

They are a map, not a knowledge base.

- **Nothing is said at two levels.**  A parent points, and the child explains.
  A directory its parent already covers needs no file.
- **Nothing the code says.**  Why a kernel is shaped so, what a compiler does
  to it and what was measured go in a comment beside that code.  An
  `AGENTS.md` states the rules that span files.
- **A comment gives the rule first, then why**, with at most one figure and the
  machine it was read on.  The other measurements, and how the code came to be
  so, are in git's history.
- **Only what holds now.**  No history, no figures from tuning, no corrections
  of earlier notes.

Change one when a file is added, moved or removed, or when an interface, a
backend, a benchmark category or the build changes.  A bug fix, a tuned
constant or a cosmetic change needs none.
