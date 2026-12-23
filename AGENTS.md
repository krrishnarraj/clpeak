# XpuPeak — CPU, GPU and NPU peaks

Cross-API compute benchmark tool. Measures compute, bandwidth, and latency
across OpenCL, Vulkan, CUDA, ROCm/HIP, Metal, oneAPI/SYCL and WebGPU GPU
backends — plus a native CPU backend, an ONNX Runtime backend that reaches
NPUs, a Core ML backend for Apple's Neural Engine, and a LiteRT backend for
Android's NPUs (Qualcomm, MediaTek, Google Tensor, Samsung) and its GPU/CPU
runtime — from a single binary.

## Architecture

```
Peak (src/common/peak.cpp, include/common/peak.h)   ← abstract base
├── CudaPeak   → src/cuda/                           ← CUDA backend
├── RocmPeak   → src/rocm/                           ← ROCm/HIP backend
├── MetalPeak  → src/metal/                          ← Metal backend
├── OneapiPeak → src/oneapi/                         ← oneAPI/SYCL backend (Intel GPUs)
├── vkPeak     → src/vulkan/                         ← Vulkan backend
├── clPeak     → src/opencl/                         ← OpenCL backend
├── WebgpuPeak → src/webgpu/                         ← WebGPU backend
├── CpuPeak    → src/cpu/                            ← native CPU backend (plain C++ / std::thread)
├── CoreMLPeak → src/coreml/                         ← Core ML backend (Apple Neural Engine / GPU / CPU; Apple only)
├── LitertPeak → src/litert/                         ← LiteRT backend (NPU / GPU / CPU accelerators; Android's native AI runtime)
└── OnnxPeak   → src/onnx/                           ← ONNX Runtime backend (NPU / GPU / CPU via execution providers)
```

Shared code lives in `src/common/` and `include/common/`. Each backend has its
own `CMakeLists.txt` that builds a static library (`peak_opencl`, etc.).
The CLI entry point is `src/cli/main.cpp`. The Flutter GUI (`app/`) drives the
same backends through the `xpupeak_ffi` C-ABI bridge (`src/ffi/`), in its own
process. Both run benchmarks through one function, `runBenchmarks()`
(`include/common/run_host.h`), over the one backend registry
(`src/registry/`), which is sorted by the `Backend` enum -- the single order
that `--help`, `--list-devices`, the GUI catalog, a run and the result
document all share. On desktop that function and the listing only
supervise: each backend's device scan and each backend's run is a worker
process of its own (`include/common/run_workers.h`) -- the CLI's is itself
again (`--in-process` keeps one process, for a debugger), the app's the
`xpupeak-engine` host -- so no vendor runtime loads beside the GUI or
another backend's runtime, and a crash costs one backend. Android and iOS
run everything in the app's process.

## Directory Map

| Path | Purpose |
|------|---------|
| `include/common/` | All neutral headers — `peak.h`, `benchmark_enums.h`, `logger.h` (base), `logger_text.h` (shared text logger), etc. |
| `include/<backend>/` | Each backend's public entry header, `<backend>_backend.h` (`vulkan_backend.h`, `onnx_backend.h`, …): the one function that gives its registry entry, and for ONNX Runtime, LiteRT and WebGPU the runtime setters the app's settings call. Nothing else, and no SDK header: the class and the rest of the backend's declarations are its internal header in `src/<backend>/` (`vk_peak.h`, `onnx_peak.h`, …) |
| `src/common/` | `Peak` base, gating, result store, calibration, inventory (no logger) |
| `src/opencl/` | OpenCL backend: `clPeak` class + per-benchmark `.cpp` + `.cl` kernels |
| `src/vulkan/` | Vulkan backend: `vkPeak` class + SPIR-V shaders |
| `src/webgpu/` | WebGPU backend: `WebgpuPeak` class + WGSL shaders |
| `src/cuda/` | CUDA backend: `CudaPeak` class + `.cu` kernels (AOT-compiled to fatbins at build time, embedded in the binary) |
| `src/rocm/` | ROCm/HIP backend: `RocmPeak` class + `.hip` kernels (AOT-compiled with hipcc --genco at build time, embedded in the binary) |
| `src/metal/` | Metal backend: `MetalPeak` class (ObjC++) + `.metal` kernels |
| `src/oneapi/` | oneAPI/SYCL backend: `OneapiPeak` class + SYCL kernels (inline lambdas, AOT/JIT via DPC++) |
| `src/cpu/` | Native CPU backend: `CpuPeak` class + `std::thread` pool + per-ISA SIMD kernels (one feature TU per ISA, runtime-dispatched); cache/DRAM bandwidth + memory latency |
| `src/onnx/` | ONNX Runtime backend: `OnnxPeak` class + per-benchmark `.cpp`. Each execution provider (QNN / OpenVINO / VitisAI / CoreML / NNAPI / GPU / CPU) is one device; the runtime is dlopen'd and models are emitted as protobuf bytes in memory |
| `src/coreml/` | Core ML backend (ObjC++ session + plain C++ tests): `CoreMLPeak` class + per-benchmark `.cpp`. Each Core ML compute device (Neural Engine / GPU / CPU) is one device; ML Program models are emitted as protobuf bytes + a weight blob and compiled at run time, and the compute plan proves per operation where they ran |
| `src/litert/` | LiteRT backend: `LitertPeak` class + per-benchmark `.cpp`. Each accelerator (NPU via a vendor dispatch library / GPU / CPU) is one device; `.tflite` models are emitted as FlatBuffer bytes in memory, the runtime is dlopen'd, and `IsFullyAccelerated` plus the profiler prove what ran where |
| `src/registry/` | `backend_registry.cpp` — the one list of backends in this build (`backendRegistry()`, `include/common/backend_registry.h`), sorted by the `Backend` enum; compiled into both `xpupeak` and `xpupeak_ffi` by `src/common/cmake/backends.cmake`, which also links the backend libraries and sets `ENABLE_*` for both |
| `src/cli/` | Desktop CLI: `main.cpp` |
| `src/ffi/` | `xpupeak_ffi` C-ABI bridge for the GUI (event-stream logger, launch/cancel, catalog, the runtime setup); the desktop app's worker host (`xpupeak-engine`), which the library finds beside itself; `xpupeak-gui` CMake target; Android/iOS build superprojects |
| `app/` | Flutter GUI — one codebase for Android, iOS, macOS, Linux, Windows (Dart FFI over `src/ffi`) |
| `third_party/` | Vendored submodules: `libopencl-stub`, `Vulkan-Headers` (Android build); vendored headers: `onnxruntime/`, `litert/` and `webgpu/` (C APIs — no library needed to build); `runtimes.properties`, the one place each runtime's version is written |
| `tools/` | Helper scripts (`build_ios_native.sh` — stages the iOS xcframework and the runtimes the app embeds; `make_dmg.sh` — macOS GUI disk image; `update_runtimes.sh` — change a runtime version in `third_party/runtimes.properties` and refetch the headers vendored from it, `--check` for what is newer; `fetch_android_libs.sh` — stage the libraries the Android app packages beyond its AARs: wgpu-native for WebGPU, and the NPU libraries -- LiteRT's vendor shims and, for Qualcomm, the QNN runtime and ONNX Runtime's QNN plugin; `fetch_winml.ps1` — stage the Windows ML runtime for `--onnx-winml`; `icons/generate_icons.py` — regenerate every platform's app icon from `icons/xpupeak_master_1024.png`; `screenshots.sh` — regenerate the README/site screenshots from `results/`, via `app/integration_test/screenshots_test.dart` and `screenshots/frame.py`) |
| `src/common/cmake/` | Version handling (`version.cmake`, `version.h.in`) — git-describe once at configure time; `embed_catalog.cmake`, which embeds the headline catalog at build time; `backends.cmake`, which lists the backends (`XPUPEAK_BACKENDS`, whose `src/<backend>/cmake/configure.cmake` the root includes) and wires the backend registry and every built backend into `xpupeak` and `xpupeak_ffi` |
| `results/` | Saved reference runs (`-o` output) per vendor — the baselines a suspicious number gets checked against, in format 4: `--compare` and the app's Import read them |
| `NOTES.md` | Every gate that exists because a runtime crashes rather than declines — the fault, where the gate lives, and the command that proves it can go.  Nothing else belongs there, and each entry is deleted when that release is fixed |
| `snap/` | Snap packaging (`snapcraft.yaml`, classic confinement): the `xpupeak` snap, titled XpuPeak, with apps `xpupeak`, `xpupeak-gui` and `clpeak` (run as `xpupeak.clpeak` unless the store grants the alias); `snap/gui/` holds the launcher entry and its icon |
| `packaging/flatpak/` | Flathub packaging for `io.github.krrishnarraj.XpuPeak` — manifest + AppStream MetaInfo (Vulkan+OpenCL+CPU only) |
| `packaging/signpath/` | Windows code signing — the SignPath artifact configuration (which binaries in each Windows zip get signed), the reviewed copy of what the dashboard holds; the `sign-windows` job in `.github/workflows/build.yml`, which would submit to it, is off (`if: false`) until a release certificate is issued, and `docs/code-signing.md` is the public policy |
| `packaging/homebrew/` | Homebrew formula (`xpupeak.rb`) for macOS + Linuxbrew, targeting homebrew-core; installs `xpupeak` and the `clpeak` link |
| `docs/` | GitHub Pages site (Jekyll, built natively by Pages from this folder — no plugins). `format-v4.md` is the published result format, a work in progress until 4.0.0: the spec, and the guide for a program that reads runs (*Reading a run as hardware*, *Comparing runs*). `format-v4.schema.json` is its JSON Schema, open to unknown keys and words. Also holds the app screenshots the README links to, in `docs/assets/img/` — generated by `tools/screenshots.sh`, never edited by hand. The site icon there, `icon.png`, is a copy of the Linux app icon (`app/linux/runner/resources/xpupeak_icon.png`) |

## Build

- Desktop: `cmake -B build && cmake --build build` gives `build/xpupeak`, and
  `build/clpeak` beside it: the 3.x command, the same program under its old
  name (a link; on Windows a copy of the exe). Help, usage and error messages
  print the name it was started as (`programName()`,
  `include/common/options.h`), and nothing else differs.
- Each backend: `-DXPUPEAK_ENABLE_VULKAN=OFF`, etc.
- GUI: built automatically as `xpupeak-gui` when the Flutter SDK is detected
  (disable with `-DXPUPEAK_ENABLE_GUI=OFF`); bundle lands in `build/xpupeak-gui/`.
  Mobile builds: see `app/AGENTS.md`.
- All backend static libs are built PIC (`CMAKE_POSITION_INDEPENDENT_CODE`):
  they link into both `xpupeak` and the `xpupeak_ffi` shared library.
- Packaging: `cpack -G ZIP` ships CLI + GUI in one archive — `bin/xpupeak`,
  `bin/clpeak` (kept as a link on Unix), `bin/xpupeak-gui` (wrapper) and the
  Flutter bundle under `gui/`; macOS puts `XpuPeak.app` at the archive root
  instead. macOS also has `--target xpupeak-gui-dmg` (`tools/make_dmg.sh`) for
  the drag-to-Applications disk image, volume `XpuPeak <version>`, shipped next
  to the zip. CI's Verify package step unpacks each zip and runs both commands.

## Quick Lookups

- **Adding a new benchmark?** → the backend's `AGENTS.md` + `include/common/benchmark_enums.h` (a `Benchmark` names what is measured, never which backend; reuse one when the measurement exists elsewhere), its row in `kFamilies` (`src/common/vocabulary.cpp`: flag, title, category, defaults) and its help line in `src/common/options.cpp`; its tests open under its `admit()`, which is what names their family in the file
- **Adding a new backend?** → `src/common/AGENTS.md` for the `Peak` interface; then a `Backend` enum value (`include/common/benchmark_enums.h`), a row in the backend table (`src/common/options.cpp`), a public entry header `include/<backend>/<backend>_backend.h` declaring `BackendEntry <backend>Backend()` and nothing that needs an SDK header, defined in its sources as `backendEntry<YourPeak>()` (`include/common/backend_registry.h`), a call to it in `src/registry/backend_registry.cpp`, its directory name in `XPUPEAK_BACKENDS` (`src/common/cmake/backends.cmake`), and its kind in `backendKind()` / `backendPortable()` (`src/common/vocabulary.cpp`); a `src/<backend>/cmake/configure.cmake` holding its `XPUPEAK_ENABLE_*` option, its SDK search and its configure-summary line (`xpupeak_<backend>_summary()`), which the root includes -- the root `CMakeLists.txt` itself needs no edit (a mobile build adds the directory in `src/ffi/android/` or `src/ffi/ios/`); in its own CMakeLists, `ENABLE_*` on `peak_common` too, which `options.cpp`'s `XPUPEAK_BUILT_*` block reads for the table's built-in column. A dlopen'd runtime with options of its own (`--webgpu-lib`) sets them in a `static configure(const CliOptions &)` on its class, and says what loaded in a `static writeRuntimeStatus(JsonWriter &)`, which its registry entry finds. The CLI, the GUI bridge, the help, the listing and `--devices` need nothing else
- **Classifying or explaining a test?** → `include/common/AGENTS.md`
  § What a backend authors at `beginTest()` (shape, axis, variant, prose)
- **Result output format?** → `docs/format-v4.md` (the schema, and the *Compatibility* rules every change to it follows) + `include/common/run_document.h`; its words — data types, dim keys, vendors, kinds, families — are `include/common/vocabulary.h`, and the headline catalog is `app/assets/measures.json`
- **Peaks, headlines, comparing two runs?** → the measure engine and the compare, twice: C++ (`include/common/measures.h`, `run_compare.h`; `--summary`, `--compare`, the catalog embedded at build time) and Dart (`app/lib/src/model/measures.dart`, `compare.dart`). They answer alike, key for key and verdict for verdict, by the rules of `docs/format-v4.md` § Comparing runs: a rule changed in one is changed in the other in the same commit
- **Which part a processor is, the same on every OS and backend?** → its model key, twice: `include/common/model_key.h` and `app/lib/src/model/model_key.dart`, byte for byte by docs/format-v4.md § Model keys; a rule changed in one is changed in the other in the same commit
- **Describing a device, or showing one?** → `include/common/AGENTS.md` § What a backend describes at `beginDevice()`: one `DeviceDescription` per device for its listing and its run, one writer, and one presenter written twice (`include/common/device_text.h`, `app/lib/src/model/device_text.dart`), which answer alike line for line by docs/format-v4.md § Showing a device -- a rule changed in one is changed in the other in the same commit
- **Which processor a device is a view of?** → `include/common/hardware_link.h` (the linker, run before every save, and its queries) and `docs/format-v4.md` § Linking; a backend's part is the `logger::Identity` and `HardwareFacts` it passes at `beginDevice()`, described in its own `AGENTS.md` § Identity, and the OS's is its own list of GPUs, `include/common/host_gpus.h`
- **Adding a data type, or a row a vendor library or an ML runtime runs?** → its answer has to show the arithmetic it is named for, or the row is skipped or named for what it shows: `include/common/AGENTS.md` § What a row's data type claims, over the probes of `include/common/arith_proof.h`
- **Saying what a reading measured, so it compares across backends?** → `dims` and `revision` at `beginTest()` / `emit()` / `skip()`: `include/common/AGENTS.md` § `dims`
- **Emitting a diagnostic, or reading one back?** → `XPUPEAK_LOG` / `XPUPEAK_VLOG` in `include/common/diagnostics.h`; every line lands on the document's `log` via `RunLog` (`include/common/run_log.h`), and with `-o` on the `<output>.log` sidecar as it happens — `--verbose` is what makes a dump debuggable without the machine
- **CLI options?** → `include/common/options.h`
- **Is this number plausible?** → the saved runs in `results/<vendor>/`
- **Reading run files in another program: by processor, compared, ranked?** → `docs/format-v4.md` § Reading a run as hardware and § Comparing runs (the measure key, the best of a key, revisions, which runs rank, `run_id`, privacy and trust), and `docs/format-v4.schema.json` to check a file
- **A run that died part-way, or was cancelled?** → it left `<output>.partial.json` beside its sidecar or its saved document (`include/common/run_checkpoint.h`); `--resume <output>` (or the checkpoint's path) continues it into the same document (`include/common/run_resume.h`), and the app offers that from History and, for one it died in, on its next launch (`app/AGENTS.md`).  A backend's gate is `admit()` (`include/common/peak.h`), whose guard is what marks a Benchmark finished
- **Changing the ONNX Runtime, Core ML or LiteRT backend?** → `include/common/AGENTS.md` § ML runtimes, the rules the three share (measurement shape, ladder bounds, placement guard, read-back, answer check); each backend's `AGENTS.md` says only how it differs
- **Gating a test's sizes on memory?** → `xpupeak::memoryBudget()` (`include/common/host_resources.h`) for the budget, and the backend's count of what a session holds (`litertHeldBytes()`, `coremlHeldBytes()`, `onnxHeldBytes()`): every copy of the constants and every intermediate tensor, not the tensor
- **Withholding a graph a runtime crashes on rather than declines?** → the narrowest existing fence that covers it (a format everywhere: `onnxProviderFenceReason()`, `litertPlanFor()`; one test's graph: `variantFence` / `decodeFence` in that test), the fault in the row's reason, and an entry in `NOTES.md` saying what lifting it takes

## AGENTS.md System

These files are a **map**, not a knowledge base. Three rules keep them useful:

- **No duplication across levels.** A parent summarizes; details live in the
  child's `AGENTS.md`. A directory whose whole content is already stated by its
  parent doesn't need a file at all.
- **No duplication with the code.** Why a kernel is shaped a certain way, what a
  compiler does to it, and what was measured belong in a comment next to that
  code, where it is read at the moment it matters. `AGENTS.md` states the rules
  that span files, and points at the code for the rest.
- **Current facts only.** Not investigation history, not before/after tuning
  deltas, not corrections of earlier notes — git holds those. If a note is only
  true of a past version of the code, delete it.

Update one when you add/remove/move files, change an interface or module
boundary, add a backend or benchmark category, or change build structure. Don't
update for bug fixes, tuning constants, or cosmetic changes.
