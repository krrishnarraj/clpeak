# app/android — what the Android app packages, and how Play delivers it

Gradle builds the native bridge from `src/ffi/android/CMakeLists.txt` and
packages each backend's runtime beside it.  The build commands, and the edits
to keep when the platform directory is regenerated, are in `app/AGENTS.md`.

## The runtimes in the app

- **ONNX Runtime and LiteRT** (with its OpenCL GPU accelerator) come from
  their AARs, for **arm64-v8a** (devices) and **x86_64** (emulator,
  Chromebooks); the 32-bit ABIs are excluded in the `packaging` block of
  `app/build.gradle.kts`.  From an AAB Play serves a split APK per ABI.
- **WebGPU's runtime and the NPU libraries** are staged by
  `tools/fetch_android_libs.sh` before a build that should have them; all of
  it is git-ignored, and the build packages whatever is staged.
  wgpu-native's `libwgpu_native.so` goes into `webgpu/jniLibs/<abi>/`, which
  the base packages for both ABIs; nothing staged, the WebGPU backend lists no
  runtime.  The NPU libraries go into the modules under `npu/`.
- **The NPU libraries** are LiteRT's vendor shims (with several vendors
  present the app picks the SoC's at launch) and, for Qualcomm, the QNN
  runtime both backends load and ONNX Runtime's QNN plugin.  MediaTek's and
  Google Tensor's runtimes are system libraries on the device; Samsung's
  shims are published nowhere.  Staging any switches the build to extracting
  native libraries at install, since LiteRT finds the shim by listing a
  directory, which an APK's internal `lib/` is not.  Gradle refuses an
  incomplete Qualcomm set, and libraries an older script left in the base.
  The backend's part: `src/litert/AGENTS.md`, Packaging.

## NPU delivery

Each NPU module is a dynamic feature module that Play installs with the app
only on the chipsets of its device groups; any other phone downloads none.
`npu/<module>/AndroidManifest.xml` names a module's groups,
`npu/module.gradle.kts` builds them all, `settings.gradle.kts` includes those
staged, and `app/device_targeting_configuration.xml` is the whitelist.

| Module | Holds | Installed on |
|---|---|---|
| `qualcomm_runtime` | the QNN runtime and both stacks' Qualcomm libraries | every whitelisted Snapdragon |
| `qualcomm_runtime_vNN` | one Hexagon generation's Skel/Stub | that generation's |
| `google_tensor_runtime` | LiteRT's shims | Tensor G3–G6 |
| `mediatek_runtime` | LiteRT's shims | the Dimensity chipsets LiteRT's MediaTek plugin names |

**Keep the whitelist current**, as new chipsets reach phones and at every
LiteRT bump.  Play matches the exact pair the phone reports
(`ro.soc.manufacturer`, `ro.soc.model`) and has no vendor-wide selector, so a
chipset missing there gets no NPU libraries and lists no NPU, silently.  Diff
it against LiteRT's own lists, at the release
`third_party/runtimes.properties` pins:

- Snapdragon: `litert/vendors/qualcomm/supported_soc.csv` (chipset → Hexagon
  generation).  Add each to its generation's group under both "QTI" and
  "Qualcomm", which Play cannot tell apart.
- Tensor: the models in
  `litert/python/aot/vendors/google_tensor/target.py`.
- MediaTek: `kPluginSocModels`
  (`litert/vendors/mediatek/compiler/compiler_plugin.cc`) and
  `litert/vendors/mediatek/supported_soc.csv`, under "Mediatek".

A chipset with no published generation stays out until one is published
(SM8735, SM7750 and SM7635 at LiteRT 2.4.1): the wrong Skel loads nothing.  A
new generation needs a module directory and a group of its own;
`fetch_android_libs.sh` stops on a Skel with no module.

What the bundle needs beyond that:

- bundletool refuses modules that carry native libraries for different ABI
  sets, so each module also builds an empty library for every ABI of the base
  (`npu/stub/`), which keeps the 32-bit and x86_64 splits.
- It decides extraction per module, so `module.gradle.kts` copies the base's
  `useLegacyPackaging`.
- Device targeting is an experimental AGP API
  (`android.experimental.enableDeviceTargetingConfigApi`).
- A universal APK built from the bundle (bundletool `--mode=universal`) fuses
  every module; `flutter build apk` carries none.

## When You Change This Directory

- New Snapdragon, Tensor or Dimensity chipsets in phones, or a LiteRT bump →
  update the whitelist before the next Play release.
