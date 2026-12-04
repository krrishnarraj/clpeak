# src/common/cmake — Version Handling, Embedded Data and Backend Wiring

Git-describe version derivation and the generated `version.h.in` template;
the headline catalog embedded in the build; the list of backends the root
configures, and the backends wired into both binaries.

## Quick Lookups

- Looking for version derivation? → `version.cmake`, configure time **only**
- Looking for the version header template? → `version.h.in`
- Looking for how a backend is enabled/disabled, or where its SDK is found? → `src/<backend>/cmake/configure.cmake`: its `XPUPEAK_ENABLE_*` option, its search and its configure-summary line, which the root includes for each name in `XPUPEAK_BACKENDS` (`backends.cmake`)

## Key Files

| File | Purpose |
|------|---------|
| `version.cmake` | git-describe → `XPUPEAK_VERSION_STR` (`"unknown"` when git-describe cannot run) → `generated/version.h`; `xpupeak_setup_version(<target>)` puts that header on the target's include path. Included once, by each top-level project (the root `CMakeLists.txt`, `src/ffi/android/`, `src/ffi/ios/`), before the subdirectories that call it |
| `version.h.in` | Template for `generated/version.h` |
| `backends.cmake` | `XPUPEAK_BACKENDS`, every backend by its directory under `src/`, in build order: after including every backend's `cmake/configure.cmake`, the root adds the directories and prints each one's `xpupeak_<backend>_summary()` line in this order. `xpupeak_link_backends(<target>)` adds the backend registry (`src/registry/backend_registry.cpp`) to `xpupeak` and `xpupeak_ffi`, links each backend library that exists, in the same order, and defines its `ENABLE_*`, so the CLI and the GUI are built with the same backends. The registry includes only the backends' public entry headers, so it takes no backend's include paths, definitions or SYCL flags; a backend keeps its SDK's usage requirements `PRIVATE` |
| `warnings.cmake` | `xpupeak_enable_warnings(<target>)`: the one warning set (`-Wall -Wextra`, GCC/Clang/clang-cl, C/C++/ObjC++ only, no `-Werror`), given to `peak_common`, the CPU feature TUs and `xpupeak-engine` where they are created, and to each backend library, the registry, `xpupeak` and `xpupeak_ffi` by `xpupeak_link_backends()`. SDK and vendored header directories are `SYSTEM` |
| `embed_catalog.cmake` | `cmake -P` script: `app/assets/measures.json` → `measures_catalog.cpp` (a byte array, `HeadlineCatalog::bundled()`'s, `include/common/measures.h`).  Run by `src/common/CMakeLists.txt` as a build step that depends on the file, so a catalog edit rebuilds without a reconfigure -- unlike the version, the catalog is data the build should follow |

## Rules

- **Derive the version once, at configure time — never during the build.** The
  GUI build rewrites tracked files (the Flutter SDK owns `pubspec.lock`,
  `analysis_options.yaml`, the generated plugin registrants), so anything
  re-deriving mid-build stamps release binaries `-dirty` from a clean checkout.
  Excluding those files is not a fix — the SDK decides that set, not us.
- The trade-off is that the string is fixed until the next configure: after
  committing, re-run `cmake -B build` to refresh it. The configure summary
  prints the version so it is visible.
- **Never hardcode a version number as the fallback.** A build with no git
  metadata (source tarball, no git binary) reports `"unknown"`, which shows up
  in `--version`, the result document and the CPack archive name. A
  stale hardcoded number there would be indistinguishable from a real release.
- **A backend's dependency search runs in the root's scope**: in its
  `configure.cmake`, which the root `include()`s, not in its own
  `CMakeLists.txt`.  What `find_package` sets in a subdirectory stays there, and
  the imported targets it makes (`CUDA::cuda_driver`, `hip::host`,
  `MKL::MKL_SYCL`, `Threads::Threads`) are invisible to `src/cli` and `src/ffi`,
  which link the backend libraries that use them.  A search only the backend's
  own directory reads may stay there (OpenCL's, Core ML's frameworks, the
  compile probes).  The CPU backend's module is included first, for the reason
  in it.  The mobile superprojects (`src/ffi/android/`, `src/ffi/ios/`) include
  no `configure.cmake`: they set what a search would find and add the backend
  directories themselves.

## When You Change This Directory

- If you change the version scheme → update `version.cmake` and `version.h.in`.
- If you add a new cmake module → update this file's Key Files table.
