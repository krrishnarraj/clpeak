# src/common/cmake — Version, backends, warnings, catalog

The CMake modules every build of the project shares.  Each one's own comments
have the detail.

## Key Files

| File | Purpose |
|------|---------|
| `version.cmake`, `version.h.in` | The version from git-describe, as `XPUPEAK_VERSION_STR` and a generated header.  `xpupeak_setup_version(<target>)` gives a target that header.  Included once by each top-level project: the root and the two mobile ones |
| `backends.cmake` | `XPUPEAK_BACKENDS`, every backend by its directory, in build order.  `xpupeak_link_backends(<target>)` puts the registry and every built backend into `xpupeak` and `xpupeak_ffi` |
| `warnings.cmake` | `xpupeak_enable_warnings(<target>)`, the one warning set, without `-Werror` |
| `embed_catalog.cmake` | `app/assets/measures.json` as bytes, in a build step that follows the file |

How a backend is enabled, and where its SDK is found, is its own
`src/<backend>/cmake/configure.cmake`, which the root includes.

## Rules

- **The version is derived once, at configure time.**  The app's build rewrites
  tracked files, so a version read during the build would say `-dirty` of a
  clean checkout.  After a commit, run `cmake -B build` again to refresh it.
- **The fallback is `unknown`, never a number**, which would look like a real
  release.
- **A backend's SDK search runs in the root's scope**, in its
  `configure.cmake`.  What `find_package` makes in a subdirectory is invisible
  to `src/cli` and `src/ffi`, which link the libraries that use it.  A search
  that only the backend's own directory reads may stay there.
- **The CPU backend's module is included first**, for the reason in it.
- **The mobile projects include no `configure.cmake`**
  (`src/ffi/android/`, `src/ffi/ios/`).  They set what a search would find and
  add the backend directories themselves.
- **A backend keeps its SDK's usage requirements `PRIVATE`**, since the registry
  is built with none of them.
