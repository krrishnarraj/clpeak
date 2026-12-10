# LiteRT C API headers

Copied verbatim from the `litert_cc_sdk.zip` asset of one LiteRT release,
Apache-2.0 licensed (copyright notices retained in each file).

- **Upstream:** https://github.com/google-ai-edge/LiteRT
- **Release:** `litert` in `../runtimes.properties`
- **Path:** `litert_cc_sdk/litert/c/` inside the release's `litert_cc_sdk.zip`

Only the C API is vendored (`litert/c/`): the transitive include
closure of the entry points `src/litert/litert_runtime.cpp` resolves by name.
The C++ wrapper in the same zip (`litert/cc/`) is deliberately left out — it
pulls in Abseil and FlatBuffers, neither of which XpuPeak builds against.

`litert/build_common/build_config.h` is not upstream's: LiteRT's own CMake
generates it at configure time from `build_config.h.in`, and the copy here
is that template with both feature toggles off.

Headers only — the LiteRT backend dlopens the runtime at run time
(`src/litert/litert_runtime.cpp`), so building XpuPeak needs no LiteRT
installation, and the shipped binary has no link-time dependency on it.

## Why these are checked in, not a submodule

`google-ai-edge/LiteRT` is the whole runtime plus the TFLite converter: a
`--depth 1` clone is well over a gigabyte to deliver a few dozen files. The
release zip is 280 KB and `tools/update_runtimes.sh` refetches it.

## Updating

```sh
tools/update_runtimes.sh litert=2.4.1
```

The script downloads the release's `litert_cc_sdk.zip`, recomputes the
include closure from the same root headers and replaces the vendored set in
one step.  After updating, rebuild and check that every entry point
`src/litert/litert_runtime.cpp` resolves still exists in
`litert_runtime_c_api_so_symbols.txt` upstream.
