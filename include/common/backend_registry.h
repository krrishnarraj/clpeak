#ifndef XPUPEAK_BACKEND_REGISTRY_H
#define XPUPEAK_BACKEND_REGISTRY_H

#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <common/benchmark_enums.h>
#include <common/inventory.h>

class Peak;
class JsonWriter;
struct CliOptions;

// One backend as the hosts see it: its identity, how to enumerate its
// devices and construct it, and the runtime it loads, if any.  Each backend
// gives its own from the one function its public entry header declares
// (`BackendEntry vulkanBackend()`, include/vulkan/vulkan_backend.h), defined
// in its sources as backendEntry<itsClass>() below, so a host reaches the
// backend without its class or its SDK's headers.
struct BackendEntry
{
    Backend id;
    BackendInventory (*enumerate)();
    std::unique_ptr<Peak> (*create)();
    // The SDK the backend was built with, its name and version ("CUDA
    // 13.0"): the result's `build.backends[].sdk`.  A backend class gives it
    // by a `static std::string buildSdk()`; one that has none -- built from
    // headers alone -- gives "".
    std::string (*sdk)();
    // The run's options for the runtime the backend loads (--onnx-lib,
    // --litert-npu-dir, --webgpu-lib, ...), set before anything enumerates,
    // since enumerating is what loads it; an option not given leaves the
    // runtime's setting as it is.  A backend class gives it by a
    // `static void configure(const CliOptions &)`; one with no options of
    // its own gives nothing, and this does nothing.
    void (*configure)(const CliOptions &);
    // The runtime the backend loads, as the app's settings show it: its
    // fields written into an open object -- `available`, `version`, `path`,
    // `error` (why none loaded), `pendingRuntime` ({`path`, ...}, a choice
    // made after it loaded, which waits for the next launch) when there is
    // one, then the backend's own.  The writer of the object adds `builtIn`
    // (xpupeak_copy_*_status_json, src/ffi).  A backend class gives it by a
    // `static void writeRuntimeStatus(JsonWriter &)`; null for one that
    // loads no runtime of its own.
    void (*runtimeStatus)(JsonWriter &);
};

// Every backend in this build, in Backend order -- the one order --help,
// --list-devices, the GUI catalog, a run and the result document share.
// Built once in src/registry/backend_registry.cpp and sorted by id there,
// so the enum alone decides the order and a backend cannot be registered
// out of place.  The CLI and the GUI bridge iterate this and nothing else,
// and both run through runBenchmarks() (include/common/run_host.h).
const std::vector<BackendEntry> &backendRegistry();

namespace backend_entry_detail
{

// A backend class's build SDK (P::buildSdk()), or "" for one without.
template <class P, class = void>
struct BuildSdk
{
    static std::string get() { return ""; }
};
template <class P>
struct BuildSdk<P, std::void_t<decltype(P::buildSdk())>>
{
    static std::string get() { return P::buildSdk(); }
};

// A backend class's runtime options (P::configure()), or nothing to set.
template <class P, class = void>
struct Configure
{
    static void apply(const CliOptions &) {}
};
template <class P>
struct Configure<P, std::void_t<decltype(P::configure(std::declval<const CliOptions &>()))>>
{
    static void apply(const CliOptions &opts) { P::configure(opts); }
};

// A backend class's runtime status (P::writeRuntimeStatus()), or none.
template <class P, class = void>
struct RuntimeStatus
{
    static constexpr void (*writer)(JsonWriter &) = nullptr;
};
template <class P>
struct RuntimeStatus<P, std::void_t<decltype(P::writeRuntimeStatus(std::declval<JsonWriter &>()))>>
{
    static constexpr void (*writer)(JsonWriter &) = &P::writeRuntimeStatus;
};

} // namespace backend_entry_detail

// The entry of backend class P, for the backend's entry function to return.
// The class says which backend it is (P::kBackend); nothing is repeated here.
template <class P>
BackendEntry backendEntry()
{
    return {P::kBackend,
            [] { return P::enumerate(); },
            []() -> std::unique_ptr<Peak> { return std::make_unique<P>(); },
            [] { return backend_entry_detail::BuildSdk<P>::get(); },
            &backend_entry_detail::Configure<P>::apply,
            backend_entry_detail::RuntimeStatus<P>::writer};
}

#endif // XPUPEAK_BACKEND_REGISTRY_H
