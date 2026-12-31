#ifndef XPUPEAK_DEVICE_INFO_H
#define XPUPEAK_DEVICE_INFO_H

#include <string>
#include <vector>
#include <common/benchmark_enums.h>   // DeviceType
#include <common/hardware_facts.h>    // HardwareFacts

// ── One device, described once ─────────────────────────────────────────────
//
// What a backend says about one of its devices, built in one place per
// backend and handed whole to both its listing (InventoryDevice,
// include/common/inventory.h) and its run (logger::DeviceSpec, which is this
// type), so `--list-devices`, the app's catalog, the live run and the saved
// file cannot disagree (docs/format-v4.md, Device).
//
// The processor says what the hardware is (`facts`, merged onto the
// processor before the save); the device says how the backend reaches it
// (`software`).  What only one backend has, and what explains one of its
// numbers, is `properties`.  include/common/AGENTS.md § What a backend
// describes at beginDevice() says what goes where.

// A backend's own fact about a device, as a display string: a key in
// sentence case and its value with the unit in it ("Working set",
// "21.3 GB").  Never a key a typed field holds, a path or an identifier.
struct DeviceProp {
    std::string key;
    std::string value;
};

// The software path a backend reaches a device by: `software` in the file.
// Every field is optional and absent where the backend has nothing to say.
struct SoftwareInfo {
    // The version of the backend's API the device is reached at: Vulkan's
    // "1.4.351", OpenCL's "3.0", CUDA's "13.0", HIP's "6.4", Metal's "4".
    std::string apiVersion;
    // The implementation of the API under the backend, where it names one:
    // WebGPU's "wgpu-native", a Vulkan driver's name ("KosmicKrisp",
    // "llvmpipe").  Not OpenCL's platform, which is the device's `platform`.
    std::string implementation;
    // The implementation's version (wgpu-native's), or an ML runtime's own
    // where the runtime is the implementation (ONNX Runtime's "1.31.0").
    std::string version;
    // The API a layered implementation runs on: a NativeApi word
    // (include/common/vocabulary.h) -- KosmicKrisp's "metal", wgpu-native's
    // "vulkan", oneAPI's "level_zero".
    std::string nativeApi;
    // ONNX Runtime's execution provider: "CoreMLExecutionProvider".
    std::string provider;
    // Where an ML runtime ran it: Core ML's compute device
    // ("neural_engine", "gpu", "cpu"), LiteRT's accelerator ("npu", "gpu",
    // "cpu"), OpenVINO's device_type.
    std::string accelerator;
    // The vendor software's version, in its own spelling ("615.71.09").
    // Absent where the OS is the driver: `system.os` holds that.
    std::string driver;

    bool empty() const
    {
        return apiVersion.empty() && implementation.empty() && version.empty() &&
               nativeApi.empty() && provider.empty() && accelerator.empty() &&
               driver.empty();
    }
};

// Who a device is, as its API says: the evidence that links it to its
// processor (docs/format-v4.md, Linking).  The identifiers are raw and stay
// in the process -- a GPU's UUID is in effect a serial number -- so the
// document gets tokens of them, never the values (DeviceEvidence::tokens),
// made as the device opens under the run's key, and a listing's under this
// process's (xpupeak::evidenceFrom / listingEvidence,
// include/common/hardware_link.h).  Each is in the one form every API's is
// written in -- xpupeak::uuidText(), luidText(), pciBusText(),
// registryText() -- or the same identifier read through two APIs gives two
// tokens.  The flags identify nothing and are kept as they are.
struct DeviceIdentity {
    std::string uuid;             // the API's device UUID: uuidText()
    std::string luid;             // Windows' adapter LUID: luidText()
    std::string pciBus;           // "0000:01:00.0": pciBusText()
    std::string registryId;       // Metal's registryID: registryText()
    bool host       = false;      // executes on the host CPU: a CPU driver, an ML runtime's CPU path
    bool socNpu     = false;      // is the SoC's NPU
    bool socGpu     = false;      // is the SoC's GPU (an Android GPU delegate, QNN's)
    bool defaultGpu = false;      // is the platform's default GPU (LiteRT WebGPU, Core ML on Metal)
    bool socAccelerator = false;  // runs on the SoC, on no one unit it names (Android NNAPI)
};

struct DeviceDescription {
    std::string name;
    // The platform it is on, for a backend with platforms (OpenCL's
    // CL_PLATFORM_NAME); empty for every other backend, whose devices are
    // on the backend itself.  Identity, beside `name` and `index`.
    std::string platform;
    int platformIndex = -1;       // that platform's index, for a backend with platforms
    int index = -1;               // the backend's own numbering: what --devices takes
    // What the backend classified the device as -- the file's `type`.
    // Every backend knows; Unknown is only for a device its API declines to
    // classify (Vulkan's OTHER, OpenCL's CUSTOM).
    DeviceType type = DeviceType::Unknown;

    HardwareFacts facts;          // what its API reports of the hardware, typed
    SoftwareInfo  software;       // the software path the backend reaches it by
    std::vector<DeviceProp> properties;   // the backend's own extras
    DeviceIdentity identity;      // becomes `evidence`; never written as it is
    std::string ext;              // experimental fields: a JSON object, or ""
};

#endif  // XPUPEAK_DEVICE_INFO_H
