#include <common/vocabulary.h>

#include <cctype>
#include <cstddef>

// Every list below is append-only (include/common/vocabulary.h): a new value
// goes at the end of its table and of its enum, and a string here is never
// changed.  The static_asserts keep each table one string per enum value.

namespace xpupeak {

namespace {

template <class E, std::size_t N>
const char *nameIn(const char *const (&names)[N], E v)
{
    const std::size_t i = static_cast<std::size_t>(v);
    return i < N ? names[i] : "";
}

template <class E, std::size_t N>
bool parseIn(const char *const (&names)[N], const std::string &s, E &out)
{
    for (std::size_t i = 0; i < N; i++)
        if (s == names[i])
        {
            out = static_cast<E>(i);
            return true;
        }
    return false;
}

#define XPUPEAK_VOCAB_LIST(E, names)                                          \
    static_assert(sizeof(names) / sizeof(names[0]) ==                        \
                      static_cast<std::size_t>(E::COUNT),                    \
                  #E " needs exactly one string per value")

// ── Data types ─────────────────────────────────────────────────────────────

const char *const kDTypes[] = {
    "fp64", "fp32", "tf32", "fp16", "bf16",
    "fp8_e4m3", "fp8_e5m2", "fp8_e4m3fnuz", "fp8_e5m2fnuz",
    "fp6_e3m2", "fp6_e2m3", "fp4_e2m1",
    "mxfp8_e4m3", "mxfp8_e5m2", "mxfp6_e3m2", "mxfp6_e2m3", "mxfp4", "nvfp4",
    "int64", "int32", "int24", "int16", "int8", "int4",
    "uint64", "uint16", "uint8", "uint4",
    "uint32",
};
XPUPEAK_VOCAB_LIST(DType, kDTypes);

// ── Dim keys and their values ──────────────────────────────────────────────

const char *const kQuant[]       = {"none", "qdq", "lut", "block", "channel"};
const char *const kSparsity[]    = {"dense", "2:4"};
const char *const kScope[]       = {"core", "device"};
const char *const kLevel[]       = {"l1", "l2", "l3", "slc", "dram"};
const char *const kPattern[]     = {"random", "linear", "page_stride", "predictable"};
const char *const kOp[]          = {"read", "write", "copy", "triad", "fdiv", "fsqrt", "dispatch",
                                    "roundtrip", "mispredict"};
const char *const kDirection[]   = {"h2d", "d2h", "roundtrip"};
const char *const kMemory[]      = {"pinned", "pageable"};
const char *const kPixelFormat[] = {"rgba32f", "rgba16f", "rgba8", "r32f"};
const char *const kPhase[]       = {"prefill", "decode"};
const char *const kContention[]  = {"none", "all"};
const char *const kIsa[]         = {"scalar", "sse2", "ssse3", "sse4_2", "avx", "avx2", "avx512",
                                    "avx10", "amx", "neon", "sve", "sve2", "sme", "sme2"};
const char *const kImpl[]        = {"cublaslt", "hipblaslt", "rocblas", "rocwmma", "onemkl", "mps",
                                    "mpsgraph", "accelerate", "bnns"};
const char *const kBound[]       = {"throughput", "latency"};
const char *const kPrecision[]   = {"full", "reduced"};
XPUPEAK_VOCAB_LIST(dim::Quant, kQuant);
XPUPEAK_VOCAB_LIST(dim::Sparsity, kSparsity);
XPUPEAK_VOCAB_LIST(dim::Scope, kScope);
XPUPEAK_VOCAB_LIST(dim::Level, kLevel);
XPUPEAK_VOCAB_LIST(dim::Pattern, kPattern);
XPUPEAK_VOCAB_LIST(dim::Op, kOp);
XPUPEAK_VOCAB_LIST(dim::Direction, kDirection);
XPUPEAK_VOCAB_LIST(dim::Memory, kMemory);
XPUPEAK_VOCAB_LIST(dim::PixelFormat, kPixelFormat);
XPUPEAK_VOCAB_LIST(dim::Phase, kPhase);
XPUPEAK_VOCAB_LIST(dim::Contention, kContention);
XPUPEAK_VOCAB_LIST(dim::Isa, kIsa);
XPUPEAK_VOCAB_LIST(dim::Impl, kImpl);
XPUPEAK_VOCAB_LIST(dim::Bound, kBound);
XPUPEAK_VOCAB_LIST(dim::Precision, kPrecision);

using DC = DimClass;
using DK = DimKind;
using DD = DimDefault;

// Indexed by Dim.  A key's class and default never change; a correction is
// a new key (docs/format-v4.md, Compatibility).
const DimKeyInfo kDims[] = {
    {"dtype", DC::Identity, DK::DataType, DD::FamilyDtype, "",
     "the data type the operation computes on: its inputs'"},
    {"weights", DC::Identity, DK::DataType, DD::SameAsDtype, "",
     "the stored weights' type, where it is not the activations'"},
    {"acc", DC::Identity, DK::DataType, DD::FamilyAcc, "",
     "the accumulator's type"},
    {"quant", DC::Variant, DK::Word, DD::None, "",
     "how quantized weights are scaled: quantize-dequantize pairs, a lookup table, "
     "a scale per block, a scale per output channel"},
    {"sparsity", DC::Identity, DK::Word, DD::Value, "dense",
     "structured sparsity"},
    {"scope", DC::Identity, DK::Word, DD::Value, "device",
     "how much of the processor ran it: one thread on one core, or all of it"},
    {"threads_per_core", DC::Identity, DK::Integer, DD::None, "",
     "threads per core, where SMT is what is measured"},
    {"level", DC::Identity, DK::Word, DD::None, "",
     "where the data lived"},
    {"pattern", DC::Identity, DK::Word, DD::Value, "random",
     "the access pattern; page_stride puts every read on another page, predictable "
     "is a branch the CPU guesses right"},
    {"in_flight", DC::Identity, DK::Integer, DD::Value, "1",
     "independent accesses in flight at once"},
    {"op", DC::Identity, DK::Word, DD::None, "",
     "the operation"},
    {"direction", DC::Identity, DK::Word, DD::None, "",
     "which way the data moved between the host and the device"},
    {"memory", DC::Identity, DK::Word, DD::None, "",
     "the host memory a transfer used"},
    {"pixel_format", DC::Identity, DK::Word, DD::None, "",
     "an image's texel format"},
    {"phase", DC::Identity, DK::Word, DD::None, "",
     "a transformer block's phase"},
    {"context", DC::Identity, DK::Integer, DD::None, "",
     "tokens: a prefill's sequence length, a decode's KV-cache length"},
    {"contention", DC::Identity, DK::Word, DD::Value, "none",
     "whether every other thread competed for the same data"},
    {"width", DC::Variant, DK::Integer, DD::None, "",
     "vector width, in elements"},
    {"chains", DC::Variant, DK::Integer, DD::None, "",
     "independent dependency chains in flight"},
    {"isa", DC::Variant, DK::Word, DD::None, "",
     "the instruction set a CPU kernel was written in"},
    {"simd_bits", DC::Variant, DK::Integer, DD::None, "",
     "vector register width in bits: 128, 256, 512, or the SVE or SME vector length"},
    {"impl", DC::Variant, DK::Word, DD::None, "",
     "the library that ran it"},
    {"form", DC::Variant, DK::Text, DD::None, "",
     "a spelling of the same work: a race's winner, a layout, a graph form"},
    {"tile", DC::Variant, DK::Text, DD::None, "",
     "a matrix tile or instruction shape"},
    {"problem_size", DC::Variant, DK::Integer, DD::None, "",
     "a GEMM's edge, where a test sweeps sizes"},
    {"bound", DC::Identity, DK::Word, DD::Value, "throughput",
     "what limits a compute kernel: enough independent chains to fill every pipe, or "
     "one chain whose every operation waits on the one before"},
    {"precision", DC::Identity, DK::Word, DD::Value, "full",
     "whether the arithmetic was as wide as the data type: reduced is an fp32 graph "
     "the device multiplied in a narrower type, by the error of its answer"},
};
XPUPEAK_VOCAB_LIST(Dim, kDims);

struct WordList {
    const char *const *names;
    unsigned           count;
};

template <std::size_t N>
constexpr WordList words(const char *const (&names)[N])
{
    return {names, static_cast<unsigned>(N)};
}

WordList wordsOf(Dim d)
{
    switch (d)
    {
    case Dim::Quant:       return words(kQuant);
    case Dim::Sparsity:    return words(kSparsity);
    case Dim::Scope:       return words(kScope);
    case Dim::Level:       return words(kLevel);
    case Dim::Pattern:     return words(kPattern);
    case Dim::Op:          return words(kOp);
    case Dim::Direction:   return words(kDirection);
    case Dim::Memory:      return words(kMemory);
    case Dim::PixelFormat: return words(kPixelFormat);
    case Dim::Phase:       return words(kPhase);
    case Dim::Contention:  return words(kContention);
    case Dim::Isa:         return words(kIsa);
    case Dim::Impl:        return words(kImpl);
    case Dim::Bound:       return words(kBound);
    case Dim::Precision:   return words(kPrecision);
    default:               return {nullptr, 0};
    }
}

// ── Families ───────────────────────────────────────────────────────────────

using FM = FamilyMethod;
using AR = AccRule;

// Indexed by Benchmark.  A flag is its family's name in every result file
// (`benchmark`, and every test's id: docs/format-v4.md § Families), and a
// family never changes its name once 4.0.0 ships: a reader groups and
// compares by it.  A new spelling for the command line is an alias beside the
// old one (options.cpp), never a rename.  A title may be reworded; nothing
// keys on it.
constexpr FamilyInfo kFamilies[] = {
    {Benchmark::ComputeSP,        "single-precision-compute",
        "Single-precision compute", Category::Compute,
        FM::Vector,  true,  DType::Fp32,   AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeHP,        "half-precision-compute",
        "Half-precision compute", Category::Compute,
        FM::Vector,  true,  DType::Fp16,   AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeDP,        "double-precision-compute",
        "Double-precision compute", Category::Compute,
        FM::Vector,  true,  DType::Fp64,   AR::SameAsDtype, DType::Fp32},
    // fp16 inputs, fp32 accumulate: what "mixed" means.
    {Benchmark::ComputeMP,        "mixed-precision-compute",
        "Mixed-precision compute", Category::Compute,
        FM::Vector,  true,  DType::Fp16,   AR::Fixed,       DType::Fp32},
    {Benchmark::ComputeBF16,      "bfloat16-compute",
        "BF16 compute", Category::Compute,
        FM::Vector,  true,  DType::Bf16,   AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeInt,       "integer-compute",
        "Integer compute", Category::Compute,
        FM::Vector,  true,  DType::Int32,  AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeIntFast,   "integer-compute-fast",
        "24-bit integer compute", Category::Compute,
        FM::Vector,  true,  DType::Int24,  AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeChar,      "integer-compute-char",
        "8-bit integer compute", Category::Compute,
        FM::Vector,  true,  DType::Int8,   AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeShort,     "integer-compute-short",
        "16-bit integer compute", Category::Compute,
        FM::Vector,  true,  DType::Int16,  AR::SameAsDtype, DType::Fp32},
    // Dot products sum into a wider accumulator.
    {Benchmark::ComputeInt8DP,    "int8-dot-product-compute",
        "INT8 dot-product compute", Category::Compute,
        FM::Vector,  true,  DType::Int8,   AR::Usual,       DType::Fp32},
    {Benchmark::ComputeInt16DP,   "int16-dot-product-compute",
        "INT16 dot-product compute", Category::Compute,
        FM::Vector,  true,  DType::Int16,  AR::Usual,       DType::Fp32},
    // E4M3 and E5M2 both: no one data type.
    {Benchmark::ComputeFP8DP,     "fp8-dot-product-compute",
        "FP8 dot-product compute", Category::Compute,
        FM::Vector,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    // fp32 and fp64 rows.
    {Benchmark::ComputeDivSqrt,   "divide-sqrt-compute",
        "Divide and square-root compute", Category::Compute,
        FM::Vector,  false, DType::Fp32,   AR::SameAsDtype, DType::Fp32},
    {Benchmark::ComputeIntDiv,    "integer-divide-compute",
        "Integer divide compute", Category::Compute,
        FM::Vector,  true,  DType::Uint64, AR::SameAsDtype, DType::Fp32},
    {Benchmark::MatrixCompute,    "matrix-compute",
        "Matrix compute", Category::Compute,
        FM::Matrix,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::Gemm,             "gemm",
        "GEMM", Category::Compute,
        FM::Library, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::Attention,        "attention",
        "Attention", Category::Compute,
        FM::Library, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::Conv,             "convolution",
        "Convolution", Category::Compute,
        FM::Graph,   false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::NumericError,     "numeric-error",
        "Numeric error", Category::Compute,
        FM::Graph,   false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::SmtScaling,       "smt-scaling",
        "SMT scaling", Category::Compute,
        FM::Vector,  true,  DType::Fp32,   AR::SameAsDtype, DType::Fp32},
    {Benchmark::CryptoAes,        "aes",
        "AES-128 encrypt", Category::Crypto,
        FM::Crypto,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::CryptoSha256,     "sha256",
        "SHA-256 hash", Category::Crypto,
        FM::Crypto,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::CryptoSha512,     "sha512",
        "SHA-512 hash", Category::Crypto,
        FM::Crypto,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::CryptoCrc32c,     "crc32c",
        "CRC32-C checksum", Category::Crypto,
        FM::Crypto,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::GlobalBW,         "global-memory-bandwidth",
        "Global memory bandwidth", Category::Bandwidth,
        FM::Memory,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::LocalBW,          "local-memory-bandwidth",
        "Local memory bandwidth", Category::Bandwidth,
        FM::Memory,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::ImageBW,          "image-memory-bandwidth",
        "Image memory bandwidth", Category::Bandwidth,
        FM::Memory,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::TransferBW,       "transfer-bandwidth",
        "Transfer bandwidth", Category::Bandwidth,
        FM::Memory,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::CacheBandwidth,   "cache-bandwidth",
        "Cache bandwidth", Category::Bandwidth,
        FM::Memory,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::TextureSample,    "texture-sample",
        "Texture sample rate", Category::Bandwidth,
        FM::Memory,  false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::KernelLatency,    "kernel-launch-latency",
        "Kernel launch latency", Category::Latency,
        FM::Latency, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::MemoryLatency,    "memory-latency",
        "Memory latency", Category::Latency,
        FM::Latency, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::Atomics,          "atomics",
        "Atomic latency", Category::Latency,
        FM::Latency, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::BranchPenalty,    "branch-penalty",
        "Branch mispredict penalty", Category::Latency,
        FM::Latency, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::StoreForward,     "store-forward",
        "Store-to-load forwarding", Category::Latency,
        FM::Latency, false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::TransformerBlock, "transformer-block",
        "Transformer block", Category::Ai,
        FM::Graph,   false, DType::Fp32,   AR::Usual,       DType::Fp32},
    {Benchmark::HostMemoryRead,   "host-memory-read",
        "GPU host memory read", Category::Bandwidth,
        FM::Memory,  false, DType::Uint32,  AR::SameAsDtype, DType::Uint32},
};
static_assert(sizeof(kFamilies) / sizeof(kFamilies[0]) ==
                  static_cast<std::size_t>(Benchmark::COUNT),
              "every Benchmark needs exactly one family row");

constexpr bool familiesInEnumOrder()
{
    for (std::size_t i = 0; i < sizeof(kFamilies) / sizeof(kFamilies[0]); i++)
        if (kFamilies[i].benchmark != static_cast<Benchmark>(i)) return false;
    return true;
}
static_assert(familiesInEnumOrder(), "family rows must be in Benchmark enum order");

const char *const kMethods[] = {"vector", "matrix", "library", "graph", "memory", "latency",
                                "crypto"};
XPUPEAK_VOCAB_LIST(FamilyMethod, kMethods);

const char *const kFacets[] = {"", "prefill", "decode"};
XPUPEAK_VOCAB_LIST(TestFacet, kFacets);

// ── Hardware, system, backends ─────────────────────────────────────────────

const char *const kProcessorKinds[] = {"cpu", "gpu", "npu", "accelerator"};
const char *const kPackageKinds[]   = {"soc", "cpu", "discrete"};
const char *const kLinks[]          = {"uuid", "luid", "pci_bus", "registry", "host", "soc",
                                       "sole", "own"};
const char *const kClusterKinds[]   = {"prime", "performance", "efficiency", "low_power"};
const char *const kCacheLevels[]    = {"l1d", "l1i", "l2", "l3", "slc"};
const char *const kEngineKinds[]    = {"matrix"};
const char *const kEngineScopes[]   = {"core", "cluster"};
const char *const kEngineReaches[]  = {"instructions", "library"};
const char *const kCpuFeatures[]    = {"sse2", "ssse3", "sse4_1", "sse4_2", "avx", "avx2", "fma",
                                       "avx512f", "avx512bw", "avx512vl", "avx512dq",
                                       "avx512_vnni", "avx512_bf16", "avx512_fp16",
                                       "avx_vnni", "avx_vnni_int8", "avx_vnni_int16", "avx10",
                                       "avx10_2", "amx_tile", "amx_int8", "amx_bf16", "amx_fp16",
                                       "amx_fp8", "vaes",
                                       "neon", "fp16", "fhm", "dotprod", "bf16", "i8mm", "sve",
                                       "sve2", "sme", "sme2", "sme_f64f64", "sme_i16i64",
                                       "fp8dot4",
                                       "aes", "sha256", "sha512", "crc32"};
const char *const kVendors[]        = {"amd", "apple", "arm", "google", "imagination", "intel",
                                       "mediatek", "nvidia", "qualcomm", "samsung", "microsoft",
                                       "broadcom", "huawei", "mesa", "pocl", "ampere", "hygon",
                                       "zhaoxin", "fujitsu", "marvell"};
const char *const kFormFactors[]    = {"mobile", "laptop", "desktop", "server"};
const char *const kFormDetails[]    = {"phone", "tablet", "embedded"};
const char *const kFormEvidence[]   = {"model", "os", "characteristics", "battery",
                                       "platform_role", "chassis", "device_tree", "default"};
const char *const kPowerSources[]   = {"ac", "battery"};
const char *const kBackendKinds[]   = {"gpu", "cpu", "ai"};
const char *const kBackendStatuses[] = {"ran", "no_runtime", "no_device", "not_selected",
                                       "not_reached", "failed"};
const char *const kNativeApis[]     = {"vulkan", "metal", "d3d12", "d3d11", "opengl", "opengles",
                                       "opencl", "level_zero", "cuda", "hip", "webgpu",
                                       "native_cpu"};
XPUPEAK_VOCAB_LIST(ProcessorKind, kProcessorKinds);
XPUPEAK_VOCAB_LIST(PackageKind, kPackageKinds);
XPUPEAK_VOCAB_LIST(LinkEvidence, kLinks);
XPUPEAK_VOCAB_LIST(ClusterKind, kClusterKinds);
XPUPEAK_VOCAB_LIST(CacheLevel, kCacheLevels);
XPUPEAK_VOCAB_LIST(EngineKind, kEngineKinds);
XPUPEAK_VOCAB_LIST(EngineScope, kEngineScopes);
XPUPEAK_VOCAB_LIST(EngineReach, kEngineReaches);
XPUPEAK_VOCAB_LIST(CpuFeature, kCpuFeatures);
XPUPEAK_VOCAB_LIST(Vendor, kVendors);
XPUPEAK_VOCAB_LIST(FormFactor, kFormFactors);
XPUPEAK_VOCAB_LIST(FormFactorDetail, kFormDetails);
XPUPEAK_VOCAB_LIST(FormFactorEvidence, kFormEvidence);
XPUPEAK_VOCAB_LIST(PowerSource, kPowerSources);
XPUPEAK_VOCAB_LIST(BackendKind, kBackendKinds);
XPUPEAK_VOCAB_LIST(BackendStatus, kBackendStatuses);
XPUPEAK_VOCAB_LIST(NativeApi, kNativeApis);

// PCI vendor ids, and the ids Khronos assigns (VkVendorId, above 0xFFFF) to
// vendors that have none.  Several ids can name one vendor.
struct PciVendor {
    std::uint32_t id;
    Vendor        vendor;
};
const PciVendor kPciVendors[] = {
    {0x1002, Vendor::Amd},          // ATI / AMD graphics
    {0x1022, Vendor::Amd},          // AMD CPUs and chipsets
    {0x106b, Vendor::Apple},
    {0x13b5, Vendor::Arm},          // Mali
    {0x1ae0, Vendor::Google},
    {0x1010, Vendor::Imagination},  // PowerVR
    {0x8086, Vendor::Intel},
    {0x8087, Vendor::Intel},
    {0x14c3, Vendor::Mediatek},
    {0x10de, Vendor::Nvidia},
    {0x5143, Vendor::Qualcomm},     // Adreno, as Vulkan and OpenCL report it
    {0x17cb, Vendor::Qualcomm},
    {0x4d4f4351, Vendor::Qualcomm}, // "QCOM", the ACPI id DXGI gives an Adreno on Windows
    {0x144d, Vendor::Samsung},      // Xclipse
    {0x1414, Vendor::Microsoft},    // WARP, the Basic Render Driver
    {0x14e4, Vendor::Broadcom},     // VideoCore
    {0x19e5, Vendor::Huawei},
    {0x10005, Vendor::Mesa},        // VK_VENDOR_ID_MESA: llvmpipe, lavapipe
    {0x10006, Vendor::Pocl},        // VK_VENDOR_ID_POCL
};

struct CpuidVendor {
    const char *id;
    Vendor      vendor;
};
const CpuidVendor kCpuidVendors[] = {
    {"GenuineIntel", Vendor::Intel},
    {"AuthenticAMD", Vendor::Amd},
    {"HygonGenuine", Vendor::Hygon},
    {"  Shanghai  ", Vendor::Zhaoxin},
    {"CentaurHauls", Vendor::Zhaoxin},
};

struct MidrVendor {
    unsigned implementer;
    Vendor   vendor;
};
const MidrVendor kMidrVendors[] = {
    {0x41, Vendor::Arm},
    {0x42, Vendor::Broadcom},
    {0x43, Vendor::Marvell},        // Cavium
    {0x46, Vendor::Fujitsu},
    {0x48, Vendor::Huawei},         // HiSilicon
    {0x4e, Vendor::Nvidia},
    {0x51, Vendor::Qualcomm},
    {0x53, Vendor::Samsung},
    {0x56, Vendor::Marvell},
    {0x61, Vendor::Apple},
    {0x69, Vendor::Intel},
    {0x6d, Vendor::Microsoft},
    {0xc0, Vendor::Ampere},
};

// The brands a SoC or a CPU is called by in place of its vendor, and the
// initials Android gives for Qualcomm (ro.soc.manufacturer, "QTI").
struct BrandVendor {
    const char *word;
    Vendor      vendor;
};
const BrandVendor kBrandVendors[] = {
    {"dimensity", Vendor::Mediatek},
    {"exynos", Vendor::Samsung},
    {"helio", Vendor::Mediatek},
    {"hisilicon", Vendor::Huawei},
    {"kirin", Vendor::Huawei},
    {"qti", Vendor::Qualcomm},
    {"snapdragon", Vendor::Qualcomm},
    {"tensor", Vendor::Google},
};

} // namespace

// ── Data types ─────────────────────────────────────────────────────────────

const char *toString(DType t) { return nameIn(kDTypes, t); }
bool fromString(const std::string &s, DType &out) { return parseIn(kDTypes, s, out); }

bool isInteger(DType t)
{
    switch (t)
    {
    case DType::Int64: case DType::Int32: case DType::Int24: case DType::Int16:
    case DType::Int8:  case DType::Int4:  case DType::Uint64: case DType::Uint32:
    case DType::Uint16: case DType::Uint8: case DType::Uint4:
        return true;
    default:
        return false;
    }
}

DType usualAccumulator(DType t)
{
    if (t == DType::Fp64) return DType::Fp64;
    if (t == DType::Int64 || t == DType::Uint64) return DType::Int64;
    return isInteger(t) ? DType::Int32 : DType::Fp32;
}

// ── Dims ───────────────────────────────────────────────────────────────────

const DimKeyInfo &dimInfo(Dim d)
{
    const std::size_t i = static_cast<std::size_t>(d);
    return kDims[i < static_cast<std::size_t>(Dim::COUNT) ? i : 0];
}

const char *toString(Dim d)
{
    return d < Dim::COUNT ? dimInfo(d).key : "";
}

bool fromString(const std::string &s, Dim &out)
{
    for (std::size_t i = 0; i < static_cast<std::size_t>(Dim::COUNT); i++)
        if (s == kDims[i].key)
        {
            out = static_cast<Dim>(i);
            return true;
        }
    return false;
}

const char *dimWord(Dim key, unsigned index)
{
    const WordList w = wordsOf(key);
    return index < w.count ? w.names[index] : nullptr;
}

unsigned dimWordCount(Dim key) { return wordsOf(key).count; }

std::string dimDefaultFor(const std::string &key, const std::string &family,
                          const std::string &dtype)
{
    Dim d;
    if (!fromString(key, d)) return "";
    const DimKeyInfo &info = dimInfo(d);

    Benchmark b = Benchmark::COUNT;
    const bool knownFamily = familyFromString(family, b);
    const FamilyInfo *fam = knownFamily ? &familyInfo(b) : nullptr;

    // The reading's data type, or else its family's.
    std::string type = dtype;
    if (type.empty() && fam && fam->hasDtype) type = toString(fam->dtype);

    switch (info.def)
    {
    case DimDefault::None:
        return "";
    case DimDefault::Value:
        return info.defaultValue;
    case DimDefault::FamilyDtype:
        return (fam && fam->hasDtype) ? toString(fam->dtype) : "";
    case DimDefault::SameAsDtype:
        return type;
    case DimDefault::FamilyAcc:
    {
        if (fam && fam->acc == AccRule::Fixed) return toString(fam->accType);
        DType t;
        if (!fromString(type, t)) return "";
        if (fam && fam->acc == AccRule::SameAsDtype) return toString(t);
        return toString(usualAccumulator(t));
    }
    }
    return "";
}

// ── Families ───────────────────────────────────────────────────────────────

const char *toString(FamilyMethod m) { return nameIn(kMethods, m); }
bool fromString(const std::string &s, FamilyMethod &out) { return parseIn(kMethods, s, out); }

const FamilyInfo &familyInfo(Benchmark b)
{
    const std::size_t i = static_cast<std::size_t>(b);
    return kFamilies[i < static_cast<std::size_t>(Benchmark::COUNT) ? i : 0];
}

bool familyFromString(const std::string &flag, Benchmark &out)
{
    for (const FamilyInfo &f : kFamilies)
        if (flag == f.flag)
        {
            out = f.benchmark;
            return true;
        }
    return false;
}

const char *toString(TestFacet f) { return nameIn(kFacets, f); }

bool fromString(const std::string &s, TestFacet &out)
{
    // None has no word: an id without a facet is not parsed for one.
    return !s.empty() && parseIn(kFacets, s, out);
}

// ── Hardware, system, backends ─────────────────────────────────────────────

const char *toString(ProcessorKind k) { return nameIn(kProcessorKinds, k); }
bool fromString(const std::string &s, ProcessorKind &out) { return parseIn(kProcessorKinds, s, out); }
const char *toString(PackageKind k) { return nameIn(kPackageKinds, k); }
bool fromString(const std::string &s, PackageKind &out) { return parseIn(kPackageKinds, s, out); }
const char *toString(LinkEvidence e) { return nameIn(kLinks, e); }
bool fromString(const std::string &s, LinkEvidence &out) { return parseIn(kLinks, s, out); }
const char *toString(ClusterKind k) { return nameIn(kClusterKinds, k); }
bool fromString(const std::string &s, ClusterKind &out) { return parseIn(kClusterKinds, s, out); }
const char *toString(CacheLevel l) { return nameIn(kCacheLevels, l); }
bool fromString(const std::string &s, CacheLevel &out) { return parseIn(kCacheLevels, s, out); }
const char *toString(EngineKind k) { return nameIn(kEngineKinds, k); }
const char *toString(EngineScope s) { return nameIn(kEngineScopes, s); }
const char *toString(EngineReach r) { return nameIn(kEngineReaches, r); }
bool fromString(const std::string &s, EngineKind &out) { return parseIn(kEngineKinds, s, out); }
bool fromString(const std::string &s, EngineScope &out) { return parseIn(kEngineScopes, s, out); }
bool fromString(const std::string &s, EngineReach &out) { return parseIn(kEngineReaches, s, out); }
const char *toString(CpuFeature f) { return nameIn(kCpuFeatures, f); }
bool fromString(const std::string &s, CpuFeature &out) { return parseIn(kCpuFeatures, s, out); }
const char *toString(Vendor v) { return nameIn(kVendors, v); }
bool fromString(const std::string &s, Vendor &out) { return parseIn(kVendors, s, out); }
const char *toString(FormFactor f) { return nameIn(kFormFactors, f); }
bool fromString(const std::string &s, FormFactor &out) { return parseIn(kFormFactors, s, out); }
const char *toString(FormFactorDetail d) { return nameIn(kFormDetails, d); }
bool fromString(const std::string &s, FormFactorDetail &out) { return parseIn(kFormDetails, s, out); }
const char *toString(FormFactorEvidence e) { return nameIn(kFormEvidence, e); }
bool fromString(const std::string &s, FormFactorEvidence &out) { return parseIn(kFormEvidence, s, out); }
const char *toString(PowerSource p) { return nameIn(kPowerSources, p); }
bool fromString(const std::string &s, PowerSource &out) { return parseIn(kPowerSources, s, out); }
const char *toString(BackendKind k) { return nameIn(kBackendKinds, k); }
bool fromString(const std::string &s, BackendKind &out) { return parseIn(kBackendKinds, s, out); }
const char *toString(BackendStatus s) { return nameIn(kBackendStatuses, s); }
bool fromString(const std::string &s, BackendStatus &out) { return parseIn(kBackendStatuses, s, out); }
const char *toString(NativeApi a) { return nameIn(kNativeApis, a); }
bool fromString(const std::string &s, NativeApi &out) { return parseIn(kNativeApis, s, out); }

bool vendorFromPciId(std::uint32_t id, Vendor &out)
{
    for (const PciVendor &v : kPciVendors)
        if (v.id == id)
        {
            out = v.vendor;
            return true;
        }
    return false;
}

bool vendorFromCpuid(const std::string &vendorString, Vendor &out)
{
    for (const CpuidVendor &v : kCpuidVendors)
        if (vendorString == v.id)
        {
            out = v.vendor;
            return true;
        }
    return false;
}

bool vendorFromMidrImplementer(unsigned implementer, Vendor &out)
{
    for (const MidrVendor &v : kMidrVendors)
        if (v.implementer == implementer)
        {
            out = v.vendor;
            return true;
        }
    return false;
}

bool vendorFromName(const std::string &name, Vendor &out)
{
    // Letters only, so "Snapdragon(R)" and "Intel(R)" are their own word.
    std::string w;
    for (char c : name)
    {
        if (std::isalpha(static_cast<unsigned char>(c)))
            w += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        else if (!w.empty())
            break;
    }
    if (w.empty()) return false;
    if (fromString(w, out)) return true;
    for (const BrandVendor &b : kBrandVendors)
        if (w == b.word)
        {
            out = b.vendor;
            return true;
        }
    return false;
}

BackendKind backendKind(Backend b)
{
    switch (b)
    {
    case Backend::Cpu:    return BackendKind::Cpu;
    case Backend::Coreml:
    case Backend::Litert:
    case Backend::Onnx:   return BackendKind::Ai;
    default:              return BackendKind::Gpu;
    }
}

bool backendPortable(Backend b)
{
    return b == Backend::Vulkan || b == Backend::OpenCL || b == Backend::Onnx ||
           b == Backend::WebGPU;
}

} // namespace xpupeak

// ── The family table, read by the rest ─────────────────────────────────────

const char *benchmarkFlag(Benchmark b)
{
    return b < Benchmark::COUNT ? xpupeak::familyInfo(b).flag : "";
}

bool benchmarkFromFlag(const std::string &flag, Benchmark &out)
{
    return xpupeak::familyFromString(flag, out);
}

Category categoryOf(Benchmark b)
{
    return b < Benchmark::COUNT ? xpupeak::familyInfo(b).category : Category::Unknown;
}
