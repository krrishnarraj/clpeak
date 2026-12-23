#ifndef XPUPEAK_CPU_FEATURES_H
#define XPUPEAK_CPU_FEATURES_H

// ── What the running CPU can do ────────────────────────────────────────────
//
// The one probe of the host's instruction-set features (x86 CPUID and
// XGETBV, ARM HWCAP, Apple's sysctls, Windows on ARM's registry copy of the
// ID registers).  The host CPU's facts list them (probeHostCpu(),
// include/common/host_cpu.h), and the CPU backend picks its kernels by them
// (src/cpu/cpu_dispatch.cpp).

namespace xpupeak {

// Runtime CPU feature flags of the running CPU and OS.
struct CpuFeatures {
  // x86.  sse2 / ssse3 / sse41 gate no kernel TU of their own (the floor is SSE2,
  // and sse42 implies the other two); they are read for the processor's
  // `features`.
  bool sse2 = false, ssse3 = false, sse41 = false;
  bool sse42 = false, avx = false, avx2 = false, fma = false;
  bool avx512f = false, avx512bw = false, avx512vl = false, avx512dq = false;
  bool avx512vnni = false, avx512bf16 = false, avx512fp16 = false;
  bool avxvnni = false;      // 256-bit VEX AVX-VNNI (Alder Lake+, Zen 5, Sierra Forest)
  bool avxvnniint8 = false;  // 256-bit AVX-VNNI-INT8 (signed×signed dpbssd; Zen 6, Lunar Lake)
  bool avxvnniint16 = false; // 256-bit AVX-VNNI-INT16 (mixed-sign int16 dot; Diamond Rapids, Nova Lake)
  bool avx10 = false, avx10_2_512 = false;  // AVX10.2 512-bit (Diamond Rapids): native bf16 FMA
  bool amx_tile = false, amx_int8 = false, amx_bf16 = false;
  bool amx_fp16 = false, amx_fp8 = false;  // Granite/Diamond Rapids AMX dtypes
  // ARM
  bool neon = false, fp16 = false, fp16fml = false, dotprod = false, bf16 = false, i8mm = false;
  // ARM SVE.  The compute kernels are vector-length-agnostic (one binary runs
  // 128-bit Oryon/Vera and 256-bit Graviton3); svebf16/svei8mm gate the SVE
  // BFDOT/BFMMLA and SMMLA paths independently (present on Neoverse V1 without
  // SVE2, and on every SVE2 core).
  bool sve = false, sve2 = false, svebf16 = false, svei8mm = false;
  // ARM SME (Scalable Matrix Extension).  `sme` gates the ZA outer-product
  // kernels + the streaming-SVE vector chains (Apple M4+, Snapdragon X2/8-Elite
  // Gen 5 clusters); `smeF64F64` gates the optional fp64 outer product and
  // `smeI16I64` the optional int16 one into 64-bit tiles.  `sme2` gates only
  // SME2's 2-way int16 outer product into 32-bit tiles; every other SME kernel
  // is base SME and runs on SME1 and SME2 hardware alike.
  bool sme = false, sme2 = false, smeF64F64 = false, smeI16I64 = false;
  // ARM FP8 (2023 dpISA): FEAT_FP8DOT4 = native fp8 4-way dot -> fp32 in NEON
  // (and, with SVE2, in SVE).  First shipped by NVIDIA Vera (Olympus cores).
  bool fp8dot4 = false;
  // Crypto/hash silicon, unified across ISAs: `aes` = AES-NI (x86) / FEAT_AES
  // (ARM); `sha256` = SHA-NI / FEAT_SHA256; `sha512` = x86 SHA512 /
  // FEAT_SHA512; `crc32` = SSE4.2 CRC32 / FEAT_CRC32.  `vaes` is x86's wide
  // AES, set only where the OS also grants the AVX-512 state.  No kernel uses
  // any of them: they are facts of the processor, which a result records
  // (commonFacts(), src/common/host_cpu.cpp).
  bool aes = false, sha256 = false, sha512 = false, crc32 = false;
  bool vaes = false;
  // x86 binary translated on an ARM64 host (Windows Prism, Apple Rosetta 2,
  // Linux qemu-user).  Informational: every x86 row still runs, and a guest
  // row above the native NEON one points at a latency-bound native kernel.
  // The document records translation as `system.translated`, from its own
  // probe (src/common/host_info.cpp).
  bool emulatedX86OnArm = false;
};

const CpuFeatures &cpuFeatures();   // cached runtime probe

} // namespace xpupeak

#endif  // XPUPEAK_CPU_FEATURES_H
