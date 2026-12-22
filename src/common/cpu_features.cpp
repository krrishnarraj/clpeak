#include <common/cpu_features.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define XPUPEAK_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)
#define XPUPEAK_ARM 1
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#endif

#if defined(__APPLE__) && defined(XPUPEAK_X86)
#include <sys/sysctl.h>   // sysctl.proc_translated (Rosetta 2)
#elif defined(_WIN32) && defined(XPUPEAK_X86)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace xpupeak {
namespace {

// ---- x86 CPUID / XGETBV ----------------------------------------------------
#if defined(XPUPEAK_X86)
static inline void cpuidex(uint32_t leaf, uint32_t sub, uint32_t r[4])
{
#if defined(_MSC_VER)
  int t[4]; __cpuidex(t, (int)leaf, (int)sub);
  r[0] = t[0]; r[1] = t[1]; r[2] = t[2]; r[3] = t[3];
#else
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}
static inline uint64_t xgetbv0()
{
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  uint32_t a, d;
  __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
  return ((uint64_t)d << 32) | a;
#endif
}

// x86 binary translated on an ARM64 host (Windows Prism, Apple Rosetta 2,
// Linux qemu-user/binfmt).  Guest CPUID describes the translator's virtual CPU
// ("Virtual CPU", AuthenticAMD under Prism): every x86 row is then a reading
// of translated code on an ARM core, not of the x86 part CPUID claims (the
// document's `system.translated`, from its own probe).  This file only builds it for x86,
// so an ARM64 host is by itself proof of translation.
//
//   - Windows Prism: x64 emulation is NOT WOW64 -- IsWow64Process2 reports the
//     process machine as IMAGE_FILE_MACHINE_UNKNOWN for an x64 process (only
//     32-bit x86 is a WOW64 guest), so only the native machine is tested.
//     GetMachineTypeAttributes(ARM64) is the fallback: ARM64 user-mode code
//     runs only on an ARM64 host.  (GetNativeSystemInfo lies: it says AMD64.)
//   - Apple Rosetta 2: sysctl.proc_translated is set.
//   - Linux qemu-user/binfmt: uname() reports the GUEST arch there, so read
//     /proc/cpuinfo instead: an ARM kernel's has "CPU implementer" lines, an
//     x86 kernel's never does.  Unverified under qemu-user.
// Not caught: system-VM emulation (the whole guest kernel is x86) and any
// translator that synthesises an x86 /proc/cpuinfo.
static bool isX86EmulatedOnArm()
{
#if defined(_WIN32)
  const USHORT kArm64 = 0xaa64;   // IMAGE_FILE_MACHINE_ARM64
  HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
  if (!k32) return false;
  using IsWow64Process2Fn = BOOL(WINAPI *)(HANDLE, USHORT *, USHORT *);
  auto wow = reinterpret_cast<IsWow64Process2Fn>(
      GetProcAddress(k32, "IsWow64Process2"));
  USHORT procMachine = 0, nativeMachine = 0;
  if (wow && wow(GetCurrentProcess(), &procMachine, &nativeMachine) &&
      nativeMachine == kArm64)
    return true;
  // MACHINE_ATTRIBUTES is an int-sized flag enum; UserEnabled = 0x1.
  using GetMachineTypeAttributesFn = HRESULT(WINAPI *)(USHORT, int *);
  auto attrsFn = reinterpret_cast<GetMachineTypeAttributesFn>(
      GetProcAddress(k32, "GetMachineTypeAttributes"));
  int attrs = 0;
  return attrsFn && SUCCEEDED(attrsFn(kArm64, &attrs)) && (attrs & 0x1);
#elif defined(__APPLE__)
  int translated = 0;
  size_t s = sizeof(translated);
  if (sysctlbyname("sysctl.proc_translated", &translated, &s, nullptr, 0) == 0)
    return translated != 0;
  return false;
#elif defined(__linux__)
  FILE *fp = std::fopen("/proc/cpuinfo", "r");
  if (!fp) return false;
  char line[256];
  bool arm = false;
  while (!arm && std::fgets(line, sizeof(line), fp))
    arm = std::strncmp(line, "CPU implementer", 15) == 0;
  std::fclose(fp);
  return arm;
#else
  return false;
#endif
}
#endif

static CpuFeatures detect()
{
  CpuFeatures f{};
#if defined(XPUPEAK_X86)
  uint32_t r[4];
  cpuidex(0, 0, r);
  uint32_t maxLeaf = r[0];
  cpuidex(1, 0, r);
  bool osxsave = (r[2] >> 27) & 1;
  bool avxcpu  = (r[2] >> 28) & 1;
  f.sse2  = (r[3] >> 26) & 1;
  f.ssse3 = (r[2] >> 9) & 1;
  f.sse41 = (r[2] >> 19) & 1;
  f.sse42 = (r[2] >> 20) & 1;
  bool fma = (r[2] >> 12) & 1;
  // Crypto (SSE-class, no OS XSTATE dependency): leaf 1 ECX bit 25 = AES-NI.
  // The CRC32 instruction is part of SSE4.2.
  f.aes   = (r[2] >> 25) & 1;
  f.crc32 = f.sse42;

  // OS must have enabled SSE+AVX (XCR0 bits 1,2) and AVX-512 (bits 5,6,7).
  bool osAvx = false, osAvx512 = false;
  if (osxsave)
  {
    uint64_t xcr0 = xgetbv0();
    osAvx    = (xcr0 & 0x6) == 0x6;
    f.avx    = avxcpu && osAvx;
    osAvx512 = osAvx && ((xcr0 & 0xE0) == 0xE0);
  }

  if (maxLeaf >= 7)
  {
    cpuidex(7, 0, r);
    uint32_t ebx = r[1], ecx = r[2], edx = r[3];
    bool avx2 = (ebx >> 5) & 1;
    f.avx2 = avx2 && osAvx && avxcpu;
    f.fma  = fma && osAvx && avxcpu;
    // Crypto: leaf 7 sub-leaf 0 EBX[29] = SHA-NI; ECX[9] = VAES (the 512-bit
    // form additionally needs the AVX-512 OS grant -- checked via f.avx512f
    // at the menu push, so gate it on osAvx512 here).
    f.sha256 = (ebx >> 29) & 1;
    f.vaes   = ((ecx >> 9) & 1) && osAvx512;
    // Leaf 7 sub-leaf 1 (bit positions per Intel ISA ref / klauspost-cpuid):
    //   EAX[4]=AVX-VNNI, EAX[5]=AVX512-BF16, EAX[21]=AMX-FP16;
    //   EDX[4]=AVX-VNNI-INT8, EDX[19]=AVX10.
    // AVX-VNNI / AVX-VNNI-INT8 are 256-bit VEX (OS AVX state only, no AVX-512).
    {
      uint32_t r1[4];
      cpuidex(7, 1, r1);
      uint32_t eax1 = r1[0], edx1 = r1[3];
      f.avxvnni      = ((eax1 >> 4) & 1) && osAvx && avxcpu;
      f.avxvnniint8  = ((edx1 >> 4) & 1) && osAvx && avxcpu;
      f.avxvnniint16 = ((edx1 >> 10) & 1) && osAvx && avxcpu;  // EDX[10] (Intel ISA ref / klauspost-cpuid)
      f.amx_fp16    = (eax1 >> 21) & 1;
      f.avx10       = (edx1 >> 19) & 1;
      // Leaf 7 sub-leaf 1 EAX[0] = SHA512 (EVEX; Arrow/Lunar Lake).  No x86
      // SHA-512 kernel yet: a feature of the CPU, and kernelMenu()'s skip
      // reason (src/cpu/cpu_dispatch.cpp).
      f.sha512      = ((eax1 >> 0) & 1) && osAvx && avxcpu;
      if (osAvx512) f.avx512bf16 = (eax1 >> 5) & 1;
      // AVX10.2 512-bit: leaf 0x24 EBX low byte = version (>=2), bit 18 = 512-bit
      // support.  512-bit AVX10 uses ZMM state, so require the AVX-512 OS grant.
      if (f.avx10 && maxLeaf >= 0x24 && osAvx512)
      {
        uint32_t r24[4];
        cpuidex(0x24, 0, r24);
        uint32_t ver = r24[1] & 0xFF;
        f.avx10_2_512 = (ver >= 2) && ((r24[1] >> 18) & 1);
      }
    }
    if (osAvx512)
    {
      f.avx512f  = (ebx >> 16) & 1;
      f.avx512dq = (ebx >> 17) & 1;
      f.avx512bw = (ebx >> 30) & 1;
      f.avx512vl = (ebx >> 31) & 1;
      f.avx512vnni = (ecx >> 11) & 1;
      f.avx512fp16 = (edx >> 23) & 1;
      f.amx_bf16 = (edx >> 22) & 1;
      f.amx_tile = (edx >> 24) & 1;
      f.amx_int8 = (edx >> 25) & 1;
      // AMX-FP8 is not in leaf 7 with the other AMX types: leaf 0x1E sub-leaf 1
      // EAX[4].  The tile and XTILEDATA gates do not stand in for this bit --
      // a CPU with AMX and no FP8 passes both and faults on the instruction.
      if (f.amx_tile && maxLeaf >= 0x1e)
      {
        uint32_t r1e[4];
        cpuidex(0x1e, 1, r1e);
        f.amx_fp8 = (r1e[0] >> 4) & 1;
      }
    }
  }
#elif defined(XPUPEAK_ARM)
  // Only AArch64 has the NEON kernels; 32-bit ARMv7 uses the scalar generic TU
  // (and its HWCAP bit layout differs from the AArch64 bits below anyway), so
  // leave every feature false there.
#if defined(__aarch64__) || defined(_M_ARM64)
  f.neon = true;   // mandatory on aarch64
#if defined(__linux__) || defined(__ANDROID__)
  unsigned long hw = getauxval(AT_HWCAP);
  unsigned long hw2 = getauxval(AT_HWCAP2);
  // bit positions from <asm/hwcap.h>
  f.fp16    = hw & (1UL << 10);  // ASIMDHP
  f.dotprod = hw & (1UL << 20);  // ASIMDDP
  f.fp16fml = hw & (1UL << 23);  // ASIMDFHM
  f.bf16    = hw2 & (1UL << 14); // BF16
  f.i8mm    = hw2 & (1UL << 13); // I8MM
  f.sve     = hw & (1UL << 22);  // HWCAP_SVE
  f.sve2    = hw2 & (1UL << 1);  // HWCAP2_SVE2
  f.svei8mm = hw2 & (1UL << 9);  // HWCAP2_SVEI8MM
  f.svebf16 = hw2 & (1UL << 12); // HWCAP2_SVEBF16
  // SME: the kernel only sets these once it supports the ZA/streaming state,
  // so a set bit implies both the hardware and the OS context handling.
  f.sme       = hw2 & (1UL << 23); // HWCAP2_SME
  f.smeI16I64 = hw2 & (1UL << 24); // HWCAP2_SME_I16I64
  f.smeF64F64 = hw2 & (1UL << 25); // HWCAP2_SME_F64F64
  f.sme2      = hw2 & (1UL << 37); // HWCAP2_SME2
  f.fp8dot4   = hw2 & (1UL << 53); // HWCAP2_F8DP4
  // Crypto extensions (all in the base HWCAP word)
  f.aes    = hw & (1UL << 3);    // HWCAP_AES
  f.sha256 = hw & (1UL << 6);    // HWCAP_SHA2
  f.crc32  = hw & (1UL << 7);    // HWCAP_CRC32
  f.sha512 = hw & (1UL << 21);   // HWCAP_SHA512
#elif defined(__APPLE__)
  auto sc = [](const char *n) {
    int v = 0; size_t s = sizeof(v);
    return sysctlbyname(n, &v, &s, nullptr, 0) == 0 && v != 0;
  };
  f.fp16    = sc("hw.optional.arm.FEAT_FP16");
  f.dotprod = sc("hw.optional.arm.FEAT_DotProd");
  f.fp16fml = sc("hw.optional.arm.FEAT_FHM");
  f.bf16    = sc("hw.optional.arm.FEAT_BF16");
  f.i8mm    = sc("hw.optional.arm.FEAT_I8MM");
  // SME (M4+; replaced Apple's private AMX).  No non-streaming SVE exists on
  // Apple Silicon, so f.sve/sve2 stay false and only the SME paths light up.
  f.sme       = sc("hw.optional.arm.FEAT_SME");
  f.sme2      = sc("hw.optional.arm.FEAT_SME2");
  f.smeF64F64 = sc("hw.optional.arm.FEAT_SME_F64F64");
  f.smeI16I64 = sc("hw.optional.arm.FEAT_SME_I16I64");
  f.fp8dot4   = sc("hw.optional.arm.FEAT_FP8DOT4");  // none ship it yet; future-proof
  // Crypto extensions (present on every Apple Silicon part; keys verified on M1)
  f.aes    = sc("hw.optional.arm.FEAT_AES");
  f.sha256 = sc("hw.optional.arm.FEAT_SHA256");
  f.sha512 = sc("hw.optional.arm.FEAT_SHA512");
  f.crc32  = sc("hw.optional.arm.FEAT_CRC32");
#elif defined(_WIN32)
  // Windows has no IsProcessorFeaturePresent() constant for most of these,
  // but the kernel exports the (sanitised) AArch64 ID registers as REG_QWORD
  // values "CP <enc>" under CentralProcessor\0, enc = 0x4000 | CRm<<3 | op2
  // (op0=3,op1=0,CRn=0):  CP 4000 = MIDR_EL1, CP 4020 = ID_AA64PFR0_EL1,
  // CP 4030 = ID_AA64ISAR0_EL1, CP 4031 = ID_AA64ISAR1_EL1.
  auto idreg = [](const char *value) -> uint64_t {
    uint64_t v = 0;
    DWORD sz = sizeof(v);
    if (RegGetValueA(HKEY_LOCAL_MACHINE,
                     "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     value, RRF_RT_REG_QWORD, nullptr, &v, &sz) != ERROR_SUCCESS)
      return 0;
    return v;
  };
  const uint64_t pfr0  = idreg("CP 4020");
  const uint64_t isar0 = idreg("CP 4030");
  const uint64_t isar1 = idreg("CP 4031");
  f.fp16    = ((pfr0 >> 16) & 0xF) == 1;   // PFR0.FP: 1 = FP + FEAT_FP16 (0xF = no FP)
  f.dotprod = ((isar0 >> 44) & 0xF) >= 1;  // ISAR0.DP   (FEAT_DotProd)
  f.fp16fml = ((isar0 >> 48) & 0xF) >= 1;  // ISAR0.FHM  (FEAT_FHM)
  f.bf16    = ((isar1 >> 44) & 0xF) >= 1;  // ISAR1.BF16 (FEAT_BF16)
  f.i8mm    = ((isar1 >> 52) & 0xF) >= 1;  // ISAR1.I8MM (FEAT_I8MM)
  // Crypto: ISAR0.AES (>=1), ISAR0.SHA2 (1 = SHA-256, 2 = +SHA-512),
  // ISAR0.CRC32.
  f.aes     = ((isar0 >> 4) & 0xF) >= 1;
  f.sha256  = ((isar0 >> 12) & 0xF) >= 1;
  f.sha512  = ((isar0 >> 12) & 0xF) >= 2;
  f.crc32   = ((isar0 >> 16) & 0xF) >= 1;
  // No SVE/SME on Windows: clang's MSVC C++ ABI can't mangle the SVE/SME
  // sizeless types, so <arm_sve.h>/<arm_sme.h> won't compile and no SVE/SME TU
  // is built (src/cpu/CMakeLists.txt).  Detecting them here would only make the
  // device header claim features with no test rows, so leave f.sve/sve2/sme
  // false until that toolchain gap closes (then read ID_AA64ZFR0/SMFR0 from
  // the registry, "CP 4024"/"CP 4045", to match).
#endif
#endif // __aarch64__ || _M_ARM64
#endif
#if defined(XPUPEAK_X86)
  f.emulatedX86OnArm = isX86EmulatedOnArm();
#endif
  return f;
}

} // anonymous namespace

const CpuFeatures &cpuFeatures()
{
  static CpuFeatures f = detect();
  return f;
}

} // namespace xpupeak
