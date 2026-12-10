#ifdef ENABLE_CPU

#include "cpu_kernels.h"
#include "cpu_tu_registry.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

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

#if defined(__linux__) && defined(XPUPEAK_X86)
#include <unistd.h>
#include <sys/syscall.h>
#elif defined(__APPLE__) && defined(XPUPEAK_X86)
#include <sys/sysctl.h>   // sysctl.proc_translated (Rosetta 2)
#elif defined(_WIN32) && defined(XPUPEAK_X86)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace xpupeak_cpu {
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
    // AMX-FP8 is enumerated in leaf 7 sub-leaf 0 ECX bit 3 (unlike the other new
    // AMX dtypes, which are in sub-leaf 1); execution is additionally gated by
    // amx_tile + the XTILEDATA XSTATE grant, so a stray bit can't SIGILL.
    f.amx_fp8 = (ecx >> 3) & 1;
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
      // SHA-512 kernel yet, so only kernelMenu()'s skip reason reads it --
      // wired so the future kernel only needs the TU + menu push.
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
    }
  }
#elif defined(XPUPEAK_ARM)
  // Only AArch64 has the NEON kernels; 32-bit ARMv7 uses the scalar generic TU
  // (and its HWCAP bit layout differs from the AArch64 bits below anyway), so
  // leave every feature false there and let isaName() report "scalar".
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
  // is built (see CMakeLists.txt).  Detecting them here would only make the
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

// AMX tile XSTATE (component 18) is disabled by default and must be granted by
// the OS on first use; the grant is process-wide, so request it once and cache
// the result.
#if defined(__linux__) && defined(XPUPEAK_X86)
static bool amxPermOk()
{
  // ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18.
  static bool ok = (syscall(SYS_arch_prctl, 0x1023, 18) == 0);
  return ok;
}
#elif defined(_WIN32) && defined(XPUPEAK_X86)
static bool amxPermOk()
{
  // Windows 11 / Server 2022 equivalent of the Linux arch_prctl grant:
  // EnableProcessOptionalXStateFeatures(XSTATE_MASK_AMX_TILE_DATA).  Resolve it
  // dynamically from kernel32 so the binary still loads on Win10 (where the
  // export is absent) and on a non-AMX host -> amxPermOk() is simply false and
  // the matrix tests emit the Unsupported row.
  static bool ok = [] {
    // XSTATE component 18 == XFEATURE_XTILEDATA; mask bit (winnt.h may not
    // define XSTATE_MASK_AMX_TILE_DATA on older SDKs, so spell it out).
    const DWORD64 amxTileData = 1ULL << 18;
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return false;
    using EnableFn = BOOL(WINAPI *)(DWORD64);
    auto enableFn = reinterpret_cast<EnableFn>(
        GetProcAddress(k32, "EnableProcessOptionalXStateFeatures"));
    if (!enableFn) return false;
    return enableFn(amxTileData) != 0;
  }();
  return ok;
}
#else
static bool amxPermOk() { return false; }
#endif

static void merge(CpuKernelTable &d, const CpuKernelTable *s)
{
  if (!s) return;
  if (s->fp32.fn)     d.fp32 = s->fp32;
  if (s->fp32lat.fn)  d.fp32lat = s->fp32lat;
  if (s->fp64.fn)     d.fp64 = s->fp64;
  if (s->int32.fn)    d.int32 = s->int32;
  if (s->fp16.fn)     d.fp16 = s->fp16;
  if (s->bf16.fn)     d.bf16 = s->bf16;
  if (s->mp.fn)       d.mp = s->mp;
  if (s->int8dp.fn)   d.int8dp = s->int8dp;
  if (s->mat_int8.fn) d.mat_int8 = s->mat_int8;
  if (s->mat_fp.fn)   d.mat_fp = s->mat_fp;
  if (s->mat_fp16.fn) d.mat_fp16 = s->mat_fp16;
  if (s->mat_fp8.fn)  d.mat_fp8 = s->mat_fp8;
  if (s->bf16fma.fn)  d.bf16fma = s->bf16fma;
  if (s->int16dp.fn)  d.int16dp = s->int16dp;
  if (s->fp8dp.fn)    d.fp8dp = s->fp8dp;
  if (s->mat_fp32.fn) d.mat_fp32 = s->mat_fp32;
  if (s->mat_fp64.fn) d.mat_fp64 = s->mat_fp64;
  if (s->ssve_fp32.fn) d.ssve_fp32 = s->ssve_fp32;
  if (s->ssve_fp64.fn) d.ssve_fp64 = s->ssve_fp64;
  if (s->aes.fn)      d.aes = s->aes;
  if (s->sha256.fn)   d.sha256 = s->sha256;
  if (s->sha512.fn)   d.sha512 = s->sha512;
  if (s->crc32c.fn)   d.crc32c = s->crc32c;
  if (s->div32.fn)    d.div32 = s->div32;
  if (s->div64.fn)    d.div64 = s->div64;
  if (s->sqrt32.fn)   d.sqrt32 = s->sqrt32;
  if (s->sqrt64.fn)   d.sqrt64 = s->sqrt64;
  if (s->intdiv.fn)   d.intdiv = s->intdiv;
  if (s->readsum)     d.readsum   = s->readsum;
  if (s->writefill)   d.writefill = s->writefill;
  if (s->copybuf)     d.copybuf   = s->copybuf;
  if (s->sveVLBytes)  d.sveVLBytes = s->sveVLBytes;
  if (s->smeSVLBytes) d.smeSVLBytes = s->smeSVLBytes;
}

} // anonymous namespace

// ---- TU accessors (defined in each compiled cpu_kernels_tu.cpp) ------------
// Declared unconditionally from the TU registry: a declaration for a TU CMake
// didn't build is harmless (the symbol is never referenced -- every call site
// is guarded by #if XPUPEAK_TU_<tag>, or sits in TU()'s discarded branch).
#define DECL_TU(tag) extern "C" const CpuKernelTable *xpupeak_table_##tag();
XPUPEAK_TU_REGISTRY(DECL_TU)
#undef DECL_TU

// TU(tag): the TU's table, or an empty one when CMake did not build that TU.
// kernelMenu() reaches every TU through it, so a feature predicate runs in
// every build and a TU this build lacks shows up as missing kernels rather
// than not at all.  CMake defines XPUPEAK_TU_<tag>=1 for each TU it built;
// stringified, that reads "1", and an undefined one reads as its own name.
// An unbuilt TU's accessor sits in the discarded branch of the `if
// constexpr`, which needs no definition, so the link never sees it.
#define XPUPEAK_STR_(x) #x
#define XPUPEAK_STR(x) XPUPEAK_STR_(x)
static constexpr bool tuBuilt(const char *v) { return v[0] == '1' && v[1] == '\0'; }
static const CpuKernelTable kNoTu{};
#define TU(tag)                                             \
  ([]() -> const CpuKernelTable * {                         \
    if constexpr (tuBuilt(XPUPEAK_STR(XPUPEAK_TU_##tag)))   \
      return xpupeak_table_##tag();                         \
    else                                                    \
      return &kNoTu;                                        \
  }())

const CpuFeatures &cpuFeatures()
{
  static CpuFeatures f = detect();
  return f;
}

const char *isaName()
{
  const CpuFeatures &f = cpuFeatures();
  if (f.avx512f) return "AVX-512";
  if (f.avx2)    return "AVX2+FMA";
  if (f.avx)     return "AVX";
  if (f.sse42)   return "SSE4.2";
  if (f.sve2)    return "SVE2";
  if (f.sve)     return "SVE";
  if (f.neon)    return "NEON";
  return "scalar";
}

const CpuKernelTable &kernels()
{
  static CpuKernelTable sel = [] {
    CpuKernelTable t{};
    const CpuFeatures &f = cpuFeatures();
    (void)f;
    // Merge supported TUs from baseline up, so the widest variant wins per kernel.
#if XPUPEAK_TU_generic
    merge(t, xpupeak_table_generic());     // ungated floor (SSE2 x86 / NEON arm / scalar)
#endif
#if XPUPEAK_TU_sse42
    if (f.sse42) merge(t, xpupeak_table_sse42());
#endif
#if XPUPEAK_TU_avx
    if (f.avx) merge(t, xpupeak_table_avx());
#endif
#if XPUPEAK_TU_avx2
    if (f.avx2 && f.fma) merge(t, xpupeak_table_avx2());
#endif
#if XPUPEAK_TU_avxvnni
    // Before avx512 so a wider AVX-512 base kernel still wins per-slot; the
    // avxvnni TU's real contribution is its 256-bit int8dp (Alder Lake+ etc.).
    if (f.avxvnni && f.avx2 && f.fma) merge(t, xpupeak_table_avxvnni());
#endif
#if XPUPEAK_TU_avxvnniint8
    if (f.avxvnniint8 && f.avx2 && f.fma) merge(t, xpupeak_table_avxvnniint8());
#endif
#if XPUPEAK_TU_avxvnniint16
    if (f.avxvnniint16 && f.avx2 && f.fma) merge(t, xpupeak_table_avxvnniint16());
#endif
#if XPUPEAK_TU_avx512
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512dq) merge(t, xpupeak_table_avx512());
#endif
#if XPUPEAK_TU_avx512vnni
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni) merge(t, xpupeak_table_avx512vnni());
#endif
#if XPUPEAK_TU_avx512bf16
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512bf16) merge(t, xpupeak_table_avx512bf16());
#endif
#if XPUPEAK_TU_avx512fp16
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512fp16) merge(t, xpupeak_table_avx512fp16());
#endif
#if XPUPEAK_TU_amx
    if (f.amx_tile && f.amx_int8 && f.amx_bf16 && amxPermOk()) merge(t, xpupeak_table_amx());
#endif
#if XPUPEAK_TU_amxfp16
    if (f.amx_tile && f.amx_fp16 && amxPermOk()) merge(t, xpupeak_table_amxfp16());
#endif
#if XPUPEAK_TU_amxfp8
    if (f.amx_tile && f.amx_fp8 && amxPermOk()) merge(t, xpupeak_table_amxfp8());
#endif
#if XPUPEAK_TU_avx10bf16
    if (f.avx10_2_512) merge(t, xpupeak_table_avx10bf16());
#endif
#if XPUPEAK_TU_fp16
    if (f.fp16) merge(t, xpupeak_table_fp16());
#endif
#if XPUPEAK_TU_fp16fml
    if (f.fp16fml) merge(t, xpupeak_table_fp16fml());
#endif
#if XPUPEAK_TU_dotprod
    if (f.dotprod) merge(t, xpupeak_table_dotprod());
#endif
#if XPUPEAK_TU_bf16
    if (f.bf16) merge(t, xpupeak_table_bf16());
#endif
#if XPUPEAK_TU_i8mm
    if (f.i8mm) merge(t, xpupeak_table_i8mm());
#endif
#if XPUPEAK_TU_sve
    if (f.sve) merge(t, xpupeak_table_sve());
#endif
#if XPUPEAK_TU_svebf16
    if (f.sve && f.svebf16) merge(t, xpupeak_table_svebf16());
#endif
#if XPUPEAK_TU_svei8mm
    if (f.sve && f.svei8mm) merge(t, xpupeak_table_svei8mm());
#endif
    // The fp8dot/svefp8dot and SME TUs are deliberately NOT merged here.
    // kernels() only feeds the bandwidth path (readsum) and those TUs add
    // nothing there -- and their -march exceeds the platform floor, so their
    // base-kernel codegen must never be selectable via a narrower feature gate
    // (e.g. the SME TU on Apple must not contribute anything non-streaming).
    // They are menu-push-only: kernelMenu() reads their specific slots.
    t.isaName = isaName();
    return t;
  }();
  return sel;
}

// Active SVE vector length in bytes (svcntb() captured by the SVE TU's table),
// 0 when the running host has no SVE.  Used for the "SVE2 (VL=256b)" header.
int sveVLBytes()
{
  return kernels().sveVLBytes;
}

// Active SME streaming vector length in bytes (svcntsb() captured by the SME
// TU's table).  Read directly from that TU -- the SME TUs are never merged
// into kernels() (see above).  0 when the host has no SME or no SME TU built.
int smeSVLBytes()
{
#if XPUPEAK_TU_sme
  if (cpuFeatures().sme)
    return xpupeak_table_sme()->smeSVLBytes;
#endif
  return 0;
}

// ---- Run-all menu: every supported variant, baseline-first -----------------
// Unlike kernels() (which merges down to the single widest variant per kernel),
// this exposes ALL supported ISA variants so the compute tests can report each
// one separately.  Labels are the canonical isaName() style.  The "collapse
// identical SSE float" rule is encoded by taking x86's 128-bit fp32/fp64 from
// the SSE2 floor and its 128-bit int32 from the sse42 TU only: SSE4.2
// fp32/fp64 codegen is identical to the SSE2 floor's, and SSE2 has no vector
// int32 multiply to measure.
//
// No route here is #if-guarded on its TU.  Each reaches its table through
// TU(), so its feature predicate runs in every build, and a kernel the CPU
// could run but this binary cannot is recorded against its slot for the skip
// to name -- otherwise an older compiler's build reads as an older CPU.
// Feature bits are per-arch, so another arch's routes never enter, except the
// crypto bits both arches share: those routes are split by arch.
//
// Every push names its ISA as an IsaTag: the label its test shows as
// `variant`, and the dims that label stands for (IsaVariant), so the two are
// authored together and cannot drift apart.  The width is the registers the
// kernel works on: 128/256/512 for XMM/YMM/ZMM and NEON, the vector length
// the CPU runs SVE or streaming SVE at, a tile row for AMX (64 bytes) as for
// SME (its SVL), and a general register for a kernel that uses no vector
// register at all (the scalar floor, CRC32).
namespace {

struct IsaTag {
  const char *label;
  xpupeak::dim::Isa isa;
  int bits;
};

using I = xpupeak::dim::Isa;
[[maybe_unused]] constexpr IsaTag xmm(const char *l, I isa) { return {l, isa, 128}; }
[[maybe_unused]] constexpr IsaTag ymm(const char *l, I isa) { return {l, isa, 256}; }
[[maybe_unused]] constexpr IsaTag zmm(const char *l, I isa) { return {l, isa, 512}; }
[[maybe_unused]] constexpr IsaTag amx(const char *l) { return {l, I::Amx, 512}; }
[[maybe_unused]] constexpr IsaTag neon(const char *l) { return {l, I::Neon, 128}; }
[[maybe_unused]] constexpr IsaTag gpr(const char *l, I isa)
{
  return {l, isa, 8 * (int)sizeof(void *)};
}

} // anonymous namespace

const CpuKernelMenu &kernelMenu()
{
  static CpuKernelMenu menu = [] {
    CpuKernelMenu m{};
    const CpuFeatures &f = cpuFeatures();
    // The scalable ISAs' widths are the running CPU's: the SVE vector length
    // and the SME streaming one.
    const int sveBits = sveVLBytes() * 8, svlBits = smeSVLBytes() * 8;
    auto sve = [sveBits](const char *l, I isa) { return IsaTag{l, isa, sveBits}; };
    auto sme = [svlBits](const char *l) { return IsaTag{l, I::Sme, svlBits}; };

    auto miss = [](MenuSlot &s, MissingKernel::Why why, const char *feature) {
      for (const MissingKernel &k : s.missing)
        if (k.why == why && std::strcmp(k.feature, feature) == 0) return;
      s.missing.push_back({why, feature});
    };
    // A route is entered only when the running CPU has `feature`, so a null
    // kernel is this build's gap, not the CPU's: CMake skipped the TU (TU()
    // then returns the empty table), or the TU compiled without that kernel.
    // The generic floor passes no feature -- it has no gate to name.
    auto add = [&](MenuSlot &s, const ChainVariant &v, const IsaTag &isa,
                   const char *feature, MissingKernel::Why why = MissingKernel::NotBuilt) {
      if (v.fn)         s.vars.push_back({v, isa.label, isa.isa, isa.bits});
      else if (feature) miss(s, why, feature);
    };
    // Push the float base dtypes (fp32/fp64) a tier TU provides, and with
    // addBase its int32 too, all one label.
    auto addFloat = [&](const CpuKernelTable *t, const IsaTag &isa, const char *feature) {
      add(m.fp32, t->fp32, isa, feature);
      add(m.fp32lat, t->fp32lat, isa, feature);
      add(m.fp64, t->fp64, isa, feature);
    };
    auto addBase = [&](const CpuKernelTable *t, const IsaTag &isa, const char *feature) {
      addFloat(t, isa, feature);
      add(m.int32, t->int32, isa, feature);
    };
    // Divide/sqrt ride with the same tier TUs (they go through cpu_simd.h /
    // the SVE kernels).  Not part of addBase: the sse42 TU pushes int32 only,
    // and its div/sqrt codegen is identical to the SSE2 floor's.
    auto addDivSqrt = [&](const CpuKernelTable *t, const IsaTag &isa, const char *feature) {
      add(m.div32, t->div32, isa, feature);
      add(m.div64, t->div64, isa, feature);
      add(m.sqrt32, t->sqrt32, isa, feature);
      add(m.sqrt64, t->sqrt64, isa, feature);
    };
    // AMX tile state needs an OS grant on top of the CPUID bits.  It is asked
    // for only when this build has the TU: without one the gap is the build's,
    // and with one a refusal is the OS's.  Either way nothing runs.
    auto amxTable = [](const CpuKernelTable *t) {
      if (t != &kNoTu && !amxPermOk())
        return std::make_pair(&kNoTu, MissingKernel::TileStateRefused);
      return std::make_pair(t, MissingKernel::NotBuilt);
    };

    // ---- x86 tier TUs (base dtypes) ----
    // The ungated floor: SSE2 on x86, NEON on aarch64, scalar elsewhere.
#if defined(XPUPEAK_X86)
    const IsaTag genIsa = xmm("SSE2", I::Sse2);
#elif defined(XPUPEAK_ARM) && (defined(__aarch64__) || defined(_M_ARM64))
    const IsaTag genIsa = neon("NEON");
#else
    const IsaTag genIsa = gpr("scalar", I::Scalar);
#endif
    {
      const CpuKernelTable *t = TU(generic);
#if defined(XPUPEAK_X86)
      // No int32 from the x86 floor: SSE2 has no vector int32 multiply
      // (PMULLD is SSE4.1), so this TU's int32 is cpu_simd.h's scalar
      // fallback -- a scalar row under an SSE2 label -- or, where the floor
      // has PMULLD (cl.exe, Apple's penryn), a copy of the SSE4.2 row.  x86's
      // int32 rows start at the sse42 TU.
      addFloat(t, genIsa, nullptr);
      // PMADDWD + PADDD: the int16 dot every x86-64 has (lowp_compute.h).
      add(m.int16dp, t->int16dp, genIsa, nullptr);
#else
      addBase(t, genIsa, nullptr);
#endif
      // The 16- and 8-bit lane multiply-adds: PMULLW + PADDW on x86 (no int8:
      // x86 has no byte multiply), MLA on NEON, none on the scalar floor.
      add(m.int16, t->int16, genIsa, nullptr);
      add(m.int8, t->int8, genIsa, nullptr);
      addDivSqrt(t, genIsa, nullptr);
      // On Apple the generic (apple-m1) floor also carries the advanced NEON
      // dtypes; push whatever it actually provides, labeled by feature.
      // Elsewhere these are null and the feature TUs below supply them; the
      // gap recorded here only shows if those cannot either.
      if (f.fp16)    add(m.fp16, t->fp16, neon("NEON FP16"), "FEAT_FP16");
      if (f.dotprod) add(m.int8dp, t->int8dp, neon("NEON DotProd"), "FEAT_DotProd");
      if (f.fp16fml) add(m.mp, t->mp, neon("NEON FP16FML"), "FEAT_FHM");
    }
    if (f.sse42)
    {
      const CpuKernelTable *t = TU(sse42);
      add(m.int32, t->int32, xmm("SSE4.2", I::Sse4_2), "SSE4.2");  // fp32/fp64 == SSE2
      // PMADDUBSW + PMADDWD + PADDD, the int8 dot before VNNI (SSSE3 is
      // implied by -msse4.2 and by f.sse42).
      add(m.int8dp, t->int8dp, xmm("SSSE3", I::Ssse3), "SSSE3");
      // The CRC32 instruction is part of SSE4.2, so the CRC32-C kernel rides
      // in this TU rather than a dedicated one (the ARM analogue is the crc TU).
      // It works on general registers, not XMM.
      if (f.crc32) add(m.crc32c, t->crc32c, gpr("SSE4.2", I::Sse4_2), "SSE4.2");
    }
    if (f.avx && !(f.avx2 && f.fma))
    {
      const CpuKernelTable *t = TU(avx);
      const IsaTag avx = ymm("AVX", I::Avx);
      addFloat(t, avx, "AVX");
      addDivSqrt(t, avx, "AVX");
    }
    if (f.avx2 && f.fma)
    {
      const CpuKernelTable *t = TU(avx2);
      const IsaTag avx2 = ymm("AVX2", I::Avx2);
      addBase(t, ymm("AVX2+FMA", I::Avx2), "AVX2");
      addDivSqrt(t, avx2, "AVX2");   // no FMA in a div/sqrt chain
      add(m.int8dp, t->int8dp, avx2, "AVX2");     // the pre-VNNI sequences
      add(m.int16dp, t->int16dp, avx2, "AVX2");
      add(m.int16, t->int16, avx2, "AVX2");
    }
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512dq)
    {
      const CpuKernelTable *t = TU(avx512);
      const IsaTag avx512 = zmm("AVX-512", I::Avx512);
      addBase(t, avx512, "AVX-512");
      addDivSqrt(t, avx512, "AVX-512");
      add(m.int8dp, t->int8dp, avx512, "AVX-512");   // AVX-512BW, pre-VNNI
      add(m.int16dp, t->int16dp, avx512, "AVX-512");
      add(m.int16, t->int16, avx512, "AVX-512");     // AVX-512BW VPMULLW
    }
    // ---- x86 feature TUs (advanced dtypes only) ----
    // The dot instructions.  The tier TUs above already pushed the int8/int16
    // dots as the sequences VNNI replaces, so a VNNI CPU shows both and an
    // older one still has rows.  256-bit AVX-VNNI is the client-x86 int8 path
    // (Alder Lake+, Zen 5, Sierra Forest have no AVX-512), pushed before the
    // 512-bit VNNI variant below.  The VNNI TUs also carry the int16 dot
    // (VPDPWSSD has shipped with VNNI from the start).
    if (f.avxvnni && f.avx2 && f.fma)
    {
      const CpuKernelTable *t = TU(avxvnni);
      const IsaTag vnni = ymm("AVX-VNNI", I::Avx2);
      add(m.int8dp, t->int8dp, vnni, "AVX-VNNI");
      add(m.int16dp, t->int16dp, vnni, "AVX-VNNI");
    }
    if (f.avxvnniint8 && f.avx2 && f.fma)
      add(m.int8dp, TU(avxvnniint8)->int8dp, ymm("AVX-VNNI-INT8", I::Avx2), "AVX-VNNI-INT8");
    // AVX-VNNI-INT16 (Diamond Rapids, Nova Lake): the mixed-sign int16 dot
    // (VPDPWSUD) as its own ISA row next to the classic VNNI VPDPWSSD.
    if (f.avxvnniint16 && f.avx2 && f.fma)
      add(m.int16dp, TU(avxvnniint16)->int16dp, ymm("AVX-VNNI-INT16", I::Avx2),
          "AVX-VNNI-INT16");
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni)
    {
      const CpuKernelTable *t = TU(avx512vnni);
      const IsaTag vnni = zmm("AVX-512 VNNI", I::Avx512);
      add(m.int8dp, t->int8dp, vnni, "AVX-512 VNNI");
      add(m.int16dp, t->int16dp, vnni, "AVX-512 VNNI");
    }
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512bf16)
      add(m.bf16, TU(avx512bf16)->bf16, zmm("AVX-512 BF16", I::Avx512), "AVX-512 BF16");
    if (f.avx512f && f.avx512bw && f.avx512vl && f.avx512fp16)
      add(m.fp16, TU(avx512fp16)->fp16, zmm("AVX-512 FP16", I::Avx512), "AVX-512 FP16");
    if (f.amx_tile && f.amx_int8 && f.amx_bf16)
    {
      auto [t, why] = amxTable(TU(amx));
      add(m.mat_int8, t->mat_int8, amx("AMX"), "AMX", why);
      add(m.mat_fp, t->mat_fp, amx("AMX"), "AMX", why);
    }
    if (f.amx_tile && f.amx_fp16)
    {
      auto [t, why] = amxTable(TU(amxfp16));
      add(m.mat_fp16, t->mat_fp16, amx("AMX FP16"), "AMX-FP16", why);
    }
    if (f.amx_tile && f.amx_fp8)
    {
      auto [t, why] = amxTable(TU(amxfp8));
      add(m.mat_fp8, t->mat_fp8, amx("AMX FP8"), "AMX-FP8", why);
    }
    if (f.avx10_2_512)
      add(m.bf16fma, TU(avx10bf16)->bf16fma, zmm("AVX10.2", I::Avx10), "AVX10.2");
    // ---- Crypto TUs (x86: AES-NI, VAES-512, SHA-NI;
    //      ARM: FEAT_AES, FEAT_SHA256, FEAT_SHA512, FEAT_CRC32) ----
    // The aes/sha256/sha512/crc32 bits are set on both arches, so these routes
    // split by arch: the other arch's TU never exists, and its feature name
    // would be the wrong one to give.
#if defined(XPUPEAK_X86)
    if (f.aes) add(m.aes, TU(aes)->aes, xmm("AES-NI", I::Sse2), "AES-NI");
    // The 512-bit EVEX form needs the AVX-512 OS grant (f.avx512f includes it).
    if (f.vaes && f.avx512f)
      add(m.aes, TU(vaes)->aes, zmm("VAES-512", I::Avx512), "VAES");
    if (f.sha256) add(m.sha256, TU(sha)->sha256, xmm("SHA-NI", I::Ssse3), "SHA-NI");
    // No SHA-512 route: XpuPeak has no kernel for the x86 SHA512 extension
    // (Arrow/Lunar Lake), so x86 runs no sha512 test (crypto.cpp).  The bit
    // is still probed, for the processor's features.
#elif defined(XPUPEAK_ARM)
    if (f.aes) add(m.aes, TU(aes)->aes, neon("NEON AES"), "FEAT_AES");
    if (f.sha256) add(m.sha256, TU(sha)->sha256, neon("NEON SHA2"), "FEAT_SHA256");
    if (f.sha512) add(m.sha512, TU(sha512)->sha512, neon("NEON SHA512"), "FEAT_SHA512");
    // CRC32 is a base A64 instruction on general registers, not NEON.
    if (f.crc32) add(m.crc32c, TU(crc)->crc32c, gpr("ARMv8 CRC32", I::Scalar), "FEAT_CRC32");
#endif
    // ---- ARM feature TUs (advanced dtypes only; base == generic NEON) ----
    if (f.fp16) add(m.fp16, TU(fp16)->fp16, neon("NEON FP16"), "FEAT_FP16");
    if (f.fp16fml) add(m.mp, TU(fp16fml)->mp, neon("NEON FP16FML"), "FEAT_FHM");
    if (f.dotprod) add(m.int8dp, TU(dotprod)->int8dp, neon("NEON DotProd"), "FEAT_DotProd");
    if (f.bf16)
    {
      const CpuKernelTable *t = TU(bf16);
      add(m.bf16, t->bf16, neon("NEON BF16"), "FEAT_BF16");
      // Matrix engine: tag with the matrix instruction itself (BFMMLA, part of
      // FEAT_BF16) rather than the feature name, paralleling x86 "AMX".
      add(m.mat_fp, t->mat_fp, neon("BFMMLA"), "FEAT_BF16");
    }
    if (f.i8mm) add(m.mat_int8, TU(i8mm)->mat_int8, neon("SMMLA"), "FEAT_I8MM");  // FEAT_I8MM matrix instr
    // Native fp8 4-way dot -> fp32 (FEAT_FP8DOT4; NVIDIA Vera first).
    if (f.fp8dot4) add(m.fp8dp, TU(fp8dot)->fp8dp, neon("NEON FP8"), "FEAT_FP8DOT4");
    // ---- ARM SVE (vector-length-agnostic; own base compute + advanced dtypes) ----
    // Base compute labeled SVE2 vs SVE by the runtime feature; the matrix/dot
    // feature TUs are tagged by their instruction (parallel to NEON BFMMLA/SMMLA)
    // with an "SVE " prefix so their rows stay distinct from the NEON variants.
    // The label names the CPU's SVE; the kernel is the +sve TU's either way,
    // so its `isa` is sve.  Only the fp8 dot is written in SVE2.
    if (f.sve)
    {
      const IsaTag sveBase = sve(f.sve2 ? "SVE2" : "SVE", I::Sve);
      const CpuKernelTable *t = TU(sve);
      add(m.fp32, t->fp32, sveBase, "FEAT_SVE");
      add(m.fp32lat, t->fp32lat, sveBase, "FEAT_SVE");
      add(m.fp64, t->fp64, sveBase, "FEAT_SVE");
      add(m.int32, t->int32, sveBase, "FEAT_SVE");
      add(m.int8dp, t->int8dp, sveBase, "FEAT_SVE");
      add(m.int16dp, t->int16dp, sveBase, "FEAT_SVE");   // SDOT 16->64, base SVE
      add(m.int16, t->int16, sveBase, "FEAT_SVE");
      add(m.int8, t->int8, sveBase, "FEAT_SVE");
      addDivSqrt(t, sveBase, "FEAT_SVE");
    }
    if (f.sve && f.svebf16)
    {
      const CpuKernelTable *t = TU(svebf16);
      add(m.bf16, t->bf16, sve("SVE BF16", I::Sve), "FEAT_BF16");
      add(m.mat_fp, t->mat_fp, sve("SVE BFMMLA", I::Sve), "FEAT_BF16");
    }
    if (f.sve && f.svei8mm)
      add(m.mat_int8, TU(svei8mm)->mat_int8, sve("SVE SMMLA", I::Sve), "FEAT_I8MM");
    if (f.sve && f.sve2 && f.fp8dot4)
      add(m.fp8dp, TU(svefp8dot)->fp8dp, sve("SVE2 FP8", I::Sve2), "FEAT_FP8DOT4");
    // ---- ARM SME (streaming; Apple M4+, Snapdragon X2 / 8 Elite Gen 5) ----
    // ZA outer products go to the matrix slots (SME is the ARM analogue of AMX,
    // labeled by the instruction like BFMMLA/SMMLA are), and the streaming-SVE
    // vector chains ride the fp32/fp64, int8/int16 dot and int16/int8 lane
    // menus as an "SSVE" ISA variant.
    // Note the SME unit is shared per cluster on all current cores, so the MT
    // rows scale with cluster count, not core count.
    // Streaming SVE runs on the SME unit, so its chains are `sme` kernels
    // too, at the streaming vector length; the TU is base SME on SME2 parts.
    if (f.sme)
    {
      const CpuKernelTable *t = TU(sme);
      add(m.fp32, t->ssve_fp32, sme("SSVE"), "FEAT_SME");
      add(m.fp64, t->ssve_fp64, sme("SSVE"), "FEAT_SME");
      add(m.int8dp, t->ssve_int8dp, sme("SSVE"), "FEAT_SME");
      add(m.int16dp, t->ssve_int16dp, sme("SSVE"), "FEAT_SME");
      add(m.int16, t->ssve_int16, sme("SSVE"), "FEAT_SME");
      add(m.int8, t->ssve_int8, sme("SSVE"), "FEAT_SME");
      add(m.mat_fp32, t->mat_fp32, sme("SME FMOPA"), "FEAT_SME");
      add(m.mat_fp, t->mat_fp, sme("SME BFMOPA"), "FEAT_SME");
      add(m.mat_fp16, t->mat_fp16, sme("SME FMOPA-FP16"), "FEAT_SME");
      add(m.mat_int8, t->mat_int8, sme("SME SMOPA"), "FEAT_SME");
    }
    if (f.sme && f.smeF64F64)
      add(m.mat_fp64, TU(smef64)->mat_fp64, sme("SME FMOPA-FP64"), "FEAT_SME_F64F64");
    // int16 outer products: FEAT_SME_I16I64's 4-way form into int64 tiles (an
    // optional base-SME feature, like F64F64) and SME2's 2-way form into int32
    // tiles -- an SME2 instruction, so its `isa` is sme2.
    if (f.sme && f.smeI16I64)
      add(m.mat_int16_i64, TU(smei16)->mat_int16_i64, sme("SME SMOPA-I16I64"),
          "FEAT_SME_I16I64");
    if (f.sme && f.sme2)
      add(m.mat_int16, TU(sme2)->mat_int16, IsaTag{"SME2 SMOPA-I16", I::Sme2, svlBits},
          "FEAT_SME2");
    return m;
  }();
  return menu;
}

} // namespace xpupeak_cpu

#endif // ENABLE_CPU
