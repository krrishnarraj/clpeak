# The feature TUs: one binary that is safe on any CPU and still uses the best
# ISA the *running* CPU has.  cpu_kernels_tu.cpp is compiled once per
# instruction set, each time with its own flags, and cpu_dispatch.cpp enters a
# TU at run time only when the CPU has every feature it was compiled with.
#
# ../CMakeLists.txt includes this file once it has made peak_cpu and set
# XPUPEAK_CPU_OPT, XPUPEAK_CPU_FAST_MATH and _xpupeak_real_msvc.  The tags are
# those of cpu_tu_registry.h.
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

# GNU-style ISA flags reach clang-cl through its /clang: passthrough prefix;
# xpupeak_add_isa_tu() puts it on every flag it is given.  Empty for cl.exe,
# whose flags are its own (/arch:...).
set(_xpupeak_gnuflag "")
if(MSVC AND NOT _xpupeak_real_msvc)
    set(_xpupeak_gnuflag "/clang:")
endif()

# Keep the feature TUs out of LTO (distros put -flto in the global CXXFLAGS).
# A TU's -m/-march flags don't survive GCC's LTRANS re-compile, so the assembler
# stops accepting its instructions at link time even though the TU assembled
# cleanly (#193) -- and LTO could inline ISA code into the baseline dispatcher
# (SIGILL on older CPUs).
set(XPUPEAK_CPU_NO_LTO "")
if(_xpupeak_real_msvc)
    set(XPUPEAK_CPU_NO_LTO /GL-)
else()
    check_cxx_compiler_flag("${_xpupeak_gnuflag}-fno-lto" _xpupeak_f_no_lto)
    if(_xpupeak_f_no_lto)
        set(XPUPEAK_CPU_NO_LTO ${_xpupeak_gnuflag}-fno-lto)
    endif()
endif()

# xpupeak_add_isa_tu(<tag> [FLAGS <flag>...] [DEFS <definition>...] [PROBE <source>])
#
# Compiles cpu_kernels_tu.cpp as <tag> into an object library, links it into
# peak_cpu, and defines XPUPEAK_TU_<tag> there so the dispatcher knows it exists.
# A compiler that refuses FLAGS, or cannot build PROBE with them, skips the TU
# (-> Unsupported rows) instead of failing the build.  Without FLAGS there is
# nothing to check.
function(xpupeak_add_isa_tu tag)
    cmake_parse_arguments(PARSE_ARGV 1 TU "" "PROBE" "FLAGS;DEFS")
    if(TU_FLAGS)
        list(TRANSFORM TU_FLAGS PREPEND "${_xpupeak_gnuflag}")
        if(TU_PROBE)
            # CMAKE_REQUIRED_FLAGS is a space-separated *string*: assigning a
            # ;-list drops everything after the first element, and the probe
            # then fails on every compiler.  XPUPEAK_CPU_NO_LTO is in it so that a
            # distro -flto in CMAKE_CXX_FLAGS can't fail a probe for the LTRANS
            # reason above, which the TU's own -fno-lto build doesn't have.
            set(_flags ${TU_FLAGS} ${XPUPEAK_CPU_NO_LTO})
            list(JOIN _flags " " CMAKE_REQUIRED_FLAGS)
            check_cxx_source_compiles("${TU_PROBE}" _xpupeak_f_${tag})
        else()
            check_cxx_compiler_flag("${TU_FLAGS}" _xpupeak_f_${tag})
        endif()
        if(NOT _xpupeak_f_${tag})
            return()
        endif()
    endif()

    set(_t peak_cpu_tu_${tag})
    add_library(${_t} OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/cpu_kernels_tu.cpp)
    target_include_directories(${_t} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(${_t} PRIVATE ENABLE_CPU XPUPEAK_ISA_TAG=${tag} ${TU_DEFS})
    target_compile_options(${_t} PRIVATE
        ${XPUPEAK_CPU_OPT} ${XPUPEAK_CPU_FAST_MATH} ${XPUPEAK_CPU_NO_LTO} ${TU_FLAGS})
    set_target_properties(${_t} PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
    xpupeak_enable_warnings(${_t})
    target_link_libraries(peak_cpu PRIVATE ${_t})
    target_compile_definitions(peak_cpu PRIVATE XPUPEAK_TU_${tag}=1)
endfunction()

# ---------------------------------------------------------------------------
# Probes.  A -march/-m flag check alone doesn't prove a bleeding-edge TU can
# build: SME also needs <arm_sme.h> + the ACLE streaming/ZA keywords (clang >=
# ~18), FP8 the fpm_t/mfloat8 intrinsics and their ACLE macro (clang >= 21), and
# on x86 the driver can accept an -mamx-* flag whose instruction the *assembler*
# then refuses (gcc + binutils 2.47 did for AMX-TF32: #193, #195).  Each source
# holds the exact constructs its kernels use.  Compile+link only: a probe never
# runs, so no AMX XSTATE permission is involved.
# ---------------------------------------------------------------------------
set(_xpupeak_probe_sme [[
    #include <arm_sme.h>
    __arm_locally_streaming __arm_new("za")
    static double f() {
      svbool_t pg = svptrue_b32();
      svfloat32_t z = svdup_f32(0.0f);
      svzero_za();
      svmopa_za32_f32_m(0, pg, pg, z, z);
      return (double)svaddv_f32(pg, svread_hor_za32_f32_m(svdup_f32(0.0f), pg, 0, 0));
    }
    int main() { return (int)f(); }
]])

# The two outer products into int64 / fp64 tiles are optional features, so each
# needs its own check that the intrinsic itself compiles.  AppleClang 21 enables
# +sme-f64f64 and +sme-i16i64 without defining their ACLE macros
# (__ARM_FEATURE_SME_F64F64 / _I16I64), so the kernels are gated by the
# XPUPEAK_SME_F64F64 / XPUPEAK_SME_I16I64 their TUs define instead -- see
# sme_compute.h.
set(_xpupeak_probe_smef64 [[
    #include <arm_sme.h>
    __arm_locally_streaming __arm_new("za")
    static double f() {
      svbool_t pg = svptrue_b64();
      svfloat64_t z = svdup_f64(0.0);
      svzero_za();
      svmopa_za64_f64_m(0, pg, pg, z, z);
      return (double)svaddv_f64(pg, svread_hor_za64_f64_m(svdup_f64(0.0), pg, 0, 0));
    }
    int main() { return (int)f(); }
]])
set(_xpupeak_probe_smei16 [[
    #include <arm_sme.h>
    __arm_locally_streaming __arm_new("za")
    static double f() {
      svbool_t ph = svptrue_b16(), pd = svptrue_b64();
      svint16_t z = svdup_s16(0);
      svzero_za();
      svmopa_za64_s16_m(0, ph, ph, z, z);
      return (double)svaddv_s64(pd, svread_hor_za64_s64_m(svdup_s64(0), pd, 0, 0));
    }
    int main() { return (int)f(); }
]])

# SME2's 2-way int16 outer product.  The probe demands the ACLE macro its kernel
# is #if-gated on, so the TU never compiles empty.
set(_xpupeak_probe_sme2 [[
    #include <arm_sme.h>
    #if !defined(__ARM_FEATURE_SME2)
    #error no __ARM_FEATURE_SME2
    #endif
    __arm_locally_streaming __arm_new("za")
    static double f() {
      svbool_t ph = svptrue_b16(), pw = svptrue_b32();
      svint16_t z = svdup_s16(0);
      svzero_za();
      svmopa_za32_s16_m(0, ph, ph, z, z);
      return (double)svaddv_s32(pw, svread_hor_za32_s32_m(svdup_s32(0), pw, 0, 0));
    }
    int main() { return (int)f(); }
]])

# The fp8 probes demand their kernels' ACLE macros for the same reason.  Clang
# 20 and the NDK r30 clang (an LLVM 21 snapshot) ship the intrinsics without
# __ARM_FEATURE_FP8DOT4, and a XPUPEAK_SME_F64F64-style define would not rescue
# them: both predate LLVM dropping repeated FPMR writes (r30 issues msr FPMR
# before every fdot), so the row would measure FPMR writes, not FDOT.  Upstream
# clang 21 has the macro and the FPMR fix.
set(_xpupeak_probe_fp8dot [[
    #include <arm_neon.h>
    #if !defined(__ARM_FEATURE_FP8DOT4)
    #error no __ARM_FEATURE_FP8DOT4
    #endif
    static double f() {
      fpm_t fpm = __arm_fpm_init();
      mfloat8x16_t a = vreinterpretq_mf8_u8(vdupq_n_u8(0x38));
      float32x4_t acc = vdupq_n_f32(0.0f);
      acc = vdotq_f32_mf8_fpm(acc, a, a, fpm);
      return (double)vaddvq_f32(acc);
    }
    int main() { return (int)f(); }
]])
set(_xpupeak_probe_svefp8dot [[
    #include <arm_sve.h>
    #if !defined(__ARM_FEATURE_FP8DOT4) || !defined(__ARM_FEATURE_SVE2)
    #error no __ARM_FEATURE_FP8DOT4 / __ARM_FEATURE_SVE2
    #endif
    static double f() {
      fpm_t fpm = __arm_fpm_init();
      svbool_t pg = svptrue_b32();
      svmfloat8_t a = svreinterpret_mf8_u8(svdup_u8(0x38));
      svfloat32_t acc = svdup_f32(0.0f);
      acc = svdot_f32_mf8_fpm(acc, a, a, fpm);
      return (double)svaddv_f32(pg, acc);
    }
    int main() { return (int)f(); }
]])

# The tile ops a kernel issues, as statements on tiles 0, 4 and 5.  Deliberately
# unguarded by any __x86_64__ #if: callers are already inside the x86 + 64-bit
# gate, and a probe that compiled vacuously elsewhere would report a false
# positive.
function(xpupeak_amx_probe outvar tile_ops)
    set(${outvar} "
        #include <immintrin.h>
        alignas(64) static char buf[16 * 64];
        int main() {
          _tile_loadd(4, buf, 64);
          _tile_loadd(5, buf, 64);
          _tile_zero(0);
          ${tile_ops}
          _tile_stored(0, buf, 64);
          return 0;
        }
    " PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# Target arch.  CMake leaves CMAKE_SYSTEM_PROCESSOR empty when it builds for iOS
# (device and simulator), so there it is the arch the compiler is given.
# ---------------------------------------------------------------------------
set(_xpupeak_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(IOS)
    set(_xpupeak_arch "${CMAKE_OSX_ARCHITECTURES}")
endif()
set(_xpupeak_x86 OFF)
set(_xpupeak_arm OFF)
set(_xpupeak_arm64 OFF)
if(_xpupeak_arch MATCHES "x86_64|AMD64|i.86|x86")
    set(_xpupeak_x86 ON)
elseif(_xpupeak_arch MATCHES "arm|aarch64|ARM64")
    set(_xpupeak_arm ON)
    # The NEON kernels are AArch64-only (fused FMA + horizontal reduce); 32-bit
    # ARMv7 (armeabi-v7a) lacks those, so it gets the scalar generic TU only and
    # none of the armv8.x feature TUs (whose -march=armv8.x flags are invalid in
    # AArch32 mode anyway).
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_xpupeak_arm64 ON)
    endif()
endif()

# ---------------------------------------------------------------------------
# The SVE/SME TUs are off on Windows, behind one toggle so a toolchain that can
# build them needs a single change (flip the option or pass
# -DXPUPEAK_CPU_ENABLE_WIN_SVE=ON).
#
# Clang's Windows/MSVC C++ ABI can't mangle the SVE/SME sizeless types
# (`__SVBool_t`, `__SVFloat32_t`, ...), so merely #including <arm_sve.h> /
# <arm_sme.h> fails to compile under clang-cl ("cannot mangle this built-in ...
# type yet") -- it's the overloaded intrinsic declarations in the header, not our
# kernels.  (For SME, Windows' streaming/ZA thread-state support is also still
# unproven.)  When that ABI gap closes, also add the Windows-ARM64 runtime probe
# in src/common/cpu_features.cpp (registry ID_AA64ZFR0/SMFR0 reads) so detection
# matches the build.
# ---------------------------------------------------------------------------
option(XPUPEAK_CPU_ENABLE_WIN_SVE
       "Build the ARM SVE/SME TUs on Windows (needs a clang-cl that can mangle SVE types)" OFF)
set(_xpupeak_sve_ok ON)
if(WIN32 AND NOT XPUPEAK_CPU_ENABLE_WIN_SVE)
    set(_xpupeak_sve_ok OFF)
endif()

# ---------------------------------------------------------------------------
# The TUs.
#
# First the always-on floor, merged ungated by the dispatcher so kernels() is
# never null: SSE2 on x86-64, NEON on aarch64, scalar elsewhere (an unknown arch
# gets nothing more).
#
# On Apple it is pinned, because AppleClang's own default can be newer than the
# oldest chip the binary runs on, and what it bakes into this ungated floor is a
# SIGILL there:
#   - macOS: the default is the *host* CPU (e.g. M4 bf16/i8mm).  The pin is the
#     oldest Apple Silicon (apple-m1: NEON+fp16+dotprod+fp16fml, common to every
#     Apple Silicon Mac).
#   - iOS: the default is an M1 in the simulator, and on a device it rises with
#     the deployment target.  The pin is plain Armv8.0: the app installs on
#     iPhones and iPads from before fp16 (A9, A10) and before dotprod and
#     fp16fml (up to A12), so those are feature TUs there.
# ---------------------------------------------------------------------------
if(IOS AND _xpupeak_arm)
    xpupeak_add_isa_tu(generic FLAGS -march=armv8-a)
elseif(APPLE AND _xpupeak_arm)
    xpupeak_add_isa_tu(generic FLAGS -mcpu=apple-m1)
endif()
if(NOT TARGET peak_cpu_tu_generic)   # nothing to pin, or a compiler without that flag
    xpupeak_add_isa_tu(generic)
endif()

if(_xpupeak_x86 AND _xpupeak_real_msvc)
    # cl.exe can't isolate AVX-512 sub-features, so its TUs are core-only
    # (fp32/fp64/int32 + read); advanced dtypes need clang(-cl)/GCC.  SSE4.2 is
    # in its x64 baseline.
    xpupeak_add_isa_tu(sse42                      DEFS XPUPEAK_CORE_ONLY)
    xpupeak_add_isa_tu(avx    FLAGS /arch:AVX     DEFS XPUPEAK_CORE_ONLY)
    xpupeak_add_isa_tu(avx2   FLAGS /arch:AVX2    DEFS XPUPEAK_CORE_ONLY)
    xpupeak_add_isa_tu(avx512 FLAGS /arch:AVX512  DEFS XPUPEAK_CORE_ONLY)

elseif(_xpupeak_x86)
    # GCC / clang / clang-cl.
    set(_avx2 -mavx2 -mfma -mf16c)
    set(_avx512 -mavx512f -mavx512bw -mavx512vl -mavx512dq)

    xpupeak_add_isa_tu(sse42 FLAGS -msse4.2)
    xpupeak_add_isa_tu(avx   FLAGS -mavx)
    xpupeak_add_isa_tu(avx2  FLAGS ${_avx2})
    # 256-bit AVX-VNNI: int8 dot for the huge installed base of client x86
    # without AVX-512 (Alder Lake -> Arrow Lake, Sierra Forest, Zen 5).  Implies
    # AVX2; the TU's int8dp comes in via the __AVXVNNI__ path.
    xpupeak_add_isa_tu(avxvnni FLAGS ${_avx2} -mavxvnni)
    # AVX-VNNI-INT8 (256-bit signed×signed int8 dot): Zen 6, Lunar/Arrow Lake.
    xpupeak_add_isa_tu(avxvnniint8 FLAGS ${_avx2} -mavxvnniint8)
    # AVX-VNNI-INT16 (256-bit mixed-sign int16 dot, VPDPWSUD): Diamond Rapids,
    # Nova Lake.  The classic signed VPDPWSSD int16 dot is part of VNNI proper,
    # so it rides in the avxvnni / avx512vnni TUs.
    xpupeak_add_isa_tu(avxvnniint16 FLAGS ${_avx2} -mavxvnniint16)
    # AVX10.2 (512-bit): native full-rate bf16 vector FMA (Diamond Rapids).
    xpupeak_add_isa_tu(avx10bf16 FLAGS -mavx10.2)
    xpupeak_add_isa_tu(avx512     FLAGS ${_avx512})
    xpupeak_add_isa_tu(avx512vnni FLAGS ${_avx512} -mavx512vnni)
    xpupeak_add_isa_tu(avx512bf16 FLAGS ${_avx512} -mavx512bf16)
    xpupeak_add_isa_tu(avx512fp16 FLAGS ${_avx512} -mavx512fp16)

    # AMX is a 64-bit-only ISA: GCC/clang accept the -mamx-* flags in 32-bit
    # mode, but <immintrin.h> only declares the _tile_* intrinsics under #ifdef
    # __x86_64__, so an i686 build would compile the AMX TU and then fail with
    # "_tile_loadd was not declared".  The probes would catch that too; the
    # explicit gate keeps it obvious.  clang-cl builds these TUs as Linux does;
    # the AMX XSTATE grant is arch_prctl on Linux / EnableProcessOptional-
    # XStateFeatures on Windows (cpu_dispatch.cpp).
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        # int8 + bf16 share one TU, so both ops have to assemble for it to build.
        xpupeak_amx_probe(_probe "_tile_dpbssd(0, 4, 5); _tile_dpbf16ps(0, 4, 5);")
        xpupeak_add_isa_tu(amx FLAGS ${_avx512} -mamx-tile -mamx-int8 -mamx-bf16 PROBE "${_probe}")
        # Newer AMX dtypes as their own TUs (each is a separate CPUID feature + a
        # newer compiler; runtime-gated so an older CPU never issues them).
        # amx-tile is the common base.
        xpupeak_amx_probe(_probe "_tile_dpfp16ps(0, 4, 5);")
        xpupeak_add_isa_tu(amxfp16 FLAGS -mamx-tile -mamx-fp16 PROBE "${_probe}")
        xpupeak_amx_probe(_probe "_tile_dphf8ps(0, 4, 5);")
        xpupeak_add_isa_tu(amxfp8 FLAGS -mamx-tile -mamx-fp8 PROBE "${_probe}")
    endif()

elseif(_xpupeak_arm64 AND NOT _xpupeak_real_msvc)
    # Linux / Android / Windows clang-cl / macOS / iOS aarch64, runtime-gated by
    # HWCAP, registry ID registers and sysctlbyname(FEAT_*).  cl.exe has no
    # -march flags and defines no __ARM_FEATURE_* macros, so it stays at the
    # NEON floor.
    #
    # A Mac's floor already holds fp16 / fp16fml / dotprod (and the menu gets
    # them from there), so building them again would only duplicate those rows.
    if(IOS OR NOT APPLE)
        xpupeak_add_isa_tu(fp16    FLAGS -march=armv8.2-a+fp16)
        xpupeak_add_isa_tu(fp16fml FLAGS -march=armv8.2-a+fp16fml)
        xpupeak_add_isa_tu(dotprod FLAGS -march=armv8.2-a+dotprod)
    endif()
    # BF16 dot + BFMMLA, and SMMLA (Apple: M2+, A15+).  Neither flag enables
    # FullFP16, so these TUs don't re-emit the fp16 kernel.
    xpupeak_add_isa_tu(bf16 FLAGS -march=armv8.6-a+bf16)
    xpupeak_add_isa_tu(i8mm FLAGS -march=armv8.6-a+i8mm)
    # NEON fp8 4-way dot (FEAT_FP8DOT4; NVIDIA Vera first, no Apple core yet).
    # mfloat8x16_t / fpm_t are fixed-width types (no sizeless-mangling issue), so
    # this TU is fine on Windows clang-cl too -- though Windows detection leaves
    # fp8dot4 false, so it only lights up on Linux hosts.
    xpupeak_add_isa_tu(fp8dot FLAGS -march=armv8.6-a+fp8dot4 PROBE "${_xpupeak_probe_fp8dot}")

    # SVE (vector-length-agnostic): base compute + int8 SDOT from a plain +sve TU
    # (covers Graviton3/Neoverse V1 without SVE2, and every SVE2 core: Neoverse
    # V2, Grace/Vera, Cortex-X925, Oryon Gen3).  BFDOT/BFMMLA and SMMLA ride in
    # separate feature TUs (present on V1 too), runtime-gated by HWCAP2_SVEBF16 /
    # HWCAP2_SVEI8MM.  Apple Silicon has no non-streaming SVE.
    if(_xpupeak_sve_ok AND NOT APPLE)
        xpupeak_add_isa_tu(sve     FLAGS -march=armv8.2-a+sve)
        xpupeak_add_isa_tu(svebf16 FLAGS -march=armv8.6-a+sve+bf16)
        xpupeak_add_isa_tu(svei8mm FLAGS -march=armv8.6-a+sve+i8mm)
        # SVE2 form of the fp8 4-way dot (Vera's headline path: 6x128-bit SVE2
        # pipes with native FDOT).
        xpupeak_add_isa_tu(svefp8dot FLAGS -march=armv8.6-a+sve2+fp8dot4
                                     PROBE "${_xpupeak_probe_svefp8dot}")
    endif()

    # SME (streaming matrix engine): Snapdragon X2 Elite / 8 Elite Gen 5,
    # Grace/Vera successors, Apple M4+ and A18+ (SVL=512b, in place of the
    # private AMX).  +sme deliberately does NOT imply +sve, so this TU's
    # non-streaming code stays NEON-only (its SVE kernels are excluded via
    # !__ARM_FEATURE_SME) -- required for any SME-without-SVE core, which every
    # Apple one is.  The optional outer products (fp64, and int16 two ways: into
    # int64 tiles, and SME2's 2-way one into int32 tiles) are each their own TU +
    # runtime gate.
    if(_xpupeak_sve_ok)
        xpupeak_add_isa_tu(sme    FLAGS -march=armv8.6-a+sme
                                  PROBE "${_xpupeak_probe_sme}")
        xpupeak_add_isa_tu(smef64 FLAGS -march=armv8.6-a+sme-f64f64 DEFS XPUPEAK_SME_F64F64
                                  PROBE "${_xpupeak_probe_smef64}")
        xpupeak_add_isa_tu(smei16 FLAGS -march=armv8.6-a+sme-i16i64 DEFS XPUPEAK_SME_I16I64
                                  PROBE "${_xpupeak_probe_smei16}")
        xpupeak_add_isa_tu(sme2   FLAGS -march=armv8.6-a+sme2
                                  PROBE "${_xpupeak_probe_sme2}")
    endif()
endif()
