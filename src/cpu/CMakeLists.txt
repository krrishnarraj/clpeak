if(NOT XPUPEAK_ENABLE_CPU)
    return()
endif()

# Benchmark kernels are meaningless unoptimized, so force optimization for the
# CPU backend in EVERY config -- a user who forgets `--config Release` (or builds
# the VS-generator default, which is Debug) would otherwise see CPU numbers ~10x
# too low.  GCC/clang already get this for free (the -O3 we append below overrides
# Debug's lack of -O).  MSVC needs help: its Debug config injects /Od /Ob0 /RTC1,
# which respectively disable optimization, disable inlining, and add runtime
# checks (and /RTC1 is mutually exclusive with /O2).  Strip all three by pattern
# -- so we don't depend on the exact flag string of a given MSVC/CMake version --
# and then unconditionally force /O2 /Ob2.  Done with a non-CACHE set() so it is
# directory-scoped: it applies to the CPU targets defined here (incl. the ISA TU
# object libs below) but not to other backends.
if(MSVC)
    foreach(_cfgflag CMAKE_CXX_FLAGS_DEBUG CMAKE_C_FLAGS_DEBUG)
        set(_v " ${${_cfgflag}} ")
        string(REGEX REPLACE " /RTC[1csu]+ " " " _v "${_v}")  # runtime checks (conflict w/ /O2)
        string(REGEX REPLACE " /Ob[0-9] "    " " _v "${_v}")  # inlining control -> let /O2 set /Ob2
        string(REGEX REPLACE " /Od "         " " _v "${_v}")  # disable-optimization
        string(STRIP "${_v}" _v)
        set(${_cfgflag} "${_v} /O2 /Ob2")   # directory-scoped override
    endforeach()
    message(STATUS "xpupeak CPU: forcing optimized Debug build -> CMAKE_CXX_FLAGS_DEBUG = [${CMAKE_CXX_FLAGS_DEBUG}]")
endif()

# ---------------------------------------------------------------------------
# Core library: orchestration + runtime dispatcher.  Compiled at the safe
# baseline (no advanced ISA) so it never SIGILLs on an older CPU.  The actual
# SIMD kernels live in per-feature TU object libraries (below), selected at
# runtime by cpu_dispatch.cpp.
# ---------------------------------------------------------------------------
add_library(peak_cpu STATIC
    cpu_peak.cpp
    cpu_device.cpp
    thread_pool.cpp
    cpu_dispatch.cpp
    compute_float.cpp
    compute_int.cpp
    cpu_matrix.cpp
    bandwidth.cpp
    cache_probe.cpp
    latency.cpp
    microarch.cpp
)

if(APPLE)
    # Accelerate GEMM / BNNS matmul tests (apple_blas.cpp): the sanctioned
    # route to the AMX / SME matrix units.  macOS + iOS.
    target_sources(peak_cpu PRIVATE apple_blas.cpp)
    target_link_libraries(peak_cpu PUBLIC "-framework Accelerate")
endif()

target_link_libraries(peak_cpu PUBLIC peak_common)
if(TARGET Threads::Threads)
    target_link_libraries(peak_cpu PUBLIC Threads::Threads)
endif()
target_include_directories(peak_cpu PUBLIC  ${CMAKE_CURRENT_LIST_DIR}/../../include)
target_include_directories(peak_cpu PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_compile_definitions(peak_cpu    PRIVATE ENABLE_CPU)
target_compile_definitions(peak_common PRIVATE ENABLE_CPU)
if(WIN32)
  target_compile_definitions(peak_cpu PRIVATE NOMINMAX)
endif()

# Compiler classification.  clang-cl reports MSVC=TRUE (it drives the MSVC ABI
# and flag style) but is a real clang: CMAKE_CXX_COMPILER_ID is "Clang" with
# SIMULATE_ID "MSVC".  Only genuine cl.exe lacks the GNU -m/-march ISA flags
# and the __ARM_FEATURE_* / AVX-512 sub-feature macros, so the restricted
# "MSVC" paths, here and in cmake/isa_tus.cmake, gate on _xpupeak_real_msvc, not
# the MSVC variable.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(_xpupeak_real_msvc ON)
else()
    set(_xpupeak_real_msvc OFF)
endif()

# Optimization flags, in two sets.  XPUPEAK_CPU_OPT goes on everything in the
# backend: GCC/clang keep -O3 (a step above the default -O2).  XPUPEAK_CPU_FAST_MATH
# (-ffast-math, /fp:fast) goes on the per-ISA feature TUs only, which hold the
# compute kernels that need it.  It stays out of peak_cpu, the orchestration
# code: fast-math implies finite-math-only, which folds the std::isfinite() in
# json_writer.h to true -- a NaN or infinity would be written as a number, not
# null -- and draws -Wnan-infinity-disabled.  The TUs include none of that.
# For MSVC, /O2 is intentionally omitted here: CMake injects it automatically via
# CMAKE_CXX_FLAGS_RELEASE for Release builds, and adding it explicitly would
# conflict with /RTC1 (runtime checks) that MSVC's Debug config injects -- the
# two flags are mutually exclusive.  /fp:fast needs explicit addition since
# CMake never sets it on its own.
if(MSVC)
    set(XPUPEAK_CPU_OPT "")
    if(NOT _xpupeak_real_msvc)
        # clang-cl: lift CMake's /O2 (-O2) to -O3 like the GNU-driver builds.
        list(APPEND XPUPEAK_CPU_OPT /clang:-O3)
    endif()
    set(XPUPEAK_CPU_FAST_MATH /fp:fast)
else()
    set(XPUPEAK_CPU_OPT -O3)
    set(XPUPEAK_CPU_FAST_MATH -ffast-math)
endif()
target_compile_options(peak_cpu PRIVATE ${XPUPEAK_CPU_OPT})

# The feature TUs, one per instruction set the compiler can build.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/isa_tus.cmake)
