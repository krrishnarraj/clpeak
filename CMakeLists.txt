cmake_minimum_required(VERSION 3.20)

# Prefer clang over the platform-default compiler when the user has not pinned
# one.  Two reasons, both from the CPU backend:
#  - codegen: the kernels keep 24 independent FMA accumulator chains in flight;
#    clang schedules those cleanly, but GCC<=14 serialises them into a single
#    register (and skips the k-loop unroll), roughly halving fp32/fp64.
#  - dtype coverage: MSVC has no GNU -m/-march ISA flags and defines no
#    __ARM_FEATURE_* / AVX-512 sub-feature macros, so the advanced-dtype TUs
#    (fp16 / bf16 / int8-dot / matrix) cannot be built with cl.exe at all;
#    clang-cl gives Windows dtype parity with the Linux build.
# Must run before project().  Respects any explicit choice: CC/CXX env vars,
# -DCMAKE_C[XX]_COMPILER, -T <toolset>, or a toolchain file.  (macOS already
# defaults to AppleClang and is left alone.)
if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED CMAKE_C_COMPILER
   AND NOT DEFINED ENV{CXX} AND NOT DEFINED ENV{CC}
   AND NOT CMAKE_TOOLCHAIN_FILE)
    if(CMAKE_HOST_UNIX AND NOT CMAKE_HOST_APPLE)
        find_program(XPUPEAK_CLANG_C   NAMES clang)
        find_program(XPUPEAK_CLANG_CXX NAMES clang++)
        if(XPUPEAK_CLANG_C AND XPUPEAK_CLANG_CXX)
            set(CMAKE_C_COMPILER   "${XPUPEAK_CLANG_C}"   CACHE FILEPATH "C compiler")
            set(CMAKE_CXX_COMPILER "${XPUPEAK_CLANG_CXX}" CACHE FILEPATH "C++ compiler")
            message(STATUS "xpupeak: preferring clang (${XPUPEAK_CLANG_CXX}) for CPU-backend codegen; pass -DCMAKE_CXX_COMPILER=g++ to override")
        endif()
    elseif(CMAKE_HOST_WIN32)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            # The VS generator selects the compiler via the toolset (-T), not
            # CMAKE_CXX_COMPILER.  Switch to ClangCL only when the VS "C++
            # Clang compiler" component is actually installed (probed via
            # vswhere), so a stock MSVC install still configures fine.
            # CMAKE_GENERATOR_TOOLSET is cached after the first configure, so
            # this runs once per build dir and stays consistent on reconfigure.
            if(NOT CMAKE_GENERATOR_TOOLSET)
                set(_xpupeak_pf86 "ProgramFiles(x86)")  # indirection: () in $ENV{} confuses the parser
                set(_xpupeak_vswhere "$ENV{${_xpupeak_pf86}}/Microsoft Visual Studio/Installer/vswhere.exe")
                if(NOT EXISTS "${_xpupeak_vswhere}")
                    set(_xpupeak_vswhere "$ENV{ProgramFiles}/Microsoft Visual Studio/Installer/vswhere.exe")
                endif()
                if(EXISTS "${_xpupeak_vswhere}")
                    execute_process(
                        COMMAND "${_xpupeak_vswhere}" -latest -products * -find "VC/Tools/Llvm/**/bin/clang-cl.exe"
                        OUTPUT_VARIABLE _xpupeak_vs_clang
                        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
                    if(_xpupeak_vs_clang)
                        set(CMAKE_GENERATOR_TOOLSET "ClangCL")
                        message(STATUS "xpupeak: preferring clang-cl (-T ClangCL) for CPU-backend dtype coverage; pass -T v143 to keep MSVC")
                    endif()
                endif()
            endif()
        else()
            # Ninja / Makefiles on Windows: pick clang-cl from PATH (LLVM install).
            find_program(XPUPEAK_CLANG_CL NAMES clang-cl)
            if(XPUPEAK_CLANG_CL)
                set(CMAKE_C_COMPILER   "${XPUPEAK_CLANG_CL}" CACHE FILEPATH "C compiler")
                set(CMAKE_CXX_COMPILER "${XPUPEAK_CLANG_CL}" CACHE FILEPATH "C++ compiler")
                message(STATUS "xpupeak: preferring clang-cl (${XPUPEAK_CLANG_CL}) for CPU-backend dtype coverage; pass -DCMAKE_CXX_COMPILER=cl to override")
            endif()
        endif()
    endif()
endif()

project(xpupeak)

set(XPUPEAK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
include(${XPUPEAK_ROOT}/src/common/cmake/version.cmake)
include(GNUInstallDirs)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# MSVC's CRT marks POSIX names (fileno) and "insecure" C functions (fopen,
# sscanf, getenv, ...) as deprecated. The code uses the portable names
# intentionally (and maps the few truly non-portable ones like dup -> _dup via
# XPUPEAK_* macros in console_mute.cpp). Define the standard opt-outs so the
# build stays warning-clean on both cl.exe and clang-cl without per-call
# pragmas.
if(MSVC)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE)
endif()

# ---- Backends --------------------------------------------------------------
# Each backend's option, dependency search and configure-summary line live in
# its src/<backend>/cmake/configure.cmake; backends.cmake lists the backends.
# They are include()d, not run in the backend's own directory, so what a search
# finds reaches every directory that needs it: find_package's variables would
# not leave a subdirectory, and its imported targets (CUDA::cuda_driver,
# hip::host, MKL::MKL_SYCL, Threads::Threads) would be invisible to src/cli and
# src/ffi, which link the backend libraries that use them.  The CPU backend's
# goes first, for its Threads search (see that file).
include(${XPUPEAK_ROOT}/src/common/cmake/backends.cmake)
set(_xpupeak_configure_order cpu ${XPUPEAK_BACKENDS})
list(REMOVE_DUPLICATES _xpupeak_configure_order)
foreach(_xpupeak_backend IN LISTS _xpupeak_configure_order)
    include(${XPUPEAK_ROOT}/src/${_xpupeak_backend}/cmake/configure.cmake)
endforeach()

option(XPUPEAK_ENABLE_GUI "Build the Flutter GUI app (xpupeak-gui target) and its native bridge" ON)

# Find the Flutter SDK (needed by src/ffi/CMakeLists.txt for xpupeak-gui).
# Like the backend dependencies: GUI is skipped (not an error) when the SDK
# isn't detectable.
if(XPUPEAK_ENABLE_GUI)
    find_program(FLUTTER_EXECUTABLE flutter
        HINTS $ENV{FLUTTER_HOME}/bin $ENV{FLUTTER_ROOT}/bin $ENV{HOME}/flutter/bin)
endif()

# Always build common
add_subdirectory(src/common)

# Each backend's directory returns early when it is off or its SDK is missing.
foreach(_xpupeak_backend IN LISTS XPUPEAK_BACKENDS)
    add_subdirectory(src/${_xpupeak_backend})
endforeach()

# CLI executable
add_subdirectory(src/cli)

# GUI native bridge (xpupeak_ffi) + xpupeak-gui Flutter build target
add_subdirectory(src/ffi)

# ---- Components summary ----------------------------------------------------
# Print a single block at the end of configure so the user can see at a
# glance which backends will be built into the resulting `xpupeak` binary:
# one line from each backend's xpupeak_<backend>_summary(), then the GUI's.
message(STATUS "")
message(STATUS "===============================================================")
message(STATUS "XpuPeak components summary")
message(STATUS "")
# Derived at configure time, so re-running cmake is what refreshes it.
message(STATUS "  Version: ${XPUPEAK_VERSION_STR}")
message(STATUS "")
foreach(_xpupeak_backend IN LISTS XPUPEAK_BACKENDS)
    cmake_language(CALL xpupeak_${_xpupeak_backend}_summary)
endforeach()
if(XPUPEAK_ENABLE_GUI AND FLUTTER_EXECUTABLE)
    message(STATUS "  GUI    : ENABLED  (${FLUTTER_EXECUTABLE})")
elseif(XPUPEAK_ENABLE_GUI)
    message(STATUS "  GUI    : disabled (Flutter SDK not found - install flutter or set FLUTTER_HOME)")
else()
    message(STATUS "  GUI    : disabled (XPUPEAK_ENABLE_GUI=OFF)")
endif()
message(STATUS "===============================================================")
message(STATUS "")

install(TARGETS xpupeak RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
# clpeak, the 3.x command, beside it (src/cli/CMakeLists.txt): a link on Unix,
# which the CPack zip keeps as one, and a copy of the exe on Windows.
if(WIN32)
    install(PROGRAMS "$<TARGET_FILE_DIR:xpupeak>/clpeak.exe"
            DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
    install(CODE "
        set(_link \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/clpeak\")
        message(STATUS \"Installing: \${_link}\")
        file(REMOVE \"\${_link}\")
        file(CREATE_LINK xpupeak \"\${_link}\" SYMBOLIC)
    ")
endif()
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/xpupeak")

# --- CPack: self-contained, clearly-named zip per build --------------------
# Name: xpupeak-<version>-<os>-<arch>[-<backend>], e.g.
# xpupeak-4.0.0-linux-x86_64-cuda.  Archive generators wrap the contents in a
# top-level dir of the same name, so each zip extracts to one clean folder.
string(TOLOWER "${CMAKE_SYSTEM_NAME}" _xpupeak_os)
if(_xpupeak_os STREQUAL "darwin")
  set(_xpupeak_os "macos")
endif()
set(XPUPEAK_PACKAGE_SUFFIX "" CACHE STRING
    "Backend tag appended to the package name (e.g. cuda, rocm, oneapi)")
set(_xpupeak_pkg "xpupeak-${XPUPEAK_VERSION_STR}-${_xpupeak_os}-${CMAKE_SYSTEM_PROCESSOR}")
if(NOT XPUPEAK_PACKAGE_SUFFIX STREQUAL "")
  set(_xpupeak_pkg "${_xpupeak_pkg}-${XPUPEAK_PACKAGE_SUFFIX}")
endif()
set(CPACK_PACKAGE_FILE_NAME "${_xpupeak_pkg}")
set(CPACK_GENERATOR "ZIP")
set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY 1)
include(CPack)

# --- macOS: drag-to-Applications disk image for the GUI ---------------------
# The zip is the developer artifact (CLI + .app); the .dmg is how a macOS user
# actually installs the GUI.  Not part of ALL -- `cmake --build build --target
# xpupeak-gui-dmg` after the normal build, which CI does on tag builds.
if(APPLE AND TARGET xpupeak-gui)
    add_custom_target(xpupeak-gui-dmg
        COMMAND "${CMAKE_CURRENT_LIST_DIR}/tools/make_dmg.sh"
                "${CMAKE_BINARY_DIR}/xpupeak-gui/XpuPeak.app"
                "${CMAKE_BINARY_DIR}/${_xpupeak_pkg}.dmg"
                "XpuPeak ${XPUPEAK_VERSION_STR}"
        COMMENT "xpupeak-gui: packaging ${_xpupeak_pkg}.dmg"
        VERBATIM)
    add_dependencies(xpupeak-gui-dmg xpupeak-gui)
endif()

option(XPUPEAK_BUILD_TESTS "Build the native tests" OFF)
if(XPUPEAK_BUILD_TESTS)
    enable_testing()
    add_executable(console_mute_check tests/console_mute_check.cpp)
    target_link_libraries(console_mute_check PRIVATE peak_common)
    add_test(NAME console_mute COMMAND console_mute_check)
    set_tests_properties(console_mute PROPERTIES TIMEOUT 15)
    if(WIN32)
        add_executable(console_mute_gui_check WIN32 tests/console_mute_check.cpp)
        target_compile_definitions(console_mute_gui_check PRIVATE XPUPEAK_TEST_GUI)
        target_link_libraries(console_mute_gui_check PRIVATE peak_common)
        add_test(NAME console_mute_gui COMMAND console_mute_gui_check)
        set_tests_properties(console_mute_gui PROPERTIES TIMEOUT 15)
    endif()
    add_executable(hardware_check tests/golden/hardware_check.cpp)
    target_link_libraries(hardware_check PRIVATE peak_common)
    add_test(NAME hardware COMMAND hardware_check)
    add_executable(golden_check tests/golden/golden_check.cpp)
    target_link_libraries(golden_check PRIVATE peak_common)
    file(GLOB_RECURSE golden_runs CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/format-v4/*.xpupeak.json")
    foreach(run IN LISTS golden_runs)
        get_filename_component(name "${run}" NAME)
        add_test(NAME "format.${name}" COMMAND golden_check "${run}")
    endforeach()
endif()
