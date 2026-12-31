# The ROCm/HIP backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option, the HIP / hipcc / vendor
# library search ../CMakeLists.txt gates on, and its configure-summary line.
option(XPUPEAK_ENABLE_ROCM "Build ROCm/HIP backend" ON)

if(XPUPEAK_ENABLE_ROCM)
    # Install roots to search.  Only Linux has a well-known default prefix; the
    # Windows HIP SDK installs under Program Files and advertises itself via
    # HIP_PATH, and a relocated Linux install sets ROCM_PATH -- so both env vars
    # are honoured first.  The backslashes the Windows SDK uses are replaced by
    # hand rather than with file(TO_CMAKE_PATH): that command splits its input on
    # the *host's* path-list separator, which shreds "C:\..." into "C;/..." when
    # the configure host is Unix.  The regex then drops the trailing separator
    # the SDK appends, so "C:/.../6.2/" can't yield "C:/.../6.2//bin".
    set(XPUPEAK_ROCM_ROOTS "")
    foreach(_xpupeak_rocm_env HIP_PATH ROCM_PATH)
        if(DEFINED ENV{${_xpupeak_rocm_env}})
            string(REPLACE "\\" "/" _xpupeak_rocm_root "$ENV{${_xpupeak_rocm_env}}")
            string(REGEX REPLACE "/+$" "" _xpupeak_rocm_root "${_xpupeak_rocm_root}")
            list(APPEND XPUPEAK_ROCM_ROOTS "${_xpupeak_rocm_root}")
        endif()
    endforeach()
    list(APPEND XPUPEAK_ROCM_ROOTS /opt/rocm)
    list(REMOVE_DUPLICATES XPUPEAK_ROCM_ROOTS)

    # The roots also go on CMAKE_PREFIX_PATH, so every later search in the
    # build sees them: this file runs in the root's scope.
    # XPUPEAK_ROCM_INCLUDE_HINTS is also read by ../CMakeLists.txt (child scopes
    # inherit it) for the configure-time hipBLASLt header probe.
    set(XPUPEAK_ROCM_BIN_HINTS "")
    set(XPUPEAK_ROCM_INCLUDE_HINTS "")
    foreach(_xpupeak_rocm_root IN LISTS XPUPEAK_ROCM_ROOTS)
        list(APPEND CMAKE_PREFIX_PATH "${_xpupeak_rocm_root}/hip" "${_xpupeak_rocm_root}")
        list(APPEND XPUPEAK_ROCM_BIN_HINTS "${_xpupeak_rocm_root}/bin")
        list(APPEND XPUPEAK_ROCM_INCLUDE_HINTS "${_xpupeak_rocm_root}/include")
    endforeach()

    find_package(hip QUIET CONFIG)
    find_package(rocblas QUIET CONFIG)
    find_package(hipblaslt QUIET CONFIG)

    # Kernels are compiled ahead-of-time with hipcc (--genco), so the shipped
    # binary needs only the HIP runtime -- no HIPRTC, no ROCm headers.
    # hipcc.bat is named explicitly because find_program only auto-appends the
    # .exe/.com suffixes: the Windows HIP SDK has shipped hipcc as a batch
    # wrapper in some releases and as a real executable in others.
    find_program(XPUPEAK_HIPCC NAMES hipcc hipcc.bat HINTS ${XPUPEAK_ROCM_BIN_HINTS})
    if(XPUPEAK_HIPCC)
        set(XPUPEAK_HIPCC_FOUND TRUE)
    else()
        set(XPUPEAK_HIPCC_FOUND FALSE)
    endif()

    find_path(XPUPEAK_ROCWMMA_INCLUDE_DIR
        NAMES rocwmma/rocwmma.hpp
        HINTS ${XPUPEAK_ROCM_INCLUDE_HINTS})
    if(XPUPEAK_ROCWMMA_INCLUDE_DIR)
        set(XPUPEAK_ROCWMMA_FOUND TRUE)
    else()
        set(XPUPEAK_ROCWMMA_FOUND FALSE)
    endif()
endif()

function(xpupeak_rocm_summary)
    if(XPUPEAK_ENABLE_ROCM AND hip_FOUND AND XPUPEAK_HIPCC_FOUND)
        set(_features "HIP")
        if(rocblas_FOUND AND TARGET roc::rocblas)
            string(APPEND _features ", rocBLAS")
        endif()
        if(hipblaslt_FOUND AND TARGET roc::hipblaslt)
            string(APPEND _features ", hipBLASLt")
        endif()
        if(XPUPEAK_ROCWMMA_FOUND)
            string(APPEND _features ", rocWMMA")
        endif()
        message(STATUS "  ROCm   : ENABLED  (${_features})")
    elseif(XPUPEAK_ENABLE_ROCM AND NOT hip_FOUND)
        message(STATUS "  ROCm   : disabled (ROCm/HIP package not found)")
    elseif(XPUPEAK_ENABLE_ROCM)
        message(STATUS "  ROCm   : disabled (hipcc not found)")
    else()
        message(STATUS "  ROCm   : disabled (XPUPEAK_ENABLE_ROCM=OFF)")
    endif()
endfunction()
