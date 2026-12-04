# The oneAPI/SYCL backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option, the IntelSYCL / oneMKL search
# and the compiler check ../CMakeLists.txt gates on, and its configure-summary
# line.
option(XPUPEAK_ENABLE_ONEAPI "Build oneAPI/SYCL backend (requires icpx/icx or clang++ -fsycl)" ON)

if(XPUPEAK_ENABLE_ONEAPI)
    # IntelSYCL ships with the Intel oneAPI Base Toolkit.  When compiling with
    # icpx (or clang++ -fsycl), it exposes add_sycl_to_target() and the
    # IntelSYCL::SYCL_CXX imported target.
    find_package(IntelSYCL CONFIG QUIET)
    # Optional vendor libraries.  MKL_SYCL is the SYCL-enabled BLAS subset of
    # oneMKL; only present when the user installed the MKL component.
    find_package(MKL CONFIG QUIET)

    # SYCL device code must be compiled AND linked by a SYCL-aware compiler
    # (CMAKE_CXX_COMPILER_ID == "IntelLLVM").  The kernels live in a static
    # lib that is link-resolved into the `xpupeak` executable, so the *whole*
    # binary must be built with icpx/icx -- MSVC and GCC cannot embed device
    # images.
    #   Linux:   cmake -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_C_COMPILER=icx
    #   Windows: cmake -G Ninja -B build -DCMAKE_CXX_COMPILER=icx -DCMAKE_C_COMPILER=icx
    if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        set(XPUPEAK_ONEAPI_COMPILER_OK TRUE)
    else()
        set(XPUPEAK_ONEAPI_COMPILER_OK FALSE)
    endif()
endif()

# XPUPEAK_ONEAPI_HAS_JOINT_MATRIX comes from ../CMakeLists.txt's probe, which
# exports it to the root's scope, where this is called.
function(xpupeak_oneapi_summary)
    if(XPUPEAK_ENABLE_ONEAPI AND IntelSYCL_FOUND AND XPUPEAK_ONEAPI_COMPILER_OK)
        set(_features "SYCL")
        if(MKL_FOUND)
            string(APPEND _features ", oneMKL")
        endif()
        if(XPUPEAK_ONEAPI_HAS_JOINT_MATRIX)
            string(APPEND _features ", joint_matrix")
        endif()
        message(STATUS "  oneAPI : ENABLED  (${_features})")
    elseif(XPUPEAK_ENABLE_ONEAPI AND IntelSYCL_FOUND AND NOT XPUPEAK_ONEAPI_COMPILER_OK)
        if(WIN32)
            message(STATUS "  oneAPI : disabled (needs icx - reconfigure with -G Ninja -DCMAKE_CXX_COMPILER=icx, current is ${CMAKE_CXX_COMPILER_ID})")
        else()
            message(STATUS "  oneAPI : disabled (needs icpx - reconfigure with -DCMAKE_CXX_COMPILER=icpx, current is ${CMAKE_CXX_COMPILER_ID})")
        endif()
    elseif(XPUPEAK_ENABLE_ONEAPI)
        if(WIN32)
            message(STATUS "  oneAPI : disabled (IntelSYCL not found - run setvars.bat then reconfigure with -G Ninja -DCMAKE_CXX_COMPILER=icx)")
        else()
            message(STATUS "  oneAPI : disabled (IntelSYCL not found - source setvars.sh then reconfigure with -DCMAKE_CXX_COMPILER=icpx)")
        endif()
    else()
        message(STATUS "  oneAPI : disabled (XPUPEAK_ENABLE_ONEAPI=OFF)")
    endif()
endfunction()
