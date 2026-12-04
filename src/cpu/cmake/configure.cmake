# The native CPU backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option, the threading library
# ../CMakeLists.txt links, and its configure-summary line.
#
# The root includes this module before every other backend's.  FindVulkan,
# FindCUDAToolkit and hip's package find Threads themselves, without QUIET;
# coming first, this search makes Threads::Threads (with
# THREADS_PREFER_PTHREAD_FLAG), and theirs reuse it instead of making their own
# and printing the checks.  The Android superproject skips it: Bionic's libc is
# the thread library.
option(XPUPEAK_ENABLE_CPU "Build native CPU backend (plain C++ / std::thread)" ON)

if(XPUPEAK_ENABLE_CPU)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads QUIET)
endif()

function(xpupeak_cpu_summary)
    if(XPUPEAK_ENABLE_CPU)
        message(STATUS "  CPU    : ENABLED  (portable: baseline + runtime ISA dispatch)")
    else()
        message(STATUS "  CPU    : disabled (XPUPEAK_ENABLE_CPU=OFF)")
    endif()
endfunction()
