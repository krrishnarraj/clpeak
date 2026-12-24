add_library(peak_common STATIC
    peak.cpp
    calibration.cpp
    console_mute.cpp
    cpu_features.cpp
    device_text.cpp
    diagnostics.cpp
    dynlib.cpp
    hardware_link.cpp
    hardware_link_identity.cpp
    hardware_names.cpp
    host_cpu.cpp
    host_gpus.cpp
    host_memory.cpp
    host_resources.cpp
    kernel_constants.cpp
    path_scrub.cpp
    inventory.cpp
    logger.cpp
    logger_text.cpp
    measures.cpp
    model_key.cpp
    nvml.cpp
    options.cpp
    host_info.cpp
    json.cpp
    keep_awake.cpp
    run_checkpoint.cpp
    run_compare.cpp
    run_cancel.cpp
    run_document.cpp
    run_document_reader.cpp
    run_document_writer.cpp
    run_log.cpp
    run_host.cpp
    run_resume.cpp
    run_workers.cpp
    runtime_library.cpp
    screen_hold.cpp
    system_read.cpp
    text.cpp
    thermal.cpp
    units.cpp
    vocabulary.cpp
)
# A backend's own process is the desktop's alone: these are the systems
# XPUPEAK_WORKERS names (run_workers_internal.h), and a phone's build has the
# stubs in run_workers.cpp and none of the rest.
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin|Windows)$")
    target_sources(peak_common PRIVATE run_workers_wire.cpp run_workers_worker.cpp)
    if(WIN32)
        target_sources(peak_common PRIVATE run_workers_win.cpp)
    else()
        target_sources(peak_common PRIVATE run_workers_posix.cpp)
    endif()
endif()
# The headline catalog the measure engine reads (include/common/measures.h):
# the app's own app/assets/measures.json, embedded as bytes by a build step
# that depends on it, so editing the catalog rebuilds the binaries with no
# reconfigure, and --summary and the app's Summary show the same headlines.
set(XPUPEAK_MEASURES_JSON ${CMAKE_CURRENT_LIST_DIR}/../../app/assets/measures.json)
set(XPUPEAK_MEASURES_CPP ${CMAKE_CURRENT_BINARY_DIR}/measures_catalog.cpp)
add_custom_command(
    OUTPUT ${XPUPEAK_MEASURES_CPP}
    COMMAND ${CMAKE_COMMAND} -DIN=${XPUPEAK_MEASURES_JSON} -DOUT=${XPUPEAK_MEASURES_CPP}
            -P ${CMAKE_CURRENT_LIST_DIR}/cmake/embed_catalog.cmake
    DEPENDS ${XPUPEAK_MEASURES_JSON} ${CMAKE_CURRENT_LIST_DIR}/cmake/embed_catalog.cmake
    COMMENT "Embedding the headline catalog (app/assets/measures.json)"
    VERBATIM)
target_sources(peak_common PRIVATE ${XPUPEAK_MEASURES_CPP})
# dlopen lives in libdl on older glibc; ${CMAKE_DL_LIBS} is empty where it's in libc.
target_link_libraries(peak_common PUBLIC ${CMAKE_DL_LIBS})
# Core ML's compile cache has to be cleared by whichever backend fills it
# (include/common/coreml_cache.h); the Objective-C++ implementation is Apple
# only and the header is a no-op stub elsewhere.
if(APPLE)
    target_sources(peak_common PRIVATE coreml_cache.mm)
    set_source_files_properties(coreml_cache.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    find_library(COMMON_FOUNDATION_FRAMEWORK Foundation)
    target_link_libraries(peak_common PUBLIC ${COMMON_FOUNDATION_FRAMEWORK})
else()
    target_sources(peak_common PRIVATE coreml_cache_stub.cpp)
endif()
# The system and its conditions (include/common/host_info.h): the device
# tree's product names and the power sources through IOKit on macOS, which
# keep_awake below already links; the low-power mode and thermal state
# through Foundation on macOS and iOS; the chip's name through Metal on iOS.
if(APPLE)
    target_sources(peak_common PRIVATE host_info_apple.mm)
    set_source_files_properties(host_info_apple.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
        find_library(COMMON_METAL_FRAMEWORK Metal)
        target_link_libraries(peak_common PUBLIC ${COMMON_METAL_FRAMEWORK})
    endif()
endif()
# A run holds the machine out of idle sleep (include/common/keep_awake.h):
# Windows asks powrprof whether this is a Modern Standby machine; macOS takes
# an IOKit power assertion, which iOS does not offer (the app holds the screen
# there instead).  Linux reaches logind and the desktop through a libsystemd
# loaded at run time, so it links nothing.
if(WIN32)
    target_link_libraries(peak_common PUBLIC powrprof)
elseif(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    find_library(COMMON_IOKIT_FRAMEWORK IOKit)
    find_library(COMMON_COREFOUNDATION_FRAMEWORK CoreFoundation)
    target_link_libraries(peak_common PUBLIC
        ${COMMON_IOKIT_FRAMEWORK} ${COMMON_COREFOUNDATION_FRAMEWORK})
endif()
# A run pauses while the OS says the device is too hot (include/common/thermal.h):
# Android's AThermal is reached through a libandroid opened at run time, iOS's
# thermal state through Foundation, which APPLE already links.
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    target_sources(peak_common PRIVATE thermal_ios.mm)
    set_source_files_properties(thermal_ios.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()
# logger.cpp (base) + logger_text.cpp (shared text formatter, writes to an
# injectable std::ostream) live here.  A host that needs a non-text channel
# subclasses the base in its own tree, as the GUI bridge's LoggerFfi does
# (src/ffi/logger_ffi.cpp).
target_include_directories(peak_common PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/../../include
)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/warnings.cmake)
xpupeak_enable_warnings(peak_common)

# version.h is generated once, at configure time, by the top-level project's
# include of cmake/version.cmake (the root CMakeLists.txt and the Android and
# iOS superprojects each include it before adding this directory)
xpupeak_setup_version(peak_common)
# The configuration goes into every run document's `build` block
# (run_host.cpp): a debug build's host-side work (model generation,
# reference arithmetic) runs unoptimised, and a report from one should say so.
# In lower case: CMake takes a configuration in any, and Flutter's Gradle
# plugin can pass Gradle's own spelling ("debug").
target_compile_definitions(peak_common PRIVATE XPUPEAK_BUILD_CONFIG="$<LOWER_CASE:$<CONFIG>>")
