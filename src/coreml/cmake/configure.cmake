# The Core ML backend's part of the top-level configure (see
# src/common/cmake/backends.cmake): its option and its configure-summary line.
# Its framework search stays in ../CMakeLists.txt, which the iOS superproject
# builds too; the line asks whether that made peak_coreml.
option(XPUPEAK_ENABLE_COREML "Build Core ML backend (Apple Neural Engine / GPU / CPU through Core ML; Apple only)" ON)

function(xpupeak_coreml_summary)
    if(XPUPEAK_ENABLE_COREML AND TARGET peak_coreml)
        message(STATUS "  CoreML : ENABLED  (Neural Engine / GPU / CPU compute devices)")
    elseif(XPUPEAK_ENABLE_COREML AND APPLE)
        message(STATUS "  CoreML : disabled (CoreML framework not found)")
    elseif(XPUPEAK_ENABLE_COREML)
        message(STATUS "  CoreML : disabled (non-Apple host)")
    else()
        message(STATUS "  CoreML : disabled (XPUPEAK_ENABLE_COREML=OFF)")
    endif()
endfunction()
