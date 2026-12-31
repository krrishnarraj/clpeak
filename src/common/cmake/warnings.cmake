# xpupeak_enable_warnings(<target>)
#
# The one warning set every first-party target builds with: -Wall -Wextra
# -Wno-unused-parameter on GCC and Clang, the same through the /clang:
# passthrough on clang-cl (which aliases -Wall to MSVC's /Wall, close to
# -Weverything), and nothing extra under MSVC proper.  The flags reach C, C++
# and Objective-C++ sources only, never CUDA, HIP or a custom command, so no
# device compilation sees them.  No -Werror: SDK and third-party headers are
# included as SYSTEM so their warnings stay out.  -Wmissing-field-initializers
# is off: the test descriptions (TestInfo and its kin) are aggregates whose
# trailing members are optional by design, left out at about ninety sites.
include_guard(GLOBAL)

function(xpupeak_enable_warnings target)
    set(_langs "$<COMPILE_LANGUAGE:C,CXX,OBJC,OBJCXX>")
    if(MSVC)
        if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            target_compile_options(${target} PRIVATE
                "$<${_langs}:/clang:-Wall;/clang:-Wextra;/clang:-Wno-unused-parameter;/clang:-Wno-missing-field-initializers>")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU|IntelLLVM")
        target_compile_options(${target} PRIVATE
            "$<${_langs}:-Wall;-Wextra;-Wno-unused-parameter;-Wno-missing-field-initializers>")
    endif()
endfunction()
