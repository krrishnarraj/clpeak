# The headers a kernel source includes by a quoted path, and those they include
# in turn, as absolute paths: what its compile command has to depend on, so that
# an edit to a header rebuilds every kernel that uses it.  They are read from the
# sources at configure time, and an edit to one of those configures again.
function(xpupeak_kernel_includes out source)
  set(_found "")
  set(_queue "${source}")
  while(_queue)
    list(POP_FRONT _queue _file)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_file}")
    get_filename_component(_dir "${_file}" DIRECTORY)
    file(STRINGS "${_file}" _includes REGEX "^#include \"")
    foreach(_include IN LISTS _includes)
      string(REGEX REPLACE "^#include \"([^\"]+)\".*" "\\1" _include "${_include}")
      get_filename_component(_header "${_include}" ABSOLUTE BASE_DIR "${_dir}")
      if(NOT _header IN_LIST _found)
        list(APPEND _found "${_header}")
        list(APPEND _queue "${_header}")
      endif()
    endforeach()
  endwhile()
  set(${out} "${_found}" PARENT_SCOPE)
endfunction()
