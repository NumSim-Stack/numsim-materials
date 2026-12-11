# True in <out> if the compiler links with GNU gold under the project's flags (those of CMAKE_BUILD_TYPE too) and
# the -fuse-ld=/--ld-path= among the given link options, plain or SHELL:; cached per flag set.
function(_numsim_materials_links_with_gold out)
  set(_text "${CMAKE_CXX_FLAGS} ${CMAKE_MODULE_LINKER_FLAGS}")
  if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
    string(APPEND _text " ${CMAKE_CXX_FLAGS_${_config}} ${CMAKE_MODULE_LINKER_FLAGS_${_config}}")
  endif()
  separate_arguments(_flags UNIX_COMMAND "${_text}")
  foreach(_option IN LISTS ARGN)
    if(_option MATCHES "^SHELL:(.*)$")
      separate_arguments(_option UNIX_COMMAND "${CMAKE_MATCH_1}")
    endif()
    foreach(_flag IN LISTS _option)
      if(_flag MATCHES "^(-fuse-ld=|--ld-path=)")
        list(APPEND _flags "${_flag}")
      endif()
    endforeach()
  endforeach()
  string(MD5 _key "${CMAKE_CXX_COMPILER};${_flags}")
  if(NOT DEFINED NUMSIM_MATERIALS_GOLD_${_key})
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} ${_flags} -Wl,--version
                    OUTPUT_VARIABLE _version ERROR_VARIABLE _version RESULT_VARIABLE _result)
    set(_gold OFF)
    if(_version MATCHES "GNU gold")
      set(_gold ON)
    endif()
    set(NUMSIM_MATERIALS_GOLD_${_key} ${_gold} CACHE INTERNAL "the linker for these flags is GNU gold")
  endif()
  set(${out} ${NUMSIM_MATERIALS_GOLD_${_key}} PARENT_SCOPE)
endfunction()

# GCC's "unique" symbols are merged across the process whatever RTLD_LOCAL says: -fno-gnu-unique. On ELF the dynamic
# list binds all but type information locally (gold needs -Bsymbolic before it for that). Decided from cached
# checks only, since the caller may be in any directory scope; the remaining arguments are the target's link options.
function(_numsim_materials_keep_plugin_apart target)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-fno-gnu-unique NUMSIM_MATERIALS_HAVE_NO_GNU_UNIQUE)
    if(NUMSIM_MATERIALS_HAVE_NO_GNU_UNIQUE)
      target_compile_options(${target} PRIVATE -fno-gnu-unique)
    endif()
  endif()
  if(UNIX AND NOT APPLE AND NOT CYGWIN)
    set(_list "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/numsim-materials-plugin.dynlist")
    include(CheckLinkerFlag)
    check_linker_flag(CXX "LINKER:--dynamic-list=${_list}" NUMSIM_MATERIALS_HAVE_DYNAMIC_LIST)
    if(NUMSIM_MATERIALS_HAVE_DYNAMIC_LIST)
      _numsim_materials_links_with_gold(_gold ${ARGN})
      if(_gold)
        target_link_options(${target} PRIVATE "LINKER:-Bsymbolic")
      endif()
      target_link_options(${target} PRIVATE "LINKER:--dynamic-list=${_list}")
      set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${_list}")
    endif()
  endif()
endfunction()

# numsim_materials_add_plugin(<target> SOURCES <files...>
#     [LINK <targets...>] [DEFINITIONS <defs...>] [OPTIONS <compile options...>] [LINK_OPTIONS <link options...>])
# builds a plugin (MODULE library) from the sources that use NUMSIM_MATERIALS_PLUGIN. Options: docs/plugins.md.
function(numsim_materials_add_plugin target)
  cmake_parse_arguments(ARG "" "" "SOURCES;LINK;DEFINITIONS;OPTIONS;LINK_OPTIONS" ${ARGN})
  set(_sources ${ARG_SOURCES})
  if(NOT _sources)
    message(FATAL_ERROR "numsim_materials_add_plugin(${target}): give SOURCES")
  endif()

  add_library(${target} MODULE ${_sources})
  target_link_libraries(${target} PRIVATE numsim-materials::numsim-materials ${ARG_LINK})
  target_compile_definitions(${target} PRIVATE ${ARG_DEFINITIONS})
  target_compile_options(${target} PRIVATE ${ARG_OPTIONS})
  target_link_options(${target} PRIVATE ${ARG_LINK_OPTIONS})
  _numsim_materials_keep_plugin_apart(${target} ${ARG_LINK_OPTIONS})
  set_target_properties(${target} PROPERTIES
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
    POSITION_INDEPENDENT_CODE ON)
endfunction()

# numsim_materials_enable_plugins(<target>): an executable that loads plugins exports its symbols on ELF and Mach-O
# (-rdynamic), which libc++ needs to compare type information by address. A no-op on Windows.
function(numsim_materials_enable_plugins target)
  if(NOT WIN32)
    set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  endif()
endfunction()
