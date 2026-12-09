# numsim_materials_apply_compiler_options(<target>)
#
# Clang casts to a final class (the properties are) by comparing vtable addresses, which a plugin's copy never
# matches. Adds -fno-assume-unique-vtables and the definition NUMSIM_MATERIALS_NO_UNIQUE_VTABLES to <target>'s
# usage requirements when the compiler of the project that includes this file supports the flag. The decision is
# the consumer's: the build tree calls it for the library target (build interface only, so the installed target
# carries nothing), the package config calls it for the imported target. A program that never loads plugins can
# opt out with -DNUMSIM_MATERIALS_ASSUME_UNIQUE_VTABLES=ON; the stamp then records the assumption, and plugins
# built without it are refused.
option(NUMSIM_MATERIALS_ASSUME_UNIQUE_VTABLES "Do not add -fno-assume-unique-vtables for Clang (no plugins are loaded)" OFF)
function(numsim_materials_apply_compiler_options target)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR NUMSIM_MATERIALS_ASSUME_UNIQUE_VTABLES)
    return()
  endif()
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-fno-assume-unique-vtables NUMSIM_MATERIALS_HAVE_NO_UNIQUE_VTABLES)
  if(NOT NUMSIM_MATERIALS_HAVE_NO_UNIQUE_VTABLES)
    return()
  endif()
  get_target_property(_imported ${target} IMPORTED)
  set(_option "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-fno-assume-unique-vtables>")
  set(_definition "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:NUMSIM_MATERIALS_NO_UNIQUE_VTABLES=1>")
  if(NOT _imported)
    set(_option "$<BUILD_INTERFACE:${_option}>")
    set(_definition "$<BUILD_INTERFACE:${_definition}>")
  endif()
  set_property(TARGET ${target} APPEND PROPERTY INTERFACE_COMPILE_OPTIONS "${_option}")
  set_property(TARGET ${target} APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS "${_definition}")
endfunction()
