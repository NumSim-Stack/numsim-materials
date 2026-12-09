# GCC makes the static locals of inline functions "unique" symbols, which the dynamic loader merges across every
# library of the process whatever RTLD_LOCAL says. Two plugins that define one class name would share them.
include(CheckCXXCompilerFlag)
include(CheckCXXSymbolExists)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  check_cxx_compiler_flag(-fno-gnu-unique NUMSIM_MATERIALS_HAVE_NO_GNU_UNIQUE)
endif()
# A host that exports its symbols (-rdynamic) would otherwise override same-named functions, vtables and statics
# of a plugin with its own: an ELF plugin binds to its own definitions. libstdc++ compares type information by
# name, so it needs no shared one; libc++ compares addresses and needs the host's (not on Mach-O and Windows,
# where binding works differently).
set(NUMSIM_MATERIALS_PLUGIN_BIND_LOCALLY OFF)
if(UNIX AND NOT APPLE AND NOT CYGWIN)
  check_cxx_symbol_exists(_LIBCPP_VERSION version NUMSIM_MATERIALS_USES_LIBCXX)
  if(NOT NUMSIM_MATERIALS_USES_LIBCXX)
    set(NUMSIM_MATERIALS_PLUGIN_BIND_LOCALLY ON)
  endif()
endif()

# numsim_materials_add_plugin(<target>
#     [SOURCES <files...>]
#     [HEADER <file> MATERIALS <name=Template...> [TRAITS <type>]]
#     [LINK <targets...>] [DEFINITIONS <defs...>] [OPTIONS <compile options...>])
#
# Builds <target> as a loadable material plugin (a MODULE library) that numsim::materials::plugin::load_plugin()
# can load. SOURCES holds hand-written translation units that use NUMSIM_MATERIALS_PLUGIN. HEADER with
# MATERIALS generates that translation unit (HEADER is a file or an include path): each "name=ns::material" registers ns::material<TRAITS>, a class
# template over the traits policy (default numsim::materials::material_policy_default), under "name".
# The plugin is built with default symbol visibility: the types a plugin and its host both use (properties,
# materials, exceptions, std::any contents) must have one identity, and a hidden type's type information is a
# separate object that libc++ compares by address. On GCC it gets -fno-gnu-unique, and on ELF with libstdc++
# -Bsymbolic: a plugin's own classes then stay its own, whichever other plugin or exporting host defines the same
# name. Where those are unavailable a plugin's classes need process-unique names (docs/plugins.md).
function(numsim_materials_add_plugin target)
  cmake_parse_arguments(ARG "" "HEADER;TRAITS" "SOURCES;MATERIALS;LINK;DEFINITIONS;OPTIONS" ${ARGN})
  set(_sources ${ARG_SOURCES})
  if(ARG_HEADER OR ARG_MATERIALS)
    if(NOT ARG_HEADER OR NOT ARG_MATERIALS)
      message(FATAL_ERROR "numsim_materials_add_plugin(${target}): HEADER and MATERIALS go together")
    endif()
    if(NOT ARG_TRAITS)
      set(ARG_TRAITS numsim::materials::material_policy_default)
    endif()
    # a file of this project, else a name on the include path
    get_filename_component(_header "${ARG_HEADER}" ABSOLUTE)
    if(NOT EXISTS "${_header}")
      set(_header "${ARG_HEADER}")
    endif()
    set(_body "")
    foreach(_item IN LISTS ARG_MATERIALS)
      if(NOT _item MATCHES "^([^=]+)=(.+)$")
        message(FATAL_ERROR "numsim_materials_add_plugin(${target}): '${_item}' is not name=Template")
      endif()
      set(_name "${CMAKE_MATCH_1}")
      set(_template "${CMAKE_MATCH_2}")
      if(NOT _name MATCHES "^[A-Za-z_][A-Za-z0-9_]*$" OR NOT _template MATCHES "^[A-Za-z_][A-Za-z0-9_:]*$")
        message(FATAL_ERROR "numsim_materials_add_plugin(${target}): '${_item}': the name must be an identifier "
                            "and the template a (qualified) C++ name")
      endif()
      string(APPEND _body "  reg.add<${_template}<${ARG_TRAITS}>>(\"${_name}\");\n")
    endforeach()
    set(_generated "${CMAKE_CURRENT_BINARY_DIR}/${target}_plugin.cpp")
    file(GENERATE OUTPUT "${_generated}" CONTENT
"#include \"${_header}\"\n#include \"numsim-materials/plugin/plugin.h\"\n\nNUMSIM_MATERIALS_PLUGIN(${ARG_TRAITS}, reg) {\n${_body}}\n")
    list(APPEND _sources "${_generated}")
  endif()
  if(NOT _sources)
    message(FATAL_ERROR "numsim_materials_add_plugin(${target}): give SOURCES or HEADER and MATERIALS")
  endif()

  add_library(${target} MODULE ${_sources})
  target_link_libraries(${target} PRIVATE numsim-materials::numsim-materials ${ARG_LINK})
  target_compile_definitions(${target} PRIVATE ${ARG_DEFINITIONS})
  target_compile_options(${target} PRIVATE ${ARG_OPTIONS})
  if(NUMSIM_MATERIALS_PLUGIN_BIND_LOCALLY)
    target_link_options(${target} PRIVATE LINKER:-Bsymbolic)
  endif()
  if(NUMSIM_MATERIALS_HAVE_NO_GNU_UNIQUE)
    target_compile_options(${target} PRIVATE -fno-gnu-unique)
  endif()
  set_target_properties(${target} PROPERTIES
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
    POSITION_INDEPENDENT_CODE ON)
endfunction()

# numsim_materials_enable_plugins(<target>)
#
# Prepares an executable that loads plugins: it exports its symbols on ELF and Mach-O (-rdynamic), which libc++
# needs to compare type information by address. A no-op on Windows.
function(numsim_materials_enable_plugins target)
  if(NOT WIN32)
    set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  endif()
endfunction()
