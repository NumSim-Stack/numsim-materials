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
# separate object that libc++ compares by address.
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
  set_target_properties(${target} PROPERTIES
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
    POSITION_INDEPENDENT_CODE ON)
endfunction()
