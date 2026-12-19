# Takes numsim-materials in by add_subdirectory and adds a plugin from this directory: the plugin must get the
# options that keep it apart from other binaries all the same.
cmake_minimum_required(VERSION 3.25)
project(numsim_materials_plugin_consumer LANGUAGES CXX)

set(NUMSIM_MATERIALS_BUILD_TESTS OFF)
set(NUMSIM_MATERIALS_BUILD_EXAMPLES OFF)
set(NUMSIM_MATERIALS_INSTALL OFF)
add_subdirectory(${NUMSIM_MATERIALS_SOURCE_DIR} numsim-materials)

numsim_materials_add_plugin(consumer_plugin SOURCES ${NUMSIM_MATERIALS_SOURCE_DIR}/tests/plugins/plugin_saint_venant_kirchhoff.cpp)
get_target_property(_compile consumer_plugin COMPILE_OPTIONS)
get_target_property(_link consumer_plugin LINK_OPTIONS)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT "-fno-gnu-unique" IN_LIST _compile)
  message(FATAL_ERROR "the plugin is built without -fno-gnu-unique: ${_compile}")
endif()
if(NOT _link MATCHES "LINKER:--dynamic-list=([^;]+)")
  message(FATAL_ERROR "the plugin is linked without the dynamic list: ${_link}")
endif()
if(NOT EXISTS "${CMAKE_MATCH_1}")
  message(FATAL_ERROR "the dynamic list ${CMAKE_MATCH_1} does not exist")
endif()

# -Bsymbolic exactly where the plugin is linked by GNU gold, chosen here by SHELL: or by the configuration's flags.
function(expect_symbolic target wanted)
  get_target_property(_link ${target} LINK_OPTIONS)
  set(_has OFF)
  if("LINKER:-Bsymbolic" IN_LIST _link)
    set(_has ON)
  endif()
  if(NOT _has STREQUAL wanted)
    message(FATAL_ERROR "${target}: -Bsymbolic is ${_has}, expected ${wanted}: ${_link}")
  endif()
endfunction()
if(DEFINED NUMSIM_TEST_GOLD)
  expect_symbolic(consumer_plugin ${NUMSIM_TEST_GOLD})
  numsim_materials_add_plugin(consumer_gold LINK_OPTIONS "SHELL:-fuse-ld=gold"
                              SOURCES ${NUMSIM_MATERIALS_SOURCE_DIR}/tests/plugins/plugin_saint_venant_kirchhoff.cpp)
  expect_symbolic(consumer_gold ON)
endif()

# A generated source goes to the binary directory of the calling project.
numsim_materials_add_plugin(consumer_generated HEADER numsim-materials/materials/neo_hooke.h
                            MATERIALS consumer_neo_hooke=numsim::materials::neo_hooke)
get_target_property(_sources consumer_generated SOURCES)
if(NOT _sources STREQUAL "${CMAKE_CURRENT_BINARY_DIR}/consumer_generated_plugin.cpp")
  message(FATAL_ERROR "the generated source is not where expected: ${_sources}")
endif()
if(DEFINED NUMSIM_TEST_MATERIALS)
  numsim_materials_add_plugin(consumer_refused HEADER numsim-materials/materials/neo_hooke.h
                              MATERIALS ${NUMSIM_TEST_MATERIALS})
endif()
