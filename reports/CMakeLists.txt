add_executable(scs_validation scs_validation.cpp)
target_link_libraries(scs_validation PRIVATE numsim-materials::numsim-materials)
numsim_target_warnings(scs_validation WERROR)

add_executable(material_report material_report.cpp)
target_link_libraries(material_report PRIVATE numsim-materials::numsim-materials)
numsim_materials_enable_plugins(material_report)

# Both reports run SCS sweeps. Unoptimized tmech expressions can exceed the report timeout.
# Keep explicit optimization flags and named build types intact.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
   AND NOT CMAKE_CXX_FLAGS MATCHES "(^| )-O[0-9sgz]*( |$)")
  target_compile_options(scs_validation PRIVATE -O1)
  target_compile_options(material_report PRIVATE -O1)
endif()

# material_report's exit codes (0 converged, 1 a step did not converge, 2 an input error) on tests/cli/*.json
if(NUMSIM_MATERIALS_BUILD_TESTS)
  set(_cli ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli)
  set(_cli_out ${CMAKE_CURRENT_BINARY_DIR}/cli_tests)
  function(material_report_exit_test name code args)
    add_test(NAME material_report_${name}
             COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:material_report> -DEXPECTED=${code} -DARGS=${args} ${ARGN}
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_exit.cmake)
    set_tests_properties(material_report_${name} PROPERTIES LABELS report TIMEOUT 120)
  endfunction()
  material_report_exit_test(usage 2 "" -DMATCH=usage)
  material_report_exit_test(converged 0 "${_cli}/elastic.json|${_cli_out}/converged")
  material_report_exit_test(unknown_material_parameter 2 "${_cli}/unknown_material_parameter.json|${_cli_out}/unknown_material_parameter"
                            "-DMATCH=unknown parameter 'colour'.*schema parameters.*material"
                            -DABSENT=${_cli_out}/unknown_material_parameter/resolved.json)
  material_report_exit_test(defaulted_parameters 0 "${_cli}/elastic.json|${_cli_out}/defaulted_parameters"
                            -DFILE=${_cli_out}/defaulted_parameters/resolved.json
                            [=[-DFILE_MATCH="elastic"[^"]*"strain_property"]=])
  material_report_exit_test(not_converged 1 "${_cli}/no_iterations.json|${_cli_out}/not_converged" "-DMATCH=did not converge")
  material_report_exit_test(unwritable_directory 2 "${_cli}/elastic.json|${_cli}/elastic.json/out")
  material_report_exit_test(bad_name 2 "${_cli}/bad_name.json|${_cli_out}/bad_name" "-DMATCH=no file name")
  material_report_exit_test(wrong_type 2 "${_cli}/string_scale.json|${_cli_out}/wrong_type" "-DMATCH=case 'u'.*scale")
  material_report_exit_test(broken_json 2 "${_cli}/broken.json|${_cli_out}/broken_json" "-DMATCH=broken.json")
  material_report_exit_test(missing_file 2 "${_cli}/missing.json|${_cli_out}/missing_file" "-DMATCH=cannot open")
  material_report_exit_test(numerical_failure 1 "${_cli}/numerical_failure.json|${_cli_out}/numerical_failure"
                            "-DMATCH='c'.*det F" -DEXISTS=${_cli_out}/numerical_failure/ok.csv
                            -DFILE=${_cli_out}/numerical_failure/c.csv "-DFILE_MATCH=\n1,1,1.5,0,0,nan,nan,")
  material_report_exit_test(unknown_key 2 "${_cli}/unknown_key.json|${_cli_out}/unknown_key" "-DMATCH=case 'u'.*stpes")
  material_report_exit_test(cases_object 2 "${_cli}/cases_object.json|${_cli_out}/cases_object" "-DMATCH=cases.*array")
  material_report_exit_test(derived_column 2 "${_cli}/derived_column.json|${_cli_out}/derived_column" "-DMATCH='p'"
                            -DABSENT=${_cli_out}/derived_column/resolved.json)
endif()

# Every docs/materials/<material>/report.json as a regression test (checks only, no figures).
if(NUMSIM_MATERIALS_BUILD_TESTS AND NOT NUMSIM_MATERIALS_REPORT_TESTS STREQUAL "OFF")
  if(NOT NUMSIM_MATERIALS_REPORT_TESTS MATCHES "^(AUTO|ON)$")
    message(FATAL_ERROR "numsim-materials: NUMSIM_MATERIALS_REPORT_TESTS must be AUTO, ON or OFF")
  endif()
  # ON: a missing module is a configure error, so CI cannot pass without the tests
  set(_missing_level WARNING)
  if(NUMSIM_MATERIALS_REPORT_TESTS STREQUAL "ON")
    set(_missing_level FATAL_ERROR)
  endif()

  find_package(Python3 COMPONENTS Interpreter)
  set(_numpy_missing 1)
  if(Python3_FOUND)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE _numpy_missing OUTPUT_QUIET ERROR_QUIET)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import matplotlib" RESULT_VARIABLE _matplotlib_missing
                    OUTPUT_QUIET ERROR_QUIET)
  endif()

  if(NOT Python3_FOUND)
    message(${_missing_level} "numsim-materials: no Python 3, the report tests are skipped")
  elseif(_numpy_missing)
    message(${_missing_level} "numsim-materials: numpy not found, the report tests are skipped")
  else()
    set(_report_python ${Python3_EXECUTABLE})
    set(_report_html ON)
    if(_matplotlib_missing)
      set(_report_html OFF)
      message(${_missing_level} "numsim-materials: matplotlib not found, the report figure tests are skipped")
    endif()
    add_test(NAME report_script COMMAND ${Python3_EXECUTABLE} -m unittest discover -q -s tests -t .
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME convert_uvwmaterial_card COMMAND ${Python3_EXECUTABLE} -m unittest discover -q -s tests -t .
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/tools)
    set(_report_tests report_script convert_uvwmaterial_card)
    add_test(NAME report_scs_validation
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scs_report.py
                     --tool $<TARGET_FILE:scs_validation> --check)
    list(APPEND _report_tests report_scs_validation)
    file(GLOB _reports CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/docs/materials/*/report.json)
    foreach(_report IN LISTS _reports)
      get_filename_component(_dir ${_report} DIRECTORY)
      get_filename_component(_name ${_dir} NAME)
      add_test(NAME report_${_name}
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/make_report.py
                       --tool $<TARGET_FILE:material_report> --check ${_dir})
      list(APPEND _report_tests report_${_name})
    endforeach()
    # no __pycache__ in the source tree
    set_tests_properties(${_report_tests} PROPERTIES LABELS report TIMEOUT 300
                         ENVIRONMENT PYTHONDONTWRITEBYTECODE=1)
  endif()

  if(Python3_FOUND)
    numsim_materials_add_plugin(report_plugin_history HEADER "${PROJECT_SOURCE_DIR}/tests/plugins/history_fixture/materials.h"
        MATERIALS history_relaxation=history_fixture::relaxation history_retry=history_fixture::retry
                  history_diagnostics=history_fixture::diagnostics
                  matlaw_NeoHooke=numsim::materials::generated::matlaw_NeoHooke)
    add_test(NAME report_history COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/history_cli.py
             $<TARGET_FILE:material_report> $<TARGET_FILE:report_plugin_history>)
    set_tests_properties(report_history PROPERTIES LABELS report TIMEOUT 120)
  endif()

  # neo_hooke loaded from a plugin: its report equals the built-in one's, and make_report.py renders it. A plugin
  # that offers a built-in name is refused.
  numsim_materials_add_plugin(report_plugin_neo_hooke HEADER plugin_neo_hooke_copy.h
                              MATERIALS plugin_neo_hooke=report_plugin_test::neo_hooke_copy)
  numsim_target_warnings(report_plugin_neo_hooke WERROR)
  add_test(NAME report_plugin
           COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:material_report> -DPLUGIN=$<TARGET_FILE:report_plugin_neo_hooke>
                   -DCONFLICT=$<TARGET_FILE:plugin_conflict> -DDOCS=${PROJECT_SOURCE_DIR}/docs/materials
                   -DWORK=${CMAKE_CURRENT_BINARY_DIR}/report_plugin "-DPYTHON=${_report_python}"
                   -DMAKE_REPORT=${CMAKE_CURRENT_SOURCE_DIR}/make_report.py -DHTML=${_report_html}
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/plugin_report_test.cmake)
  set_tests_properties(report_plugin PROPERTIES LABELS report TIMEOUT 300 ENVIRONMENT PYTHONDONTWRITEBYTECODE=1)
endif()

