# cmake -DTOOL=<material_report> -DPLUGIN=<plugin of plugin_neo_hooke> -DCONFLICT=<plugin offering "neo_hooke">
#       -DDOCS=<docs/materials> -DWORK=<directory> [-DPYTHON=<python> -DMAKE_REPORT=<make_report.py> -DHTML=ON|OFF]
#       -P plugin_report_test.cmake
# The neo_hooke report run on the law loaded from PLUGIN must write the same CSV files as on the built-in law; a
# report listing CONFLICT is refused.

function(fail)
  message(FATAL_ERROR "report_plugin: " ${ARGN})
endfunction()

function(run_tool report out)
  execute_process(COMMAND "${TOOL}" "${report}" "${out}" RESULT_VARIABLE code)
  if(NOT code EQUAL 0)
    fail("material_report ${report} exited with ${code}")
  endif()
endfunction()

function(write_report file plugin type)
  get_filename_component(dir "${file}" DIRECTORY)
  file(RELATIVE_PATH base_report "${dir}" "${DOCS}/neo_hooke/report.json")
  file(WRITE "${file}" "{
  \"title\": \"neo_hooke as a plugin\",
  \"include\": [\"${base_report}\"],
  \"plugins\": [\"${plugin}\"],
  \"model\": {\"materials\": [
    {\"type\": \"${type}\", \"name\": \"nh\", \"deformation_gradient_source\": \"F\",
     \"kinematics_source\": \"kinematics\", \"K\": \"$K\", \"G\": \"$G\"}]}
}
")
endfunction()

file(REMOVE_RECURSE "${WORK}")
set(folder "${WORK}/neo_hooke_plugin")
file(MAKE_DIRECTORY "${folder}")
# relative to the document, as a report next to its plugin would name it
file(RELATIVE_PATH plugin "${folder}" "${PLUGIN}")
write_report("${folder}/report.json" "${plugin}" plugin_neo_hooke)

run_tool("${DOCS}/neo_hooke/report.json" "${WORK}/built_in")
run_tool("${folder}/report.json" "${WORK}/plugin")

file(READ "${WORK}/plugin/resolved.json" resolved)
string(JSON type GET "${resolved}" model materials 2 type)
string(JSON registered GET "${resolved}" plugins 0 materials 0)
if(NOT type STREQUAL "plugin_neo_hooke" OR NOT registered STREQUAL "plugin_neo_hooke")
  fail("the report did not run the plugin's law (type '${type}', registered '${registered}')")
endif()

file(GLOB expected RELATIVE "${WORK}/built_in" "${WORK}/built_in/*.csv")
file(GLOB written RELATIVE "${WORK}/plugin" "${WORK}/plugin/*.csv")
if(NOT expected OR NOT expected STREQUAL written)
  fail("the CSV files differ: built in '${expected}', plugin '${written}'")
endif()
# The same code in both binaries gives the same bytes; should a platform ever round differently, compare numbers.
foreach(csv IN LISTS expected)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${WORK}/built_in/${csv}" "${WORK}/plugin/${csv}"
                  RESULT_VARIABLE differs)
  if(differs)
    fail("${csv} differs between the built-in law and the plugin")
  endif()
endforeach()

# "neo_hooke" is built in: the plugin offering it is refused before any case runs
write_report("${WORK}/conflict.json" "${CONFLICT}" neo_hooke)
execute_process(COMMAND "${TOOL}" "${WORK}/conflict.json" "${WORK}/conflict" RESULT_VARIABLE code ERROR_VARIABLE err)
if(NOT code EQUAL 2 OR NOT err MATCHES "'neo_hooke' is already registered: registered in the program \\(built in\\)")
  fail("a plugin offering a built-in name was not refused (exit ${code}): ${err}")
endif()

if(PYTHON)
  set(mode --check)
  if(HTML)
    set(mode --out "${WORK}/html")
  endif()
  execute_process(COMMAND "${PYTHON}" "${MAKE_REPORT}" --tool "${TOOL}" ${mode} "${folder}" RESULT_VARIABLE code)
  if(NOT code EQUAL 0)
    fail("make_report.py ${mode} exited with ${code}")
  endif()
  if(HTML)
    file(READ "${WORK}/html/neo_hooke_plugin.html" page)
    get_filename_component(name "${PLUGIN}" NAME)
    string(FIND "${page}" "<h2>Plugins</h2>" section)
    string(FIND "${page}" "${name}" named)
    if(section EQUAL -1 OR named EQUAL -1)
      fail("the HTML report does not name the plugin ${name}")
    endif()
  endif()
endif()
