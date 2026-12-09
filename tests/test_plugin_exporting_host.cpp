// A host that exports its symbols (-rdynamic, which libc++ under ELF needs) and defines demo::law itself, with
// another required parameter than the plugin's demo::law. The plugin's material must still run its own copy.
#define NUMSIM_TEST_ODR 3
#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include "numsim-materials/default_materials.h"
#include "numsim-materials/io/json_material_factory.h"
#include "numsim-materials/plugin/plugin_loader.h"
#include "plugins/odr_law.h"

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;

std::string creation_failure(std::string const &type, std::string const &parameter) {
  nm::material_context<policy> ctx;
  try {
    nm::create_from_json(ctx, nlohmann::json{{"name", "m"}, {"type", type}, {parameter, 2.0}});
    ctx.finalize();
  } catch (std::exception const &e) {
    return e.what();
  }
  return {};
}

TEST(PluginExportingHost, APluginKeepsItsOwnCopyOfAClassTheHostDefinesToo) {
  nm::object_store<policy>::factory_type::instance().register_type<demo::law<policy>>("demo_host");
  EXPECT_EQ(creation_failure("demo_host", "value"), ""); // the host's own: requires "value"
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_ODR_B);
  EXPECT_EQ(creation_failure("demo_b", "alpha"), "");    // the plugin's: requires "alpha"
  EXPECT_EQ(creation_failure("demo_host", "value"), "");
}

} // namespace
