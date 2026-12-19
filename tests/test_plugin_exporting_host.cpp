// A host that exports its symbols (-rdynamic, which libc++ under ELF needs) and defines demo::law itself, with
// another required parameter than the plugin's demo::law. On ELF the plugin's material must still run its own copy.
#define NUMSIM_TEST_ODR 3
#include "numsim-materials/core/register_type.h"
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

void expect_own_copy(char const *plugin, std::string const &name) {
#if defined(__APPLE__)
  GTEST_SKIP() << "Mach-O coalesces the weak definitions of an exporting host and a plugin: class names must be "
                  "unique in the process there (docs/plugins.md)";
#endif
  numsim::materials::register_type_checked<demo::law<policy>>(nm::object_store<policy>::factory_type::instance(), "demo_host");
  EXPECT_EQ(creation_failure("demo_host", "value"), ""); // the host's own: requires "value"
  nm::plugin::load_plugin(plugin);
  EXPECT_EQ(creation_failure(name, "alpha"), "");        // the plugin's: requires "alpha"
  EXPECT_EQ(creation_failure("demo_host", "value"), "");
}

// Only the static-runtime plugins use it, and they are not built on every platform.
[[maybe_unused]] void expect_refused_for_its_runtime(char const *plugin) {
  try {
    nm::plugin::load_plugin(plugin);
    ADD_FAILURE() << "loaded";
  } catch (nm::plugin::abi_mismatch_error const &e) {
    EXPECT_NE(std::string{e.what()}.find("own copy of the C++ standard library"), std::string::npos) << e.what();
  }
}

TEST(PluginExportingHost, APluginKeepsItsOwnCopyOfAClassTheHostDefinesToo) {
  expect_own_copy(NUMSIM_TEST_PLUGIN_ODR_B, "demo_b");
}

// The host's std::cout is exported here, which a plugin that binds it locally must not take for its own.
#if defined(NUMSIM_TEST_PLUGIN_STATIC_RUNTIME)
TEST(PluginExportingHost, APluginWithAStandardLibraryOfItsOwnIsRefused) {
  expect_refused_for_its_runtime(NUMSIM_TEST_PLUGIN_STATIC_RUNTIME);
}
#endif

// GNU gold binds the symbols outside the dynamic list locally only with -Bsymbolic, which the plugin helper adds.
#if defined(NUMSIM_TEST_PLUGIN_ODR_B_GOLD)
TEST(PluginExportingHost, APluginLinkedByGoldKeepsItsOwnCopyToo) {
  expect_own_copy(NUMSIM_TEST_PLUGIN_ODR_B_GOLD, "demo_b_gold");
}
#endif

#if defined(NUMSIM_TEST_PLUGIN_STATIC_RUNTIME_GOLD)
TEST(PluginExportingHost, APluginLinkedByGoldWithAStandardLibraryOfItsOwnIsRefused) {
  expect_refused_for_its_runtime(NUMSIM_TEST_PLUGIN_STATIC_RUNTIME_GOLD);
}
#endif

} // namespace
