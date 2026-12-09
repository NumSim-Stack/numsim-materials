// Built under clang with the assumption of unique vtables that the library target switches off: the host casts a
// plugin's final-class objects by vtable address and cannot. The load-time probe must refuse the plugin.
#include <gtest/gtest.h>

#include "numsim-materials/default_materials.h"
#include "numsim-materials/plugin/plugin_loader.h"

namespace {

namespace nm = numsim::materials;

TEST(PluginProbe, AHostThatAssumesUniqueVtablesRefusesAPlugin) {
  try {
    nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
    FAIL() << "the plugin was loaded";
  } catch (nm::plugin::error const &e) {
    EXPECT_EQ(e.kind(), nm::plugin::error_kind::abi_mismatch);
    EXPECT_NE(std::string{e.what()}.find("do not share type information"), std::string::npos) << e.what();
    EXPECT_FALSE(nm::material_factory<nm::material_policy_default>::instance().contains("plugin_neo_hooke"));
  }
}

TEST(PluginProbe, ThePluginWithPrivateTypeInformationIsRefusedToo) {
  EXPECT_THROW(nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_HIDDEN), nm::plugin::error);
}

} // namespace
