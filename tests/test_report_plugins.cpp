#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include <nlohmann/json.hpp>

#include "numsim-materials/report/report_plugins.h"

// Nothing registers the built-in materials here: load_plugins must, before the plugins' names are checked.
namespace {

namespace nm = numsim::materials;
namespace r = numsim::materials::report;
namespace fs = std::filesystem;
using policy = nm::material_policy_default;
using factory_type = nm::object_store<policy>::factory_type;
using json = nlohmann::json;

TEST(ReportPlugins, APluginOfferingABuiltInNameIsRefusedAndNothingOfItIsRegistered) {
  json const doc{{"plugins", json::array({NUMSIM_TEST_PLUGIN_CONFLICT})}};
  try {
    r::load_plugins<policy>(doc);
    FAIL() << "the plugin was loaded";
  } catch (nm::plugin::name_conflict_error const &e) {
    EXPECT_NE(std::string{e.what()}.find("built in"), std::string::npos) << e.what();
  }
  EXPECT_TRUE(factory_type::instance().contains("neo_hooke"));
  EXPECT_FALSE(factory_type::instance().contains("plugin_conflict_fresh"));
}

TEST(ReportPlugins, AFileListedUnderSeveralPathsIsOnePlugin) {
  fs::path const file{NUMSIM_TEST_PLUGIN_NEO_HOOKE};
  json doc{{"plugins", json::array({file.generic_string(), (file.parent_path() / "." / file.filename()).generic_string()})}};
#ifndef _WIN32
  auto const dir{fs::temp_directory_path() /
                 ("numsim_report_plugins_link_" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};
  ASSERT_TRUE(fs::create_directory(dir));
  auto const link{dir / "link"};
  fs::create_directory_symlink(file.parent_path(), link);
  doc["plugins"].push_back((link / file.filename()).generic_string());
#endif
  auto const records = r::load_plugins<policy>(doc);
  ASSERT_EQ(records.size(), 1u) << records.dump();
  EXPECT_EQ(fs::path{records[0]["file"].get<std::string>()}, fs::canonical(file));
  EXPECT_EQ(records[0]["materials"], json::array({"plugin_neo_hooke"}));
#ifndef _WIN32
  std::error_code cleanup_error;
  fs::remove_all(dir, cleanup_error);
  EXPECT_FALSE(cleanup_error) << cleanup_error.message();
#endif
}

} // namespace
