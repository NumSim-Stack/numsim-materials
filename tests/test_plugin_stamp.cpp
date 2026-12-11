// check_stamp against stamps that are tampered with in one field each, in this process.
#include <gtest/gtest.h>

#include <array>
#include <string>

#include "numsim-materials/default_materials.h"
#include "numsim-materials/plugin/stamp_check.h"

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;

/// A copy of the host's stamp with a table of its own, to change.
struct their_stamp {
  std::array<nm::plugin::layout_entry, nm::plugin::layout_entry_count> table;
  nm::plugin::stamp value;

  explicit their_stamp(nm::plugin::stamp const &ours) : value{ours} {
    std::copy_n(ours.layout, ours.layout_count, table.begin());
    value.layout = table.data();
  }
  their_stamp(their_stamp const &) = delete;
};

struct stamp_check_result {
  bool refused{false};
  bool mismatch{false}; ///< refused with abi_mismatch_error
  std::string message;
};

stamp_check_result check(nm::plugin::stamp const *theirs, nm::plugin::stamp const &ours) {
  try {
    nm::plugin::detail::check_stamp(theirs, ours, "plugin.so");
  } catch (nm::plugin::error const &e) {
    return {true, dynamic_cast<nm::plugin::abi_mismatch_error const *>(&e) != nullptr, e.what()};
  }
  return {};
}

class PluginStamp : public ::testing::Test {
protected:
  nm::plugin::stamp_storage<policy> const storage;
  nm::plugin::stamp const &ours{storage.value};
  their_stamp theirs{ours};

  void expect_refused(std::string const &needle) {
    auto const r{check(&theirs.value, ours)};
    ASSERT_TRUE(r.refused);
    EXPECT_TRUE(r.mismatch);
    EXPECT_NE(r.message.find(needle), std::string::npos) << r.message;
  }
};

TEST_F(PluginStamp, AnIdenticalStampIsAccepted) { EXPECT_FALSE(check(&theirs.value, ours).refused); }

TEST_F(PluginStamp, ANullStampIsNotAPlugin) {
  EXPECT_THROW(nm::plugin::detail::check_stamp(nullptr, ours, "plugin.so"), nm::plugin::not_a_plugin_error);
}

TEST_F(PluginStamp, AnotherAbiVersionIsReportedBeforeAnythingElse) {
  theirs.value.abi_version += 1;
  theirs.value.struct_size += 8; // would be refused too, but the version comes first
  theirs.value.build = nullptr;
  expect_refused("ABI version");
}

TEST_F(PluginStamp, AnotherStructSizeIsRefused) {
  theirs.value.struct_size += 8;
  expect_refused("another size");
}

TEST_F(PluginStamp, AnotherInterfaceVersionIsRefused) {
  theirs.value.interface_version += 1;
  expect_refused("interface version");
}

TEST_F(PluginStamp, AnotherBuildIsRefusedAndBothAreNamed) {
  theirs.value.build = "another-compiler";
  expect_refused("another-compiler");
  expect_refused(ours.build);
}

TEST_F(PluginStamp, AStaticRuntimeIsRefusedEvenWhenBothSidesHaveIt) {
  nm::plugin::stamp mine{ours};
  mine.build = "msvc-v14x msvc-stl crt-static";
  theirs.value.build = mine.build;
  auto const r{check(&theirs.value, mine)};
  ASSERT_TRUE(r.refused);
  EXPECT_TRUE(r.mismatch);
  EXPECT_NE(r.message.find("static C runtime"), std::string::npos) << r.message;
}

TEST_F(PluginStamp, AStaticRuntimeOfOnlyTheHostIsRefused) {
  nm::plugin::stamp mine{ours};
  mine.build = "msvc-v14x msvc-stl crt-static";
  auto const r{check(&theirs.value, mine)};
  ASSERT_TRUE(r.refused);
  EXPECT_NE(r.message.find("static C runtime"), std::string::npos) << r.message;
}

TEST_F(PluginStamp, AnotherLibraryVersionIsRefusedAndBothAreNamed) {
  theirs.value.versions = "numsim-materials 0.0.1, numsim-core 0.0.2, tmech 0.0.3";
  expect_refused("numsim-core 0.0.2");
  expect_refused(ours.versions);
}

TEST_F(PluginStamp, AnotherTraitsPolicyIsRefused) {
  theirs.value.traits = "another_policy";
  expect_refused("traits policy 'another_policy'");
}

TEST_F(PluginStamp, ASizeThatDiffersIsNamedByTheTypeAndOnlyThatType) {
  theirs.table[3].size += 32;
  expect_refused(std::string{ours.layout[3].name} + " is ");
  auto const r{check(&theirs.value, ours)};
  EXPECT_EQ(r.message.find(ours.layout[2].name), std::string::npos) << r.message;
}

TEST_F(PluginStamp, AnAlignmentThatDiffersAloneIsRefused) {
  theirs.table[2].align *= 2;
  expect_refused(std::string{ours.layout[2].name} + " is ");
}

TEST_F(PluginStamp, ADifferentEntryNameIsRefused) {
  theirs.table[1].name = "a different type";
  expect_refused("entry 1 is 'a different type'");
}

TEST_F(PluginStamp, AnotherNumberOfEntriesIsRefused) {
  theirs.value.layout_count -= 1;
  expect_refused("layout entries");
}

TEST_F(PluginStamp, AMissingTableIsRefused) {
  theirs.value.layout = nullptr;
  expect_refused("layout entries");
}

TEST(PluginStampContent, NamesTheTmechVersionOfTheCompiledHeaders) {
  nm::plugin::stamp_storage<policy> const storage;
  auto const expected{std::to_string(TMECH_VERSION_MAJOR) + "." + std::to_string(TMECH_VERSION_MINOR) + "." +
                      std::to_string(TMECH_VERSION_PATCH)};
  EXPECT_NE(std::string{storage.value.versions}.find("tmech " + expected), std::string::npos) << storage.value.versions;
}

TEST(PluginStampContent, ListsTheRegistrarAndTheProbeInTheLayout) {
  auto const layout{nm::plugin::layout_of<policy>()};
  EXPECT_EQ(layout.size(), nm::plugin::layout_entry_count);
  bool registrar{false}, probe{false};
  for (auto const &e : layout) {
    registrar |= std::string{e.name} == "registrar" && e.size == sizeof(nm::plugin::registrar<policy>);
    probe |= std::string{e.name} == "probe_data" && e.size == sizeof(nm::plugin::probe_data<policy>);
    EXPECT_GT(e.size, 0u) << e.name; // every entry is filled
  }
  EXPECT_TRUE(registrar);
  EXPECT_TRUE(probe);
}

} // namespace
