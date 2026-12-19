// The registrar a plugin offers its materials to, and the entry-point body that runs the plugin's code against it,
// in this process.
#include "numsim-materials/core/register_type.h"
#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "numsim-materials/materials/neo_hooke.h"
#include "numsim-materials/materials/saint_venant_kirchhoff.h"
#include "numsim-materials/plugin/registrar.h"

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;
using registrar = nm::plugin::registrar<policy>;
using factory_type = registrar::factory_type;

TEST(PluginRegistrar, CheckedRegistrationRejectsAnotherType) {
  factory_type factory;
  nm::register_type_checked<nm::neo_hooke<policy>>(factory, "checked");
  EXPECT_NO_THROW(nm::register_type_checked<nm::neo_hooke<policy>>(factory, "checked"));
  try {
    nm::register_type_checked<nm::saint_venant_kirchhoff<policy>>(factory, "checked");
    FAIL() << "accepted a conflicting type";
  } catch (std::logic_error const& error) {
    EXPECT_NE(std::string(error.what()).find("checked"), std::string::npos);
  }
  EXPECT_EQ(factory.size(), 1u);
}

TEST(PluginRegistrar, AMaterialNeedsAName) {
  registrar offered;
  EXPECT_THROW(offered.add<nm::neo_hooke<policy>>(""), std::invalid_argument);
}

TEST(PluginRegistrar, ANameTakenInTheFactoryIsAConflict) {
  auto &factory{factory_type::instance()};
  numsim::materials::register_type_checked<nm::neo_hooke<policy>>(factory, "registrar_taken");
  registrar offered;
  offered.add<nm::saint_venant_kirchhoff<policy>>("registrar_fresh").add<nm::neo_hooke<policy>>("registrar_taken");
  EXPECT_EQ(offered.conflict(factory), "registrar_taken");
}

TEST(PluginRegistrar, ANameOfferedTwiceIsAConflict) {
  registrar offered;
  offered.add<nm::neo_hooke<policy>>("registrar_twice").add<nm::saint_venant_kirchhoff<policy>>("registrar_twice");
  EXPECT_EQ(offered.conflict(factory_type::instance()), "registrar_twice");
}

TEST(PluginRegistrar, CommitRegistersEveryName) {
  auto &factory{factory_type::instance()};
  auto const before{factory.size()};
  registrar offered;
  offered.add<nm::neo_hooke<policy>>("registrar_a").add<nm::saint_venant_kirchhoff<policy>>("registrar_b");
  EXPECT_EQ(offered.conflict(factory), "");
  EXPECT_EQ(offered.names(), (std::vector<std::string>{"registrar_a", "registrar_b"}));
  offered.commit(factory);
  EXPECT_TRUE(factory.contains("registrar_a"));
  EXPECT_TRUE(factory.contains("registrar_b"));
  EXPECT_EQ(factory.size(), before + 2);
}

TEST(PluginRegistrar, TheEntryPointBodyReportsSuccess) {
  registrar offered;
  EXPECT_EQ(nm::plugin::run_registration<policy>(&offered, [](registrar &r) { r.add<nm::neo_hooke<policy>>("n"); }), 0);
  EXPECT_EQ(offered.names(), std::vector<std::string>{"n"});
  EXPECT_EQ(offered.failure(), "");
}

TEST(PluginRegistrar, TheEntryPointBodyTurnsAnExceptionIntoAFailure) {
  registrar offered;
  EXPECT_NE(nm::plugin::run_registration<policy>(&offered, [](registrar &) { throw std::runtime_error{"broken"}; }), 0);
  EXPECT_EQ(offered.failure(), "broken");
  registrar other;
  EXPECT_NE(nm::plugin::run_registration<policy>(&other, [](registrar &) { throw 42; }), 0);
  EXPECT_EQ(other.failure(), "unknown exception");
}

} // namespace
