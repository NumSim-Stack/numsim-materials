#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <string>

#include <nlohmann/json.hpp>

#include "numsim-materials/default_materials.h"
#include "numsim-materials/driver/deformation_gradient_driver.h"
#include "numsim-materials/driver/external_state_source.h"
#include "numsim-materials/io/json_material_factory.h"
#include "numsim-materials/materials/deformation_gradient_kinematics.h"
#include "numsim-materials/plugin/plugin_loader.h"

namespace {

namespace nm = numsim::materials;
namespace fs = std::filesystem;
using policy = nm::material_policy_default;
using factory_type = nm::object_store<policy>::factory_type;
using ctx_type = nm::material_context<policy>;
using driver = nm::deformation_gradient_driver<policy>;
using tensor2 = driver::tensor2;
using nm::plugin::error_kind;

const bool registered_{(nm::register_default_materials<policy>(), true)};

constexpr double K{166.67};
constexpr double G{76.92};

/// P and dP/dF of a model of the given factory type under one deformation gradient, as bits.
struct response {
  std::array<double, 9> stress;
  std::array<double, 81> tangent;
  bool operator==(response const &) const = default;
};

response evaluate(std::string const &type, double stretch = 1.2) {
  ctx_type ctx;
  policy::ParameterHandler p;
  p.insert<std::string>("name", "F");
  ctx.create<nm::external_deformation_gradient_source<policy>>(p);
  p.clear();
  p.insert<std::string>("name", "kinematics");
  p.insert<std::string>("deformation_gradient_source", "F");
  ctx.create<nm::deformation_gradient_kinematics<policy>>(p);
  nlohmann::json model{{"name", "model"}, {"type", type}, {"deformation_gradient_source", "F"}, {"K", K}, {"G", G}};
  if (type.find("saint_venant") == std::string::npos) // the one model that needs no kinematics node
    model["kinematics_source"] = "kinematics";
  nm::create_from_json(ctx, model);
  ctx.finalize();

  policy::ParameterHandler para;
  para.insert<std::string>("deformation_gradient_source", "F");
  para.insert<std::string>("stress_source", "model");
  driver d(ctx, para);
  tensor2 F{tmech::eye<double, 3, 2>()};
  F(0, 0) = stretch;
  F(0, 1) = 0.3;
  F(1, 1) = 0.9;
  auto const res{d.step(F, tensor2{}, nm::deformation_control<double>::deformation(), 0, 1)};
  response out{};
  for (std::size_t i{0}; i < 9; ++i)
    out.stress[i] = res.stress(i / 3, i % 3);
  for (std::size_t i{0}; i < 81; ++i)
    out.tangent[i] = res.tangent(i / 27, i / 9 % 3, i / 3 % 3, i % 3);
  return out;
}


template <typename Fn> error_kind kind_of(Fn &&fn) {
  try {
    fn();
  } catch (nm::plugin::error const &e) {
    return e.kind();
  }
  ADD_FAILURE() << "no plugin::error thrown";
  return error_kind::load_failed;
}

template <typename Fn> std::string message_of(Fn &&fn) {
  try {
    fn();
  } catch (nm::plugin::error const &e) {
    return e.what();
  }
  return {};
}

TEST(PluginLoader, MaterialFromAPluginMatchesTheBuiltInOneBitForBit) {
  auto const plugin{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE)};
  EXPECT_EQ(plugin.materials(), std::vector<std::string>{"plugin_neo_hooke"});
  EXPECT_TRUE(factory_type::instance().contains("plugin_neo_hooke"));
  EXPECT_TRUE(evaluate("plugin_neo_hooke") == evaluate("neo_hooke"));
  EXPECT_NE(evaluate("plugin_neo_hooke").stress[0], 0.0);
}

TEST(PluginLoader, TwoPluginsAreIndependent) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  auto const second{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_SAINT_VENANT_KIRCHHOFF)};
  EXPECT_EQ(second.materials(), std::vector<std::string>{"plugin_saint_venant_kirchhoff"});
  EXPECT_TRUE(evaluate("plugin_neo_hooke") == evaluate("neo_hooke"));
  EXPECT_TRUE(evaluate("plugin_saint_venant_kirchhoff") == evaluate("saint_venant_kirchhoff"));
  EXPECT_FALSE(evaluate("plugin_neo_hooke") == evaluate("plugin_saint_venant_kirchhoff"));
}

TEST(PluginLoader, LoadingThePluginAgainChangesNothing) {
  auto const first{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE)};
  auto const size{factory_type::instance().size()};
  auto const again{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE)};
  EXPECT_EQ(factory_type::instance().size(), size);
  EXPECT_EQ(again.path(), first.path());
  EXPECT_EQ(again.materials(), first.materials());
  // another spelling of the same file
  auto const file{fs::path{NUMSIM_TEST_PLUGIN_NEO_HOOKE}};
  auto const spelled{nm::plugin::load_plugin(file.parent_path() / "." / file.filename())};
  EXPECT_EQ(spelled.path(), first.path());
  EXPECT_EQ(factory_type::instance().size(), size);
}

TEST(PluginLoader, MissingFileIsReported) {
  auto const file{(fs::path{NUMSIM_TEST_TEMP_DIR} / "there_is_no_such_plugin.so").string()};
  auto const run{[&] { nm::plugin::load_plugin(file); }};
  EXPECT_EQ(kind_of(run), error_kind::file_not_found);
  EXPECT_NE(message_of(run).find("there_is_no_such_plugin"), std::string::npos);
}

TEST(PluginLoader, AFileThatIsNoLibraryIsRefusedBySystem) {
  auto const file{fs::path{NUMSIM_TEST_TEMP_DIR} / "plugin_loader_text_file.so"};
  std::ofstream{file} << "this is not a shared library\n";
  EXPECT_EQ(kind_of([&] { nm::plugin::load_plugin(file); }), error_kind::load_failed);
  fs::remove(file);
}

TEST(PluginLoader, ALibraryWithoutEntryPointsIsNotAPlugin) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NOT_A_PLUGIN); }};
  EXPECT_EQ(kind_of(run), error_kind::not_a_plugin);
  EXPECT_NE(message_of(run).find("NUMSIM_MATERIALS_PLUGIN"), std::string::npos);
}

TEST(PluginLoader, AnotherAbiVersionIsRefusedBeforeAnythingElseIsRead) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_ABI); }};
  EXPECT_EQ(kind_of(run), error_kind::abi_mismatch);
  EXPECT_NE(message_of(run).find("ABI version"), std::string::npos);
}

TEST(PluginLoader, AnotherBuildIsRefusedAndBothBuildsAreNamed) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_BUILD); }};
  EXPECT_EQ(kind_of(run), error_kind::abi_mismatch);
  auto const text{message_of(run)};
  EXPECT_NE(text.find("gcc-1 libstdc++-abi1"), std::string::npos);
  EXPECT_NE(text.find(nm::plugin::make_stamp<policy>().build), std::string::npos);
}

TEST(PluginLoader, AnotherInterfaceLayoutIsRefused) {
  EXPECT_EQ(kind_of([] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_LAYOUT); }), error_kind::abi_mismatch);
}

TEST(PluginLoader, APluginForAnotherTraitsPolicyIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_2D); }};
  EXPECT_EQ(kind_of(run), error_kind::abi_mismatch);
  EXPECT_NE(message_of(run).find("traits policy"), std::string::npos);
  EXPECT_FALSE(factory_type::instance().contains("plugin_constant_scalar_2d"));
}

TEST(PluginLoader, ABuiltInNameIsNotOverwrittenAndNothingOfThePluginIsRegistered) {
  auto const before{factory_type::instance().size()};
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_CONFLICT); }};
  EXPECT_EQ(kind_of(run), error_kind::name_conflict);
  EXPECT_NE(message_of(run).find("'neo_hooke'"), std::string::npos);
  EXPECT_EQ(factory_type::instance().size(), before);
  EXPECT_FALSE(factory_type::instance().contains("plugin_conflict_fresh"));
}

TEST(PluginLoader, ANameOfAnotherPluginIsAConflictToo) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  auto &factory{factory_type::instance()};
  nm::plugin::registrar<policy> offered;
  offered.add<nm::neo_hooke<policy>>("plugin_neo_hooke");
  EXPECT_EQ(offered.conflict(factory), "plugin_neo_hooke");
}

TEST(PluginLoader, ANameRegisteredTwiceByOnePluginIsAConflict) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_TWICE); }};
  EXPECT_EQ(kind_of(run), error_kind::name_conflict);
  EXPECT_FALSE(factory_type::instance().contains("plugin_twice"));
}

TEST(PluginLoader, AnExceptionOfTheRegistrationCodeBecomesAnError) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_THROWS); }};
  EXPECT_EQ(kind_of(run), error_kind::registration_failed);
  EXPECT_NE(message_of(run).find("the registration code failed"), std::string::npos);
}

TEST(PluginLoader, AMaterialNeedsAName) {
  nm::plugin::registrar<policy> offered;
  EXPECT_THROW(offered.add<nm::neo_hooke<policy>>(""), std::invalid_argument);
}

TEST(PluginLoader, ExceptionsOfAPluginMaterialReachTheHost) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  EXPECT_THROW(evaluate("neo_hooke", -1.2), nm::cutback_error); // det F < 0
  EXPECT_THROW(evaluate("plugin_neo_hooke", -1.2), nm::cutback_error);
}

TEST(PluginLoader, ThePluginsParameterSchemaApplies) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  ctx_type ctx;
  nlohmann::json const model{{"name", "model"}, {"type", "plugin_neo_hooke"}, {"K", K}};
  EXPECT_THROW(nm::create_from_json(ctx, model), std::exception); // G and the sources are required
}

} // namespace
