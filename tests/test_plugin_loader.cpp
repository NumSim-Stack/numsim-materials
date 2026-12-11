#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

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

const bool registered_{(nm::register_default_materials<policy>(), true)};

constexpr double K{166.67};
constexpr double G{76.92};

/// P and dP/dF of a model of the given factory type under one deformation gradient, as bits.
struct response {
  std::array<double, 9> stress;
  std::array<double, 81> tangent;
};

bool identical_bits(response const &a, response const &b) { return std::memcmp(&a, &b, sizeof(response)) == 0; }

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


/// `fn` throws a plugin::error, and it is an `Error`.
template <typename Error, typename Fn> bool fails_with(Fn &&fn) {
  try {
    fn();
  } catch (nm::plugin::error const &e) {
    return dynamic_cast<Error const *>(&e) != nullptr;
  }
  ADD_FAILURE() << "no plugin::error thrown";
  return false;
}

template <typename Fn> std::string message_of(Fn &&fn) {
  try {
    fn();
  } catch (nm::plugin::error const &e) {
    return e.what();
  }
  return {};
}

/// Creates a model of `type` whose one required parameter is `parameter`; false with the reason if that fails.
std::string creation_failure(std::string const &type, std::string const &parameter) {
  ctx_type ctx;
  try {
    nm::create_from_json(ctx, nlohmann::json{{"name", "m"}, {"type", type}, {parameter, 2.0}});
    ctx.finalize();
  } catch (std::exception const &e) {
    return e.what();
  }
  return {};
}

TEST(PluginLoader, MaterialFromAPluginMatchesTheBuiltInOneBitForBit) {
  auto const plugin{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE)};
  EXPECT_EQ(plugin.materials(), std::vector<std::string>{"plugin_neo_hooke"});
  EXPECT_TRUE(factory_type::instance().contains("plugin_neo_hooke"));
  EXPECT_TRUE(identical_bits(evaluate("plugin_neo_hooke"), evaluate("neo_hooke")));
  EXPECT_NE(evaluate("plugin_neo_hooke").stress[0], 0.0);
}

TEST(PluginLoader, TwoPluginsAreIndependent) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  auto const second{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_SAINT_VENANT_KIRCHHOFF)};
  EXPECT_EQ(second.materials(), std::vector<std::string>{"plugin_saint_venant_kirchhoff"});
  EXPECT_TRUE(identical_bits(evaluate("plugin_neo_hooke"), evaluate("neo_hooke")));
  EXPECT_TRUE(identical_bits(evaluate("plugin_saint_venant_kirchhoff"), evaluate("saint_venant_kirchhoff")));
  EXPECT_FALSE(identical_bits(evaluate("plugin_neo_hooke"), evaluate("plugin_saint_venant_kirchhoff")));
}

// Each plugin defines demo::law, with another required parameter. Their copies of the class must stay apart in
// both load orders, or the second plugin's material asks for the first one's parameter.
TEST(PluginLoader, TwoPluginsWithTheSameClassNameKeepTheirOwnCopyAThenB) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_ODR_A);
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_ODR_B);
  EXPECT_EQ(creation_failure("demo_a", "value"), "");
  EXPECT_EQ(creation_failure("demo_b", "alpha"), "");
}

// Tells the orders apart only in a process of its own (ctest runs every test alone), where A is not loaded yet.
TEST(PluginLoader, TwoPluginsWithTheSameClassNameKeepTheirOwnCopyBThenA) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_ODR_B);
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_ODR_A);
  EXPECT_EQ(creation_failure("demo_a", "value"), "");
  EXPECT_EQ(creation_failure("demo_b", "alpha"), "");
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
  EXPECT_TRUE(fails_with<nm::plugin::file_not_found_error>(run));
  EXPECT_NE(message_of(run).find("there_is_no_such_plugin"), std::string::npos);
}

TEST(PluginLoader, AFileThatIsNoLibraryIsRefusedBySystem) {
  auto const file{fs::path{NUMSIM_TEST_TEMP_DIR} / ("plugin_loader_text_file" NUMSIM_TEST_VARIANT ".so")};
  std::ofstream{file} << "this is not a shared library\n";
  auto const run{[&] { nm::plugin::load_plugin(file); }};
  EXPECT_TRUE(fails_with<nm::plugin::load_error>(run));
  EXPECT_NE(message_of(run).find("plugin_loader_text_file"), std::string::npos);
  EXPECT_GT(message_of(run).size(), std::string{"plugin_loader_text_file"}.size() + 20); // the system's reason follows
  fs::remove(file);
}

TEST(PluginLoader, ALibraryWithoutEntryPointsIsNotAPlugin) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NOT_A_PLUGIN); }};
  EXPECT_TRUE(fails_with<nm::plugin::not_a_plugin_error>(run));
  EXPECT_NE(message_of(run).find("NUMSIM_MATERIALS_PLUGIN"), std::string::npos);
}

TEST(PluginLoader, AnotherAbiVersionIsRefusedBeforeAnythingElseIsRead) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_ABI); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  // the plugin's stamp is otherwise garbage: only a loader that checks the version first reports this
  EXPECT_NE(message_of(run).find("ABI version"), std::string::npos);
}

TEST(PluginLoader, AnotherBuildIsRefusedAndBothBuildsAreNamed) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_BUILD); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  auto const text{message_of(run)};
  EXPECT_NE(text.find("gcc-1 libstdc++-abi1"), std::string::npos);
  EXPECT_NE(text.find(nm::plugin::stamp_storage<policy>{}.value.build), std::string::npos);
}

TEST(PluginLoader, AnotherLayoutIsRefusedAndTheTypeIsNamed) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_LAYOUT); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  auto const text{message_of(run)};
  EXPECT_NE(text.find("factory is"), std::string::npos);
  EXPECT_EQ(text.find("tensor rank"), std::string::npos); // only the entry that differs
}

TEST(PluginLoader, AnotherLibraryVersionIsRefusedAndBothAreNamed) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_VERSIONS); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  auto const text{message_of(run)};
  EXPECT_NE(text.find("numsim-core 0.0.0"), std::string::npos);
  EXPECT_NE(text.find(std::string{"numsim-materials "} + NUMSIM_MATERIALS_VERSION), std::string::npos);
}

TEST(PluginLoader, AnotherInterfaceVersionIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_INTERFACE); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("interface version"), std::string::npos);
}

TEST(PluginLoader, AnotherNumberOfLayoutEntriesIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_COUNT); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("layout entries"), std::string::npos);
}

TEST(PluginLoader, ANullStampIsNotAPlugin) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NULL_STAMP); }};
  EXPECT_TRUE(fails_with<nm::plugin::not_a_plugin_error>(run));
  EXPECT_NE(message_of(run).find("null"), std::string::npos);
}

TEST(PluginLoader, AMissingEntryPointNamesIt) {
  auto const no_register{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NO_REGISTER); }};
  EXPECT_TRUE(fails_with<nm::plugin::not_a_plugin_error>(no_register));
  EXPECT_NE(message_of(no_register).find(nm::plugin::register_symbol), std::string::npos);
  auto const no_probe{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NO_PROBE); }};
  EXPECT_TRUE(fails_with<nm::plugin::not_a_plugin_error>(no_probe));
  EXPECT_NE(message_of(no_probe).find(nm::plugin::probe_symbol), std::string::npos);
}

TEST(PluginLoader, AFileLoadedForOneTraitsPolicyIsNotLoadableForAnother) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  auto const run{[] { nm::plugin::load_plugin<nm::material_policy_2d>(NUMSIM_TEST_PLUGIN_NEO_HOOKE); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("already loaded"), std::string::npos);
}

TEST(PluginLoader, TwoThreadsLoadingOnePluginGetOneRegistration) {
  auto const before{factory_type::instance().size()};
  std::array<std::string, 2> path;
  std::array<std::thread, 2> threads;
  for (std::size_t i{0}; i < threads.size(); ++i)
    threads[i] = std::thread{[&path, i] {
      path[i] = nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_SAINT_VENANT_KIRCHHOFF).path().string();
    }};
  for (auto &t : threads)
    t.join();
  EXPECT_EQ(path[0], path[1]);
  EXPECT_FALSE(path[0].empty());
  EXPECT_LE(factory_type::instance().size(), before + 1);
  EXPECT_TRUE(factory_type::instance().contains("plugin_saint_venant_kirchhoff"));
}

// Private type information: where a host compares it by address (libc++ with a hidden symbol) the probe refuses
// the plugin; where the host does not (libstdc++ compares names) it works. It never loads and misbehaves.
TEST(PluginLoader, APluginWithPrivateTypeInformationIsRefusedOrWorks) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_HIDDEN); }};
  try {
    run();
    EXPECT_TRUE(identical_bits(evaluate("plugin_hidden"), evaluate("neo_hooke")));
  } catch (nm::plugin::abi_mismatch_error const &e) {
    EXPECT_NE(std::string{e.what()}.find("do not share type information"), std::string::npos);
    EXPECT_FALSE(factory_type::instance().contains("plugin_hidden"));
  }
}

// libstdc++ and MSVC compare type information by name, so a real plugin passes the probe there: these two show
// that the loader acts on the probe's answer on every platform.
TEST(PluginLoader, APluginWhoseProbeShowsTypesItDoesNotShareIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_BAD_PROBE); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("type_index"), std::string::npos);
  EXPECT_FALSE(factory_type::instance().contains("plugin_bad_probe"));
}

TEST(PluginLoader, APluginWhoseProbeCannotRunIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_FAILING_PROBE); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("could not run"), std::string::npos);
  EXPECT_FALSE(factory_type::instance().contains("plugin_bad_probe"));
}

#if defined(NUMSIM_TEST_PLUGIN_STATIC_RUNTIME)
TEST(PluginLoader, APluginWithAStandardLibraryOfItsOwnIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_STATIC_RUNTIME); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("own copy of the C++ standard library"), std::string::npos) << message_of(run);
  EXPECT_FALSE(factory_type::instance().contains("plugin_static_runtime"));
}
#endif

TEST(PluginLoader, TheStampNamesTheVersionsAndTheLayout) {
  nm::plugin::stamp_storage<policy> const storage;
  auto const &s{storage.value};
  EXPECT_NE(std::string{s.versions}.find(NUMSIM_MATERIALS_TMECH_VERSION), std::string::npos);
  EXPECT_NE(std::string{s.build}.find("checks="), std::string::npos);
  EXPECT_EQ(s.layout_count, nm::plugin::layout_of<policy>().size());
#if defined(__clang__)
  // clang must not assume unique vtables, or a cast of a plugin's property to its final class fails
  EXPECT_EQ(std::string{s.build}.find("unique-vtables-assumed"), std::string::npos);
#endif
}

#if defined(NUMSIM_TEST_PLUGIN_WIDE_SIMD) && !defined(__AVX__)
TEST(PluginLoader, APluginBuiltForWiderSimdIsRefusedBecauseTensorsLayOutDifferently) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_WIDE_SIMD); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("tensor rank 2 is"), std::string::npos);
  EXPECT_FALSE(factory_type::instance().contains("plugin_wide_simd"));
}
#endif

TEST(PluginLoader, APluginForAnotherTraitsPolicyIsRefused) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_2D); }};
  EXPECT_TRUE(fails_with<nm::plugin::abi_mismatch_error>(run));
  EXPECT_NE(message_of(run).find("traits policy"), std::string::npos);
  EXPECT_FALSE(factory_type::instance().contains("plugin_constant_scalar_2d"));
}

TEST(PluginLoader, ABuiltInNameIsNotOverwrittenAndNothingOfThePluginIsRegistered) {
  auto const before{factory_type::instance().size()};
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_CONFLICT); }};
  EXPECT_TRUE(fails_with<nm::plugin::name_conflict_error>(run));
  EXPECT_NE(message_of(run).find("'neo_hooke'"), std::string::npos);
  EXPECT_NE(message_of(run).find("built in"), std::string::npos);
  EXPECT_EQ(factory_type::instance().size(), before);
  EXPECT_FALSE(factory_type::instance().contains("plugin_conflict_fresh"));
}

TEST(PluginLoader, ANameOfAnotherPluginIsAConflict) {
  nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_SAME_NAME); }};
  EXPECT_TRUE(fails_with<nm::plugin::name_conflict_error>(run));
  EXPECT_NE(message_of(run).find("'plugin_neo_hooke'"), std::string::npos);
  EXPECT_NE(message_of(run).find("by the plugin"), std::string::npos); // and not "built in"
  EXPECT_NE(message_of(run).find(fs::path{NUMSIM_TEST_PLUGIN_NEO_HOOKE}.filename().string()), std::string::npos);
  EXPECT_TRUE(identical_bits(evaluate("plugin_neo_hooke"), evaluate("neo_hooke"))); // the first one still serves
}

TEST(PluginLoader, ACopyOfALoadedPluginIsAnotherFileAndConflicts) {
  auto const first{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE)};
  auto const copy{fs::path{NUMSIM_TEST_TEMP_DIR} / ("plugin_loader_copy" NUMSIM_TEST_VARIANT +
                                                    fs::path{NUMSIM_TEST_PLUGIN_NEO_HOOKE}.extension().string())};
  std::error_code ec;
  fs::copy_file(NUMSIM_TEST_PLUGIN_NEO_HOOKE, copy, fs::copy_options::overwrite_existing, ec);
  ASSERT_FALSE(ec) << ec.message();
  EXPECT_TRUE(fails_with<nm::plugin::name_conflict_error>([&] { nm::plugin::load_plugin(copy); }));
  fs::remove(copy, ec);
}

TEST(PluginLoader, AHardLinkToALoadedPluginIsTheSamePlugin) {
  auto const first{nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_NEO_HOOKE)};
  auto const link{fs::path{NUMSIM_TEST_TEMP_DIR} / ("plugin_loader_link" NUMSIM_TEST_VARIANT +
                                                    fs::path{NUMSIM_TEST_PLUGIN_NEO_HOOKE}.extension().string())};
  std::error_code ec;
  fs::remove(link, ec);
  fs::create_hard_link(NUMSIM_TEST_PLUGIN_NEO_HOOKE, link, ec);
  if (ec)
    GTEST_SKIP() << "no hard links here: " << ec.message();
  auto const again{nm::plugin::load_plugin(link)};
  EXPECT_EQ(again.path(), first.path());
  fs::remove(link, ec);
}

TEST(PluginLoader, ANameRegisteredTwiceByOnePluginIsAConflict) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_TWICE); }};
  EXPECT_TRUE(fails_with<nm::plugin::name_conflict_error>(run));
  EXPECT_NE(message_of(run).find("offers it twice"), std::string::npos);
  EXPECT_FALSE(factory_type::instance().contains("plugin_twice"));
}

TEST(PluginLoader, AnExceptionOfTheRegistrationCodeBecomesAnError) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_THROWS); }};
  EXPECT_TRUE(fails_with<nm::plugin::registration_error>(run));
  EXPECT_NE(message_of(run).find("the registration code failed"), std::string::npos);
}

TEST(PluginLoader, AnExceptionThatIsNoStdExceptionBecomesAnError) {
  auto const run{[] { nm::plugin::load_plugin(NUMSIM_TEST_PLUGIN_THROWS_INT); }};
  EXPECT_TRUE(fails_with<nm::plugin::registration_error>(run));
  EXPECT_NE(message_of(run).find("unknown exception"), std::string::npos);
}

fs::path copy_of(char const *plugin, std::string const &name) {
  auto const copy{fs::path{NUMSIM_TEST_TEMP_DIR} / (name + NUMSIM_TEST_VARIANT + fs::path{plugin}.extension().string())};
  std::error_code ec;
  fs::remove(copy, ec);
  fs::copy_file(plugin, copy, ec);
  EXPECT_FALSE(ec) << ec.message();
  return copy;
}

/// Puts `plugin` at `file`, as a build does: the old file is moved aside (Windows cannot overwrite or remove a
/// loaded library, but can rename it), the new one copied in.
void replace(fs::path const &file, char const *plugin) {
  auto const aside{fs::path{file}.concat(".old")};
  std::error_code ec;
  fs::remove(aside, ec);
  fs::rename(file, aside);
  fs::copy_file(plugin, file);
}

void expect_changed(fs::path const &file) {
  auto const run{[&] { nm::plugin::load_plugin(file); }};
  EXPECT_TRUE(fails_with<nm::plugin::load_error>(run));
  EXPECT_NE(message_of(run).find("changed after"), std::string::npos);
}

// A mapped file is never unloaded and the system returns the mapped image for its path.
TEST(PluginLoader, AFileRebuiltInPlaceAfterItWasLoadedIsRefusedNotServedFromTheOldImage) {
  auto const file{copy_of(NUMSIM_TEST_PLUGIN_NEO_HOOKE, "plugin_loader_rebuilt")};
  EXPECT_EQ(nm::plugin::load_plugin(file).materials(), std::vector<std::string>{"plugin_neo_hooke"});
  replace(file, NUMSIM_TEST_PLUGIN_SAINT_VENANT_KIRCHHOFF);
  expect_changed(file);
  EXPECT_FALSE(factory_type::instance().contains("plugin_saint_venant_kirchhoff"));
}

TEST(PluginLoader, AFileRefusedAndThenRebuiltInPlaceIsRefusedAsChangedToo) {
  auto const file{copy_of(NUMSIM_TEST_PLUGIN_NOT_A_PLUGIN, "plugin_loader_refused")};
  EXPECT_TRUE(fails_with<nm::plugin::not_a_plugin_error>([&] { nm::plugin::load_plugin(file); }));
  // unchanged: the same answer
  EXPECT_TRUE(fails_with<nm::plugin::not_a_plugin_error>([&] { nm::plugin::load_plugin(file); }));
  replace(file, NUMSIM_TEST_PLUGIN_SAINT_VENANT_KIRCHHOFF);
  expect_changed(file);
}

TEST(PluginLoader, AnotherFileOfTheSameSizeAndTimeIsAChange) {
  auto const file{copy_of(NUMSIM_TEST_PLUGIN_NEO_HOOKE, "plugin_loader_same_size")};
  auto const time{fs::last_write_time(file)};
  nm::plugin::load_plugin(file);
  replace(file, NUMSIM_TEST_PLUGIN_NEO_HOOKE);
  fs::last_write_time(file, time);
  ASSERT_EQ(fs::file_size(file), fs::file_size(NUMSIM_TEST_PLUGIN_NEO_HOOKE));
  expect_changed(file);
}

/// Sets another modification time on `file`; false where a loaded library's time cannot be set.
bool touch(fs::path const &file) {
  std::error_code ec;
  fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds{10}, ec);
  return !ec;
}

TEST(PluginLoader, TheSameFileWithAnotherTimeIsAChange) {
  auto const file{copy_of(NUMSIM_TEST_PLUGIN_NEO_HOOKE, "plugin_loader_touched")};
  nm::plugin::load_plugin(file);
  if (!touch(file))
    GTEST_SKIP() << "the time of a loaded library cannot be set here";
  expect_changed(file);
}

TEST(PluginLoader, AFileChangedAfterItWasLoadedIsAChangeUnderAnotherPathToo) {
  auto const file{copy_of(NUMSIM_TEST_PLUGIN_NEO_HOOKE, "plugin_loader_linked")};
  auto const link{fs::path{file}.concat(".link")};
  std::error_code ec;
  fs::remove(link, ec);
  nm::plugin::load_plugin(file);
  fs::create_hard_link(file, link, ec);
  if (ec || !touch(file))
    GTEST_SKIP() << "no hard links here, or the time of a loaded library cannot be set";
  expect_changed(link);
}

TEST(PluginLoader, AnExceptionThatIsNoPluginErrorBecomesALoadFailure) {
  auto const wrapped{[] { nm::plugin::detail::as_plugin_error("some/x.so", []() -> int { throw std::runtime_error{"boom"}; }); }};
  EXPECT_TRUE(fails_with<nm::plugin::load_error>(wrapped));
  EXPECT_NE(message_of(wrapped).find("boom"), std::string::npos);
  EXPECT_NE(message_of(wrapped).find("x.so"), std::string::npos);
  auto const own{[] {
    nm::plugin::detail::as_plugin_error("x.so", []() -> int {
      throw nm::plugin::name_conflict_error{"x.so", "kept"};
    });
  }};
  EXPECT_TRUE(fails_with<nm::plugin::name_conflict_error>(own)); // a plugin::error passes unchanged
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
  EXPECT_THROW(nm::create_from_json(ctx, model), std::invalid_argument); // G and the sources are required
}

} // namespace
