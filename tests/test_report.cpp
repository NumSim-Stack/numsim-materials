#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>
#include <tmech/tmech.h>
#include "numsim-materials/driver/material_point_driver.h"
#include "numsim-materials/report/property_columns.h"
#include "numsim-materials/report/report_spec.h"
#include "numsim-materials/umat/json_model.h"

namespace {

namespace nm = numsim::materials;
namespace r = numsim::materials::report;

using policy = nm::material_policy_default;
using T = policy::value_type;
using ctx_type = nm::material_context<policy>;
using driver = nm::material_point_driver<policy>;
using columns = r::property_columns<policy>;
using json = nlohmann::json;

/// The message of the invalid_argument `f` throws; empty if it does not throw.
template <typename F>
std::string error_of(F &&f) {
  try {
    static_cast<void>(f());
  } catch (std::invalid_argument const &e) {
    return e.what();
  } catch (std::exception const &e) {
    return std::string{"not an invalid_argument: "} + e.what();
  }
  return {};
}

constexpr T H{1000.0};

json j2_model() {
  return json::parse(R"({"materials": [
    {"type": "external_strain_source", "name": "strain"},
    {"type": "local_newton", "name": "solver"},
    {"type": "linear_isotropic_hardening", "name": "hardening", "source": "j2", "K": 1000.0},
    {"type": "j2_plasticity", "name": "j2", "strain_source": "strain", "solver_source": "solver",
     "hardening_source": "hardening", "K": 166.67, "G": 76.92, "sigma_0": 0.5}]})");
}

struct j2_point {
  ctx_type ctx;
  std::unique_ptr<driver> d;
  driver::step_result res;

  j2_point() {
    nm::umat::make_json_builder<policy>(j2_model().dump())(ctx, {});
    policy::ParameterHandler parameters;
    parameters.insert<std::string>("strain_source", "strain");
    parameters.insert<std::string>("stress_source", "j2");
    d = std::make_unique<driver>(ctx, parameters);
    driver::tensor2 eps;
    eps(0, 0) = 5e-3;
    res = d->step(eps, driver::tensor2{}, nm::load_control<T>::uniaxial_stress(), 0, 1);
  }
};

TEST(PropertyColumns, ScalarHistoryPropertyIsOneColumn) {
  j2_point p;
  columns const c(p.ctx, {{"kappa", "j2::equivalent_plastic_strain"}});
  ASSERT_EQ(c.names(), std::vector<std::string>{"kappa"});
  auto const v{c.values()};
  EXPECT_GT(v[0], 0);
  EXPECT_DOUBLE_EQ(v[0], p.ctx.get<T>("j2", "equivalent_plastic_strain"));
}

TEST(PropertyColumns, TensorExpandsToSixSymmetricComponents) {
  j2_point p;
  columns const c(p.ctx, {{"sig", "j2::stress"}});
  EXPECT_EQ(c.names(), (std::vector<std::string>{"sig_11", "sig_22", "sig_33", "sig_12", "sig_13", "sig_23"}));
  auto const v{c.values()};
  EXPECT_NEAR(v[0], p.res.stress(0, 0), 1e-12);
  EXPECT_NEAR(v[1], 0, 1e-8);
}

TEST(PropertyColumns, ComponentSelectionIsOneBased) {
  j2_point p;
  columns const c(p.ctx, {{"eps_p11", "j2::plastic_strain[1,1]"}, {"C1111", "j2::tangent[1,1,1,1]"}});
  ASSERT_EQ(c.names().size(), 2u);
  auto const v{c.values()};
  auto const &eps_p{p.ctx.get<driver::tensor2>("j2", "plastic_strain")};
  EXPECT_DOUBLE_EQ(v[0], eps_p(0, 0));
  EXPECT_DOUBLE_EQ(v[1], p.res.tangent(0, 0, 0, 0));
}

TEST(PropertyColumns, WiresPropertiesOfOtherMaterials) {
  j2_point p;
  columns const c(p.ctx, {{"R", "hardening::hardening_stress"}, {"kappa", "j2::equivalent_plastic_strain"}});
  auto const v{c.values()};
  EXPECT_NEAR(v[0], H * v[1], 1e-12);
}

TEST(PropertyColumns, RecordsTheReturnMapIterations) {
  j2_point p;
  columns const c(p.ctx, {{"it", "solver::iterations"}});
  EXPECT_GT(c.values()[0], 0);
}

TEST(PropertyColumns, RejectsUnknownAndUnsupported) {
  j2_point p;
  EXPECT_THROW(columns(p.ctx, {{"x", "j2::nope"}}), std::invalid_argument);
  EXPECT_THROW(columns(p.ctx, {{"x", "nope::stress"}}), std::invalid_argument);
  EXPECT_THROW(columns(p.ctx, {{"x", "j2::tangent"}}), std::invalid_argument);   // rank 4 needs a component
  EXPECT_THROW(columns(p.ctx, {{"x", "j2::stress[1,4]"}}), std::invalid_argument);
  EXPECT_THROW(columns(p.ctx, {{"x", "j2::stress[1]"}}), std::invalid_argument);
}

TEST(PropertyColumns, ComponentsAreCommaSeparatedNumbers) {
  j2_point p;
  EXPECT_THROW(columns(p.ctx, {{"x", "j2::stress[1 2,1]"}}), std::invalid_argument);
  EXPECT_THROW(columns(p.ctx, {{"x", "j2::stress[1,,2]"}}), std::invalid_argument);
  EXPECT_EQ(columns(p.ctx, {{"x", "j2::stress[ 1, 2 ]"}}).names().size(), 1u);
  for (auto const *bad : {"j2::stress[99999999999999999999,1]", "j2::stress[1,]", "j2::stress[]"}) {
    auto const message{error_of([&] { return columns(p.ctx, {{"x", bad}}); })};
    EXPECT_TRUE(message.starts_with("column 'x': indices")) << bad << ": " << message;
  }
}

TEST(ReportSpec, SubstitutesParameters) {
  auto const spec = json::parse(R"({"parameters": {"K": 2.5, "name": "j2"},
    "model": {"materials": [{"type": "x", "K": "$K", "list": [1, "$K"], "src": "$name"}]}})");
  auto const out = r::resolve_report(spec, ".");
  EXPECT_EQ(out["model"]["materials"][0]["K"], 2.5);
  EXPECT_EQ(out["model"]["materials"][0]["list"][1], 2.5);
  EXPECT_EQ(out["model"]["materials"][0]["src"], "j2");
}

TEST(ReportSpec, RecordsWhereEachParameterIsUsed) {
  auto const spec = json::parse(R"({"parameters": {"K": 2.5, "unused": 1},
    "model": {"materials": [{"type": "x", "name": "m", "K": "$K"}]}, "cases": [{"scale": "$K"}]})");
  auto const out = r::resolve_report(spec, ".");
  EXPECT_EQ(out["parameter_usage"]["K"], json::parse(R"(["cases[0].scale", "model.materials[0].K"])"));
  EXPECT_EQ(out["parameter_usage"]["unused"], json::array());
}

TEST(ReportSpec, ANamedEntryReplacesTheIncludedOne) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_replace"};
  std::filesystem::create_directories(dir);
  std::ofstream{dir / "standard.json"} << R"({"checks": [{"name": "tangent", "tolerance": 1e-6}, {"name": "other"}]})";
  auto const out = r::resolve_report(json::parse(R"({"include": ["standard.json"], "checks": [{"name": "tangent", "tolerance": 1e-3}, {"name": "new"}]})"), dir.string());
  ASSERT_EQ(out["checks"].size(), 3u);
  EXPECT_EQ(out["checks"][0]["tolerance"], 1e-3);
  EXPECT_EQ(out["checks"][2]["name"], "new");
}

TEST(ReportSpec, IncludeCycleThrows) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_cycle"};
  std::filesystem::create_directories(dir);
  std::ofstream{dir / "a.json"} << R"({"include": ["b.json"]})";
  std::ofstream{dir / "b.json"} << R"({"include": ["./a.json"]})";
  auto const message{error_of([&] { return r::resolve_report(json::parse(R"({"include": ["a.json"]})"), dir); })};
  EXPECT_NE(message.find("cycle"), std::string::npos) << message;
  EXPECT_NE(message.find("b.json"), std::string::npos) << message;
}

TEST(ReportSpec, ADiamondIncludeMergesTheSharedFileOnce) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_diamond"};
  std::filesystem::create_directories(dir / "sub");
  std::ofstream{dir / "base.json"} << R"({"figures": [{"title": "f"}], "cases": [{"name": "a"}]})";
  std::ofstream{dir / "left.json"} << R"({"include": ["base.json"]})";
  std::ofstream{dir / "sub" / "right.json"} << R"({"include": ["../base.json"], "figures": [{"title": "g"}]})";
  auto const out = r::resolve_report(json::parse(R"({"include": ["left.json", "sub/right.json"]})"), dir);
  ASSERT_EQ(out["figures"].size(), 2u);
  EXPECT_EQ(out["figures"][1]["title"], "g");
  EXPECT_EQ(out["cases"].size(), 1u);
}

TEST(ReportSpec, IncludesAreRelativeFilesHoldingAnObject) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_include_checks"};
  std::filesystem::create_directories(dir);
  std::ofstream{dir / "list.json"} << "[1, 2]";
  std::ofstream{dir / "base.json"} << R"({"cases": []})";
  auto const error = [&](json const &spec) { return error_of([&] { return r::resolve_report(spec, dir); }); };
  EXPECT_NE(error(json::parse(R"({"include": ["list.json"]})")).find("list.json"), std::string::npos);
  EXPECT_NE(error(json{{"include", json::array({(dir / "base.json").string()})}}).find("absolute"), std::string::npos);
  EXPECT_NE(error(json::parse(R"({"include": "base.json"})")).find("include"), std::string::npos);
  EXPECT_NE(error(json::parse(R"({"include": ["missing.json"]})")).find("missing.json"), std::string::npos);
  EXPECT_NE(error(json::array()).find("object"), std::string::npos);
}

TEST(ReportSpec, AnIncludedFileThatIsNoJsonIsNamed) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_parse_error"};
  std::filesystem::create_directories(dir);
  std::ofstream{dir / "broken.json"} << R"({"cases": [)";
  try {
    static_cast<void>(r::resolve_report(json::parse(R"({"include": ["broken.json"]})"), dir));
    ADD_FAILURE() << "no throw";
  } catch (std::invalid_argument const &e) {
    EXPECT_NE(std::string{e.what()}.find("broken.json"), std::string::npos) << e.what();
  } catch (std::exception const &e) {
    ADD_FAILURE() << "not an invalid_argument: " << e.what();
  }
}

TEST(ReportSpec, OnlyADollarAndANameIsAParameter) {
  auto const spec = json::parse(R"({"parameters": {"K": 2.5, "_k2": 1},
    "figures": [{"ylabel": "$\\sigma_{11}$", "a": "$", "b": "$1", "c": "$K", "d": "$_k2", "e": "$K x", "f": "$K$"}]})");
  auto const out = r::resolve_report(spec, ".");
  auto const &f{out["figures"][0]};
  EXPECT_EQ(f["ylabel"], "$\\sigma_{11}$");
  EXPECT_EQ(f["a"], "$");
  EXPECT_EQ(f["b"], "$1");
  EXPECT_EQ(f["c"], 2.5);
  EXPECT_EQ(f["d"], 1);
  EXPECT_EQ(f["e"], "$K x");
  EXPECT_EQ(f["f"], "$K$");
}

TEST(ReportSpec, UnknownParameterThrows) {
  auto const spec = json::parse(R"({"parameters": {}, "model": {"K": "$K"}})");
  EXPECT_THROW(r::resolve_report(spec, "."), std::invalid_argument);
}

TEST(ReportSpec, IncludeAppendsArraysAndKeepsLocalValues) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_test"};
  std::filesystem::create_directories(dir);
  std::ofstream{dir / "standard.json"} << R"({"cases": [{"name": "a"}], "plots": [{"case": "a"}],
    "parameters": {"steps": 10, "K": 1}})";
  auto const spec = json::parse(R"({"include": ["standard.json"], "parameters": {"K": 2},
    "cases": [{"name": "b", "steps": "$steps"}]})");
  auto const out = r::resolve_report(spec, dir.string());
  ASSERT_EQ(out["cases"].size(), 2u);
  EXPECT_EQ(out["cases"][0]["name"], "a");
  EXPECT_EQ(out["cases"][1]["steps"], 10);
  EXPECT_EQ(out["plots"].size(), 1u);
  EXPECT_EQ(out["parameters"]["K"], 2);
  EXPECT_FALSE(out.contains("include"));
}

TEST(ReportSpec, PluginsAreRelativeToTheDocumentThatListsThem) {
  auto const dir{std::filesystem::absolute(std::filesystem::temp_directory_path() / "numsim_report_spec_plugins")};
  std::filesystem::create_directories(dir / "sub");
  std::ofstream{dir / "sub" / "standard.json"} << R"({"plugins": ["lib/a.so"]})";
  auto const out = r::resolve_report(json::parse(R"({"include": ["sub/standard.json"], "plugins": ["b.so"]})"), dir.string());
  ASSERT_EQ(out["plugins"].size(), 2u);
  EXPECT_EQ(std::filesystem::path{out["plugins"][0].get<std::string>()}, dir / "sub" / "lib" / "a.so");
  EXPECT_EQ(std::filesystem::path{out["plugins"][1].get<std::string>()}, dir / "b.so");
}

TEST(ReportSpec, APluginPathThroughALinkedDirectoryResolvesLikeAnInclude) {
#ifdef _WIN32
  GTEST_SKIP() << "symbolic links need privileges on Windows";
#else
  namespace fs = std::filesystem;
  auto const dir{fs::temp_directory_path() /
                 ("numsim_report_spec_plugin_link_" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};
  ASSERT_TRUE(fs::create_directories(dir / "real" / "reports"));
  fs::create_directory_symlink(dir / "real" / "reports", dir / "link");
  ASSERT_TRUE(fs::is_directory(dir / "link"));
  std::ofstream{dir / "real" / "plugin.so"} << "x";
  std::ofstream{dir / "real" / "standard.json"} << "{}";
  auto const out = r::resolve_report(json::parse(R"({"include": ["../standard.json"], "plugins": ["../plugin.so"]})"),
                                     dir / "link");
  EXPECT_TRUE(fs::exists(out["plugins"][0].get<std::string>()));
  std::error_code cleanup_error;
  fs::remove_all(dir, cleanup_error);
  EXPECT_FALSE(cleanup_error) << cleanup_error.message();
#endif
}

TEST(ReportSpec, PluginsMustBeAListOfFileNames) {
  for (auto const *plugins : {R"("a.so")", "[1]", R"([""])", R"(["$plugin"])"}) {
    EXPECT_THROW(r::resolve_report(json::parse(std::string{R"({"plugins": )"} + plugins + "}"), "."),
                 std::invalid_argument) << plugins;
  }
}

TEST(ReportSpec, AWrongPluginListNamesTheFileItIsIn) {
  auto const dir{std::filesystem::temp_directory_path() / "numsim_report_spec_bad_plugins"};
  std::filesystem::create_directories(dir);
  std::ofstream{dir / "standard.json"} << R"({"plugins": "a.so"})";
  try {
    r::resolve_report(json::parse(R"({"include": ["standard.json"]})"), dir.string());
    FAIL() << "no exception";
  } catch (std::invalid_argument const &e) {
    EXPECT_NE(std::string{e.what()}.find("standard.json"), std::string::npos) << e.what();
  }
}

} // namespace
