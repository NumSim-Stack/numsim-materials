#include "numsim-materials/core/register_type.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <locale>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <tmech/tmech.h>
#include <sstream>
#include "numsim-materials/report/case_runner.h"
#include "numsim-materials/report/csv_sink.h"
#include "numsim-materials/report/step_record.h"
#include "numsim-materials/report/graph_description.h"
#include "numsim-materials/driver/load_control.h"
#include "numsim-materials/report/load_path.h"
#include "numsim-materials/report/report_json.h"
#include "numsim-materials/umat/json_model.h"

namespace {

namespace nm = numsim::materials;
namespace r = numsim::materials::report;

using policy = nm::material_policy_default;
using T = policy::value_type;
using tensor2 = tmech::tensor<T, 3, 2>;
using tensor4 = tmech::tensor<T, 3, 4>;
using control = nm::load_control<T>;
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

/// `message` is an invalid_argument's and holds every part.
bool names(std::string const &message, std::initializer_list<std::string_view> parts) {
  return !message.empty() && !message.starts_with("not an invalid_argument") &&
         std::ranges::all_of(parts, [&](auto p) { return message.find(p) != std::string::npos; });
}

TEST(LoadControl, StrainControlPrescribesNoStress) {
  EXPECT_EQ(tmech::norm(control::strain().stress_projector()), 0);
}

TEST(LoadControl, UniaxialStressFreesAllButEleven) {
  auto const I{tmech::eye<T, 3, 2>()};
  tensor2 const free{tmech::dcontract(control::uniaxial_stress().stress_projector(), I)};
  EXPECT_DOUBLE_EQ(free(0, 0), 0);
  EXPECT_DOUBLE_EQ(free(1, 1), 1);
  EXPECT_DOUBLE_EQ(free(2, 2), 1);
}

TEST(LoadControl, MixedSelectsShearComponents) {
  tensor2 g;
  g(0, 1) = g(1, 0) = 1;
  tensor2 const out{tmech::dcontract(control::mixed({"12"}).stress_projector(), g)};
  EXPECT_DOUBLE_EQ(out(0, 1), 1);
  EXPECT_DOUBLE_EQ(out(1, 0), 1);
  EXPECT_THROW(control::mixed({"14"}), std::invalid_argument);
}

TEST(LoadPath, InterpolatesSegmentsWithScaleAndTime) {
  r::load_path<T> const path{{0, 1, -1}, 2, 0.5, 0.1};
  ASSERT_EQ(path.size(), 4u);
  std::vector<T> loads, ends;
  for (auto const &s : path.steps()) {
    loads.push_back(s.load);
    ends.push_back(s.time + s.dt);
  }
  EXPECT_EQ(loads, (std::vector<T>{0.25, 0.5, 0, -0.5}));
  EXPECT_NEAR(ends.back(), 0.4, 1e-15);
  EXPECT_EQ(path.steps().front().index, 1);
}

TEST(LoadPath, StepsKnowTheirSegmentAndFraction) {
  r::load_path<T> const path{{0, 1, 0}, 2};
  auto const s3{path.at(3)};
  EXPECT_EQ(s3.segment, 1u);
  EXPECT_DOUBLE_EQ(s3.fraction, 0.5);
  EXPECT_DOUBLE_EQ(s3.load, 0.5);
}

TEST(ReportJson, ParsesANonProportionalCaseFromPoints) {
  auto const c{r::parse_case<T>(json::parse(R"({"name": "ts", "points": [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0]],
    "scale": 0.01, "steps": 10})"))};
  ASSERT_EQ(c.points.size(), 3u);
  EXPECT_DOUBLE_EQ(c.points[2](0, 0), 0.01);
  EXPECT_DOUBLE_EQ(c.points[2](0, 1), 0.01);
  EXPECT_EQ(c.path.size(), 20u);
  EXPECT_DOUBLE_EQ(c.path.at(15).fraction, 0.5);
  EXPECT_DOUBLE_EQ(c.strain_at(c.path.at(15))(0, 1), 0.005);
  EXPECT_DOUBLE_EQ(c.strain_at(c.path.at(15))(0, 0), 0.01);
  EXPECT_THROW(r::parse_case<T>(json::parse(R"({"name": "x", "points": [[0, 0, 0, 0, 0, 0]], "path": [0, 1]})")), std::invalid_argument);
}

TEST(ReportJson, ADirectionWithAPathExpandsToPoints) {
  auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1, -1], "scale": 0.01, "steps": 4})"))};
  ASSERT_EQ(c.points.size(), 3u);
  EXPECT_DOUBLE_EQ(c.points[2](0, 0), -0.01);
  EXPECT_DOUBLE_EQ(c.strain_at(c.path.at(6))(0, 0), 0.0);
}

TEST(LoadPath, SubstepsSplitAStepFromTheEndOfTheOneBefore) {
  r::load_path<T> const path{{0, 1, -1}, 2, 0.5, 0.1};
  auto const s3{path.at(3)}; // first step of the second segment: from load 0.5 to 0
  auto const subs{path.substeps(s3, 4)};
  ASSERT_EQ(subs.size(), 4u);
  std::vector<T> loads, fractions;
  for (auto const &sub : subs) {
    EXPECT_EQ(sub.index, 3);
    EXPECT_EQ(sub.segment, 1u);
    EXPECT_NEAR(sub.dt, 0.025, 1e-15);
    loads.push_back(sub.load);
    fractions.push_back(sub.fraction);
  }
  EXPECT_EQ(fractions, (std::vector<T>{0.125, 0.25, 0.375, 0.5}));
  EXPECT_EQ(loads, (std::vector<T>{0.375, 0.25, 0.125, 0}));
  EXPECT_NEAR(subs.front().time, s3.time, 1e-15);
  EXPECT_NEAR(subs.back().time + subs.back().dt, s3.time + s3.dt, 1e-15);
  EXPECT_EQ(path.substeps(path.at(1), 2).front().load, 0.125) << "the first step starts unloaded";
  auto const whole{path.substeps(s3, 1)};
  ASSERT_EQ(whole.size(), 1u);
  EXPECT_EQ(whole[0].load, s3.load);
  EXPECT_EQ(whole[0].fraction, s3.fraction);
  EXPECT_EQ(whole[0].time, s3.time);
  EXPECT_EQ(whole[0].dt, s3.dt);
}

TEST(ReportJson, ParsesMaxCutbacks) {
  auto const with = [](std::string const &extra) {
    return json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1])" + extra + "}");
  };
  EXPECT_EQ(r::parse_case<T>(with("")).max_cutbacks, 0) << "no cutbacks by default";
  EXPECT_EQ(r::parse_case<T>(with(R"(, "max_cutbacks": 3)")).max_cutbacks, 3);
  EXPECT_THROW(r::parse_case<T>(with(R"(, "max_cutbacks": -1)")), std::invalid_argument);
  EXPECT_THROW(r::parse_case<T>(with(R"(, "max_cutbacks": 1.5)")), std::invalid_argument);
  EXPECT_THROW(r::parse_case<T>(with(R"(, "max_cutbacks": 21)")), std::invalid_argument);
}

TEST(LoadPath, RejectsStepsOutsideThePath) {
  r::load_path<T> const path{{0, 1}, 2};
  EXPECT_THROW((void)path.at(0), std::out_of_range);
  EXPECT_THROW((void)path.at(3), std::out_of_range);
  EXPECT_NO_THROW((void)path.at(2));
}

TEST(LoadPath, StartsUnloaded) {
  EXPECT_THROW((r::load_path<T>{{0, 1}, std::numeric_limits<int>::max()}), std::invalid_argument);
  EXPECT_THROW((r::load_path<T>{{0, 1, 0}, std::numeric_limits<int>::max() / 2 + 1}), std::invalid_argument);
  EXPECT_THROW((r::load_path<T>{{0.5, 1}, 2}), std::invalid_argument);
  EXPECT_EQ((r::load_path<T>{{0, 1}, 2, 0.5}).unloaded().load, 0);
}

TEST(ReportJson, WrongTypesNameTheCaseAndTheKey) {
  auto const u = [](std::string const &extra) { return R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1])" + extra + "}"; };
  for (auto const &[spec, key] : std::vector<std::pair<std::string, std::string_view>>{
           {u(R"(, "scale": "0.01")"), "scale"},
           {R"({"name": "u", "points": 3})", "points"},
           {R"({"name": "u", "points": [[0, 0, 0, 0, 0, 0], [1, 0]]})", "points"},
           {R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": 1})", "path"},
           {R"({"name": "u", "direction": "x", "path": [0, 1]})", "direction"},
           {u(R"(, "stress": [1])"), "stress"},
           {u(R"(, "control": 1)"), "control"},
           {u(R"(, "control": "mixed")"), "stress_components"},
           {u(R"(, "control": "mixed", "stress_components": ["14"])"), "stress_components"},
           {u(R"(, "dt": "1")"), "dt"},
           {u(R"(, "fd_step": null)"), "fd_step"}}) {
    auto const message{error_of([&] { return r::parse_case<T>(json::parse(spec)); })};
    EXPECT_TRUE(names(message, {"case 'u'", key})) << spec << "\n" << message;
  }
  auto const unnamed{error_of([] { return r::parse_case<T>(json::parse(R"({"direction": [1, 0, 0, 0, 0, 0], "path": [0, 1]})")); })};
  EXPECT_TRUE(names(unnamed, {"name"})) << unnamed;
}

TEST(ReportJson, PointAndColumnErrorsNameTheKey) {
  auto const point = [](std::string const &p) { return json::parse(R"({"point": {"strain_source": "s", "stress_source": "m")" + p + "}}"); };
  auto const parse_point = [](json const &doc) { return error_of([&] { return r::parse_point<policy>(doc); }); };
  EXPECT_TRUE(names(parse_point(json::parse(R"({"point": {"strain_source": 1}})")), {"point", "strain_source"}));
  EXPECT_TRUE(names(parse_point(point(R"(, "tolerance": "x")")), {"point", "tolerance"}));
  EXPECT_TRUE(names(parse_point(point(R"(, "max_iter": "x")")), {"point", "max_iter"}));
  EXPECT_TRUE(names(parse_point(json::object()), {"point"}));
  auto const parse_columns = [](json const &doc) { return error_of([&] { return r::parse_columns(doc); }); };
  EXPECT_TRUE(names(parse_columns(json::parse(R"({"point": {"strain_source": "s"}})")), {"point", "stress_source"}));
  auto with_record = point("");
  with_record["record"] = json::parse(R"({"k": 1})");
  EXPECT_TRUE(names(parse_columns(with_record), {"record", "k"}));
  with_record["record"] = json::parse(R"({"k": {"full": true}})");
  EXPECT_TRUE(names(parse_columns(with_record), {"record", "k", "source"}));
}

TEST(LoadPath, TheUnloadedStepTakesATimeStepEndingAtZero) {
  r::load_path<T> const path{{0, 1}, 2, 1, 0.25};
  EXPECT_EQ(path.unloaded().dt, 0.25);
  EXPECT_EQ(path.unloaded().time + path.unloaded().dt, 0);
  EXPECT_EQ(path.at(1).time, 0);
  for (T const dt : {0.0, -1.0, std::numeric_limits<T>::quiet_NaN()})
    EXPECT_THROW((r::load_path<T>{{0, 1}, 2, 1, dt}), std::invalid_argument) << dt;
}

TEST(ReportJson, TimeStepAndTolerancesAreCheckedWhenParsed) {
  auto const u = [](std::string const &extra) { return R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1])" + extra + "}"; };
  for (auto const *extra : {R"(, "dt": 0)", R"(, "dt": -0.1)"})
    EXPECT_TRUE(names(error_of([&] { return r::parse_case<T>(json::parse(u(extra))); }), {"case 'u'", "dt"})) << extra;
  for (auto const *extra : {R"(, "fd_step": 0)", R"(, "fd_step": -1e-7)"})
    EXPECT_TRUE(names(error_of([&] { return r::parse_case<T>(json::parse(u(extra))); }), {"case 'u'", "fd_step"})) << extra;
  EXPECT_EQ(r::parse_case<T>(json::parse(u(R"(, "dt": 0.5)"))).path.at(1).dt, 0.5);
  auto const point = [](std::string const &p) { return json::parse(R"({"point": {"strain_source": "s", "stress_source": "m", )" + p + "}}"); };
  for (auto const *bad : {R"("tolerance": -1e-10)", R"("fd_step": 0)", R"("residual_tolerance": -1)"})
    EXPECT_TRUE(names(error_of([&] { return r::parse_point<policy>(point(bad)); }), {"point"})) << bad;
  EXPECT_EQ(error_of([&] { return r::parse_point<policy>(point(R"("tolerance": 0, "fd_step": 1e-6)")); }), "");
}

TEST(ReportJson, APathStartsAtTheUnloadedState) {
  auto const error = [](std::string const &spec) { return error_of([&] { return r::parse_case<T>(json::parse(spec)); }); };
  EXPECT_NE(error(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0.5, 1]})").find("case 'u'"), std::string::npos);
  EXPECT_NE(error(R"({"name": "p", "points": [[1e-3, 0, 0, 0, 0, 0], [2e-3, 0, 0, 0, 0, 0]]})").find("case 'p'"), std::string::npos);
  EXPECT_EQ(error(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "scale": 2})"), "");
  EXPECT_EQ(error(R"({"name": "p", "points": [[0, 0, 0, 0, 0, 0], [2e-3, 0, 0, 0, 0, 0]]})"), "");
}

TEST(ReportJson, ParsesThePointAndTheColumns) {
  auto const doc = json::parse(R"({"point": {"strain_source": "s", "stress_source": "m", "tangent_source": "t",
    "stress_property": "damaged_stress", "tangent_property": "damaged_tangent"}, "record": {"kappa": "m::kappa"}})");
  auto const p{r::parse_point<policy>(doc)};
  EXPECT_EQ(p.get<std::string>("strain_source"), "s");
  EXPECT_EQ(p.get<std::string>("stress_source"), "m");
  EXPECT_EQ(p.get<std::string>("tangent_source"), "t");
  EXPECT_EQ(p.get<std::string>("stress_property"), "damaged_stress");
  EXPECT_EQ(p.get<std::string>("tangent_property"), "damaged_tangent");
  EXPECT_THROW(r::parse_point<policy>(json::parse(R"({"point": {"strain": "s"}})")), std::invalid_argument)
      << "not a driver parameter";
  auto const fixed_point{r::parse_point<policy>(json::parse(R"({"point": {"strain_source": "s", "stress_source": "m",
    "residual_source": "scs::residual", "residual_tolerance": 1e-11, "max_passes": 200}})"))};
  EXPECT_EQ(fixed_point.get<std::string>("residual_source"), "scs::residual");
  EXPECT_EQ(fixed_point.get<T>("residual_tolerance"), 1e-11);
  EXPECT_EQ(fixed_point.get<int>("max_passes"), 200);
  auto const cols{r::parse_columns(doc)};
  ASSERT_EQ(cols.size(), 3u);
  EXPECT_EQ(cols[0].name, "strain");
  EXPECT_EQ(cols[0].source, "s::strain");
  EXPECT_FALSE(cols[0].full);
  EXPECT_EQ(cols[1].source, "m::damaged_stress");
  EXPECT_EQ(cols[2].name, "kappa");
  EXPECT_EQ(cols[2].source, "m::kappa");
}

TEST(ReportJson, ParsesRefinementStudies) {
  auto const doc = json::parse(R"({"cases": [{"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 50}],
    "studies": [{"name": "s", "case": "u", "steps": [10, 20]}]})");
  auto const studies{r::parse_studies(doc)};
  ASSERT_EQ(studies.size(), 1u);
  EXPECT_EQ(studies[0].name, "s");
  EXPECT_EQ(studies[0].steps, (std::vector<int>{10, 20}));
  auto const c{r::parse_case<T>(r::with_steps(studies[0].case_spec, 20))};
  EXPECT_EQ(c.path.size(), 20u);
  EXPECT_EQ(c.name, "u");
  EXPECT_TRUE(r::parse_studies(json::parse(R"({"cases": []})")).empty());
  EXPECT_THROW(r::parse_studies(json::parse(R"({"cases": [], "studies": [{"name": "s", "case": "nope", "steps": [1]}]})")),
               std::invalid_argument);
}

TEST(ReportJson, StudyErrorsNameTheStudy) {
  auto const error = [](std::string const &doc) { return error_of([&] { return r::parse_studies(json::parse(doc)); }); };
  EXPECT_TRUE(names(error(R"({"cases": [{"direction": [1, 0, 0, 0, 0, 0]}, {"name": "u"}], "studies": [{"name": "s", "case": "u", "steps": [1]}]})"),
                    {"case without a \"name\""}));
  EXPECT_TRUE(names(error(R"({"cases": [{"name": "u"}], "studies": [{"case": "u", "steps": [1]}]})"), {"study", "name"}));
  EXPECT_TRUE(names(error(R"({"cases": [{"name": "u"}], "studies": [{"name": "s", "steps": [1]}]})"), {"study 's'", "case"}));
  EXPECT_TRUE(names(error(R"({"cases": [{"name": "u"}], "studies": [{"name": "s", "case": "u", "steps": 4}]})"), {"study 's'", "steps"}));
}

TEST(ReportJson, ParsesALoadCase) {
  auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "control": "mixed", "stress_components": ["22", "33"],
    "direction": [1, 0, 0, 0.5, 0, 0], "path": [0, 1], "steps": 4, "scale": 0.01})"))};
  EXPECT_EQ(c.name, "u");
  EXPECT_EQ(c.path.size(), 4u);
  EXPECT_DOUBLE_EQ(c.points[1](0, 1), 0.005); // scale * path * direction
  EXPECT_DOUBLE_EQ(c.points[1](1, 0), 0.005);
  tensor2 const free{tmech::dcontract(c.control.stress_projector(), tmech::eye<T, 3, 2>())};
  EXPECT_DOUBLE_EQ(free(1, 1), 1);
  EXPECT_DOUBLE_EQ(free(0, 0), 0);
  EXPECT_EQ(c.tangent_every, 1);
  EXPECT_FALSE(c.fd_step.has_value()); // the driver's default applies
  EXPECT_DOUBLE_EQ(r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "fd_step": 1e-6})")).fd_step.value(), 1e-6);
  EXPECT_EQ(r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "tangent_every": 0})")).tangent_every, 0);
  EXPECT_THROW(r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0]})")), std::exception);
  EXPECT_THROW(r::parse_case<T>(json::parse(R"({"name": "u", "control": "x", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1]})")),
               std::invalid_argument);
}

struct recording_sink {
  std::vector<std::string> names;
  std::vector<r::step_record<policy>> records;
  void begin(std::vector<std::string> const &n) { names = n; }
  void record(r::step_record<policy> const &rec) { records.push_back(rec); }
};

json elastic_report() {
  return json::parse(R"({
    "model": {"materials": [
      {"type": "external_strain_source", "name": "strain"},
      {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain", "K": 100.0, "G": 50.0}]},
    "point": {"strain_source": "strain", "stress_source": "elastic"},
    "record": {"sig": "elastic::stress[1,1]"}})");
}

json neo_hooke_report() {
  return json::parse(R"({
    "model": {"materials": [
      {"type": "external_deformation_gradient_source", "name": "F"},
      {"type": "deformation_gradient_kinematics", "name": "kinematics", "deformation_gradient_source": "F"},
      {"type": "neo_hooke", "name": "model", "deformation_gradient_source": "F", "kinematics_source": "kinematics", "K": 100.0, "G": 50.0}]},
    "point": {"deformation_gradient_source": "F", "stress_source": "model"}})");
}

TEST(ReportJson, FiniteStrainPointAndNineComponentTensors) {
  auto const doc = neo_hooke_report();
  EXPECT_TRUE(r::is_finite_strain(doc));
  EXPECT_FALSE(r::is_finite_strain(elastic_report()));
  auto const p{r::parse_point<policy>(doc)};
  EXPECT_EQ(p.get<std::string>("deformation_gradient_source"), "F");
  EXPECT_FALSE(p.contains("strain_source"));
  auto const t{r::parse_tensor<T>(json::parse("[1, 2, 3, 4, 5, 6, 7, 8, 9]"))};
  EXPECT_EQ(t(0, 1), 4);
  EXPECT_EQ(t(1, 0), 7);
  EXPECT_EQ(t(2, 1), 9);
  EXPECT_EQ(r::parse_tensor<T>(json::parse("[1, 2, 3, 4, 5, 6]"))(1, 0), 4);
  EXPECT_THROW(r::parse_tensor<T>(json::parse("[1, 2, 3]")), std::invalid_argument);
}

TEST(ReportJson, NineComponentsOnlyAtFiniteStrain) {
  std::string const nine{"[1, 0, 0, 0, 0, 0, 0, 0, 1]"}, zero{"[0, 0, 0, 0, 0, 0, 0, 0, 0]"};
  for (auto const &[spec, key] : std::vector<std::pair<std::string, std::string_view>>{
           {R"({"name": "u", "path": [0, 1], "direction": )" + nine + "}", "direction"},
           {R"({"name": "u", "points": [)" + zero + ", " + nine + "]}", "points"},
           {R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "stress": )" + nine + "}", "stress"}}) {
    EXPECT_TRUE(names(error_of([&] { return r::parse_case<T>(json::parse(spec)); }), {"case 'u'", key, "six"})) << spec;
    EXPECT_EQ(error_of([&] { return r::parse_case<T>(json::parse(spec), true); }), "") << spec;
  }
  EXPECT_THROW(r::parse_symmetric<T>(json::parse(nine)), std::invalid_argument);
}

TEST(ReportJson, FiniteStrainMixedControlMayNameTheLowerComponents) {
  auto const spec = json::parse(R"({"name": "f", "control": "mixed", "stress_components": ["22", "33", "21"],
    "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1]})");
  EXPECT_THROW(r::parse_case<T>(spec), std::invalid_argument) << "21 is no small-strain component";
  auto const c{r::parse_case<T>(spec, true)};
  tensor2 g;
  g(1, 0) = 1;
  EXPECT_DOUBLE_EQ(tensor2{tmech::dcontract(c.finite_control.stress_projector(), g)}(1, 0), 1);
}

TEST(ReportJson, CountsMustBeIntegersInRange) {
  auto const with = [](std::string const &extra) {
    return json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], )" + extra + "}");
  };
  EXPECT_THROW(r::parse_case<T>(with(R"("steps": 2.5)")), std::invalid_argument);
  EXPECT_THROW(r::parse_case<T>(with(R"("steps": 0)")), std::invalid_argument);
  EXPECT_THROW(r::parse_case<T>(with(R"("steps": 1e12)")), std::invalid_argument);
  EXPECT_THROW(r::parse_case<T>(with(R"("tangent_every": -1)")), std::invalid_argument);
  EXPECT_EQ(r::parse_case<T>(with(R"("steps": 7)")).path.size(), 7u);
  auto doc = json::parse(R"({"point": {"strain_source": "s", "stress_source": "m", "max_iter": 1e10}})");
  EXPECT_THROW(static_cast<void>(r::parse_point<policy>(doc)), std::invalid_argument);
  doc["point"]["max_iter"] = 2.5;
  EXPECT_THROW(static_cast<void>(r::parse_point<policy>(doc)), std::invalid_argument);
  doc["point"].erase("max_iter");
  doc["point"]["max_passes"] = 0;
  EXPECT_THROW(static_cast<void>(r::parse_point<policy>(doc)), std::invalid_argument);
  auto const studies = json::parse(R"({"cases": [{"name": "u"}], "studies": [{"name": "s", "case": "u", "steps": [4, 2.5]}]})");
  EXPECT_THROW(static_cast<void>(r::parse_studies(studies)), std::invalid_argument);
}

TEST(ReportJson, OutputNamesStayInTheOutputDirectoryAndAreUnique) {
  for (auto const *bad : {"", ".", "..", "../x", "/tmp/x", "a/b", "a\\b", "a\tb"})
    EXPECT_THROW(static_cast<void>(r::output_stems(json::object({{"cases", json::array({json::object({{"name", bad}})})}}))),
                 std::invalid_argument) << bad;
  EXPECT_THROW(r::output_stems(json::parse(R"({"cases": [{"name": "U"}, {"name": "u_iterations"}]})")), std::invalid_argument);
  EXPECT_THROW(r::output_stems(json::parse(R"({"cases": [{"name": "u_iterations"}, {"name": "u"}]})")), std::invalid_argument);
  EXPECT_THROW(r::output_stems(json::parse(R"({"cases": [{"name":"u"}], "studies": [
    {"name":"s", "case":"u", "steps":[1,2]}, {"name":"s", "case":"u", "steps":[3,4]}]})")), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(r::output_stems(json::parse(R"({"cases": [{"name": "u"}, {"name": "u"}]})"))),
               std::invalid_argument);
  EXPECT_THROW(static_cast<void>(r::output_stems(json::parse(
                   R"({"cases": [{"name": "u_4"}, {"name": "u"}], "studies": [{"name": "u", "case": "u", "steps": [4]}]})"))),
               std::invalid_argument) << "the study's u_4 collides with the case";
  EXPECT_EQ(r::output_stems(json::parse(
                R"({"cases": [{"name": "u-1.a"}], "studies": [{"name": "a study", "case": "u-1.a", "steps": [2, 4]}]})")),
            (std::vector<std::string>{"u-1.a", "a study_2", "a study_4"}));
}

TEST(ReportJson, RecordIsAnObjectOfCsvSafeNames) {
  auto doc = elastic_report();
  doc["record"] = json::array({"elastic::stress"});
  EXPECT_TRUE(names(error_of([&] { return r::parse_columns(doc); }), {"record", "object"}));
  for (auto const *bad : {"a,b", "a\"b", "a\nb", ""}) {
    doc["record"] = json::object({{bad, "elastic::stress[1,1]"}});
    EXPECT_TRUE(names(error_of([&] { return r::parse_columns(doc); }), {"record"})) << bad;
  }
  doc["record"] = json::object({{"a b-c.d", "elastic::stress[1,1]"}});
  EXPECT_EQ(r::parse_columns(doc).size(), 3u);
}

TEST(ReportJson, UnknownKeysAreNamedWithTheirPlace) {
  auto const u = [](std::string const &extra) { return R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1])" + extra + "}"; };
  for (auto const &[extra, key] : std::vector<std::pair<std::string, std::string_view>>{{R"(, "stpes": 1)", "stpes"},
                                                                                         {R"(, "contorl": "mixed")", "contorl"}}) {
    auto const message{error_of([&] { return r::parse_case<T>(json::parse(u(extra))); })};
    EXPECT_TRUE(names(message, {"case 'u'", key})) << message;
  }
  EXPECT_EQ(error_of([&] { return r::parse_case<T>(json::parse(u(R"(, "control": "mixed", "stress_components": ["22"],
    "stress": [0, 0, 0, 0, 0, 0], "steps": 2, "scale": 2, "dt": 1, "tangent_every": 1, "fd_step": 1e-7, "max_cutbacks": 1)"))); }), "");

  auto const study = json::parse(R"({"cases": [{"name": "u"}], "studies": [{"name": "s", "case": "u", "steps": [1, 2],
    "quantity": "stress_11", "min_order": 1, "quanity": "x"}]})");
  EXPECT_TRUE(names(error_of([&] { return r::parse_studies(study); }), {"study 's'", "quanity"}));

  auto doc = elastic_report();
  doc["record"] = json::parse(R"({"k": {"source": "elastic::stress", "fulll": true}})");
  EXPECT_TRUE(names(error_of([&] { return r::parse_columns(doc); }), {"record", "k", "fulll"}));

  doc = elastic_report();
  EXPECT_EQ(error_of([&] { r::check_report_keys(doc); }), "");
  for (auto const *key : {"title", "notes", "parameters", "parameter_usage", "derived", "figures", "checks", "studies"})
    doc[key] = json::object();
  EXPECT_EQ(error_of([&] { r::check_report_keys(doc); }), "");
  doc["cses"] = json::array();
  EXPECT_TRUE(names(error_of([&] { r::check_report_keys(doc); }), {"report", "cses"}));
}

TEST(ReportJson, CasesStudyStepsAndStressComponentsAreNonEmptyArrays) {
  auto const stems = [](std::string const &doc) { return error_of([&] { return r::output_stems(json::parse(doc)); }); };
  EXPECT_TRUE(names(stems(R"({"cases": {"x": {"name": "u"}}})"), {"\"cases\"", "array"}));
  EXPECT_TRUE(names(stems(R"({"cases": []})"), {"\"cases\""}));
  EXPECT_TRUE(names(error_of([] { return r::parse_studies(json::parse(R"({"cases": {"x": {"name": "u"}}, "studies": [{"name": "s", "case": "u", "steps": [1, 2]}]})")); }),
                    {"\"cases\"", "array"}));
  for (auto const *steps : {"[]", "[4]"})
    EXPECT_TRUE(names(error_of([&] { return r::parse_studies(json::parse(std::string{R"({"cases": [{"name": "u"}], "studies": [{"name": "s", "case": "u", "steps": )"} + steps + "}]}")); }),
                      {"study 's'", "steps"})) << steps;
  auto const mixed = json::parse(R"({"name": "u", "control": "mixed", "stress_components": [], "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1]})");
  EXPECT_TRUE(names(error_of([&] { return r::parse_case<T>(mixed); }), {"case 'u'", "stress_components"}));
  EXPECT_TRUE(names(error_of([&] { return r::parse_case<T>(mixed, true); }), {"case 'u'", "stress_components"}));
}

TEST(CaseRunner, ColumnNamesAreUnique) {
  auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 1})"))};
  for (auto const &[record, duplicate] : std::vector<std::pair<json, std::string_view>>{
           {json::object({{"strain_11", "elastic::stress[1,1]"}}), "strain_11"},
           {json::object({{"stress", "elastic::stress"}}), "stress_11"},
           {json::object({{"time", "elastic::stress[1,1]"}}), "time"},
           {json::object({{"converged", "elastic::stress[1,1]"}}), "converged"},
           {json::object({{"p", "elastic::stress[1,1]"}}), "'p'"},
           {json::object({{"q", "elastic::stress[1,1]"}}), "'q'"}}) {
    auto doc = elastic_report();
    doc["record"] = record;
    recording_sink sink;
    EXPECT_TRUE(names(error_of([&] { return r::run_case<policy>(doc, c, sink); }), {duplicate})) << record.dump();
  }
  auto doc = neo_hooke_report();
  doc["record"] = json::object({{"J", "model::stress[1,1]"}});
  recording_sink sink;
  auto const finite{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 1})"), true)};
  EXPECT_TRUE(names(error_of([&] { return r::run_case<policy>(doc, finite, sink); }), {"'J'"}));
}

TEST(CaseRunner, ModelPointAndColumnErrorsShowWithoutACase) {
  EXPECT_EQ(error_of([] { r::check_model_and_columns<policy>(elastic_report()); }), "");
  EXPECT_EQ(error_of([] { r::check_model_and_columns<policy>(neo_hooke_report()); }), "");
  auto doc = elastic_report();
  doc["record"] = json::object({{"p", "elastic::stress[1,1]"}});
  EXPECT_TRUE(names(error_of([&] { r::check_model_and_columns<policy>(doc); }), {"'p'"}));
  doc["record"] = json::object({{"k", "elastic::nope"}});
  EXPECT_TRUE(names(error_of([&] { r::check_model_and_columns<policy>(doc); }), {"'k'", "nope"}));
  doc = neo_hooke_report();
  doc["record"] = json::object({{"J", "model::stress[1,1]"}});
  EXPECT_TRUE(names(error_of([&] { r::check_model_and_columns<policy>(doc); }), {"'J'"}));
  doc = elastic_report();
  doc["point"]["tolerance"] = -1;
  EXPECT_TRUE(names(error_of([&] { r::check_model_and_columns<policy>(doc); }), {"point", "tolerance"}));
  doc = elastic_report();
  doc["point"]["stress_source"] = "nope";
  EXPECT_THROW(r::check_model_and_columns<policy>(doc), nm::umat::fatal_error) << "the driver's own check";
}

TEST(CaseRunner, FiniteStrainRecordsFPCauchyAndJ) {
  auto const doc = neo_hooke_report();
  auto const spec = json::parse(R"({"name": "u", "control": "uniaxial_stress",
    "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 2, "scale": 0.1})");
  auto const c{r::parse_case<T>(spec, true)};
  recording_sink sink;
  EXPECT_THROW(r::run_case<policy>(doc, r::parse_case<T>(spec), sink), std::invalid_argument)
      << "parsed with the small-strain control";
  ASSERT_TRUE(r::run_case<policy>(doc, c, sink));
  auto const col = [&](std::string const &n) {
    auto const it{std::find(sink.names.begin(), sink.names.end(), n)};
    EXPECT_NE(it, sink.names.end()) << n;
    return sink.records.back().columns[static_cast<std::size_t>(it - sink.names.begin())];
  };
  EXPECT_DOUBLE_EQ(col("F_11"), 1.1);
  EXPECT_NEAR(col("P_22"), 0, 1e-8);
  EXPECT_GT(col("stress_11"), 0); // Cauchy
  EXPECT_NEAR(col("stress_11"), col("P_11") * col("F_11") / col("J"), 1e-10);
  EXPECT_LT(col("J"), 1.1);
  EXPECT_EQ(sink.names.size(), 9u + 9u + 6u + 1u);
}

TEST(CaseRunner, TheCaseFdStepReachesTheDriver) {
  auto c{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 1,
    "scale": 0.001, "fd_step": 1e-6})"))};
  c.fd_step = 0; // past the parser's check
  recording_sink sink;
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(elastic_report(), c, sink)), nm::umat::fatal_error)
      << "fd_step must be > 0";
}

/// Elastic, plus a degree of cure z with dz/dt = z (1 - z) (E = 0), integrated by backward Euler from z = 0.5.
json curing_report() {
  return json::parse(R"({
    "model": {"materials": [
      {"type": "external_strain_source", "name": "strain"},
      {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain", "K": 100.0, "G": 50.0},
      {"type": "external_scalar_source", "name": "time"},
      {"type": "scalar_stepper", "name": "temperature", "increment": 300.0},
      {"type": "backward_euler", "name": "solver", "function": "curing"},
      {"type": "autocatalytic_reaction", "name": "curing", "A": 1.0, "E": 0.0, "n": 1.0, "m": 1.0, "start_value": 0.5}]},
    "point": {"strain_source": "strain", "stress_source": "elastic", "time_source": "time"},
    "record": {"z": "curing::current_state", "t": "time::state"}})");
}

TEST(CaseRunner, TheUnloadedStepRunsWithTheCaseTimeStep) {
  for (T const dt : {0.5, 2.0}) {
    auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 2,
      "scale": 1e-3, "tangent_every": 0, "dt": )" + std::to_string(dt) + "}"))};
    recording_sink sink;
    ASSERT_TRUE(r::run_case<policy>(curing_report(), c, sink));
    auto const col = [&](std::size_t step, std::string const &n) {
      return sink.records[step].columns[static_cast<std::size_t>(std::ranges::find(sink.names, n) - sink.names.begin())];
    };
    // backward Euler over step 0: dz = dt (0.5 + dz) (0.5 - dz)
    EXPECT_NEAR(col(0, "z"), 0.5 + (std::sqrt(1 + dt * dt) - 1) / (2 * dt), 1e-10) << "dt " << dt;
    EXPECT_EQ(col(0, "t"), 0) << "step 0 ends at time 0";
    EXPECT_EQ(col(2, "t"), 2 * dt);
  }
}

TEST(CaseRunner, RecordsTheUnloadedStateAndEveryStep) {
  auto const doc = elastic_report();
  auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "control": "uniaxial_stress",
    "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 3, "scale": 0.003})"))};
  recording_sink sink;
  EXPECT_TRUE(r::run_case<policy>(doc, c, sink));
  ASSERT_EQ(sink.records.size(), 4u);
  EXPECT_EQ(sink.records.front().step.index, 0);
  EXPECT_EQ(sink.names.front(), "strain_11");
  EXPECT_EQ(sink.names.back(), "sig");
  auto const &last{sink.records.back()};
  EXPECT_TRUE(last.result.converged);
  auto const stress_11{static_cast<std::size_t>(std::find(sink.names.begin(), sink.names.end(), "stress_11") - sink.names.begin())};
  EXPECT_DOUBLE_EQ(last.columns.back(), last.columns[stress_11]); // "sig" is elastic::stress[1,1]
  EXPECT_LT(last.tangent_error, 1e-6);
}

TEST(CaseRunner, ChecksTheTangentOnlyEveryNthStep) {
  auto const doc = elastic_report();
  auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1],
    "steps": 4, "scale": 1e-3, "tangent_every": 2})"))};
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, c, sink));
  ASSERT_EQ(sink.records.size(), 5u);
  for (std::size_t i{1}; i <= 4; ++i)
    EXPECT_EQ(std::isfinite(sink.records[i].tangent_error), i % 2 == 0) << i;
}

/// Exponential damage under uniaxial stress, one step to 2 %: Newton needs 7 corrections at the full increment, 6 at
/// half of it and at most 5 at a quarter; the point allows 5.
json softening_report() {
  return json::parse(R"({
    "model": {"materials": [
      {"type": "external_strain_source", "name": "strain"},
      {"type": "von_mises_state_function", "name": "state", "strain_source": "strain"},
      {"type": "strain_threshold_yield", "name": "yield", "state_source": "state", "kappa_critical": 0.002},
      {"type": "exponential_damage_law", "name": "law", "yield_source": "yield", "kappa_0": 0.002, "beta": 300.0},
      {"type": "linear_elasticity", "name": "elastic", "strain_producer_name": "strain", "K": 166666.67, "G": 76923.08},
      {"type": "isotropic_damage", "name": "damaged", "elastic_source": "elastic", "damage_source": "law",
       "state_source": "state", "yield_source": "yield"}]},
    "point": {"strain_source": "strain", "stress_source": "damaged", "stress_property": "damaged_stress",
              "tangent_property": "damaged_tangent", "max_iter": 5},
    "record": {"d": "law::damage"}})");
}

json softening_case(int steps, std::string const &extra = "") {
  return json::parse(R"({"name": "u", "control": "uniaxial_stress", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1],
    "scale": 0.02, "tangent_every": 0, "steps": )" + std::to_string(steps) + extra + "}");
}

/// The case's CSV rows and residuals, as the report writes them.
template <typename Case>
std::pair<std::string, bool> csv_of(json const &doc, Case const &c) {
  std::ostringstream csv, its;
  r::csv_sink<policy> sink{csv, its};
  bool const converged{r::run_case<policy>(doc, c, sink)};
  return {csv.str() + its.str(), converged};
}

TEST(CaseRunner, ASofteningStepThatFailsWholeConvergesInFourSubsteps) {
  auto const doc = softening_report();
  for (int const cutbacks : {0, 1}) {
    recording_sink sink;
    EXPECT_FALSE(r::run_case<policy>(doc, r::parse_case<T>(softening_case(1, R"(, "max_cutbacks": )" + std::to_string(cutbacks))), sink))
        << cutbacks;
    ASSERT_EQ(sink.records.size(), 2u);
    EXPECT_FALSE(sink.records.back().result.converged);
    EXPECT_EQ(sink.records.back().cutbacks, cutbacks);
  }
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(softening_case(1, R"(, "max_cutbacks": 2)")), sink));
  ASSERT_EQ(sink.records.size(), 2u);
  auto const &rec{sink.records.back()};
  EXPECT_EQ(rec.step.index, 1);
  EXPECT_EQ(rec.step.load, 0.02);
  EXPECT_EQ(rec.cutbacks, 2);
  ASSERT_EQ(rec.substeps.size(), 4u);
  EXPECT_TRUE(std::ranges::all_of(rec.substeps, &r::step_summary<T>::converged));
  EXPECT_EQ(rec.substeps.back().residuals, rec.result.residuals);
  EXPECT_EQ(sink.records.front().cutbacks, 0);
  EXPECT_EQ(sink.records.front().substeps.size(), 1u);

  // the four substeps are the four steps of the case with steps = 4, from the restored start
  recording_sink four;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(softening_case(4)), four));
  EXPECT_EQ(rec.columns, four.records.back().columns);
}

TEST(CaseRunner, WithoutCutbacksTheCsvIsUnchanged) {
  auto const doc = softening_report();
  auto const plain{csv_of(doc, r::parse_case<T>(softening_case(1)))};
  EXPECT_FALSE(plain.second);
  EXPECT_EQ(csv_of(doc, r::parse_case<T>(softening_case(1, R"(, "max_cutbacks": 0)"))), plain);
  // cutbacks a step does not need change nothing
  auto const four{csv_of(doc, r::parse_case<T>(softening_case(4)))};
  EXPECT_TRUE(four.second);
  EXPECT_EQ(csv_of(doc, r::parse_case<T>(softening_case(4, R"(, "max_cutbacks": 3)"))), four);
}

/// The failure rule of the cutback test materials: an increment above "limit" (above "late_limit" once the strain
/// is past "late_from") throws the exception named by "throws"; every throw is counted.
int g_throws{0};

template <typename Traits, typename Controller>
void failure_parameters(Controller &para) {
  using V = typename Traits::value_type;
  nm::required<V>(para, "limit");
  nm::optional<V>(para, "late_from", V{1e30});
  nm::optional<V>(para, "late_limit", V{1e30});
  nm::optional<std::string>(para, "throws", std::string{"cutback"});
}

template <typename V>
struct failure_rule {
  V limit, late_from, late_limit;
  std::string throws;

  template <typename Base>
  explicit failure_rule(Base &b)
      : limit(b.template get_parameter<V>("limit")), late_from(b.template get_parameter<V>("late_from")),
        late_limit(b.template get_parameter<V>("late_limit")), throws(b.template get_parameter<std::string>("throws")) {}

  void check(V increment, V reached) const {
    if (increment <= (reached > late_from ? late_limit : limit))
      return;
    ++g_throws;
    if (throws == "runtime")
      throw std::runtime_error("increment too large");
    if (throws == "logic")
      throw std::logic_error("increment too large");
    if (throws == "fatal")
      throw nm::umat::fatal_error("increment too large");
    throw nm::umat::cutback_error("increment too large");
  }
};

/// Linear elastic (tangent 2 I^sym + I x I) with a failure rule on the strain increment; "n" counts the computes.
template <typename Traits>
class increment_limited final : public nm::material_base<increment_limited<Traits>, Traits> {
public:
  using base = nm::material_base<increment_limited<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;

  template <typename... Args>
  explicit increment_limited(Args &&...args)
      : base(std::forward<Args>(args)...), m_stress(base::template add_output<tensor2>("stress")),
        m_tangent(base::template add_output<tensor4>("tangent")),
        m_n(base::template add_history_output<value_type>("n")), m_rule(*this),
        m_strain(base::template add_input_history<tensor2>(nm::connection_source{"strain", "strain"}, nm::EdgeKind::Global)) {
    base::add_callback(&increment_limited::compute, m_stress, m_tangent, m_n).reads(m_strain);
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    failure_parameters<Traits>(para);
    return para;
  }

  void compute() {
    m_rule.check(tmech::norm(tensor2{m_strain.new_value() - m_strain.old_value()}), tmech::norm(m_strain.new_value()));
    auto const I{tmech::eye<value_type, 3, 2>()};
    m_tangent = 2 * nm::sym_identity<value_type, 3>() + tmech::otimes(I, I);
    m_stress = tmech::dcontract(m_tangent, m_strain.new_value());
    m_n.new_value() = m_n.old_value() + 1;
  }

private:
  tensor2 &m_stress;
  tensor4 &m_tangent;
  nm::history_property<value_type> &m_n;
  failure_rule<value_type> m_rule;
  nm::input_history<tensor2, nm::property_traits> const &m_strain;
};

/// The same at finite strain: P = (2 I^sym + I x I) : (F - I), the rule on the increment of F.
template <typename Traits>
class f_limited final : public nm::material_base<f_limited<Traits>, Traits> {
public:
  using base = nm::material_base<f_limited<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;

  template <typename... Args>
  explicit f_limited(Args &&...args)
      : base(std::forward<Args>(args)...), m_stress(base::template add_output<tensor2>("stress")),
        m_tangent(base::template add_output<tensor4>("tangent")),
        m_energy(base::template add_output<value_type>("strain_energy")), m_rule(*this),
        m_F(base::template add_input_history<tensor2>(nm::connection_source{"F", "deformation_gradient"}, nm::EdgeKind::Global)) {
    base::add_callback(&f_limited::compute, m_stress, m_tangent, m_energy).reads(m_F);
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    failure_parameters<Traits>(para);
    return para;
  }

  void compute() {
    auto const I{tmech::eye<value_type, 3, 2>()};
    m_rule.check(tmech::norm(tensor2{m_F.new_value() - m_F.old_value()}), tmech::norm(tensor2{m_F.new_value() - I}));
    m_tangent = 2 * nm::sym_identity<value_type, 3>() + tmech::otimes(I, I);
    m_stress = tmech::dcontract(m_tangent, tensor2{m_F.new_value() - I});
    m_energy = 0.5 * tmech::dcontract(m_stress, tensor2{m_F.new_value() - I});
  }

private:
  tensor2 &m_stress;
  tensor4 &m_tangent;
  value_type &m_energy;
  failure_rule<value_type> m_rule;
  nm::input_history<tensor2, nm::property_traits> const &m_F;
};

/// A strain (or F) driven point of the material `type`, with its failure rule: limit 0.0025.
json limited_report(std::string const &type, std::string const &extra = "") {
  static bool const registered{[] {
    numsim::materials::register_type_checked<increment_limited<policy>>(nm::material_factory<policy>::instance(), "increment_limited");
    numsim::materials::register_type_checked<f_limited<policy>>(nm::material_factory<policy>::instance(), "f_limited");
    return true;
  }()};
  static_cast<void>(registered);
  bool const finite{type == "f_limited"};
  std::string const source{finite ? "F" : "strain"};
  auto const source_type{finite ? "external_deformation_gradient_source" : "external_strain_source"};
  auto const key{finite ? "deformation_gradient_source" : "strain_source"};
  return json::parse(R"({"model": {"materials": [{"type": ")" + std::string{source_type} + R"(", "name": ")" + source +
                     R"("}, {"type": ")" + type + R"(", "name": "m", "limit": 0.0025)" + extra + R"(}]},
    "point": {")" + key + R"(": ")" + source + R"(", "stress_source": "m"})" +
                     (finite ? "" : R"(, "record": {"n": "m::n"})") + "}");
}

json increment_limited_report(std::string const &extra = "") { return limited_report("increment_limited", extra); }

json limited_case(int steps, T scale, int cutbacks, std::string const &extra = "") {
  return json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "tangent_every": 0, "steps": )" +
                     std::to_string(steps) + R"(, "scale": )" + std::to_string(scale) + R"(, "max_cutbacks": )" +
                     std::to_string(cutbacks) + extra + "}");
}

TEST(CaseRunner, ACutbackErrorCutsTheStepToo) {
  auto const doc = increment_limited_report();
  auto const spec = [](int cutbacks) { return r::parse_case<T>(limited_case(1, 0.004, cutbacks)); };
  recording_sink failed;
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(doc, spec(0), failed)), nm::umat::cutback_error) << "as without cutbacks";
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, spec(1), sink));
  ASSERT_EQ(sink.records.size(), 2u);
  EXPECT_EQ(sink.records.back().cutbacks, 1);
  EXPECT_EQ(sink.records.back().substeps.size(), 2u);
  EXPECT_DOUBLE_EQ(sink.records.back().columns.front(), 0.004); // strain_11 at the end of the step
}

TEST(CaseRunner, ARuntimeErrorCutsTheStepLikeInUmat) {
  // the return maps throw runtime_error, not cutback_error
  auto const doc = increment_limited_report(R"(, "throws": "runtime")");
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(limited_case(1, 0.004, 1)), sink));
  EXPECT_EQ(sink.records.back().cutbacks, 1);
  EXPECT_EQ(sink.records.back().substeps.size(), 2u);
  recording_sink last;
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(doc, r::parse_case<T>(limited_case(1, 0.004, 0)), last)),
               std::runtime_error) << "at the last level it is rethrown";
}

TEST(CaseRunner, AnOutputFailureIsNeverRetried) {
  struct failing_sink : recording_sink {
    void record(r::step_record<policy> const &rec) {
      recording_sink::record(rec);
      if (rec.step.index != 0)
        throw std::ios_base::failure("write failed");
    }
  } sink;
  auto const c{r::parse_case<T>(limited_case(1, 0.004, 3))};
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(increment_limited_report(), c, sink)), std::ios_base::failure);
  ASSERT_EQ(sink.records.size(), 2u);
  EXPECT_EQ(sink.records.back().cutbacks, 1);
}

TEST(CaseRunner, ALogicErrorAndAFatalErrorAreNotCutBack) {
  g_throws = 0;
  recording_sink sink;
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(increment_limited_report(R"(, "throws": "logic")"),
                                                     r::parse_case<T>(limited_case(1, 0.004, 3)), sink)),
               std::logic_error);
  EXPECT_EQ(g_throws, 1) << "no retry";
  g_throws = 0;
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(increment_limited_report(R"(, "throws": "fatal")"),
                                                     r::parse_case<T>(limited_case(1, 0.004, 3)), sink)),
               nm::umat::fatal_error);
  EXPECT_EQ(g_throws, 1) << "no retry";
}

TEST(CaseRunner, CutbacksNeedBetweenZeroAndTwentyOfThem) {
  auto const doc = elastic_report();
  for (int const bad : {-1, 21, 40}) {
    auto c{r::parse_case<T>(json::parse(R"({"name": "u", "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 1})"))};
    c.max_cutbacks = bad;
    recording_sink sink;
    EXPECT_THROW(static_cast<void>(r::run_case<policy>(doc, c, sink)), std::invalid_argument) << bad;
  }
}

TEST(CaseRunner, AStepThatFailsAfterAcceptedSubstepsReturnsToItsStart) {
  // 0.004 in two substeps of 0.002: the first passes, the second is past late_from and above late_limit
  auto const doc = increment_limited_report(R"(, "late_from": 0.002, "late_limit": 0.0012, "throws": "runtime")");
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(limited_case(1, 0.004, 2)), sink));
  auto const &rec{sink.records.back()};
  EXPECT_EQ(rec.cutbacks, 2);
  ASSERT_EQ(rec.substeps.size(), 4u);
  EXPECT_DOUBLE_EQ(rec.columns.front(), 0.004);
  // the initial state and the four substeps: the accepted substep of the failed level was undone
  EXPECT_DOUBLE_EQ(rec.columns.back(), 5.0);
  recording_sink four;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(limited_case(4, 0.004, 0)), four));
  EXPECT_EQ(rec.columns, four.records.back().columns);
}

TEST(CaseRunner, TheTangentIsCheckedAfterACutStep) {
  auto const doc = increment_limited_report(R"(, "throws": "runtime")");
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(limited_case(2, 0.008, 1, R"(, "tangent_every": 1)")), sink));
  ASSERT_EQ(sink.records.size(), 3u);
  for (std::size_t i{1}; i < sink.records.size(); ++i) {
    EXPECT_EQ(sink.records[i].cutbacks, 1) << i;
    EXPECT_TRUE(std::isfinite(sink.records[i].tangent_error)) << i;
    EXPECT_LT(sink.records[i].tangent_error, 1e-5) << i;
  }
}

TEST(CaseRunner, AFiniteStrainStepIsCutBackToo) {
  auto const doc = limited_report("f_limited", R"(, "throws": "runtime")");
  auto const spec = [](int cutbacks) { return limited_case(1, 0.004, cutbacks); };
  recording_sink failed;
  EXPECT_THROW(static_cast<void>(r::run_case<policy>(doc, r::parse_case<T>(spec(0), true), failed)), std::runtime_error);
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(spec(1), true), sink));
  ASSERT_EQ(sink.records.size(), 2u);
  EXPECT_EQ(sink.records.back().cutbacks, 1);
  EXPECT_EQ(sink.records.back().substeps.size(), 2u);
  EXPECT_DOUBLE_EQ(sink.records.back().columns.front(), 1.004); // F_11
}

TEST(CaseRunner, StopsAtAStepThatDoesNotConverge) {
  auto const doc = elastic_report();
  auto doc_without_iterations = doc;
  doc_without_iterations["point"]["max_iter"] = 0;
  auto const c{r::parse_case<T>(json::parse(R"({"name": "u", "control": "uniaxial_stress",
    "direction": [1, 0, 0, 0, 0, 0], "path": [0, 1], "steps": 3})"))};
  recording_sink sink;
  EXPECT_FALSE(r::run_case<policy>(doc_without_iterations, c, sink));
  ASSERT_EQ(sink.records.size(), 2u);
  EXPECT_FALSE(sink.records.back().result.converged);
}

} // namespace

namespace {

TEST(CsvSink, WritesHeaderRowsAndResiduals) {
  std::ostringstream csv, its;
  r::csv_sink<policy> sink{csv, its};
  sink.begin({"strain_11", "kappa"});
  r::step_record<policy> rec;
  rec.step = {1, 0, 1, 0.5};
  rec.result.residuals = {1.0, 1e-12};
  rec.result.converged = true;
  rec.columns = {1e-3, 2.0};
  rec.tangent_error = 1e-9;
  sink.record(rec);
  EXPECT_EQ(csv.str(), "step,time,load,iterations,converged,tangent_error,strain_11,kappa\n1,1,0.5,1,1,1e-09,0.001,2\n");
  EXPECT_EQ(its.str(), "step,iteration,residual\n1,0,1\n1,1,1e-12\n");
}

/// A locale writing 1.234,5 for 1234.5.
struct comma_decimal : std::numpunct<char> {
  char do_decimal_point() const override { return ','; }
  char do_thousands_sep() const override { return '.'; }
  std::string do_grouping() const override { return "\3"; }
};

TEST(CsvSink, KeepsTheStreamsPrecisionAndIgnoresItsLocale) {
  std::ostringstream csv, its;
  csv.precision(3);
  its.precision(3);
  csv.imbue(std::locale(std::locale::classic(), new comma_decimal));
  its.imbue(std::locale(std::locale::classic(), new comma_decimal));
  {
    r::csv_sink<policy> sink{csv, its};
    sink.begin({"x"});
    r::step_record<policy> rec;
    rec.step = {1000, 0, 1, 1234.5};
    rec.result.residuals = {0.123456789, 1e-12};
    rec.columns = {0.1 + 0.2};
    rec.tangent_error = 1e-9;
    sink.record(rec);
  }
  EXPECT_EQ(csv.str(), "step,time,load,iterations,converged,tangent_error,x\n1000,1,1234.5,1,0,1e-09,0.30000000000000004\n");
  EXPECT_EQ(its.str(), "step,iteration,residual\n1000,0,0.123457\n1000,1,1e-12\n");
  EXPECT_EQ(csv.precision(), 3);
  EXPECT_EQ(its.precision(), 3);
}

TEST(CsvSink, WritesNanAndInfinity) {
  std::ostringstream csv, its;
  r::csv_sink<policy> sink{csv, its};
  sink.begin({"a", "b", "c", "d"});
  r::step_record<policy> rec;
  rec.columns = {std::numeric_limits<T>::infinity(), -std::numeric_limits<T>::infinity(), std::numeric_limits<T>::quiet_NaN(),
                 std::copysign(std::numeric_limits<T>::quiet_NaN(), T{-1})}; // x86 0/0 has the sign bit set
  sink.record(rec);
  EXPECT_EQ(csv.str(), "step,time,load,iterations,converged,tangent_error,a,b,c,d\n0,0,0,0,0,nan,inf,-inf,nan,nan\n");
}

TEST(ReportEnergy, ScalarRecordRemainsAlignedAcrossCyclesAndFailure) {
  auto doc = limited_report("f_limited");
  doc["record"] = {{"energy", "m::strain_energy"}};
  auto spec = limited_case(2, 0.004, 0);
  spec["path"] = {0, 1, 0, 1};
  recording_sink sink;
  ASSERT_TRUE(r::run_case<policy>(doc, r::parse_case<T>(spec, true), sink));
  ASSERT_EQ(sink.records.size(), 7u);
  auto index = std::find(sink.names.begin(), sink.names.end(), "energy") - sink.names.begin();
  EXPECT_DOUBLE_EQ(sink.records[2].columns[index], sink.records[6].columns[index]);
  EXPECT_DOUBLE_EQ(sink.records[4].columns[index], 0);
  auto g = r::describe_graph<policy>(doc);
  EXPECT_EQ(g[1]["outputs"]["strain_energy"]["convention"], "reference_volume");
  recording_sink failed;
  doc["model"]["materials"][1]["limit"] = 1.0;
  doc["point"]["max_iter"] = 0;
  auto failed_spec = limited_case(1, 0.004, 0);
  failed_spec["control"] = "uniaxial_stress";
  ASSERT_FALSE(r::run_case<policy>(doc, r::parse_case<T>(failed_spec, true), failed));
  ASSERT_EQ(failed.records.size(), 2u);
  EXPECT_TRUE(std::isnan(failed.records.back().columns[index]));
}

TEST(ReportEnergy, NonfiniteScalarNormalizesToNaNAndAliasesHonorFailure) {
  auto doc = limited_report("f_limited");
  doc["record"] = {{"arbitrary_alias", "m::strain_energy"}};
  r::case_model<policy> model(doc);
  r::property_columns<policy> columns(model.context(), r::parse_columns(doc));
  auto* value = const_cast<T*>(nm::property_value<T>(model.context().find_property("m", "strain_energy")));
  ASSERT_NE(value, nullptr);
  *value = std::numeric_limits<T>::infinity();
  auto index = std::find(columns.names().begin(), columns.names().end(), "arbitrary_alias") - columns.names().begin();
  EXPECT_TRUE(std::isnan(columns.values()[index]));
  *value = 3;
  EXPECT_DOUBLE_EQ(columns.values()[index], 3);
  EXPECT_TRUE(std::isnan(columns.values(false)[index]));
}

TEST(GraphDescription, ErrorsNameTheModel) {
  auto doc = elastic_report();
  doc.erase("model");
  EXPECT_TRUE(names(error_of([&] { return r::describe_graph<policy>(doc); }), {"\"model\""}));
}

TEST(GraphDescription, ListsMaterialsParametersAndWiring) {
  auto const doc = elastic_report();
  auto const g = r::describe_graph<policy>(doc);
  ASSERT_EQ(g.size(), 2u);
  EXPECT_EQ(g[1]["name"], "elastic");
  EXPECT_EQ(g[1]["outputs"]["strain_energy"]["supported"], false);
  EXPECT_EQ(g[1]["inputs"][0]["source"], "strain::strain");
  bool has_K{false};
  for (auto const &p : g[1]["parameters"])
    has_K = has_K || (p["name"] == "K" && p["value"] == 100.0);
  EXPECT_TRUE(has_K);
}

} // namespace
