// check_probe against probes of this process that are tampered with in one place each: every check must be able
// to refuse, whatever the platform's type information lets a real plugin do.
#define NUMSIM_TEST_ODR 3
#include <gtest/gtest.h>

#include <iostream>
#include <stdexcept>
#include <string>

#include "numsim-materials/default_materials.h"
#include "numsim-materials/plugin/plugin_probe.h"
#include "plugins/odr_law.h"

namespace {

namespace nm = numsim::materials;
using policy = nm::material_policy_default;
using probe = nm::plugin::probe_data<policy>;
using tensor2 = probe::tensor2;

probe filled() {
  probe p;
  nm::plugin::fill_probe(p);
  return p;
}

nm::property_traits traits() { return nm::plugin::detail::probe_traits<policy>(); }

/// A material of another class than the probe's.
struct other_material {
  policy::PropertyHandler properties;
  policy::MaterialHandler materials;
  policy::ParameterHandler parameters;
  std::unique_ptr<demo::law<policy>> material;
  other_material() {
    parameters.insert<std::string>("name", "other");
    parameters.insert<double>("value", 1);
    material = std::make_unique<demo::law<policy>>(parameters, properties, materials);
  }
};

void expect_refused(probe const &p, std::string const &needle) {
  auto const failure{nm::plugin::check_probe(p)};
  EXPECT_NE(failure.find(needle), std::string::npos) << "'" << failure << "'";
}

TEST(PluginProbeChecks, AnUntamperedProbeIsAccepted) { EXPECT_EQ(nm::plugin::check_probe(filled()), ""); }

TEST(PluginProbeChecks, AProbeWithoutAnyOneOfItsPartsIsRefused) {
  using part = void (*)(probe &);
  for (part const clear : {+[](probe &p) { p.plain.reset(); }, +[](probe &p) { p.history.reset(); },
                           +[](probe &p) { p.material = nullptr; }, +[](probe &p) { p.throw_cutback = nullptr; },
                           +[](probe &p) { p.throw_fatal = nullptr; }, +[](probe &p) { p.accepts = nullptr; },
                           +[](probe &p) { p.runtime = nullptr; }}) {
    auto p{filled()};
    clear(p);
    expect_refused(p, "incomplete");
  }
}

TEST(PluginProbeChecks, AStandardLibraryOfItsOwnIsRefusedBeforeAnythingElse) {
  auto p{filled()};
  p.runtime = &std::cerr;
  p.tensor_type = std::type_index{typeid(int)}; // would be refused too, but the runtime comes first
  expect_refused(p, "own copy of the C++ standard library");
}

TEST(PluginProbeChecks, APropertyOfAnotherTypeIsRefused) {
  auto p{filled()};
  p.plain = nm::make_property<double>(2.0, traits());
  expect_refused(p, "property");
}

TEST(PluginProbeChecks, AHistoryPropertyOfAnotherTypeIsRefused) {
  auto p{filled()};
  p.history = std::make_unique<nm::history_property<double>>(2.0, 2.0, traits());
  expect_refused(p, "property");
}

TEST(PluginProbeChecks, APropertyWithAnotherValueIsRefused) {
  auto p{filled()};
  tensor2 value{};
  value(0, 0) = 3;
  p.plain = nm::make_property<tensor2>(value, traits());
  expect_refused(p, "property");
}

TEST(PluginProbeChecks, AHistoryPropertyWithAnotherValueIsRefused) {
  auto p{filled()};
  tensor2 value{};
  value(0, 0) = 3;
  p.history = std::make_unique<nm::history_property<tensor2>>(value, value, traits());
  expect_refused(p, "property");
}

TEST(PluginProbeChecks, AMaterialOfAnotherClassIsRefused) {
  auto p{filled()};
  other_material other;
  p.material = other.material.get();
  expect_refused(p, "material");
}

TEST(PluginProbeChecks, AnExceptionOfAnotherClassIsNotTakenForACutback) {
  auto p{filled()};
  p.throw_cutback = [] { throw nm::fatal_error{"not a cutback"}; };
  expect_refused(p, "cutback_error");
  p.throw_cutback = [] { throw std::runtime_error{"not a cutback"}; };
  expect_refused(p, "cutback_error");
}

TEST(PluginProbeChecks, ACutbackFunctionThatDoesNotThrowIsRefused) {
  auto p{filled()};
  p.throw_cutback = [] {};
  expect_refused(p, "cutback_error");
}

TEST(PluginProbeChecks, AnExceptionOfAnotherClassIsNotTakenForAFatalError) {
  auto p{filled()};
  p.throw_fatal = [] { throw nm::cutback_error{"not fatal"}; };
  expect_refused(p, "fatal_error");
  p.throw_fatal = [] { throw 1; };
  expect_refused(p, "fatal_error");
}

TEST(PluginProbeChecks, AFatalFunctionThatDoesNotThrowIsRefused) {
  auto p{filled()};
  p.throw_fatal = [] {};
  expect_refused(p, "fatal_error");
}

TEST(PluginProbeChecks, AnyOfAnotherTypeIsRefusedForEachOfTheThree) {
  {
    auto p{filled()};
    p.scalar = 1;
    expect_refused(p, "any_cast");
  }
  {
    auto p{filled()};
    p.text = 1;
    expect_refused(p, "any_cast");
  }
  {
    auto p{filled()};
    p.tensor = 2.0;
    expect_refused(p, "any_cast");
  }
}

TEST(PluginProbeChecks, ATypeIndexOfAnotherTypeIsRefused) {
  auto p{filled()};
  p.tensor_type = std::type_index{typeid(int)};
  expect_refused(p, "type_index");
}

TEST(PluginProbeChecks, APluginThatCannotCastTheHostsObjectsIsRefused) {
  auto p{filled()};
  p.accepts = [](nm::property_base const *, nm::property_base const *, nm::material_interface<policy> const *) {
    return false;
  };
  expect_refused(p, "plugin cannot cast");
}

TEST(PluginProbeChecks, TheCastsOfThePluginTellWhatTheHostMakesApart) {
  auto const p{filled()};
  tensor2 value{};
  nm::plugin::detail::probe_material<policy> mine;
  other_material other;
  auto const plain{nm::make_property<tensor2>(value, traits())};
  auto const history{std::make_unique<nm::history_property<tensor2>>(value, value, traits())};
  auto const plain_double{nm::make_property<double>(1.0, traits())};
  auto const history_double{std::make_unique<nm::history_property<double>>(1.0, 1.0, traits())};
  EXPECT_TRUE(p.accepts(plain.get(), history.get(), mine.material.get()));
  EXPECT_FALSE(p.accepts(plain_double.get(), history.get(), mine.material.get()));
  EXPECT_FALSE(p.accepts(plain.get(), history_double.get(), mine.material.get()));
  EXPECT_FALSE(p.accepts(plain.get(), history.get(), other.material.get()));
}

TEST(PluginProbeChecks, RunningTheProbeReportsAFailureInsteadOfThrowing) {
  probe p;
  EXPECT_EQ(nm::plugin::run_probe<policy>(&p, &nm::plugin::fill_probe<policy>), 0);
  EXPECT_EQ(nm::plugin::check_probe(p), "");
  probe q;
  EXPECT_NE(nm::plugin::run_probe<policy>(&q, [](probe &) { throw std::runtime_error{"cannot fill"}; }), 0);
  EXPECT_NE(nm::plugin::run_probe<policy>(&q, [](probe &) { throw 1; }), 0);
}

} // namespace
