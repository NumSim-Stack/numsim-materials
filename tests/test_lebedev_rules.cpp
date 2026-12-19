#include <gtest/gtest.h>
#include <limits>
#include "numsim-materials/core/polarisation.h"
namespace {
namespace nm = numsim::materials;
namespace pol = nm::polarisation;
using tensor2 = tmech::tensor<double,3,2>;
tensor2 identity() { return tensor2{tmech::eye<double,3,2>()}; }
TEST(LebedevRules, MappedRulesRetainUnitMassAndHalfTheNodes) {
  for (auto degree : nm::lebedev::precisions()) {
    auto rule=pol::lebedev<double>({4,2,1},identity(),degree);
    EXPECT_EQ(2*rule.size(),nm::lebedev::rule(degree).size());
    double total=0;
    for (auto const& node : rule) { total+=node.weight; EXPECT_NEAR(tmech::norm(node.xi),1,1e-13); }
    EXPECT_NEAR(total,1,1e-12); // Tables retain 15 decimal digits; match the sphere-table tolerance.
  }
}
TEST(LebedevRules, AutomaticSpheresAndExplicitLegendreRemainDistinct) {
  auto automatic=pol::rule<double>({1,1,1},identity(),{});
  EXPECT_EQ(automatic.size(),nm::lebedev::rule(pol::sphere_degree).size()/2);
  for (std::size_t order : {4u,12u}) {
    auto explicit_rule=pol::rule<double>({1,1,1},identity(),{pol::quadrature::legendre,order});
    EXPECT_EQ(explicit_rule.size(),pol::legendre<double>({1,1,1},identity(),order).size());
  }
}
TEST(LebedevRules, CylinderFallbackAndDegreeValidation) {
  for (auto degree : nm::lebedev::precisions()) {
    auto rule=pol::lebedev<double>({std::numeric_limits<double>::infinity(),1,1},identity(),degree);
    EXPECT_GE(rule.size(),48u);
    double total=0; for(auto const& node:rule) total+=node.weight;
    EXPECT_NEAR(total,1,1e-12); // Tables retain 15 decimal digits; match the sphere-table tolerance.
  }
  EXPECT_THROW((void)pol::lebedev<double>({1,1,1},identity(),4),std::invalid_argument);
}
} // namespace
