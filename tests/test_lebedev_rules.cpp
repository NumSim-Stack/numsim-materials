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

TEST(LebedevRules, CoordinatePlanesSurviveInverseAxisScaling) {
  auto r = pol::lebedev<double>({1e13, 1, 1}, identity(), 3);
  ASSERT_EQ(r.size(), 3u);
  for (auto const& q : r)
    EXPECT_EQ(std::abs(q.xi(0)) + std::abs(q.xi(1)) + std::abs(q.xi(2)), 1.);
}

TEST(LebedevRules, IntegratesPureAndMixedMomentsUpToTheAdvertisedDegree) {
  for (auto degree : nm::lebedev::precisions()) {
    for (std::size_t k = 0; k <= degree / 2; ++k) {
      double even = 0, odd = 0, mixed = 0;
      for (auto const& q : nm::lebedev::rule(degree)) {
        double term = q.w * std::pow(q.x, static_cast<int>(2 * k));
        even += term;
        odd += term * q.z;
        mixed += term * q.y * q.y;
      }
      double const d = static_cast<double>(2 * k + 1);
      EXPECT_NEAR(even, 1 / d, 1e-12);
      EXPECT_NEAR(odd, 0, 1e-12);
      if (2 * k + 2 <= degree) { EXPECT_NEAR(mixed, 1 / (d * (d + 2)), 1e-12); }
    }
  }
}

} // namespace
