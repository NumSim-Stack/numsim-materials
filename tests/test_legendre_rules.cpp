#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <limits>
#include "numsim-materials/core/polarisation.h"
namespace {
namespace pol = numsim::materials::polarisation;
using tensor2 = tmech::tensor<double, 3, 2>;
tensor2 identity() { return tensor2{tmech::eye<double, 3, 2>()}; }
TEST(LegendreRules, IntegratesPolynomialsThroughDegreeTwoNMinusOne) {
  for (std::size_t n : {2u, 5u, 12u})
    for (std::size_t degree = 0; degree < 2*n; ++degree) {
      double integral = 0;
      for (auto const& [x,w] : pol::gauss_legendre<double>(n)) integral += w*std::pow(x,static_cast<int>(degree));
      EXPECT_NEAR(integral,degree%2 ? 0.0 : 2.0/static_cast<double>(degree+1),1e-13);
    }
}
TEST(LegendreRules, ResolvesEllipsoidsAndCylindersWithEveryAzimuthMapping) {
  auto check = []<pol::azimuth_mapping Mapping>() {
    for (auto axes : {std::array{1.,1.,1.},std::array{100.,10.,1.},std::array{std::numeric_limits<double>::infinity(),10.,1.}}) {
      auto rule = pol::legendre<double,Mapping>(axes,identity(),12);
      double total = 0;
      for (auto const& node : rule) {
        total += node.weight;
        EXPECT_NEAR(tmech::norm(node.xi),1,1e-13);
        EXPECT_TRUE(std::isfinite(node.weight));
      }
      EXPECT_NEAR(total,1,1e-9);
    }
  };
  check.template operator()<pol::azimuth_mapping::none>();
  check.template operator()<pol::azimuth_mapping::balanced>();
  check.template operator()<pol::azimuth_mapping::flat_weight>();
}
TEST(LegendreRules, CommonAxisScaleLeavesTheRuleUnchanged) {
  auto reference=pol::legendre<double>({4,2,1},identity(),12);
  for (double scale : {1e-200,1e200}) {
    auto rule=pol::legendre<double>({4*scale,2*scale,scale},identity(),12);
    ASSERT_EQ(reference.size(),rule.size());
    for (std::size_t i=0;i<rule.size();++i) {
      EXPECT_LT(tmech::norm(tmech::tensor<double,3,1>{reference[i].xi-rule[i].xi}),1e-13);
      EXPECT_NEAR(reference[i].weight,rule[i].weight,1e-13);
    }
  }
}
TEST(LegendreRules, RejectsInvalidAndUnresolvableGeometry) {
  EXPECT_THROW((void)pol::legendre<double>({0,1,1},identity(),12),std::invalid_argument);
  EXPECT_THROW((void)pol::legendre<double>({1,1,1},identity(),1),std::invalid_argument);
  EXPECT_THROW((void)pol::legendre<double>({1e300,1,1e-300},identity(),12),std::invalid_argument);
}
TEST(LegendreRules, GradedProlateCoordinatesRetainAccuracyAtLargeAspectRatios) {
  auto check = []<typename T>(T aspect, double tolerance) {
    auto R = tmech::tensor<T,3,2>{tmech::eye<T,3,2>()};
    auto rule = pol::legendre<T>({aspect,T{1},T{1}},R,12);
    double total = 0;
    for (auto const& node : rule) total += static_cast<double>(node.weight);
    EXPECT_NEAR(total,1,tolerance);
  };
  check(1e12,1e-10);
  check(1e4f,2e-6);
}
TEST(LegendreRules, RejectsInvalidRatiosBeforeComputingNodeCount) {
  for (double ratio : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), 0., -1.})
    EXPECT_THROW((pol::azimuth_count<double, pol::azimuth_mapping::balanced>(ratio, 32)), std::invalid_argument);
}
TEST(LegendreRules, RejectsOrdersBeforeNodeCountMultiplicationCanOverflow) {
  auto const order = std::numeric_limits<std::size_t>::max()/4 + 1;
  EXPECT_THROW((void)pol::legendre<double>({std::numeric_limits<double>::infinity(),1,1},identity(),order),std::invalid_argument);
  EXPECT_THROW((void)pol::legendre<double>({1,1,1},identity(),order),std::invalid_argument);
  EXPECT_THROW((void)pol::legendre<double>({1e12,1,1},identity(),250000),std::invalid_argument);
}

TEST(LegendreRules, MirroredNodesAndGradedMassConverge) {
  EXPECT_THROW(pol::gauss_legendre<double>(0), std::invalid_argument);
  for (auto n : {3u, 12u, 64u}) {
    auto points = pol::gauss_legendre<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_EQ(points[i].first, -points[n - 1 - i].first);
      EXPECT_EQ(points[i].second, points[n - 1 - i].second);
    }
  }
  double previous = 1;
  for (auto n : {2u, 4u, 12u}) {
    double mass = 0;
    for (auto const& q : pol::legendre<double>({1.26, 1, 1}, identity(), n)) mass += q.weight;
    EXPECT_LT(std::abs(mass - 1), previous);
    previous = std::abs(mass - 1);
  }
  EXPECT_LT(previous, 1e-12);
}

} // namespace
