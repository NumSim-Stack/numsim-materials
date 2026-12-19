#include <gtest/gtest.h>
#include "numsim-materials/core/polarisation.h"
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/core/tensor_space.h"
#include "numsim-materials/mean_field/eshelby_polarisation.h"
#include "numsim-materials/core/traits.h"
#include "test_support.h"
namespace {
namespace nm = numsim::materials;
using tensor4=tmech::tensor<double,3,4>;
using nm::test::relative;
TEST(PolarisationDerivative, MatchesActualDiscreteRule) {
  tensor4 C = nm::isotropic_stiffness<double, 3>(3, 1);
  C(0, 0, 0, 0) += 2;
  C(0, 0, 1, 1) += 0.3; // Minor symmetry only: no symmetric-Jacobian assumption.
  auto rule = nm::polarisation::rule<double>({1, 2, 4}, tmech::tensor<double, 3, 2>{tmech::eye<double, 3, 2>()},
                                             {nm::polarisation::quadrature::lebedev, 41, nm::polarisation::azimuth_mapping::balanced});
  auto [P, dP] = nm::polarisation::hill_with_derivative<double>(rule, C);
  EXPECT_LT(relative(P, nm::polarisation::hill<double>(rule, C)), 1e-14);
  nm::tensor_space<double, 3> space({4, nm::tensor_symmetry::minor});
  std::array<double, 36 * 36> matrix{};
  space.pack_derivative(space, dP.raw_data(), matrix.data());
  for (std::size_t col = 0; col < 36; ++col) {
    std::array<double, 36> unit{};
    unit[col] = 1;
    tensor4 H, expected;
    space.unpack(unit.data(), H.raw_data());
    space.unpack(matrix.data() + 36 * col, expected.raw_data());
    double const h = 1e-5;
    tensor4 fd =
        (nm::polarisation::hill<double>(rule, tensor4{C + h * H}) - nm::polarisation::hill<double>(rule, tensor4{C - h * H})) / (2 * h);
    EXPECT_LT(tmech::norm(tensor4{fd - expected}), 1e-9) << col;
  }
}

TEST(PolarisationDerivative, AnalyticalEshelbyValuesAndModulusPartials) {
  using policy = nm::material_policy_default;
  using parameters = policy::ParameterHandler;
  using spec = nm::object_spec<parameters>;
  namespace mf = nm::mean_field;
  parameters cylinder, spheroid, ellipsoid;
  cylinder.insert<std::vector<double>>("direction", {1, 2, 3});
  spheroid.insert<double>("aspect_ratio", 4.);
  spheroid.insert<std::vector<double>>("direction", {2, -1, 3});
  ellipsoid.insert<std::vector<double>>("semi_axes", {1, 2, 4});
  for (auto const &geometry : {spec{"sphere", {}}, spec{"cylinder", cylinder}, spec{"spheroid", spheroid}, spec{"ellipsoid", ellipsoid}}) {
    SCOPED_TRACE(geometry.type);
    auto const shape = mf::shape_registry<policy>().make(geometry);
    mf::eshelby_polarisation<policy> const analytical(*shape);
    auto direct = [&](double K, double G) {
      tensor4 const compliance{tmech::inv(nm::isotropic_stiffness<double, 3>(K, G))};
      return tensor4{tmech::dcontract(shape->eshelby(nm::poisson_ratio(K, G)), compliance)};
    };
    for (double K : {0.25, 3., 12.}) {
      constexpr double G = 1.25, h = 1e-5;
      tensor4 P, dK, dG;
      analytical.evaluate(P, K, G, &dK, &dG);
      EXPECT_LT(relative(P, direct(K, G)), 1e-12);
      tensor4 const bulk{(direct(K + h, G) - direct(K - h, G)) / (2 * h)};
      tensor4 const shear{(direct(K, G + h) - direct(K, G - h)) / (2 * h)};
      EXPECT_LT(relative(dK, bulk), 1e-7);
      EXPECT_LT(relative(dG, shear), 1e-7);
    }
    tensor4 P, dK, dG;
    EXPECT_NO_THROW(analytical.evaluate(P, 1e-200, 1e-200));
    EXPECT_THROW(analytical.evaluate(P, 1e-200, 1e-200, &dK, &dG), nm::cutback_error);
    EXPECT_THROW(analytical.evaluate(P, 1., 0.), nm::cutback_error);
    EXPECT_THROW(analytical.evaluate(P, -4., 3.), nm::cutback_error);
    analytical.evaluate(P, 3., -0.5);
    auto const rule = shape->polarisation_rule({nm::polarisation::quadrature::legendre, 20, nm::polarisation::azimuth_mapping::balanced});
    EXPECT_LT(relative(P, nm::polarisation::hill<double>(rule, nm::isotropic_stiffness<double, 3>(3., -0.5))), 1e-10);
  }
}

TEST(PolarisationDerivative, InvalidAcousticMatricesGiveCutbacksAtAnyScale) {
  auto const rule = nm::polarisation::lebedev<double>({1, 1, 1}, tmech::tensor<double, 3, 2>{tmech::eye<double, 3, 2>()}, 3);
  tensor4 C;
  EXPECT_THROW((void)nm::polarisation::hill<double>(rule, C), nm::cutback_error);
  EXPECT_THROW((void)nm::polarisation::hill_with_derivative<double>(rule, C), nm::cutback_error);
  C = nm::sym_identity<double, 3>();
  C(0, 0, 0, 0) = 1e-20;
  EXPECT_THROW((void)nm::polarisation::hill<double>(rule, C), nm::cutback_error);
  // The inverse still fits, but the quadratic derivative does not.
  C = 1e-200 * nm::sym_identity<double, 3>();
  EXPECT_NO_THROW((void)nm::polarisation::hill<double>(rule, C));
  EXPECT_THROW((void)nm::polarisation::hill_with_derivative<double>(rule, C), nm::cutback_error);
  for (double scale : {1e-120, 1e120}) {
    C = scale * nm::sym_identity<double, 3>();
    auto const P = nm::polarisation::hill<double>(rule, C);
    EXPECT_NEAR(P(0, 0, 0, 0) * scale, 1. / 3, 1e-14);
  }
}

} // namespace
