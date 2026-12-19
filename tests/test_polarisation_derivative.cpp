#include <gtest/gtest.h>
#include "numsim-materials/core/polarisation.h"
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/core/tensor_space.h"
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
} // namespace
