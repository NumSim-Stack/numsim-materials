#ifndef NUMSIM_MATERIALS_UMAT_FINITE_STRAIN_CONVERSION_H
#define NUMSIM_MATERIALS_UMAT_FINITE_STRAIN_CONVERSION_H

#include <cmath>
#include <stdexcept>

#include "numsim-materials/umat/tensor_conversion.h"

namespace numsim::materials::umat {

enum class finite_stress_measure { cauchy, second_piola };

template <typename T>
struct deformation_gradients {
  const T* old_value{nullptr};
  const T* new_value{nullptr};
  finite_stress_measure measure{finite_stress_measure::cauchy};
  bool elastic_only{false};
};

template <typename T>
tmech::tensor<T, 3, 2> read_deformation_gradient(const T* column_major) {
  tmech::tensor<T, 3, 2> F;
  for (std::size_t j = 0; j < 3; ++j)
    for (std::size_t i = 0; i < 3; ++i) F(i, j) = column_major[i + 3 * j];
  return F;
}

/// Abaqus wants Cauchy stress and the zero-spin variation of Kirchhoff stress
/// divided by J. CalculiX wants second Piola stress and its variation with
/// respect to Green-Lagrange strain. Both use the same material-point P and
/// dP/dF. One unit of engineering shear has off-diagonal entries of 1/2.
template <typename T>
void finite_host_response(const tmech::tensor<T, 3, 2>& F, T J,
                          const tmech::tensor<T, 3, 2>& P,
                          const tmech::tensor<T, 3, 4>& A,
                          finite_stress_measure measure, T* stress, T* tangent) {
  using tensor2 = tmech::tensor<T, 3, 2>;
  const bool cauchy = measure == finite_stress_measure::cauchy;
  tensor2 inverse, host_stress;
  if (cauchy) {
    host_stress = P * tmech::trans(F) / J;
  } else {
    inverse = tmech::inv(F);
    host_stress = inverse * P;
  }
  stress_to_buffer(host_stress, stress);
  for (std::size_t column = 0; column < canonical_width; ++column) {
    T unit[canonical_width]{};
    unit[column] = T{1};
    const auto increment = strain_from_buffer(unit);
    tensor2 dF, dP, derivative;
    if (cauchy) {
      dF = increment * F;
    } else {
      dF = tmech::trans(inverse) * increment;
    }
    dP = tmech::dcontract(A, dF);
    if (cauchy) {
      derivative = (dP * tmech::trans(F) + P * tmech::trans(dF)) / J;
    } else {
      derivative = inverse * (dP - dF * host_stress);
    }
    stress_to_buffer(derivative, tangent + column * canonical_width);
  }
  for (std::size_t i = 0; i < canonical_width; ++i)
    if (!std::isfinite(stress[i]))
      throw std::runtime_error("finite-strain host stress is non-finite");
  for (std::size_t i = 0; i < canonical_width * canonical_width; ++i)
    if (!std::isfinite(tangent[i]))
      throw std::runtime_error("finite-strain host tangent is non-finite");
}

}  // namespace numsim::materials::umat

#endif  // NUMSIM_MATERIALS_UMAT_FINITE_STRAIN_CONVERSION_H
