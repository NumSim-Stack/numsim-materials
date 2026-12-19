#ifndef NUMSIM_MATERIALS_DRIVER_TANGENT_ERROR_H
#define NUMSIM_MATERIALS_DRIVER_TANGENT_ERROR_H

#include <limits>
#include <tmech/tmech.h>

namespace numsim::materials::detail {

/// Compare the trial tangent with central differences in the given orthonormal basis.
/// evaluate_stress reuses graph storage, so snapshot the positive side before the negative evaluation.
template <typename T, typename Basis, typename Evaluate>
T tangent_error(tmech::tensor<T, 3, 2> const &x, tmech::tensor<T, 3, 2> const &stress,
                tmech::tensor<T, 3, 4> const &tangent, T h, Basis const &basis, Evaluate evaluate_stress) {
  using tensor2 = tmech::tensor<T, 3, 2>;
  using tensor4 = tmech::tensor<T, 3, 4>;
  tensor4 fd{};
  try {
    for (auto const &E : basis) {
      tensor2 const plus{evaluate_stress(tensor2{x + h * E})};
      auto const &minus{evaluate_stress(tensor2{x - h * E})};
      fd += tmech::otimes(tensor2{(plus - minus) / (2 * h)}, E);
    }
  } catch (...) {
    try {
      evaluate_stress(x);
    } catch (...) { // Keep the original exception. A failed trial evaluation blocks accept().
    }
    throw;
  }
  evaluate_stress(x);

  // Roundoff of the differences is about eps |stress| / h per direction.
  auto const noise{static_cast<T>(basis.size()) * std::numeric_limits<T>::epsilon() * tmech::norm(stress) / h};
  auto const scale{tmech::norm(fd) + noise};
  // At zero stress with exactly zero reference tangent, use the absolute error.
  auto const error{tmech::norm(tensor4{fd - tangent})};
  return scale == T{} ? error : error / scale;
}

} // namespace numsim::materials::detail

#endif // NUMSIM_MATERIALS_DRIVER_TANGENT_ERROR_H
