#ifndef NUMSIM_MATERIALS_ESHELBY_POLARISATION_H
#define NUMSIM_MATERIALS_ESHELBY_POLARISATION_H

#include "numsim-materials/core/errors.h"
#include "numsim-materials/mean_field/shapes.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace numsim::materials::mean_field {

/// For a fixed inclusion in an isotropic medium the transverse and longitudinal
/// acoustic projectors give P = A/G + L/(K + 4G/3). Recover A and L exactly
/// from the shape's analytical S(nu) at two unit-shear reference media.
template<class Traits>
class eshelby_polarisation {
  using T = typename Traits::value_type;
  using tensor4 = tmech::tensor<T, 3, 4>;
  tensor4 A, L;

public:
  explicit eshelby_polarisation(shape<Traits> const &inclusion) {
    auto const &V = vol_projector<T, 3>();
    auto const &D = dev_projector<T, 3>();
    // P = S : (V/(3K) + D/(2G)). At nu=0 and 1/3, K=2/3 and 8/3.
    tensor4 const half{inclusion.eshelby(T{0}) / T{2}};
    tensor4 const quarter{tmech::dcontract(inclusion.eshelby(T{1} / T{3}), tensor4{V / T{8} + D / T{2}})};
    A = T{2} * quarter - half;
    L = T{4} * (half - quarter);
  }

  /// Newton trials can be indefinite. Reject singular acoustic modes, without
  /// requiring a positive bulk modulus or inverting the full stiffness.
  void evaluate(tensor4 &P, T K, T G, tensor4 *dK = nullptr, tensor4 *dG = nullptr) const {
    constexpr T ratio = T{4} / T{3};
    T const axial = K + ratio * G;
    auto const [small, large] = std::minmax({std::abs(G), std::abs(axial)});
    if (!std::isfinite(G) || !std::isfinite(axial) || !(small > std::numeric_limits<T>::epsilon() * large) ||
        !std::isfinite(T{1} / small))
      throw cutback_error("self_consistent: singular or non-finite isotropic acoustic tensor");
    T const a = T{1} / G, b = T{1} / axial;
    P = a * A + b * L;
    // A representable polarisation can still have unrepresentable derivatives.
    if (((dK || dG) && !std::isfinite(b * b)) ||
        (dG && (!std::isfinite(a * a) || !std::isfinite(ratio * b * b))))
      throw cutback_error("self_consistent: non-finite isotropic polarisation derivative");
    if (dK) *dK = -(b * b) * L;
    if (dG) *dG = -(a * a) * A - (ratio * b * b) * L;
  }
};

} // namespace numsim::materials::mean_field
#endif
