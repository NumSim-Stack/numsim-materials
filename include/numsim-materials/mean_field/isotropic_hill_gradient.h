#ifndef NUMSIM_MATERIALS_ISOTROPIC_HILL_GRADIENT_H
#define NUMSIM_MATERIALS_ISOTROPIC_HILL_GRADIENT_H

#include "numsim-materials/core/polarisation.h"

namespace numsim::materials::mean_field {

/// Geometry moments of the discrete Hill gradient at isotropic reference media.
/// The inverse acoustic tensor splits into transverse and longitudinal parts,
/// so G = A / mu + B / (K + 4 mu / 3). Integrate the three coefficients of
/// -G:H:G once. H remains an arbitrary minor-symmetric perturbation.
template<class T>
class isotropic_hill_gradient {
  using tensor2 = tmech::tensor<T, 3, 2>;
  using tensor4 = tmech::tensor<T, 3, 4>;
  using tensor8 = tmech::tensor<T, 3, 8>;
  tensor8 transverse, mixed, longitudinal;

  static auto sandwich(tensor4 const &left, tensor4 const &right) {
    // Both factors have major symmetry at the isotropic reference.
    return tmech::outer_product<tmech::sequence<1, 2, 5, 6>, tmech::sequence<3, 4, 7, 8>>(left, right);
  }

public:
  explicit isotropic_hill_gradient(std::span<polarisation::node<T> const> rule) {
    auto const &I = sym_identity<T, 3>();
    for (auto const &[xi, w] : rule) {
      tensor2 const xx{tmech::otimes(xi, xi) / tmech::dot(xi, xi)};
      tensor2 const orthogonal{tmech::eye<T, 3, 2>() - xx};
      tensor4 const X{tmech::otimesu(orthogonal, xx)};
      tensor4 const A{tmech::dcontract(I, tensor4{tmech::dcontract(X, I)})};
      tensor4 const B{tmech::otimes(xx, xx)};
      tensor4 const wA{w * A}, wB{w * B};
      transverse -= sandwich(wA, A);
      mixed -= sandwich(wA, B) + sandwich(wB, A);
      longitudinal -= sandwich(wB, B);
    }
  }

  void evaluate(tensor8 &out, T shear, T axial) const {
    T const a = T{1} / shear, b = T{1} / axial;
    out = (a * a) * transverse + (a * b) * mixed + (b * b) * longitudinal;
  }
};

} // namespace numsim::materials::mean_field
#endif
