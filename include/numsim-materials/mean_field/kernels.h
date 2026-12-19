#ifndef NUMSIM_MATERIALS_MEAN_FIELD_KERNELS_H
#define NUMSIM_MATERIALS_MEAN_FIELD_KERNELS_H

#include <cmath>
#include <ranges>
#include <map>
#include <memory>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tmech/tmech.h>
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/core/isotropize.h"
#include "numsim-materials/core/object_spec.h"
#include "numsim-materials/core/parameter_helpers.h"
#include "numsim-materials/core/polarisation.h"
#include "numsim-materials/core/tensor_identities.h"
#include "numsim-materials/mean_field/kernel.h"
#include "numsim-materials/mean_field/self_consistent_kernel.h"
#include "numsim-materials/core/errors.h"

namespace numsim::materials::mean_field {

namespace detail {

/// The dilute concentration of a phase C_r in a reference medium: (I + S : C_ref^-1 : (C_r - C_ref))^-1.
template <typename T>
tmech::tensor<T, 3, 4> dilute(tmech::tensor<T, 3, 4> const &S, tmech::tensor<T, 3, 4> const &C_ref_inv, tmech::tensor<T, 3, 4> const &C_ref,
                              tmech::tensor<T, 3, 4> const &C) {
  return tmech::inv(sym_identity<T, 3>() + tmech::dcontract(S, tmech::tensor<T, 3, 4>{tmech::dcontract(C_ref_inv, tmech::tensor<T, 3, 4>{C - C_ref})}));
}

} // namespace detail

/// Equal strain: A_r = I.
template <typename Traits>
class voigt final : public kernel_base<voigt<Traits>, Traits> {
public:
  using base = kernel_base<voigt<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit voigt(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {false, false}; }
  void concentrations(std::span<phase_view<value_type> const>, std::span<tensor4> A) override {
    for (auto &a : A)
      a = sym_identity<value_type, 3>();
  }
};

/// Equal stress weighted with equal strain: A_r = (1 - w) I + w C_r^-1 : C_R, C_R = (sum_r c_r C_r^-1)^-1;
/// Reuss w = 1, Hill w = 1/2.
template <typename Traits>
class reuss_hill_base {
protected:
  using value_type = typename Traits::value_type;
  using tensor4 = tmech::tensor<value_type, 3, 4>;
  static void compute(value_type w, std::span<phase_view<value_type> const> phases, std::span<tensor4> A) {
    std::vector<tensor4> C_inv(phases.size());
    tensor4 compliance;
    for (auto const& [phase, inverse] : std::views::zip(phases, C_inv)) {
      inverse = tmech::inv(*phase.tangent);
      compliance += phase.fraction * inverse;
    }
    tensor4 const C_R{tmech::inv(compliance)};
    for (auto const& [a, inverse] : std::views::zip(A, C_inv))
      a = (1 - w) * sym_identity<value_type, 3>() + w * tmech::dcontract(inverse, C_R);
  }
};

template <typename Traits>
class reuss final : public kernel_base<reuss<Traits>, Traits>, reuss_hill_base<Traits> {
public:
  using base = kernel_base<reuss<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit reuss(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, false}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    reuss_hill_base<Traits>::compute(value_type{1}, phases, A);
  }
};

template <typename Traits>
class hill final : public kernel_base<hill<Traits>, Traits>, reuss_hill_base<Traits> {
public:
  using base = kernel_base<hill<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit hill(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, false}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    reuss_hill_base<Traits>::compute(value_type{0.5}, phases, A);
  }
};

/// Every inclusion alone in the matrix (the first phase): A_r = T_r from the phase's Eshelby tensor and
/// A_m = (I - sum_r c_r T_r) / c_m, so that the phase strains average to the composite strain.
template <typename Traits>
class dilute final : public kernel_base<dilute<Traits>, Traits> {
public:
  using base = kernel_base<dilute<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit dilute(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, true}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    auto const &Cm{*phases[0].tangent};
    tensor4 const Cm_inv{tmech::inv(Cm)};
    tensor4 rest{sym_identity<value_type, 3>()};
    for (std::size_t r{1}; r < phases.size(); ++r) {
      A[r] = detail::dilute(*phases[r].eshelby, Cm_inv, Cm, *phases[r].tangent);
      rest -= phases[r].fraction * A[r];
    }
    A[0] = rest / phases[0].fraction;
  }
};

/// The inclusions in the matrix strain: A_m = (c_m I + sum_r c_r T_r)^-1, A_r = T_r : A_m.
template <typename Traits>
class mori_tanaka final : public kernel_base<mori_tanaka<Traits>, Traits> {
public:
  using base = kernel_base<mori_tanaka<Traits>, Traits>;
  using typename kernel<Traits>::value_type;
  using typename kernel<Traits>::tensor4;
  explicit mori_tanaka(typename base::parameter_handler p) : base(std::move(p)) {}
  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, true}; }
  void concentrations(std::span<phase_view<value_type> const> phases, std::span<tensor4> A) override {
    auto const &Cm{*phases[0].tangent};
    tensor4 const Cm_inv{tmech::inv(Cm)};
    tensor4 sum{phases[0].fraction * sym_identity<value_type, 3>()};
    for (std::size_t r{1}; r < phases.size(); ++r) {
      A[r] = detail::dilute(*phases[r].eshelby, Cm_inv, Cm, *phases[r].tangent);
      sum += phases[r].fraction * A[r];
    }
    A[0] = tmech::inv(sum);
    for (std::size_t r{1}; r < phases.size(); ++r)
      A[r] = tmech::dcontract(tensor4{A[r]}, A[0]);
  }
};

} // namespace numsim::materials::mean_field

#endif // NUMSIM_MATERIALS_MEAN_FIELD_KERNELS_H
