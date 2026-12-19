#ifndef NUMSIM_MATERIALS_CORE_POLARISATION_H
#define NUMSIM_MATERIALS_CORE_POLARISATION_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include "numsim-materials/core/errors.h"
#include <utility>
#include <vector>

#include <tmech/tmech.h>
#include "numsim-materials/core/lebedev.h"
#include "numsim-materials/core/tensor_identities.h"

/// Hill's polarisation tensor P of an ellipsoid in an anisotropic medium C (S = P : C):
/// P = (a1 a2 a3 / 4 pi) int_{|xi| = 1} sym[xi_j N_ik xi_l] / |A xi|^3 dS, N = (C_ijkl xi_j xi_l)^-1,
/// as a quadrature rule of directions that depends on the shape only.
namespace numsim::materials::polarisation {

template <typename T>
struct node {
  tmech::tensor<T, 3, 1> xi;
  T weight;
};

enum class azimuth_mapping { none, balanced, flat_weight };

inline constexpr std::size_t max_rule_nodes{1'000'000};

/// A mapped trapezoid needs to resolve both the geometric weight and the angular change of Gamma.
template <typename T, azimuth_mapping Mapping>
T azimuth_stretch(T ratio) {
  if constexpr (Mapping == azimuth_mapping::none)
    return T{1};
  if constexpr (Mapping == azimuth_mapping::flat_weight)
    return ratio;
  return std::sqrt(ratio);
}

template <typename T, azimuth_mapping Mapping>
std::size_t azimuth_count(T ratio, std::size_t minimum, std::size_t polar_points = 1) {
  // A NaN resolution bypasses the upper bound and cannot be converted to size_t.
  if (!(ratio > 0) || !std::isfinite(ratio))
    throw std::invalid_argument("polarisation: azimuth ratio must be finite and positive");
  T const contrast{std::max(ratio, T{1} / ratio)};
  // The mapped weight varies over width s / ratio, while the direction varies over width 1 / s.
  T const resolution{Mapping == azimuth_mapping::balanced ? std::sqrt(contrast) : contrast};
  if (polar_points == 0 || minimum > max_rule_nodes / polar_points || 32 * resolution > T(max_rule_nodes / polar_points))
    throw std::invalid_argument("polarisation: azimuth rule exceeds one million directions; reduce the axis ratio or change the mapping");
  std::size_t count{std::max(minimum, static_cast<std::size_t>(std::ceil(32 * resolution)))};
  if (count % 2)
    ++count;
  if (count > max_rule_nodes / polar_points)
    throw std::invalid_argument("polarisation: azimuth rule exceeds one million directions; reduce the axis ratio or change the mapping");
  return count;
}

/// Gauss-Legendre nodes and weights on [-1, 1].
template <typename T>
std::vector<std::pair<T, T>> gauss_legendre(std::size_t n) {
  if (!n || n > max_rule_nodes)
    throw std::invalid_argument("gauss_legendre: invalid order");
  std::vector<std::pair<T, T>> points(n);
  auto polynomial = [n](T x) {
    T p0{1}, p1{x};
    for (std::size_t k{2}; k <= n; ++k) {
      T const p2{((2 * T(k) - 1) * x * p1 - (T(k) - 1) * p0) / T(k)};
      p0 = p1;
      p1 = p2;
    }
    return std::pair{p1, T(n) * (x * p1 - p0) / (x * x - 1)};
  };
  for (std::size_t i{0}; i < (n + 1) / 2; ++i) {
    T x{std::cos(std::numbers::pi_v<T> * (T(i) + T{0.75}) / (T(n) + T{0.5}))};
    bool converged = false;
    for (int step = 0; step < 100; ++step) {
      auto const [value, derivative] = polynomial(x);
      T const dx = value / derivative;
      x -= dx;
      if (!std::isfinite(x)) break;
      if (std::abs(dx) <= 4 * std::numeric_limits<T>::epsilon()) {
        converged = true;
        break;
      }
    }
    if (!converged) throw std::runtime_error("gauss_legendre: root iteration failed");
    if (i == n - 1 - i) x = 0;
    T const dp = polynomial(x).second;
    T const weight = 2 / ((1 - x * x) * dp * dp);
    if (!(weight > 0 && std::isfinite(weight))) throw std::runtime_error("gauss_legendre: invalid weight");
    points[i] = {x, weight};
    points[n - 1 - i] = {-x, weight};
  }
  return points;
}

/// The m-th of n trapezoid points in u, tan(phi) = stretch tan(u) gathering them towards phi = pi / 2:
/// cos(phi), sin(phi) and the step in phi.
template <typename T>
std::array<T, 3> azimuth_point(std::size_t m, std::size_t n, T stretch) {
  T const u{2 * std::numbers::pi_v<T> * T(m) / T(n)}, cu{std::cos(u)}, su{std::sin(u)};
  T const d{cu * cu + stretch * stretch * su * su};
  return {cu / std::sqrt(d), stretch * su / std::sqrt(d), 2 * std::numbers::pi_v<T> / T(n) * stretch / d};
}

namespace detail {
template<class T>
using medium = tmech::tensor<T, 3, 4>;
template<class T>
using gradient = tmech::tensor<T, 3, 8>;

/// Scale extreme magnitudes before inversion. Bound conditioning with the Frobenius norms.
/// Do not assume a symmetric or positive definite Newton trial medium.
template<class T>
auto acoustic_inverse(tmech::tensor<T, 3, 2> K, std::size_t index) {
  auto fail = [index] {
    throw cutback_error("polarisation: singular or non-finite acoustic matrix at direction " + std::to_string(index));
  };
  // Keep the 3x3 determinant in range without dividing every ordinary matrix.
  T largest{};
  for (std::size_t i = 0; i < 9; ++i)
    largest = std::max(largest, std::abs(K.raw_data()[i]));
  if (!(largest > 0) || !std::isfinite(largest)) fail();
  constexpr int threshold = std::numeric_limits<T>::max_exponent / 4;
  bool const rescale = largest < std::ldexp(T{1}, -threshold) || largest > std::ldexp(T{1}, threshold);
  if (rescale) K /= largest;
  auto const det = tmech::det(K);
  if (!std::isfinite(det) || det == 0) fail();
  tmech::tensor<T, 3, 2> N{tmech::inv(K)};
  constexpr T limit = T{1} / std::numeric_limits<T>::epsilon();
  if (!(tmech::dcontract(K, K) * tmech::dcontract(N, N) < limit * limit)) fail();
  if (rescale) {
    N /= largest;
    for (std::size_t i = 0; i < 9; ++i)
      if (!std::isfinite(N.raw_data()[i])) fail();
  }
  return N;
}

template<bool Differentiate, class T>
void evaluate(std::span<node<T> const> rule, medium<T> const& C, medium<T>* P, gradient<T>* dP) {
  using tensor2 = tmech::tensor<T, 3, 2>;
  using tensor4 = medium<T>;
  tensor4 const Ct{tmech::basis_change<tmech::sequence<1, 3, 2, 4>>(C)};
  auto const& Is{sym_identity<T, 3>()};
  if (P) P->fill(0);
  if constexpr (Differentiate) dP->fill(0);
  for (std::size_t i = 0; i < rule.size(); ++i) {
    auto const& [xi, w] = rule[i];
    tensor2 const xx{tmech::otimes(xi, xi)};
    auto const N = acoustic_inverse<T>(tensor2{tmech::dcontract(Ct, xx)}, i);
    if constexpr (Differentiate) {
      tensor4 const X{tmech::otimesu(N, xx)};
      tensor4 const G{tmech::dcontract(Is, tensor4{tmech::dcontract(X, Is)})};
      tensor4 const weighted{w * G};
      if (P) *P += weighted;
      // dP_ijklmnop -= w G_ijmn G_opkl, with no major symmetry assumption.
      tensor4 const right{tmech::basis_change<tmech::sequence<3, 4, 1, 2>>(G)};
      *dP -= tmech::outer_product<tmech::sequence<1, 2, 5, 6>, tmech::sequence<3, 4, 7, 8>>(weighted, right);
    } else {
      *P += w * tmech::otimesu(N, xx);
    }
  }
  if constexpr (!Differentiate)
    *P = tmech::dcontract(Is, tensor4{tmech::dcontract(*P, Is)});
  // The inverse can be representable while its weighted sum or quadratic derivative overflows.
  auto check_finite = [](auto const& tensor) {
    for (std::size_t i = 0; i < tensor.size(); ++i)
      if (!std::isfinite(tensor.raw_data()[i]))
        throw cutback_error("polarisation: non-finite Hill tensor or derivative");
  };
  if (P) check_finite(*P);
  if constexpr (Differentiate) check_finite(*dP);
}
} // namespace detail

template<class T>
[[nodiscard]] detail::medium<T> hill(std::span<node<T> const> rule, detail::medium<T> const& C) {
  detail::medium<T> P;
  detail::evaluate<false, T>(rule, C, &P, nullptr);
  return P;
}

/// For fixed directions dG[H] = -G : H : G. Write into caller-owned tmech storage.
template<class T>
void hill_with_derivative_into(std::span<node<T> const> rule, detail::medium<T> const& C,
                               detail::medium<T>& P, detail::gradient<T>& dP) {
  detail::evaluate<true, T>(rule, C, &P, &dP);
}

template<class T>
void hill_derivative_into(std::span<node<T> const> rule, detail::medium<T> const& C, detail::gradient<T>& dP) {
  detail::evaluate<true, T>(rule, C, nullptr, &dP);
}

template<class T>
[[nodiscard]] auto hill_with_derivative(std::span<node<T> const> rule, detail::medium<T> const& C) {
  std::pair<detail::medium<T>, detail::gradient<T>> result;
  hill_with_derivative_into<T>(rule, C, result.first, result.second);
  return result;
}

/// The frame axes R e_i and the semi-axes by size, largest first; at most one may be infinite.
template <typename T>
std::pair<std::array<tmech::tensor<T, 3, 1>, 3>, std::array<std::size_t, 3>> frame(std::array<T, 3> const &a, tmech::tensor<T, 3, 2> const &R) {
  for (auto const x : a)
    if (!(x > 0))
      throw std::invalid_argument("polarisation: semi-axes must be positive");
  std::array<tmech::tensor<T, 3, 1>, 3> e;
  for (std::size_t i{0}; i < 3; ++i) {
    tmech::tensor<T, 3, 1> ei;
    ei(i) = 1;
    e[i] = R * ei;
  }
  std::array<std::size_t, 3> idx{0, 1, 2};
  std::ranges::sort(idx, [&](std::size_t i, std::size_t j) { return a[i] > a[j]; });
  if (std::isinf(a[idx[1]]))
    throw std::invalid_argument("polarisation: at most one semi-axis may be infinite");
  return {e, idx};
}

/// Only axis ratios enter the rule. Keep one infinite cylinder axis and reject ratios too narrow
/// to resolve when forming polar angles in floating point.
template <typename T>
std::array<T, 3> normalised_axes(std::array<T, 3> a, std::array<std::size_t, 3> const &idx) {
  T const scale{a[std::isinf(a[idx[0]]) ? idx[1] : idx[0]]};
  for (auto &axis : a)
    if (std::isfinite(axis)) {
      axis /= scale;
      if (axis < 64 * std::numeric_limits<T>::epsilon())
        throw std::invalid_argument("polarisation: semi-axis ratio is too small to resolve");
    }
  return a;
}

/// Infinite cylinder: (1 / 2 pi) int a_q a_r / (a_q^2 cos^2 + a_r^2 sin^2) Gamma dphi across the axis,
/// with at least n points, increased for an elliptic cross section.
template <typename T, azimuth_mapping Mapping = azimuth_mapping::balanced>
std::vector<node<T>> cylinder(T aq, T ar, tmech::tensor<T, 3, 1> const &eq, tmech::tensor<T, 3, 1> const &er, std::size_t n) {
  if (!(std::isfinite(aq) && std::isfinite(ar) && aq > 0 && ar > 0))
    throw std::invalid_argument("polarisation: cylinder semi-axes must be finite and positive");
  T const scale{std::max(aq, ar)};
  aq /= scale;
  ar /= scale;
  if (std::min(aq, ar) < 64 * std::numeric_limits<T>::epsilon())
    throw std::invalid_argument("polarisation: semi-axis ratio is too small to resolve");
  T const ratio{aq / ar}, stretch{azimuth_stretch<T, Mapping>(ratio)};
  n = azimuth_count<T, Mapping>(ratio, n);
  std::vector<node<T>> rule;
  rule.reserve(n);
  for (std::size_t m{0}; m < n; ++m) {
    auto const [cp, sp, dphi]{azimuth_point(m, n, stretch)};
    rule.push_back({tmech::tensor<T, 3, 1>{cp * eq + sp * er}, aq * ar / (aq * aq * cp * cp + ar * ar * sp * sp) * dphi / (2 * std::numbers::pi_v<T>)});
  }
  return rule;
}

/// Ellipsoid with semi-axes a in its frame, R taking the frame to the global one; one semi-axis may be infinite.
/// Gauss-Legendre in the polar angle on panels graded towards the weight's peak, trapezoid in the azimuth.
template <typename T, azimuth_mapping Mapping = azimuth_mapping::balanced>
[[nodiscard]] std::vector<node<T>> legendre(std::array<T, 3> const &a, tmech::tensor<T, 3, 2> const &R, std::size_t order) {
  constexpr T pi{std::numbers::pi_v<T>};
  if (order < 2)
    throw std::invalid_argument("polarisation: the quadrature order must be at least two");
  if (order > max_rule_nodes / 4)
    throw std::invalid_argument("polarisation: quadrature order exceeds the one-million-node limit");
  auto const [e, idx]{frame(a, R)};
  auto const axes{normalised_axes(a, idx)};
  if (std::isinf(a[idx[0]]))
    return cylinder<T, Mapping>(axes[idx[1]], axes[idx[2]], e[idx[1]], e[idx[2]], 4 * order);
  std::vector<node<T>> rule;
  T const a_max{axes[idx[0]]}, a_mid{axes[idx[1]]}, a_min{axes[idx[2]]};
  bool const prolate{a_mid / a_min <= a_max / a_mid}; // peak on the equator of the longest axis, else at the shortest pole
  std::size_t const p{prolate ? idx[0] : idx[2]}, q{prolate ? idx[1] : idx[0]}, r{prolate ? idx[2] : idx[1]};
  T const ratio{axes[q] / axes[r]}, stretch{azimuth_stretch<T, Mapping>(ratio)}, scale{a_min / a_max};

  std::vector<T> edges{0}; // distances from the peak, doubling from the peak's width
  for (T x{scale}; x < pi / 4; x *= 2)
    edges.push_back(x);
  edges.push_back(pi / 2);
  std::size_t const panels{edges.size() - 1};
  if (order > max_rule_nodes / panels)
    throw std::invalid_argument("polarisation: polar rule exceeds one million directions");
  std::size_t const polar_points{panels * order};
  std::size_t const azimuth{azimuth_count<T, Mapping>(ratio, 4 * order, polar_points)};
  rule.reserve(polar_points * azimuth);
  auto const gl{gauss_legendre<T>(order)};
  T const det{axes[0] * axes[1] * axes[2]};
  for (std::size_t k{0}; k + 1 < edges.size(); ++k)
    for (auto const &[t, wt] : gl) {
      T const half{(edges[k + 1] - edges[k]) / 2}, tau{edges[k] + half * (1 + t)};
      // Preserve tiny equatorial distances instead of subtracting them from pi/2.
      T const ct{prolate ? std::sin(tau) : std::cos(tau)}, st{prolate ? std::cos(tau) : std::sin(tau)};
      for (std::size_t m{0}; m < azimuth; ++m) {
        auto const [cp, sp, dphi]{azimuth_point(m, azimuth, stretch)};
        T const Axi{std::sqrt(axes[p] * axes[p] * ct * ct + st * st * (axes[q] * axes[q] * cp * cp + axes[r] * axes[r] * sp * sp))};
        T const w{det / (Axi * Axi * Axi) * st * half * wt * dphi / (2 * pi)}; // the upper hemisphere twice
        rule.push_back({tmech::tensor<T, 3, 1>{ct * e[p] + st * (cp * e[q] + sp * e[r])}, w});
      }
    }
  return rule;
}

/// Ellipsoid as above by Lebedev nodes u mapped to xi = R A^-1 u / |A^-1 u|, which absorbs the weight
/// a1 a2 a3 / |A xi|^3 exactly; one node per antipodal pair. An infinite axis uses the line rule, at least 48 points.
template <typename T, azimuth_mapping Mapping = azimuth_mapping::balanced>
[[nodiscard]] std::vector<node<T>> lebedev(std::array<T, 3> const &a, tmech::tensor<T, 3, 2> const &R, std::size_t degree) {
  auto const nodes{numsim::materials::lebedev::rule(degree)};
  auto const [e, idx]{frame(a, R)};
  auto const axes{normalised_axes(a, idx)};
  if (std::isinf(a[idx[0]]))
    return cylinder<T, Mapping>(axes[idx[1]], axes[idx[2]], e[idx[1]], e[idx[2]], std::max<std::size_t>(degree + 1, 48));
  constexpr T zero{1e-12};
  T const smallest{axes[idx[2]]};
  std::vector<node<T>> rule;
  rule.reserve(nodes.size() / 2);
  for (auto const &q : nodes) {
    T const u[3]{T(q.x), T(q.y), T(q.z)};
    if (!(u[2] > zero || (u[2] > -zero && (u[1] > zero || (u[1] > -zero && u[0] > 0)))))
      continue; // the partner -u carries the same weight
    tmech::tensor<T, 3, 1> xi{u[0] * (smallest / axes[0]) * e[0] + u[1] * (smallest / axes[1]) * e[1] + u[2] * (smallest / axes[2]) * e[2]};
    rule.push_back({tmech::tensor<T, 3, 1>{xi / tmech::norm(xi)}, 2 * T(q.w)});
  }
  return rule;
}

enum class quadrature { automatic, legendre, lebedev };

/// The scheme and its order: Gauss points per panel (legendre) or the Lebedev degree; azimuth mapping is
/// used by Legendre and by the cylinder line rule under either quadrature.
struct scheme {
  quadrature kind{quadrature::automatic};
  std::size_t order{12};
  azimuth_mapping mapping{azimuth_mapping::balanced};
};

/// The largest Lebedev table: the automatic sphere rule, whose Legendre pole would single out an axis.
inline constexpr std::size_t sphere_degree{77};

template <typename T, azimuth_mapping Mapping>
[[nodiscard]] std::vector<node<T>> mapped_rule(std::array<T, 3> const &a, tmech::tensor<T, 3, 2> const &R, scheme const &s) {
  if (s.kind == quadrature::lebedev)
    return lebedev<T, Mapping>(a, R, s.order);
  if (s.kind == quadrature::automatic && a[0] == a[1] && a[1] == a[2])
    return lebedev<T, Mapping>(a, R, sphere_degree);
  return legendre<T, Mapping>(a, R, s.order);
}

template <typename T>
[[nodiscard]] std::vector<node<T>> rule(std::array<T, 3> const &a, tmech::tensor<T, 3, 2> const &R, scheme const &s) {
  switch (s.mapping) {
  case azimuth_mapping::none: return mapped_rule<T, azimuth_mapping::none>(a, R, s);
  case azimuth_mapping::balanced: return mapped_rule<T, azimuth_mapping::balanced>(a, R, s);
  case azimuth_mapping::flat_weight: return mapped_rule<T, azimuth_mapping::flat_weight>(a, R, s);
  }
  throw std::invalid_argument("polarisation: unknown azimuth mapping");
}

} // namespace numsim::materials::polarisation

#endif // NUMSIM_MATERIALS_CORE_POLARISATION_H
