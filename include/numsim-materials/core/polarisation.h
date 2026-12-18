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
  std::vector<std::pair<T, T>> points(n);
  for (std::size_t i{0}; i < n; ++i) {
    T x{std::cos(std::numbers::pi_v<T> * (T(i) + T{0.75}) / (T(n) + T{0.5}))}, dp{0};
    for (int newton{0}; newton < 100; ++newton) {
      T p0{1}, p1{x};
      for (std::size_t k{2}; k <= n; ++k) {
        T const p2{((2 * T(k) - 1) * x * p1 - (T(k) - 1) * p0) / T(k)};
        p0 = p1;
        p1 = p2;
      }
      dp = T(n) * (x * p1 - p0) / (x * x - 1);
      T const dx{p1 / dp};
      x -= dx;
      if (std::abs(dx) <= 4 * std::numeric_limits<T>::epsilon())
        break;
    }
    points[i] = {x, 2 / ((1 - x * x) * dp * dp)};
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

/// P from a rule in the medium C; one 3x3 inverse per direction.
template <typename T>
[[nodiscard]] tmech::tensor<T, 3, 4> hill(std::span<node<T> const> rule, tmech::tensor<T, 3, 4> const &C) {
  using tensor2 = tmech::tensor<T, 3, 2>;
  tmech::tensor<T, 3, 4> const Ct{tmech::basis_change<tmech::sequence<1, 3, 2, 4>>(C)}; // Ct_ikjl = C_ijkl
  tmech::tensor<T, 3, 4> X;
  for (auto const &[xi, w] : rule) {
    tensor2 const xx{tmech::otimes(xi, xi)};
    tensor2 const N{tmech::inv(tensor2{tmech::dcontract(Ct, xx)})};
    X += w * tmech::otimesu(N, xx);
  }
  auto const &Is{sym_identity<T, 3>()};
  return tmech::tensor<T, 3, 4>{tmech::dcontract(Is, tmech::tensor<T, 3, 4>{tmech::dcontract(X, Is)})};
}

/// Value and analytical derivative with respect to the minor-symmetric medium.
/// For a fixed direction, G = V^T K^-1 V and dG[H] = -G : H : G.
/// Shape and quadrature directions/weights are held fixed.
template <typename T>
[[nodiscard]] auto hill_with_derivative(std::span<node<T> const> rule, tmech::tensor<T, 3, 4> const& C) {
  using tensor2 = tmech::tensor<T, 3, 2>;
  using tensor4 = tmech::tensor<T, 3, 4>;
  using tensor8 = tmech::tensor<T, 3, 8>;
  tensor4 const Ct{tmech::basis_change<tmech::sequence<1, 3, 2, 4>>(C)};
  tensor4 P;
  tensor8 dP;
  auto const& Is{sym_identity<T, 3>()};
  for (auto const& [xi, w] : rule) {
    tensor2 const xx{tmech::otimes(xi, xi)};
    tensor2 const N{tmech::inv(tensor2{tmech::dcontract(Ct, xx)})};
    tensor4 const X{tmech::otimesu(N, xx)};
    tensor4 const G{tmech::dcontract(Is, tensor4{tmech::dcontract(X, Is)})};
    P += w * G;
    dP -= w * tmech::outer_product<tmech::sequence<1, 2, 5, 6>, tmech::sequence<7, 8, 3, 4>>(G, G);
  }
  return std::pair{P, dP};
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
