#ifndef NUMSIM_MATERIALS_MEAN_FIELD_SELF_CONSISTENT_H
#define NUMSIM_MATERIALS_MEAN_FIELD_SELF_CONSISTENT_H

#include <algorithm>
#include <format>
#include <string>
#include <vector>
#include "numsim-materials/mean_field/shapes.h"
#include "numsim-materials/core/tensor_identities.h"

namespace numsim::materials::mean_field {

enum class reference_medium { anisotropic, isotropised };

struct self_consistent_options {
  reference_medium reference;
  polarisation::scheme scheme;

  template<class Controller>
  static void declare(Controller& para) {
    optional<std::string>(para, "reference", std::string{"anisotropic"});
    optional<std::string>(para, "quadrature", std::string{"auto"});
    optional<std::string>(para, "azimuth_mapping", std::string{"balanced"});
    optional<int>(para, "quadrature_order", 12);
    optional<int>(para, "lebedev_degree", 41);
  }

  template<class Parameters>
  static self_consistent_options read(Parameters const& parameters) {
    auto const reference = parse_reference(parameters.template get<std::string>("reference"));
    auto const kind = parse_quadrature(parameters.template get<std::string>("quadrature"));
    auto const mapping = parse_azimuth_mapping(parameters.template get<std::string>("azimuth_mapping"));
    int const order = parameters.template get<int>(kind == polarisation::quadrature::lebedev ? "lebedev_degree" : "quadrature_order");
    if (kind != polarisation::quadrature::lebedev && (order < 2 || order > max_order))
      throw std::invalid_argument(std::format("self_consistent: quadrature_order must lie in [2, {}], got {}", max_order, order));
    if (kind == polarisation::quadrature::lebedev) {
      try {
        (void)lebedev::rule(static_cast<std::size_t>(order));
      } catch (std::invalid_argument const &e) {
        throw std::invalid_argument(std::string{"self_consistent: lebedev_degree: "} + e.what());
      }
    }
    return {reference, {kind, static_cast<std::size_t>(order), mapping}};
  }

private:
  static reference_medium parse_reference(std::string const &s) {
    if (s == "anisotropic")
      return reference_medium::anisotropic;
    if (s == "isotropised")
      return reference_medium::isotropised;
    throw std::invalid_argument("self_consistent: unknown reference '" + s + "' (anisotropic, isotropised)");
  }

  static polarisation::quadrature parse_quadrature(std::string const &s) {
    if (s == "auto")
      return polarisation::quadrature::automatic;
    if (s == "legendre")
      return polarisation::quadrature::legendre;
    if (s == "lebedev")
      return polarisation::quadrature::lebedev;
    throw std::invalid_argument("self_consistent: unknown quadrature '" + s + "' (auto, legendre, lebedev)");
  }

  static polarisation::azimuth_mapping parse_azimuth_mapping(std::string const &s) {
    if (s == "none")
      return polarisation::azimuth_mapping::none;
    if (s == "balanced")
      return polarisation::azimuth_mapping::balanced;
    if (s == "flat_weight")
      return polarisation::azimuth_mapping::flat_weight;
    throw std::invalid_argument("self_consistent: unknown azimuth_mapping '" + s + "' (none, balanced, flat_weight)");
  }

  static constexpr int max_order{64};
};

/// Intern equal direction lists at bind time. All phases see the same trial
/// medium, so only the first occurrence of a rule needs an integration per pass.
template<class Traits>
class phase_rules {
  using rule = typename shape<Traits>::rule;
  struct entry {
    std::size_t first;
    rule nodes;
  };
  std::vector<entry> m_entries;

public:
  void add(rule nodes) {
    // An empty integral would silently turn the scheme into Voigt averaging.
    if (nodes.empty())
      throw std::invalid_argument("self_consistent: empty polarisation rule");
    for (std::size_t i = 0; i < m_entries.size(); ++i) {
      auto const& candidate = m_entries[i];
      if (candidate.first != i) continue;
      if (std::ranges::equal(candidate.nodes, nodes, [](auto const& a, auto const& b) {
            return a.weight == b.weight && std::equal(a.xi.raw_data(), a.xi.raw_data() + 3, b.xi.raw_data());
          })) {
        m_entries.push_back({i, {}});
        return;
      }
    }
    m_entries.push_back({m_entries.size(), std::move(nodes)});
  }
  std::size_t first(std::size_t i) const { return m_entries[i].first; }
  rule const& operator[](std::size_t i) const { return m_entries[first(i)].nodes; }
};

template<class T>
auto dilute_from_hill(tmech::tensor<T, 3, 4> const& P, tmech::tensor<T, 3, 4> const& contrast) {
  using tensor4 = tmech::tensor<T, 3, 4>;
  return tensor4{tmech::inv(tensor4{sym_identity<T, 3>() + tmech::dcontract(P, contrast)})};
}

/// Full tmech Jacobian of H -> factor * A:H:B on minor-symmetric tensors.
/// No directional basis sweeps or rank-eight return temporaries.
template<class T>
void sandwich_derivative(tmech::tensor<T, 3, 8>& out, tmech::tensor<T, 3, 4> const& A,
                         tmech::tensor<T, 3, 4> const& B, T factor = T{1}) {
  out = factor * tmech::outer_product<tmech::sequence<1, 2, 5, 6>, tmech::sequence<7, 8, 3, 4>>(A, B);
}
} // namespace numsim::materials::mean_field
#endif
