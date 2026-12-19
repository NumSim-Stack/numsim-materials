#ifndef NUMSIM_MATERIALS_TENSOR_SPACE_H
#define NUMSIM_MATERIALS_TENSOR_SPACE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace numsim::materials {

enum class tensor_symmetry { none, minor, major, minor_major };

struct tensor_descriptor {
  std::size_t rank{0};
  tensor_symmetry symmetry{tensor_symmetry::none};
  bool operator==(tensor_descriptor const&) const = default;
  void validate() const {
    switch (symmetry) {
    case tensor_symmetry::none:
    case tensor_symmetry::minor:
    case tensor_symmetry::major:
    case tensor_symmetry::minor_major:
      break;
    default:
      throw std::invalid_argument("unknown tensor symmetry");
    }
    if (rank != 0 && rank != 2 && rank != 4)
      throw std::invalid_argument("tensor rank must be 0, 2 or 4");
    if ((rank == 0 && symmetry != tensor_symmetry::none) ||
        (rank == 2 && (symmetry == tensor_symmetry::major || symmetry == tensor_symmetry::minor_major)))
      throw std::invalid_argument("major symmetry requires rank 4; scalars have no tensor symmetry");
  }
};

/// Orthonormal coordinates of a tensor space. Each basis vector is one permutation orbit,
/// weighted by 1/sqrt(orbit size). Major symmetry swaps the two index pairs.
/// The order is an internal detail; values and derivatives use the same basis.
template <typename T, std::size_t Dim> class tensor_space {
public:
  explicit tensor_space(tensor_descriptor descriptor = {}) : m_descriptor(descriptor) {
    descriptor.validate();
    std::size_t n{1};
    for (std::size_t i{0}; i < descriptor.rank; ++i)
      n *= Dim;
    m_component.resize(n);
    m_weight.resize(n);
    std::vector<std::size_t> representatives, counts;
    bool const minor{descriptor.symmetry == tensor_symmetry::minor || descriptor.symmetry == tensor_symmetry::minor_major};
    bool const major{descriptor.symmetry == tensor_symmetry::major || descriptor.symmetry == tensor_symmetry::minor_major};
    for (std::size_t flat{0}; flat < n; ++flat) {
      std::array<std::size_t, 4> index{};
      auto rest{flat};
      for (auto k{descriptor.rank}; k-- > 0; rest /= Dim)
        index[k] = rest % Dim;
      if (minor)
        for (std::size_t k{0}; k < descriptor.rank; k += 2)
          if (index[k] > index[k + 1])
            std::swap(index[k], index[k + 1]);
      if (major && index[0] * Dim + index[1] > index[2] * Dim + index[3]) {
        std::swap(index[0], index[2]);
        std::swap(index[1], index[3]);
      }
      std::size_t canonical{0};
      for (std::size_t k{0}; k < descriptor.rank; ++k)
        canonical = canonical * Dim + index[k];
      auto const it{std::find(representatives.begin(), representatives.end(), canonical)};
      auto const c{static_cast<std::size_t>(it - representatives.begin())};
      if (it == representatives.end()) {
        representatives.push_back(canonical);
        counts.push_back(0);
      }
      m_component[flat] = c;
      ++counts[c];
    }
    m_width = counts.size();
    for (std::size_t i{0}; i < n; ++i)
      m_weight[i] = T{1} / std::sqrt(static_cast<T>(counts[m_component[i]]));
  }
  std::size_t width() const noexcept { return m_width; }
  std::size_t size() const noexcept { return m_component.size(); }
  tensor_descriptor descriptor() const noexcept { return m_descriptor; }
  void pack(T const *full, T *packed) const {
    std::fill_n(packed, width(), T{});
    for (std::size_t i{0}; i < size(); ++i)
      packed[m_component[i]] += m_weight[i] * full[i];
  }
  void unpack(T const *packed, T *full) const {
    for (std::size_t i{0}; i < size(); ++i)
      full[i] = m_weight[i] * packed[m_component[i]];
  }
  /// E_out^T J E_in, with full tensor indices output first and packed matrix column major.
  void pack_derivative(tensor_space const &in, T const *full, T *packed, std::size_t stride = 0) const {
    if (!stride) stride = width();
    for (std::size_t col = 0; col < in.width(); ++col)
      std::fill_n(packed + col * stride, width(), T{});
    for (std::size_t i{0}; i < size(); ++i)
      for (std::size_t j{0}; j < in.size(); ++j)
        packed[m_component[i] + stride * in.m_component[j]] += m_weight[i] * in.m_weight[j] * full[i * in.size() + j];
  }
  void unpack_derivative(tensor_space const &in, T const *packed, T *full, std::size_t stride = 0) const {
    if (!stride) stride = width();
    for (std::size_t i{0}; i < size(); ++i)
      for (std::size_t j{0}; j < in.size(); ++j)
        full[i * in.size() + j] = m_weight[i] * in.m_weight[j] * packed[m_component[i] + stride * in.m_component[j]];
  }
  void identity(T *full) const {
    for (std::size_t i{0}; i < size(); ++i)
      for (std::size_t j{0}; j < size(); ++j)
        full[i * size() + j] = m_component[i] == m_component[j] ? m_weight[i] * m_weight[j] : T{};
  }

private:
  tensor_descriptor m_descriptor;
  std::size_t m_width{};
  std::vector<std::size_t> m_component;
  std::vector<T> m_weight;
};
} // namespace numsim::materials
#endif
