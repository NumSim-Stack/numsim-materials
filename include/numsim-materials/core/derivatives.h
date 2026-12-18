#ifndef NUMSIM_MATERIALS_CORE_DERIVATIVES_H
#define NUMSIM_MATERIALS_CORE_DERIVATIVES_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <tmech/tmech.h>
#include "numsim-materials/core/tensor_space.h"
#include "numsim-materials/core/history_property.h"
#include "numsim-materials/core/input_types.h"
#include "numsim-materials/core/property.h"
#include "numsim-materials/core/property_traits.h"

/// Partial derivatives of a callback's outputs with respect to its reads (#217), packed into Mandel blocks.
///
/// Every index pair maps to one Mandel component with the weight sqrt(2) off the diagonal, the layout of
/// solvers/unknown_layout.h. The weights make A : B = mandel(A) . mandel(B), so the chain rule over any
/// middle quantity (scalar, tensor2, tensor4) is a plain matrix product of the packed blocks. The index pairs of
/// a value declared unsymmetric_output() keep their Dim^2 entries instead (pack_layout(), #234).
namespace numsim::materials::derivatives {

/// Rank of a value the graph differentiates: 0 for a scalar.
template <typename V>
constexpr std::size_t rank_of() {
  if constexpr (std::is_arithmetic_v<V>)
    return 0;
  else
    return V::rank();
}

/// The value behind an output or a read: T of history_property<T>, input_property<T> and input_history<T>.
template <typename A>
struct value_of {
  using type = A;
};
template <typename T, typename Tr>
struct value_of<numsim_core::history_property<T, Tr>> {
  using type = T;
};
template <typename T, typename Tr>
struct value_of<input_property<T, Tr>> {
  using type = T;
};
template <typename T, typename Tr>
struct value_of<input_history<T, Tr>> {
  using type = T;
};
template <typename A>
using value_of_t = typename value_of<A>::type;

/// A value with a derivative: a scalar or a tensor of rank 2 or 4. The type does not tell a symmetric tensor (minor
/// symmetric for rank 4) from an unsymmetric one, as F: its producer declares the latter (unsymmetric_output()).
template <typename V, typename T, std::size_t Dim>
concept node_value = std::is_same_v<V, T> || std::is_same_v<V, tmech::tensor<T, Dim, 2>> ||
                     std::is_same_v<V, tmech::tensor<T, Dim, 4>>;

/// The type a derivative is read as: node_value's scalar, or a tensor of rank 2 to 8 (d tensor4 / d tensor4), of the same T and Dim.
template <typename R, typename T, std::size_t Dim>
concept derivative_value = node_value<R, T, Dim> || std::is_same_v<R, tmech::tensor<T, Dim, 6>> ||
                           std::is_same_v<R, tmech::tensor<T, Dim, 8>>;

template <typename T, std::size_t Dim, std::size_t Rank>
struct partial_value {
  using type = tmech::tensor<T, Dim, Rank>;
};
template <typename T, std::size_t Dim>
struct partial_value<T, Dim, 0> {
  using type = T;
};
/// d out / d in: rank(out) + rank(in), a scalar for two scalars.
template <typename Out, typename In, typename T, std::size_t Dim>
using partial_t = typename partial_value<T, Dim, rank_of<Out>() + rank_of<In>()>::type;

/// Mandel components of a symmetric index pair.
template <std::size_t Dim>
inline constexpr std::size_t pair_width{Dim * (Dim + 1) / 2};

/// Mandel components of a value of rank `rank`, one Mandel index per index pair.
template <std::size_t Dim>
constexpr std::size_t width(std::size_t rank) {
  std::size_t w{1};
  for (std::size_t pair{0}; pair < rank / 2; ++pair)
    w *= pair_width<Dim>;
  return w;
}

namespace detail {
/// The index pairs in tmech's Mandel order: 11, 22, 33, 23, 13, 12 (2D: 11, 22, 12).
template <std::size_t Dim>
constexpr auto pairs() {
  if constexpr (Dim == 2)
    return std::array<std::array<std::size_t, 2>, 3>{{{0, 0}, {1, 1}, {0, 1}}};
  else
    return std::array<std::array<std::size_t, 2>, 6>{{{0, 0}, {1, 1}, {2, 2}, {1, 2}, {0, 2}, {0, 1}}};
}

/// The Mandel component of the index pair (i, j).
template <std::size_t Dim>
constexpr std::size_t component(std::size_t i, std::size_t j) {
  if (i == j)
    return i;
  if constexpr (Dim == 2)
    return 2;
  else
    return 6 - i - j;
}

template <typename V, std::size_t... I>
constexpr decltype(auto) entry(V& v, std::array<std::size_t, sizeof...(I)> const& idx, std::index_sequence<I...>) {
  return v(idx[I]...);
}

constexpr std::size_t power(std::size_t base, std::size_t exponent) {
  std::size_t p{1};
  while (exponent-- > 0)
    p *= base;
  return p;
}
} // namespace detail

/// Entries of a value of rank `rank` in full notation.
template <std::size_t Dim>
constexpr std::size_t full_size(std::size_t rank) {
  return detail::power(Dim, rank);
}

/// Components of a value of rank `rank`: Mandel ones, or its full_size() when it is unsymmetric (`full`).
template <std::size_t Dim>
constexpr std::size_t width(std::size_t rank, bool full) {
  return full ? full_size<Dim>(rank) : width<Dim>(rank);
}

/// pack_data() of a tensor of rank `rank` split at `out_rank`, but the output's index pairs (`full_out`) or the
/// read's (`full_in`) keep their entries, (i, j) at i Dim + j: the layout of a partial of an unsymmetric value.
/// Not table driven: used by the partial check and, on the update path, by the fold of an unsymmetric seed through a
/// residual system (property_engine pack_seed_block / unpack_seed_columns).
template <std::size_t Dim, typename T>
void pack_layout(T const* data, std::size_t rank, std::size_t out_rank, bool full_out, bool full_in, T* block) {
  constexpr auto pair{detail::pairs<Dim>()};
  auto const n{rank / 2};
  auto const full{[&](std::size_t p) { return 2 * p < out_rank ? full_out : full_in; }};
  auto const rows{width<Dim>(out_rank, full_out)}, cols{width<Dim>(rank - out_rank, full_in)};
  for (std::size_t q{0}; q < rows * cols; ++q) {
    std::array<std::size_t, 4> m{}; // the component of each index pair, the first pair slowest
    std::size_t r{q % rows}, c{q / rows};
    for (std::size_t p{n}; p-- > 0;) {
      auto& rest{2 * p < out_rank ? r : c};
      auto const w{full(p) ? Dim * Dim : pair_width<Dim>};
      m[p] = rest % w;
      rest /= w;
    }
    T sum{0};
    for (std::size_t swaps{0}; swaps < (std::size_t{1} << n); ++swaps) {
      std::size_t flat{0};
      T weight{1};
      bool counted{true};
      for (std::size_t p{0}; p < n && counted; ++p) {
        bool const flip{((swaps >> p) & 1) != 0};
        std::size_t i{full(p) ? m[p] / Dim : pair[m[p]][0]}, j{full(p) ? m[p] % Dim : pair[m[p]][1]};
        counted = !flip || (!full(p) && i != j); // a full or diagonal pair has one entry
        if (!full(p) && i != j)
          weight *= std::numbers::sqrt2_v<T> / 2;
        if (flip)
          std::swap(i, j);
        flat = (flat * Dim + i) * Dim + j;
      }
      if (counted)
        sum += weight * data[flat];
    }
    block[q] = sum;
  }
}

/// The inverse of pack_layout(); a symmetric index pair comes back as its symmetric part.
template <std::size_t Dim, typename T>
void unpack_layout(T const* block, std::size_t rank, std::size_t out_rank, bool full_out, bool full_in, T* data) {
  auto const n{rank / 2};
  auto const full{[&](std::size_t p) { return 2 * p < out_rank ? full_out : full_in; }};
  auto const rows{width<Dim>(out_rank, full_out)};
  for (std::size_t flat{0}; flat < full_size<Dim>(rank); ++flat) {
    std::size_t r{0}, c{0}, rest{flat};
    std::array<std::size_t, 8> idx{};
    for (std::size_t k{rank}; k-- > 0; rest /= Dim)
      idx[k] = rest % Dim;
    T weight{1};
    for (std::size_t p{0}; p < n; ++p) {
      auto const i{idx[2 * p]}, j{idx[2 * p + 1]};
      auto& at{2 * p < out_rank ? r : c};
      if (full(p)) {
        at = at * Dim * Dim + i * Dim + j;
      } else {
        at = at * pair_width<Dim> + detail::component<Dim>(i, j);
        if (i != j)
          weight *= std::numbers::sqrt2_v<T>;
      }
    }
    data[flat] = block[r + c * rows] / weight;
  }
}

namespace detail {
/// Index tables of pack() and unpack() for a tensor of rank `Rank` split at `OutRank`, over its contiguous storage
/// (the first index slowest). The weight of an entry is sqrt(2)^count, count being its off-diagonal pairs.
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank>
struct mandel_tables {
  static constexpr std::size_t n{Rank / 2}, W{pair_width<Dim>}, copies{std::size_t{1} << n};
  static constexpr std::size_t rows{width<Dim>(OutRank)}, cols{width<Dim>(Rank - OutRank)}, size{power(Dim, Rank)};

  /// tensor entry -> its position in the column-major block, and its off-diagonal pairs
  std::array<std::uint16_t, size> position{};
  std::array<std::uint8_t, size> count{};
  /// block position -> the `copies` tensor entries of its index pairs, and the off-diagonal pairs
  std::array<std::array<std::uint16_t, copies>, rows * cols> entries{};
  std::array<std::uint8_t, rows * cols> weight_count{};

  constexpr mandel_tables() {
    for (std::size_t flat{0}; flat < size; ++flat) {
      std::size_t mandel{0}, off{0}, rest{flat};
      std::array<std::size_t, Rank> idx{};
      for (std::size_t k{Rank}; k-- > 0; rest /= Dim)
        idx[k] = rest % Dim;
      for (std::size_t k{0}; k < Rank; k += 2) {
        auto const c{component<Dim>(idx[k], idx[k + 1])};
        mandel = mandel * W + c;
        off += c >= Dim;
      }
      position[flat] = static_cast<std::uint16_t>(mandel / cols + (mandel % cols) * rows);
      count[flat] = static_cast<std::uint8_t>(off);
    }
    constexpr auto pair{pairs<Dim>()};
    for (std::size_t mandel{0}; mandel < rows * cols; ++mandel) {
      std::array<std::size_t, n> m{};
      std::size_t rest{mandel}, off{0};
      for (std::size_t k{n}; k-- > 0; rest /= W) {
        m[k] = rest % W;
        off += m[k] >= Dim;
      }
      auto const q{mandel / cols + (mandel % cols) * rows};
      weight_count[q] = static_cast<std::uint8_t>(off);
      for (std::size_t swaps{0}; swaps < copies; ++swaps) {
        std::size_t flat{0};
        for (std::size_t k{0}; k < n; ++k) {
          auto const flip{(swaps >> k) & 1};
          flat = (flat * Dim + pair[m[k]][flip]) * Dim + pair[m[k]][1 - flip];
        }
        entries[q][swaps] = static_cast<std::uint16_t>(flat);
      }
    }
  }
};
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank>
inline constexpr mandel_tables<Dim, Rank, OutRank> mandel_table{};

/// The tables for a loop: a rank-8 table exceeds clang's constant-evaluation limit, so it is built at first use.
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank>
mandel_tables<Dim, Rank, OutRank> const& mandel_table_of() noexcept {
  if constexpr (Rank <= 6) {
    return mandel_table<Dim, Rank, OutRank>;
  } else {
    static mandel_tables<Dim, Rank, OutRank> const table{};
    return table;
  }
}

/// The sum of the tensor entries of block position Q (its index pairs swapped), indices as constants.
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank, std::size_t Q, typename T, std::size_t... C>
T entry_sum(T const* data, std::index_sequence<C...>) noexcept {
  return (data[mandel_table<Dim, Rank, OutRank>.entries[Q][C]] + ...);
}

/// pack() and unpack() of up to this many entries run with the table indices as constants.
inline constexpr std::size_t unroll_limit{256};

/// sqrt(2)^c for c = 0..n, multiplied up one factor at a time.
template <typename T, std::size_t N>
constexpr std::array<T, N + 1> sqrt2_powers() {
  std::array<T, N + 1> w{};
  w[0] = T{1};
  for (std::size_t c{1}; c <= N; ++c)
    w[c] = w[c - 1] * std::numbers::sqrt2_v<T>;
  return w;
}
} // namespace detail

template <std::size_t Dim, std::size_t Rank, std::size_t OutRank, typename T>
void pack_data(T const* data, T* block);
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank, typename T>
void unpack_data(T const* block, T* data);

/// Packs P = d out / d in (rank(out) = OutRank) into a width(OutRank) x width(rank(P) - OutRank) column-major block;
/// each index pair is projected onto its symmetric part. Table driven: packing is the boundary to the matrices.
template <std::size_t Dim, std::size_t OutRank, typename P, typename T>
void pack(P const& p, T* block) {
  if constexpr (std::is_arithmetic_v<P>)
    *block = p;
  else
    pack_data<Dim, P::rank(), OutRank>(p.raw_data(), block);
}

/// pack() of a tensor of rank `Rank` given by its storage.
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank, typename T>
void pack_data(T const* data, T* block) {
  if constexpr (Rank == 0) {
    *block = *data;
  } else {
    constexpr std::size_t rank{Rank};
    using table_type = detail::mandel_tables<Dim, rank, OutRank>;
    constexpr auto scale{detail::sqrt2_powers<T, table_type::n>()};
    if constexpr (table_type::rows * table_type::cols <= detail::unroll_limit) {
      constexpr auto const& table{detail::mandel_table<Dim, rank, OutRank>};
      [&]<std::size_t... q>(std::index_sequence<q...>) {
        ((block[q] = (scale[table.weight_count[q]] / T(table_type::copies)) *
                     detail::entry_sum<Dim, rank, OutRank, q>(data, std::make_index_sequence<table_type::copies>{})),
         ...);
      }(std::make_index_sequence<table_type::rows * table_type::cols>{});
    } else {
      auto const& table{detail::mandel_table_of<Dim, rank, OutRank>()};
      for (std::size_t q{0}; q < table_type::rows * table_type::cols; ++q) {
        T sum{0};
        for (auto const flat : table.entries[q])
          sum += data[flat];
        block[q] = (scale[table.weight_count[q]] / T(table_type::copies)) * sum;
      }
    }
  }
}

/// The inverse of pack(): a minor-symmetric tensor (or a scalar) from its column-major Mandel block.
template <std::size_t Dim, std::size_t OutRank, typename P, typename T>
void unpack(T const* block, P& p) {
  if constexpr (std::is_arithmetic_v<P>)
    p = *block;
  else
    unpack_data<Dim, P::rank(), OutRank>(block, p.raw_data());
}

/// unpack() into the storage of a tensor of rank `Rank`.
template <std::size_t Dim, std::size_t Rank, std::size_t OutRank, typename T>
void unpack_data(T const* block, T* data) {
  if constexpr (Rank == 0) {
    *data = *block;
  } else {
    constexpr std::size_t rank{Rank};
    using table_type = detail::mandel_tables<Dim, rank, OutRank>;
    constexpr auto scale{detail::sqrt2_powers<T, table_type::n>()};
    if constexpr (table_type::size <= detail::unroll_limit) {
      constexpr auto const& table{detail::mandel_table<Dim, rank, OutRank>};
      [&]<std::size_t... flat>(std::index_sequence<flat...>) {
        ((data[flat] = block[table.position[flat]] / scale[table.count[flat]]), ...);
      }(std::make_index_sequence<table_type::size>{});
    } else {
      auto const& table{detail::mandel_table_of<Dim, rank, OutRank>()};
      for (std::size_t flat{0}; flat < table_type::size; ++flat)
        data[flat] = block[table.position[flat]] / scale[table.count[flat]];
    }
  }
}

namespace detail {
/// f.template operator()<OutRank, InRank>() for a system row and column of rank 0, 2 or 4.
template <typename F>
void with_ranks(std::size_t out_rank, std::size_t in_rank, F&& f) {
  auto const in{[&]<std::size_t A>() {
    switch (in_rank) {
    case 0: f.template operator()<A, 0>(); return;
    case 2: f.template operator()<A, 2>(); return;
    case 4: f.template operator()<A, 4>(); return;
    default: throw std::logic_error("derivatives: no node value has rank " + std::to_string(in_rank));
    }
  }};
  switch (out_rank) {
  case 0: in.template operator()<0>(); return;
  case 2: in.template operator()<2>(); return;
  case 4: in.template operator()<4>(); return;
  default: throw std::logic_error("derivatives: a system row has rank 0, 2 or 4, not " + std::to_string(out_rank));
  }
}
} // namespace detail

/// pack() of d out / d in (ranks known at run time) given in full notation: the boundary to an LU solve.
template <std::size_t Dim, typename T>
void pack_full(std::size_t out_rank, std::size_t in_rank, T const* data, T* block) {
  detail::with_ranks(out_rank, in_rank, [&]<std::size_t A, std::size_t B>() { pack_data<Dim, A + B, A>(data, block); });
}

/// unpack() of d out / d in into full notation.
template <std::size_t Dim, typename T>
void unpack_full(std::size_t out_rank, std::size_t in_rank, T const* block, T* data) {
  detail::with_ranks(out_rank, in_rank, [&]<std::size_t A, std::size_t B>() { unpack_data<Dim, A + B, A>(block, data); });
}

/// The value of `source` as V: a property's value or a history property's new value.
template <typename V>
V& value_in(property_base& source) {
  if (auto* plain{dynamic_cast<property<V>*>(&source)})
    return plain->get();
  if (auto* history{dynamic_cast<history_property<V, property_traits>*>(&source)})
    return history->new_value();
  throw std::logic_error("derivatives: '" + source.traits().id.owner + "::" + source.traits().id.name +
                         "' holds another type than its reader");
}

/// The rank of the value `prop` holds when it has a derivative (node_value), else nothing.
template <typename T, std::size_t Dim>
std::optional<std::size_t> property_rank(property_base const& prop) {
  auto const holds{[&]<typename V>(std::type_identity<V>) {
    return dynamic_cast<property<V> const*>(&prop) || dynamic_cast<history_property<V, property_traits> const*>(&prop);
  }};
  if (holds(std::type_identity<T>{}))
    return 0;
  if (holds(std::type_identity<tmech::tensor<T, Dim, 2>>{}))
    return 2;
  if (holds(std::type_identity<tmech::tensor<T, Dim, 4>>{}))
    return 4;
  return std::nullopt;
}

/// A read the check perturbs one component at a time: a Mandel one, or an entry of a read declared unsymmetric
/// (`full`); its value is held by a property, given as `source`.
template <typename T>
class read_probe {
public:
  virtual ~read_probe() = default;
  template <std::size_t Dim>
  std::size_t width(tensor_space<T, Dim> const& space) const { return space.width(); }
  template <std::size_t Dim>
  T read_component(property_base& source, std::size_t k, tensor_space<T, Dim> const& space) const {
    std::vector<T> full(space.size()), packed(space.width());
    for (std::size_t i{0}; i < full.size(); ++i) full[i] = read_component(source, i, true);
    space.pack(full.data(), packed.data());
    return packed[k];
  }
  template <std::size_t Dim>
  std::function<void()> perturb(property_base& source, std::size_t k, T h, tensor_space<T, Dim> const& space) const {
    std::vector<T> packed(space.width()), full(space.size());
    packed[k] = h;
    space.unpack(packed.data(), full.data());
    auto restore{perturb(source, 0, T{}, true)};
    try {
      for (std::size_t i{0}; i < full.size(); ++i) if (full[i] != T{}) (void)perturb(source, i, full[i], true);
    } catch (...) { restore(); throw; }
    return restore;
  }

  /// Components of the read.
  virtual std::size_t width(bool full) const noexcept = 0;
  /// Component k of the read's value, held by `source`.
  virtual T read_component(property_base& source, std::size_t k, bool full) const = 0;
  /// Adds h to component k of the read's value; the returned function restores the value.
  virtual std::function<void()> perturb(property_base& source, std::size_t k, T h, bool full) const = 0;
};

template <typename T, std::size_t Dim, typename V>
class typed_read : public read_probe<T> {
public:
  std::size_t width(bool full) const noexcept override { return derivatives::width<Dim>(rank_of<V>(), full); }

  T read_component(property_base& source, std::size_t k, bool full) const override {
    if constexpr (std::is_arithmetic_v<V>) {
      return value_in<V>(source);
    } else {
      if (full)
        return value_in<V>(source).raw_data()[k];
      std::array<T, derivatives::width<Dim>(rank_of<V>())> packed{};
      derivatives::pack<Dim, rank_of<V>()>(value_in<V>(source), packed.data());
      return packed[k];
    }
  }

  std::function<void()> perturb(property_base& source, std::size_t k, T h, bool full) const override {
    auto& v{value_in<V>(source)};
    std::function<void()> restore{[&v, old = v] { v = old; }};
    if constexpr (std::is_arithmetic_v<V>) {
      v += h;
    } else if (full) {
      v.raw_data()[k] += h;
    } else {
      std::array<T, derivatives::width<Dim>(rank_of<V>())> unit{};
      unit[k] = h;
      V step;
      derivatives::unpack<Dim, rank_of<V>()>(unit.data(), step);
      v = V{v + step};
    }
    return restore;
  }
};

/// A distinct address per type: identifies a type-erased block without a dynamic_cast. Writable, so no linker
/// folds the tags of different types as identical read-only data.
template <typename B>
inline char type_tag{};

/// Who reads a partial block, as bits: a fill writes the blocks of the readers asking.
enum reader : std::uint8_t { derivative_reader = 1, jacobian_reader = 2, every_reader = 3 };

/// One declared partial d output / d read of a callback: the value the callback fills, packed on demand.
template <typename T>
class partial_block : public read_probe<T> {
public:
  partial_block(std::size_t out_rank, std::size_t in_rank, std::size_t rows, std::size_t cols, std::size_t full_rows,
                std::size_t full_cols) noexcept
      : m_out_rank(out_rank), m_in_rank(in_rank), m_rows(rows), m_cols(cols), m_full_rows(full_rows), m_full_cols(full_cols) {}
  partial_block(partial_block const&) = delete;
  partial_block& operator=(partial_block const&) = delete;

  std::size_t out_rank() const noexcept { return m_out_rank; }
  std::size_t in_rank() const noexcept { return m_in_rank; }
  /// Components of the output and of the read: Mandel ones, all entries for an unsymmetric value (`full`).
  std::size_t rows(bool full = false) const noexcept { return full ? m_full_rows : m_rows; }
  std::size_t cols(bool full = false) const noexcept { return full ? m_full_cols : m_cols; }
  /// The partial as its tmech value: the plans read it here.
  virtual void const* object() const noexcept = 0;
  virtual T const* data() const noexcept = 0;
  template <std::size_t Dim>
  std::size_t rows(tensor_space<T, Dim> const& space) const { return space.width(); }
  template <std::size_t Dim>
  std::size_t cols(tensor_space<T, Dim> const& space) const { return space.width(); }
  template <std::size_t Dim>
  void pack(T* packed, tensor_space<T, Dim> const& out, tensor_space<T, Dim> const& in) const {
    out.pack_derivative(in, data(), packed);
  }
  template <std::size_t Dim>
  void pack_output(T* packed, tensor_space<T, Dim> const& out) const {
    std::vector<T> full(out.size());
    pack_output(full.data(), true);
    out.pack(full.data(), packed);
  }
  template <std::size_t Dim>
  T asymmetry(tensor_space<T, Dim> const& out, tensor_space<T, Dim> const& in) const {
    std::vector<T> packed(out.width() * in.width()), projected(out.size() * in.size());
    out.pack_derivative(in, data(), packed.data());
    out.unpack_derivative(in, packed.data(), projected.data());
    T error{}, norm{};
    for (std::size_t i{0}; i < projected.size(); ++i) {
      error += (data()[i] - projected[i]) * (data()[i] - projected[i]);
      norm += data()[i] * data()[i];
    }
    return norm > T{} ? std::sqrt(error / norm) : T{};
  }

  /// The partial as a rows(full_out) x cols(full_in) column-major block (pack_layout()).
  virtual void pack(T* block, bool full_out, bool full_in) const = 0;
  /// The partial of two symmetric values as a rows() x cols() column-major Mandel block.
  void pack(T* block) const { pack(block, false, false); }
  /// The output's value, rows(full) components.
  virtual void pack_output(T* value, bool full) const = 0;
  /// The value of a scalar by scalar partial, else null.
  virtual T const* scalar() const noexcept { return nullptr; }
  /// |P - sym(P)| / |P|, symmetrising the index pairs of the symmetric values only: plans use partials as written,
  /// so those must be minor-symmetric.
  virtual T asymmetry(bool full_out, bool full_in) const = 0;

  /// The readers (reader bits) of the block.
  std::uint8_t readers() const noexcept { return m_readers; }
  void add_readers(std::uint8_t readers) noexcept { m_readers |= readers; }

private:
  std::size_t m_out_rank, m_in_rank, m_rows, m_cols, m_full_rows, m_full_cols;
  std::uint8_t m_readers{0};
};

template <typename T, std::size_t Dim, typename Out, typename In>
class typed_partial final : public partial_block<T> {
public:
  using output_value = value_of_t<Out>;
  using read_value = value_of_t<In>;
  static constexpr std::size_t out_rank{rank_of<output_value>()};

  explicit typed_partial(Out const& output)
      : partial_block<T>{out_rank,
                         rank_of<read_value>(),
                         derivatives::width<Dim>(out_rank),
                         derivatives::width<Dim>(rank_of<read_value>()),
                         full_size<Dim>(out_rank),
                         full_size<Dim>(rank_of<read_value>())},
        m_output(output) {}

  partial_t<output_value, read_value, T, Dim> value{};

  T const* data() const noexcept override {
    if constexpr (std::is_arithmetic_v<decltype(value)>) return &value;
    else return value.raw_data();
  }
  using partial_block<T>::pack;
  void pack(T* block, bool full_out, bool full_in) const override {
    if constexpr (std::is_arithmetic_v<decltype(value)>)
      *block = value;
    else if (full_out || full_in)
      pack_layout<Dim>(value.raw_data(), value.rank(), out_rank, full_out, full_in, block);
    else
      derivatives::pack<Dim, out_rank>(value, block);
  }

  void const* object() const noexcept override { return &value; }

  T asymmetry(bool full_out, bool full_in) const override {
    if constexpr (std::is_arithmetic_v<decltype(value)>) {
      return T{0};
    } else {
      std::vector<T> block(this->rows(full_out) * this->cols(full_in));
      pack(block.data(), full_out, full_in);
      auto symmetric{std::make_unique<std::remove_cvref_t<decltype(value)>>()};
      unpack_layout<Dim>(block.data(), value.rank(), out_rank, full_out, full_in, symmetric->raw_data());
      T const size{tmech::norm(value)};
      return size > T{0} ? tmech::norm(value - *symmetric) / size : T{0};
    }
  }

  T const* scalar() const noexcept override {
    if constexpr (std::is_same_v<decltype(value), T>)
      return &value;
    else
      return nullptr;
  }

  void pack_output(T* out, bool full) const override {
    auto const& v{[&]() -> output_value const& {
      if constexpr (requires(Out const& o) { o.new_value(); })
        return m_output.new_value();
      else
        return m_output;
    }()};
    if constexpr (std::is_arithmetic_v<output_value>)
      *out = v;
    else if (full)
      std::copy_n(v.raw_data(), full_size<Dim>(out_rank), out);
    else
      derivatives::pack<Dim, out_rank>(v, out);
  }

  std::size_t width(bool full) const noexcept override { return m_read.width(full); }

  T read_component(property_base& source, std::size_t k, bool full) const override { return m_read.read_component(source, k, full); }

  std::function<void()> perturb(property_base& source, std::size_t k, T h, bool full) const override {
    return m_read.perturb(source, k, h, full);
  }

private:
  Out const& m_output;
  typed_read<T, Dim, read_value> m_read;
};

/// A value of a plan, d node / d seed, held as its tmech type; a requested derivative is the host's view of one.
template <typename T>
class value_holder {
public:
  virtual ~value_holder() = default;
  /// The tmech value, for the kernels.
  virtual void* object() noexcept = 0;
  /// Its storage in full notation, for the Mandel boundary of an LU.
  virtual T* data() noexcept = 0;
  virtual void fill(T v) noexcept = 0;
  void zero() noexcept { fill(T{0}); }
};

template <typename T, typename V>
class typed_value final : public value_holder<T> {
public:
  V value{};

  typed_value() noexcept { this->zero(); }
  void* object() noexcept override { return &value; }
  T* data() noexcept override {
    if constexpr (std::is_arithmetic_v<V>)
      return &value;
    else
      return value.raw_data();
  }
  void fill(T v) noexcept override {
    if constexpr (std::is_arithmetic_v<V>)
      value = v;
    else
      value.fill(v);
  }
};

template <typename T>
using derivative_slot_base = value_holder<T>;
template <typename T, std::size_t, typename R>
using derivative_slot = typed_value<T, R>;

} // namespace numsim::materials::derivatives

#endif // NUMSIM_MATERIALS_CORE_DERIVATIVES_H
