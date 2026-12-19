#ifndef MATERIAL_INTERFACE_H
#define MATERIAL_INTERFACE_H

#include <algorithm>
#include <any>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <utility>
#include <stdexcept>
#include <type_traits>
#include <memory>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <vector>
#include <tmech/tmech.h>

#include "numsim-materials/core/derivatives.h"
#include "numsim-materials/core/property_traits.h"
#include "numsim-materials/core/property.h"
#include "numsim-materials/core/history_property.h"
#include "numsim-materials/core/history_slot.h"
#include "numsim-materials/core/input_types.h"
#include "numsim-materials/core/property_registry_interface.h"
#include "numsim-materials/core/material_ref.h"
#include "numsim-materials/core/parameter_helpers.h"
#include "numsim-materials/core/traits.h"
#include "numsim-materials/core/unknown_spec.h"

namespace numsim::materials {

namespace detail {
/// Types whose recomputed value same_value() can compare with the stored one; only these can be constant.
template <typename T>
concept verifiable = std::copy_constructible<T> && !std::is_pointer_v<T> && // a pointer compares by address
                     (std::is_arithmetic_v<T> || requires(T const& a) { tmech::norm(a - a); } || std::equality_comparable<T>);

/// Whether a recomputed value equals the stored one, to sqrt(eps) relative: independent of the units.
template <verifiable T>
bool same_value(T const& a, T const& b) {
  using std::abs;
  if constexpr (std::is_arithmetic_v<T>) {
    return abs(a - b) <= std::sqrt(std::numeric_limits<T>::epsilon()) * std::max(abs(a), abs(b));
  } else if constexpr (requires { tmech::norm(a - b); }) {
    auto const tol{std::sqrt(std::numeric_limits<std::decay_t<decltype(tmech::norm(a))>>::epsilon())};
    return tmech::norm(a - b) <= tol * std::max(tmech::norm(a), tmech::norm(b));
  } else {
    return a == b;
  }
}

/// How far `b` is from `a` relative to the larger of the two: 0 when equal, infinite when they differ and one is not finite.
template <verifiable T>
double relative_deviation(T const& a, T const& b) {
  double distance, size;
  if constexpr (std::is_arithmetic_v<T>) {
    distance = std::abs(static_cast<double>(a) - static_cast<double>(b));
    size = std::max(std::abs(static_cast<double>(a)), std::abs(static_cast<double>(b)));
  } else if constexpr (requires { tmech::norm(a - b); }) {
    distance = static_cast<double>(tmech::norm(a - b));
    size = static_cast<double>(std::max(tmech::norm(a), tmech::norm(b)));
  } else {
    return a == b ? 0 : 1;
  }
  return distance == 0 ? 0 : std::isfinite(distance) && std::isfinite(size) ? distance / size : std::numeric_limits<double>::infinity();
}

/// Whether a value is finite; types without a norm are.
template <verifiable T>
bool is_finite(T const& a) {
  if constexpr (std::is_floating_point_v<T>)
    return std::isfinite(a);
  else if constexpr (!std::is_arithmetic_v<T> && requires { tmech::norm(a - a); })
    return std::isfinite(tmech::norm(a));
  else
    return true;
}

/// A rerun constant compared with its stored value.
enum class verdict { same, changed, not_finite };
} // namespace detail

/// What the engine reports back to a residual system (solvers/system.h).
struct system_report {
  int iterations{0};                                            ///< updates of the unknowns in the last solve
  std::vector<std::pair<std::size_t, std::size_t>> zero_blocks; ///< (row, column) without a path, from finalize()
  bool planned{false};                                          ///< finalize() has filled zero_blocks
};

/// Virtual base for all materials: property registration, typed input wiring and material references;
/// work happens in the callbacks bound to properties, there is no virtual update() to override.
/// Plugins share this class with their host: bump plugin::interface_version (plugin/plugin_abi.h) when it changes.
template <typename Traits>
class material_interface {
public:
  using value_type = typename Traits::value_type;
  using input_parameter_controller = typename Traits::InputParameterController;
  using property_handler = typename Traits::PropertyHandler;
  using material_handler = typename Traits::MaterialHandler;
  using property_registry_type = property_registry_interface<property_handler, property_traits>;
  using parameter_handler = typename Traits::ParameterHandler;

  material_interface(parameter_handler param_handler,
                     property_handler& prop_handler)
      : m_parameter_handler(std::move(param_handler)),
        m_property_handler(prop_handler),
        m_name(m_parameter_handler.template get<std::string>("name")) {}

  virtual ~material_interface() = default;

  const std::string& name() const noexcept { return m_name; }

  /// Reads a parameter; a missing key or a wrong stored type is reported with the material, the key and the
  /// type this material reads (not as a bare bad_any_cast or the handler's "Key not found").
  template <typename T>
  const T& get_parameter(std::string const& key) const {
    try {
      return m_parameter_handler.template get<T>(key);
    } catch (const std::bad_any_cast&) {
      throw std::invalid_argument("material '" + m_name + "': parameter '" + key + "' is not " + detail::parameter_type_label<T>() +
                                  " as this material reads it (a whole number written without a decimal point is the usual cause)");
    } catch (const std::invalid_argument&) {
      throw std::invalid_argument("material '" + m_name + "': parameter '" + key + "' is missing");
    }
  }

  /// Overwrite a parameter in place so references bound by get_parameter() stay
  /// valid and see the new value. Assigns through the non-const get<T>(), not
  /// insert(): insert_or_assign replaces the whole std::any and relocates
  /// anything past its small buffer.
  ///
  /// T is not deduced -- set_parameter<double>("K", 250) compiles,
  /// set_parameter("K", 250) does not, where deducing int lost the write to a
  /// run-time bad_any_cast.
  ///
  /// Reaches only what the material re-reads through its bound reference: not
  /// state derived at construction, copied into a member, or consumed once for
  /// wiring, and not other materials, which hold their own handler copy.
  template <typename T>
  void set_parameter(std::string const& key,
                     std::type_identity_t<T> const& value) {
    if (m_running || (m_evaluating && *m_evaluating))
      throw std::logic_error("set_parameter(): called during evaluation");
    // The identity is cached in m_name and used as the registry key, so a write
    // here would leave the parameter disagreeing with both.
    if (key == "name")
      throw std::invalid_argument(
          "material_interface::set_parameter(): 'name' is the material's "
          "identity and cannot be changed after construction");
    try {
      m_parameter_handler.template get<T>(key) = value;
      if (m_revision)
        ++*m_revision; // the engine recomputes its constant properties
    } catch (const std::bad_any_cast&) {
      // Otherwise this surfaces as a bare "bad any_cast" naming nothing, and
      // from a type that is neither invalid_argument nor runtime_error.
      throw std::invalid_argument(
          "material_interface::set_parameter('" + key +
          "'): the requested type does not match the stored one");
    }
  }

  const auto& get_property_registry() const { return m_property_handler; }

  /// Wire all property inputs. Called at finalize().
  void wire_inputs() {
    for (auto& input : m_typed_inputs) {
      auto prop = m_property_handler.find(input->source_owner(), input->source_name());
      if (!prop)
        throw std::runtime_error(
            "wire_inputs(): property '" + input->source_owner() + "::" +
            input->source_name() + "' not found (required by material '" +
            m_name + "')");
      input->wire(**prop);
    }
  }

  /// Wire all material references. Called at finalize() before wire_inputs().
  /// Collects ALL missing materials and reports them in one error.
  void wire_materials(material_handler& handler) {
    std::vector<std::string> missing;
    std::vector<std::string> wrong_type;
    for (auto& ref : m_material_refs) {
      // Look-up and type-check are separate failures and must stay separate.
      // A single catch(...) around both reported a wrongly-typed material as
      // MISSING, so swapping a solver for one of another type told the user
      // their solver did not exist.
      material_interface* target = nullptr;
      try {
        auto& any_ref = handler.get(ref->target_name());
        target = &std::any_cast<
            std::reference_wrapper<material_interface> const&>(any_ref).get();
      } catch (...) {
        missing.push_back(ref->target_name());
        continue;
      }
      try {
        ref->wire(*target);
      } catch (...) {
        wrong_type.push_back(ref->target_name());
      }
    }
    if (!missing.empty() || !wrong_type.empty()) {
      std::string msg = "wire_materials(): material '" + m_name + "'";
      if (!missing.empty()) {
        msg += " references materials that do not exist:";
        for (auto& name : missing) msg += " '" + name + "'";
      }
      if (!wrong_type.empty()) {
        if (!missing.empty()) msg += ";";
        msg += " references materials of the wrong type:";
        for (auto& name : wrong_type) msg += " '" + name + "'";
        msg += " (they exist, but are not the type this material requires)";
      }
      throw std::runtime_error(msg);
    }
  }

  const std::vector<std::unique_ptr<input_wire_base>>& typed_inputs() const noexcept {
    return m_typed_inputs;
  }

  using property_base_type = numsim_core::property_base<property_traits>;
  /// Copies a value; the returned check compares it with the current one. Empty for types never constant.
  using snapshot = std::function<std::function<detail::verdict()>()>;
  using deviation_probe = std::function<std::function<double()>()>;

  /// An output declared a function of the parameters, of `reads` (all inputs when unset) and of the outputs
  /// `own_reads` of this material (material_base::constant_output, callback_handle::reads).
  struct constant_declaration {
    property_base_type const* output;
    std::optional<std::vector<input_wire_base const*>> reads;
    std::vector<property_base_type const*> own_reads;
    snapshot take;
  };
  const std::vector<constant_declaration>& constant_outputs() const noexcept { return m_constant_outputs; }

  /// The outputs declared unsymmetric_output(): tensors such as F, whose derivatives keep all their entries.
  auto unsymmetric_outputs() const {
    std::vector<property_base_type const*> result;
    for (auto const& [property, symmetry] : m_tensor_symmetries)
      if (is_unsymmetric(property)) result.push_back(property);
    return result;
  }
  bool is_unsymmetric(property_base_type const* output) const noexcept {
    auto const symmetry = symmetry_of(output);
    return symmetry == tensor_symmetry::none || symmetry == tensor_symmetry::major;
  }
  auto const& minor_inputs() const noexcept { return m_minor_inputs; }
  auto const& tensor_symmetries() const noexcept { return m_tensor_symmetries; }
  tensor_symmetry symmetry_of(property_base_type const* output) const noexcept {
    auto const it{m_tensor_symmetries.find(output)};
    return it == m_tensor_symmetries.end() ? tensor_symmetry::minor : it->second;
  }

  /// A callback with declared reads: the inputs it reads and the outputs it fills (its own first).
  struct read_declaration {
    property_base_type const* callback;
    std::vector<input_wire_base const*> inputs;
    std::vector<property_base_type const*> outputs;
    std::vector<input_wire_base const*> drives; ///< local inputs whose source callbacks it reruns
    std::vector<property_base_type const*> own_reads; ///< outputs of this material it reads
  };
  const std::vector<read_declaration>& declared_reads() const noexcept { return m_declared_reads; }

  /// A residual system update() solves (solvers/system.h): the unknowns, outputs of this material, until the
  /// residuals reach |R|_inf <= *tolerance. converges() declares one without unknowns.
  struct system_declaration {
    system_method method;
    std::vector<property_base_type const*> unknowns; ///< in column order
    std::vector<value_type> seeds;                   ///< start values of the scalar unknowns
    std::vector<input_wire_base const*> residuals;   ///< row i is solved for unknown i
    property_base_type const* own_residual;          ///< converges(): the output iterated to, max_iter counts passes
    value_type const* tolerance;
    int const* max_iter;
    system_report* report; ///< null for converges()
  };
  const std::vector<system_declaration>& systems() const noexcept { return m_systems; }

  /// The names of the materials this one reaches through material_ref.
  auto material_ref_targets() const {
    return m_material_refs | std::views::transform([](auto const& ref) -> const std::string& { return ref->target_name(); });
  }

  /// (output, writer): the output has no callback of its own, the writer's callback fills it.
  const auto& written_outputs() const noexcept { return m_written_by; }
  /// (earlier, later): callbacks of this material in the order they must run.
  const auto& callback_order() const noexcept { return m_callback_order; }
  /// The outputs declared stateful().
  const auto& stateful_outputs() const noexcept { return m_stateful; }
  /// The outputs declared on_demand().
  const auto& on_demand_outputs() const noexcept { return m_on_demand; }
  /// Set by the engine at finalize(): the on-demand outputs no node reads.
  void set_unread(std::vector<property_base_type const*> unread) { m_unread = std::move(unread); }

  /// Throws when an output read by a callback of this material has no writer; at finalize(), when all are bound.
  void check_reads() const {
    for (auto const& [read, reader] : m_callback_order)
      if (std::ranges::contains(m_read_declared, reader) && !read->traits().update &&
          !std::ranges::contains(m_written_by, read, &decltype(m_written_by)::value_type::first))
        throw std::logic_error("reads(): '" + m_name + "::" + read->traits().id.name + "' has no callback or writer to run after");
  }

  /// Gives the callbacks reading every input the inputs the material has now; at finalize(), before the engine reads them.
  void resolve_all_inputs() {
    for (auto& d : m_declared_reads | std::views::filter([this](auto const& d) { return std::ranges::contains(m_reads_all, d.callback); })) {
      d.inputs = all_inputs();
      for (auto& c : m_constant_outputs | std::views::filter([&](auto const& c) { return std::ranges::contains(d.outputs, c.output); }))
        c.reads = d.inputs;
    }
  }

  /// Every input of the material, as a callback reading all of them declares it (callback_handle::reads_all_inputs()).
  std::vector<input_wire_base const*> all_inputs() const {
    return m_typed_inputs | std::views::transform([](auto const& input) -> input_wire_base const* { return input.get(); }) |
           std::ranges::to<std::vector>();
  }

  /// The engine's revision counter, bumped by set_parameter(); bound at finalize().
  void bind_revision(std::size_t* revision) noexcept { m_revision = revision; }
  void bind_evaluation(bool const* running) noexcept { m_evaluating = running; }

  /// d output / d read declared by a callback (callback_handle::partials()); the read is an input or an output of
  /// this material, the block holds what partial() returns.
  struct partial_declaration {
    property_base_type const* callback;
    property_base_type const* output;
    input_wire_base const* input;  ///< the read when it is an input ...
    property_base_type const* own; ///< ... else the output of this material it is
    void const* output_value;      ///< the addresses partial() is called with
    void const* read_value;
    void const* type; ///< derivatives::type_tag of the block, checked by partial()
    std::unique_ptr<derivatives::partial_block<value_type>> block;
  };
  const std::vector<partial_declaration>& partials() const noexcept { return m_partials; }

  /// A read whose partials are declared zero (callback_handle::independent_of()), as in partial_declaration;
  /// `probe` perturbs the read for check_partials(), empty for a read that is not a scalar or tensor.
  struct independent_declaration {
    property_base_type const* callback;
    input_wire_base const* input;
    property_base_type const* own;
    std::unique_ptr<derivatives::read_probe<value_type>> probe;
  };
  const std::vector<independent_declaration>& independent_reads() const noexcept { return m_independent; }

  /// The worst relative deviation of an output of a callback from a copy taken earlier.
  struct output_deviation {
    property_base_type const* output{nullptr};
    double relative{0};
  };
  /// Copies the outputs of the callback filling `callback` (with declared reads); the returned function reports the
  /// largest relative deviation of any from its copy. Outputs of types without a comparison are not watched.
  std::function<output_deviation()> watch_outputs(property_base_type const* callback) const {
    auto const it{std::ranges::find(m_declared_reads, callback, &read_declaration::callback)};
    if (it == m_declared_reads.end())
      throw std::logic_error("watch_outputs(): the callback has no declared reads");
    std::vector<std::pair<property_base_type const*, std::function<double()>>> watched;
    for (auto const* output : it->outputs)
      for (auto const& [address, entry] : m_outputs)
        if (entry.property == output && entry.deviation)
          watched.emplace_back(output, entry.deviation());
    return [watched = std::move(watched)] {
      output_deviation worst;
      for (auto const& [output, deviation] : watched)
        if (auto const relative{deviation()}; relative > worst.relative || !worst.output)
          worst = {output, relative};
      return worst;
    };
  }

  /// Whether `callback` fills its partials when it runs: the engine sets it for the callbacks on a requested derivative.
  void request_partials(property_base_type const* callback, bool on) {
    std::erase(m_partials_requested, callback);
    if (on)
      m_partials_requested.push_back(callback);
  }
  bool partials_requested(property_base_type const* callback) const noexcept {
    return std::ranges::contains(m_partials_requested, callback);
  }

  /// Marks the partial held by `block` as read by `readers` (derivatives::reader bits): want_partial() is true for it
  /// while a fill for one of them runs.
  void request_partial(derivatives::partial_block<value_type> const* block, std::uint8_t readers = derivatives::derivative_reader) {
    if (auto const it{std::ranges::find(m_partials, block, [](auto const& p) { return p.block.get(); })}; it != m_partials.end())
      it->block->add_readers(readers);
  }
  bool checking_perturbation() const noexcept { return m_checking_perturbation; }
  /// Only the perturbed callback may evaluate a smooth extension off a constraint.
  template<class Run>
  void run_perturbed(Run const& run) {
    struct restore {
      bool& flag;
      bool previous;
      ~restore() { flag = previous; }
    } guard{m_checking_perturbation, std::exchange(m_checking_perturbation, true)};
    run();
  }
  /// Makes want_partial() true for every partial of the requested callbacks, as the finite-difference check needs.
  void request_all_partials(bool on) noexcept { m_all_partials = on; }

  /// A callback whose partials a separate function fills (callback_handle::fills_partials()).
  struct fill_declaration {
    property_base_type const* callback;
    std::function<void()> fill;
    mutable std::uint8_t filled{0}; ///< the readers whose blocks hold the state the callback last ran at
  };
  /// The fill of `callback`, null if the callback fills its partials itself. Stable once the material is built.
  fill_declaration const* fill_of(property_base_type const* callback) const noexcept {
    auto const it{std::ranges::find(m_fills, callback, &fill_declaration::callback)};
    return it != m_fills.end() ? &*it : nullptr;
  }

  /// Runs `run`, the update of `callback`, with want_partials() as requested for it; the engine wraps those callbacks.
  /// A callback with a fill (`fill`) runs with want_partials() false.
  template <typename Run>
  void run_callback(property_base_type const* callback, Run const& run, fill_declaration const* fill = nullptr) {
    struct restore {
      material_interface& self;
      bool outer;
      property_base_type const* outer_callback;
      std::uint8_t outer_readers;
      ~restore() {
        self.m_want_partials = outer;
        self.m_running = outer_callback;
        self.m_want_readers = outer_readers;
      }
    } const guard{*this, std::exchange(m_want_partials, !fill && partials_requested(callback)), std::exchange(m_running, callback),
                  std::exchange(m_want_readers, derivatives::every_reader)};
    if (fill)
      fill->filled = 0; // before run(): a throwing run may have changed what the partials depend on
    run();
  }

  /// Fills the partials `readers` read of the callback of `fill`, unless filled for them since it last ran:
  /// want_partials() is true and want_partial() true for the blocks of those readers.
  void fill_partials(fill_declaration const& fill, std::uint8_t readers = derivatives::derivative_reader) {
    if (!(readers & ~fill.filled))
      return;
    struct restore {
      material_interface& self;
      bool outer;
      property_base_type const* outer_callback;
      std::uint8_t outer_readers;
      ~restore() {
        self.m_want_partials = outer;
        self.m_running = outer_callback;
        self.m_want_readers = outer_readers;
      }
    } const guard{*this, std::exchange(m_want_partials, true), std::exchange(m_running, fill.callback),
                  std::exchange(m_want_readers, readers)};
    fill.fill();
    fill.filled |= readers;
  }

  /// A declared partial found once (partial_of()): wanted() and value() search nothing.
  template <typename Out, typename In>
  class partial_handle {
  public:
    partial_handle() = default;
    /// As want_partial() for the callback the partial belongs to; false for a handle never set.
    bool wanted() const noexcept {
      return m_block && m_owner->m_want_partials && (m_owner->m_all_partials || (m_block->readers() & m_owner->m_want_readers));
    }
    auto& value() noexcept { return *m_value; }

  private:
    friend class material_interface;
    using value_t = derivatives::partial_t<Out, In, value_type, Traits::Dim>;
    partial_handle(material_interface const* owner, derivatives::partial_block<value_type> const* block, value_t* value) noexcept
        : m_owner(owner), m_block(block), m_value(value) {}
    material_interface const* m_owner{nullptr};
    derivatives::partial_block<value_type> const* m_block{nullptr};
    value_t* m_value{nullptr};
  };

protected:
  /// False for an output declared on_demand() that no node reads: its callback may leave it unfilled.
  template <typename Out>
  bool is_read(Out const& output) const noexcept {
    auto const it{m_outputs.find(static_cast<void const*>(&output))};
    return it == m_outputs.end() || !std::ranges::contains(m_unread, it->second.property);
  }

  /// True while the running callback is to fill its declared partials: a requested derivative passes through it.
  bool want_partials() const noexcept { return m_want_partials; }

  /// True while the running callback is requested and a requested derivative reads d output / d read; a partial
  /// that is not requested is not read by any plan, so the callback may skip it.
  template <typename Out, typename In>
  bool want_partial(Out const& output, In const& read) const noexcept {
    if (!m_want_partials)
      return false;
    return std::ranges::any_of(m_partials, [&](auto const& p) {
      return p.callback == m_running && (m_all_partials || (p.block->readers() & m_want_readers)) &&
             p.output_value == static_cast<void const*>(&output) &&
             p.read_value == static_cast<void const*>(&read);
    });
  }

  /// The partial d output / d read the callback fills, declared by partials(): rank(output) + rank(read).
  template <typename Out, typename In>
  auto& partial(Out const& output, In const& read) {
    return block_of("partial", output, read).value;
  }

  /// partial(), found once: a handle for a member, set in the constructor after partials().
  template <typename Out, typename In>
  auto partial_of(Out const& output, In const& read) {
    auto& block{block_of("partial_of", output, read)};
    return partial_handle<derivatives::value_of_t<Out>, derivatives::value_of_t<In>>{this, &block, &block.value};
  }

  template <typename Out, typename In>
  auto& block_of(char const* what, Out const& output, In const& read) {
    using block_type = derivatives::typed_partial<value_type, Traits::Dim, Out, In>;
    auto const it{std::ranges::find_if(m_partials, [&](auto const& p) {
      return p.output_value == static_cast<void const*>(&output) && p.read_value == static_cast<void const*>(&read);
    })};
    if (it == m_partials.end() || it->type != &derivatives::type_tag<block_type>)
      throw std::logic_error(std::string{what} + "(): material '" + m_name + "' fills a partial its callback did not declare in partials()");
    return *static_cast<block_type*>(it->block.get());
  }

  /// The callback filling `callback` (after its reads()) fills d output / d read through partial().
  template <typename Out, typename In>
  void declare_partial(void const* callback, Out const& output, In const& read) {
    static_assert(derivatives::node_value<derivatives::value_of_t<Out>, value_type, Traits::Dim> &&
                      derivatives::node_value<derivatives::value_of_t<In>, value_type, Traits::Dim>,
                  "partials(): outputs and reads are scalars or tensors of rank 2 or 4, symmetric or declared unsymmetric_output()");
    auto const& [d, entry]{declared_read_of("partials", callback)};
    auto const& out{output_entry_of("partials", &output)};
    if (!std::ranges::contains(d->outputs, out.property))
      throw std::logic_error("partials(): '" + key_of(out) + "' is not an output of the callback of '" + key_of(entry) + "'");
    auto const [input, own]{read_of<In>("partials", *d, entry, read)};
    if (std::ranges::any_of(m_partials, [&](auto const& p) { return p.output == out.property && p.input == input && p.own == own; }))
      throw std::logic_error("partials(): '" + key_of(out) + "' declares a partial twice");
    if (is_independent(d->callback, input, own))
      throw std::logic_error("partials(): '" + key_of(entry) + "' declares a read both in partials() and independent_of()");
    using block_type = derivatives::typed_partial<value_type, Traits::Dim, Out, In>;
    m_partials.push_back({d->callback, out.property, input, own, &output, &read, &derivatives::type_tag<block_type>,
                          std::make_unique<block_type>(output)});
  }

  /// `fill` fills the partials the callback filling `callback` declared (after its partials()).
  void declare_fill(void const* callback, std::function<void()> fill) {
    auto const& [d, entry]{declared_read_of("fills_partials", callback)};
    if (!std::ranges::contains(m_partials, d->callback, &partial_declaration::callback))
      throw std::logic_error("fills_partials(): the callback of '" + key_of(entry) + "' declares no partials() before it");
    if (fill_of(d->callback))
      throw std::logic_error("fills_partials(): the callback of '" + key_of(entry) + "' declares a fill twice");
    m_fills.push_back({d->callback, std::move(fill)});
  }

  /// The outputs of the callback filling `callback` do not depend on `read`: its partials are zero. It holds for every
  /// output of the callback, and check_partials() perturbs the read to verify it.
  template <typename In>
  void declare_independent(void const* callback, In const& read) {
    auto const& [d, entry]{declared_read_of("independent_of", callback)};
    auto const [input, own]{read_of<In>("independent_of", *d, entry, read)};
    if (is_independent(d->callback, input, own) ||
        std::ranges::any_of(m_partials, [&](auto const& p) { return p.callback == d->callback && p.input == input && p.own == own; }))
      throw std::logic_error("independent_of(): '" + key_of(entry) + "' declares a read twice or also in partials()");
    std::unique_ptr<derivatives::read_probe<value_type>> probe;
    if constexpr (derivatives::node_value<derivatives::value_of_t<In>, value_type, Traits::Dim>)
      probe = std::make_unique<derivatives::typed_read<value_type, Traits::Dim, derivatives::value_of_t<In>>>();
    m_independent.push_back({d->callback, input, own, std::move(probe)});
  }

  template <typename T>
  T& add_property(std::string const& property_name, T&& data = T()) {
    T& value{m_property_handler.template add_property<T>(name(), property_name, std::forward<T>(data))};
    snapshot take;
    if constexpr (detail::verifiable<T>)
      take = [&value] {
        return std::function<detail::verdict()>{[&value, copy = value] {
          using enum detail::verdict;
          return !detail::is_finite(value) ? not_finite : detail::same_value(copy, value) ? same : changed;
        }};
      };
    deviation_probe deviation;
    if constexpr (detail::verifiable<T>)
      deviation = [&value] { return std::function<double()>{[&value, copy = value] { return detail::relative_deviation(copy, value); }}; };
    m_outputs[&value] = {*m_property_handler.find(name(), property_name), std::move(take), std::move(deviation)};
    return value;
  }

  template <typename T>
  history_property<T>& add_history(std::string const& property_name, T&& data = T()) {
    auto& value{m_property_handler.template add_history<T>(name(), property_name, std::forward<T>(data))};
    deviation_probe deviation;
    if constexpr (detail::verifiable<T>)
      deviation = [&value] {
        return std::function<double()>{[&value, copy = value.new_value()] { return detail::relative_deviation(copy, value.new_value()); }};
      };
    m_outputs[&value] = {*m_property_handler.find(name(), property_name), {}, std::move(deviation)}; // never constant
    if constexpr (history_codec_for<default_codec<T>, T, value_type>)
      m_history_slots.insert_or_assign(&value, history_slot<value_type>{value, default_codec<T>{}});
    return value;
  }

  /// A history a host stores and rotates as `codec` says (core/history_codec.h).
  template <typename T, typename Codec>
    requires history_codec_for<Codec, T, value_type>
  history_property<T>& add_history(std::string const& property_name, T&& data, Codec codec) {
    auto& value{add_history<T>(property_name, std::forward<T>(data))};
    m_history_slots.insert_or_assign(&value, history_slot<value_type>{value, codec});
    m_explicit_history_codecs.push_back(&value);
    return value;
  }

public:
  /// How a host stores and rotates `history`; null when its value has no codec.
  history_slot<value_type> const* history_slot_of(property_base_type const* history) const {
    auto const it{m_history_slots.find(history)};
    return it == m_history_slots.end() ? nullptr : &it->second;
  }

private:
  std::unordered_map<property_base_type const*, history_slot<value_type>> m_history_slots;
  std::vector<property_base_type const*> m_explicit_history_codecs;

protected:
  template <typename T>
  input_property<T, property_traits>& add_input(
      std::string source_material, std::string source_property,
      EdgeKind edge_kind = EdgeKind::Global) {
    auto ptr = std::make_unique<input_property<T, property_traits>>(
        std::move(source_material), std::move(source_property), edge_kind);
    auto& ref = *ptr;
    m_typed_inputs.push_back(std::move(ptr));
    return ref;
  }

  /// One input per entry of the list parameter `parameter` (missing: none), each "material" (reading
  /// `default_property`) or "material::property"; an entry listed twice is an error.
  template <typename T>
  std::vector<input_property<T, property_traits> const*> add_inputs(std::string const& parameter, std::string const& default_property,
                                                                   EdgeKind edge_kind = EdgeKind::Global) {
    std::vector<input_property<T, property_traits> const*> inputs;
    if (!m_parameter_handler.contains(parameter))
      return inputs;
    for (auto const& entry : get_parameter<std::vector<std::string>>(parameter)) {
      auto const source{[&] {
        try {
          return parse_source(entry, default_property);
        } catch (std::invalid_argument const& e) {
          throw std::invalid_argument(m_name + ": " + parameter + ": " + e.what());
        }
      }()};
      if (std::ranges::any_of(inputs, [&](auto const* i) { return i->source_owner() == source.material && i->source_name() == source.property; }))
        throw std::invalid_argument(m_name + ": " + parameter + " lists '" + source.material + "::" + source.property + "' twice");
      inputs.push_back(&add_input<T>(source.material, source.property, edge_kind));
    }
    return inputs;
  }

  template <typename T>
  input_history<T, property_traits>& add_input_history(
      const connection_source& src, EdgeKind edge_kind = EdgeKind::Global) {
    auto ptr = std::make_unique<input_history<T, property_traits>>(
        src.material, src.property, edge_kind);
    auto& ref = *ptr;
    m_typed_inputs.push_back(std::move(ptr));
    return ref;
  }

  /// The callback filling `outputs` reads every input, as the material has them at finalize().
  void declare_reads_all(std::vector<void const*> const& outputs, bool verifiable) {
    declare_reads(outputs, {}, {}, verifiable);
    m_reads_all.push_back(m_declared_reads.back().callback);
  }

  /// `output` is the value add_property() returned, its address identifies the property.
  void declare_constant(void const* output, std::optional<std::vector<input_wire_base const*>> reads) {
    auto const& entry{output_entry_of("constant_output", output)};
    if (entry.property->is_history())
      throw std::logic_error("constant_output(): '" + key_of(entry) + "' is history, never constant");
    if (!entry.take)
      throw std::logic_error("constant_output(): '" + key_of(entry) + "' has a type that cannot be compared");
    if (reads)
      check_inputs("constant_output", entry, *reads);
    check_undeclared("constant_output", entry);
    m_constant_outputs.push_back({entry.property, std::move(reads), {}, entry.take});
  }

  /// Elasticity inputs require both minor symmetries. Optionally retain the exact
  /// producer symmetry for an identity partial, resolved once during finalization.
  void require_minor(input_wire_base const& input, tensor_symmetry* resolved = nullptr) {
    m_minor_inputs.emplace_back(&input, resolved);
  }

  /// The given output is a tensor without minor symmetry.
  void declare_unsymmetric(void const* output) {
    declare_tensor_symmetry(output, tensor_symmetry::none);
  }

  void declare_tensor_symmetry(void const* output, tensor_symmetry symmetry) {
    auto const& entry{output_entry_of("tensor_symmetry", output)};
    auto const rank{derivatives::property_rank<value_type, Traits::Dim>(*entry.property)};
    if (!rank || *rank == 0) throw std::invalid_argument("tensor_symmetry(): requires a rank-2 or rank-4 output");
    tensor_descriptor{*rank, symmetry}.validate();
    if (!m_tensor_symmetries.emplace(entry.property, symmetry).second)
      throw std::logic_error("tensor_symmetry(): '" + key_of(entry) + "' is declared twice");
    if (symmetry == tensor_symmetry::none || symmetry == tensor_symmetry::major) {
      if constexpr (Traits::Dim == 3) {
        if (entry.property->is_history() && !std::ranges::contains(m_explicit_history_codecs, entry.property)) {
          auto const replace{[&]<std::size_t Rank>() {
            using V = tmech::tensor<value_type, 3, Rank>;
            auto& history{dynamic_cast<history_property<V>&>(**m_property_handler.find(name(), entry.property->traits().id.name))};
            m_history_slots.insert_or_assign(entry.property, history_slot<value_type>{history, codecs::full_spatial_tensor<Rank>{}});
          }};
          if (*rank == 2) replace.template operator()<2>();
          else replace.template operator()<4>();
        }
      }
    }
  }

  /// The callback filling `outputs` reads the parameters, `inputs` and the outputs `own` of this material only:
  /// it runs after their writers, and its outputs are constant once all reads are (when they can be constant).
  void declare_reads(std::vector<void const*> const& outputs, std::vector<input_wire_base const*> inputs,
                     std::vector<void const*> const& own, bool verifiable) {
    auto const& callback{output_entry_of("reads", outputs.front())};
    if (std::ranges::contains(m_read_declared, callback.property))
      throw std::logic_error("reads(): '" + key_of(callback) + "' declares its reads twice");
    m_read_declared.push_back(callback.property);
    check_inputs("reads", callback, inputs);
    std::vector<property_base_type const*> own_reads;
    for (auto const* output : own) {
      auto const& read{output_entry_of("reads", output)};
      if (std::ranges::contains(outputs, output))
        throw std::logic_error("reads(): '" + key_of(callback) + "' reads its own output '" + key_of(read) + "'");
      m_callback_order.emplace_back(read.property, callback.property); // after its writer: writer -> read
      own_reads.push_back(read.property);
    }
    auto const entries{outputs | std::views::transform([this](void const* output) { return &output_entry_of("reads", output); }) |
                       std::ranges::to<std::vector>()};
    m_declared_reads.push_back({callback.property, inputs,
                                entries | std::views::transform(&output_entry::property) | std::ranges::to<std::vector>(), {},
                                own_reads});
    if (verifiable && std::ranges::none_of(entries, [this](auto const* entry) {
          return entry->property->is_history() || std::ranges::contains(m_stateful, entry->property);
        }))
      for (auto const* entry : entries) {
        check_undeclared("reads", *entry);
        m_constant_outputs.push_back({entry->property, inputs, own_reads, entry->take});
      }
  }

  /// The callback filling `callback` (after its reads()) reruns the source callbacks of the local inputs `driven`.
  void declare_drives(void const* callback, std::vector<input_wire_base const*> driven) {
    auto const& entry{output_entry_of("drives", callback)};
    auto const it{std::ranges::find(m_declared_reads, entry.property, &read_declaration::callback)};
    if (it == m_declared_reads.end())
      throw std::logic_error("drives(): '" + key_of(entry) + "' declares what it drives before its reads");
    if (!it->drives.empty())
      throw std::logic_error("drives(): '" + key_of(entry) + "' declares what it drives twice");
    check_inputs("drives", entry, driven);
    if (!std::ranges::all_of(driven, [&](auto const* input) {
          return input->edge_kind() == EdgeKind::Local && std::ranges::contains(it->inputs, input);
        }))
      throw std::logic_error("drives(): '" + key_of(entry) + "' drives an input it does not read over a local edge");
    it->drives = std::move(driven);
  }

  /// The outputs are never constant: the callback filling them keeps state or has side effects.
  void declare_stateful(std::vector<void const*> const& outputs) {
    for (auto const* output : outputs) {
      auto const* property{output_entry_of("stateful", output).property};
      m_stateful.push_back(property);
      std::erase_if(m_constant_outputs, [property](auto const& d) { return d.output == property; });
    }
  }

  /// The output is filled only while a node reads it (is_read()).
  void declare_on_demand(void const* output) { m_on_demand.push_back(output_entry_of("on_demand", output).property); }

  /// `residual` is one of `outputs` (a callback's); `tolerance` and `max_passes` live in the parameter handler.
  void declare_converges(std::vector<void const*> const& outputs, value_type const& residual, value_type const& tolerance,
                         int const& max_passes) {
    auto const& entry{output_entry_of("converges", &residual)};
    if (!std::ranges::contains(outputs, static_cast<void const*>(&residual)))
      throw std::logic_error("converges(): '" + key_of(entry) + "' is not an output of the callback of '" +
                             key_of(output_entry_of("converges", outputs.front())) + "'");
    if (std::ranges::contains(m_systems, entry.property, &system_declaration::own_residual))
      throw std::logic_error("converges(): '" + key_of(entry) + "' is declared twice");
    m_systems.push_back({system_method::picard, {}, {}, {}, entry.property, &tolerance, &max_passes, nullptr});
  }

  /// `unknowns` are values add_property() or add_history() returned, `residuals` inputs of this material.
  void declare_system(system_method method, std::vector<void const*> const& unknowns, std::vector<value_type> seeds,
                      std::vector<input_wire_base const*> residuals, value_type const& tolerance, int const& max_iter,
                      system_report& report) {
    if (residuals.empty() || (unknowns.empty() && method != system_method::picard))
      throw std::logic_error("system(): material '" + m_name + "' requires residuals and only Picard allows no unknowns");
    if (seeds.size() != unknowns.size() || (method == system_method::picard && !unknowns.empty() && residuals.size() != unknowns.size()))
      throw std::logic_error("system(): material '" + m_name + "' requires one seed per unknown and matching Picard residuals");
    if (!std::ranges::all_of(residuals, [this](auto const* r) { return std::ranges::contains(m_typed_inputs, r, &std::unique_ptr<input_wire_base>::get); }))
      throw std::logic_error("system(): material '" + m_name + "' names a residual that is not one of its inputs");
    std::vector<property_base_type const*> properties;
    for (auto const* unknown : unknowns)
      properties.push_back(output_entry_of("system", unknown).property);
    m_systems.push_back({method, std::move(properties), std::move(seeds), std::move(residuals), nullptr, &tolerance, &max_iter, &report});
  }

  void declare_written_by(void const* output, void const* writer) {
    auto const& out{output_entry_of("written_by", output)};
    auto const& by{output_entry_of("written_by", writer)};
    if (has_callback(out) || has_writer(out))
      throw std::logic_error("written_by(): '" + key_of(out) + "' has a callback or a writer already");
    if (!has_callback(by))
      throw std::logic_error("written_by(): '" + key_of(by) + "' has no callback to write with");
    m_written_by.emplace_back(out.property, by.property);
  }

  const std::string& output_name(void const* output) const {
    return output_entry_of("add_callback", output).property->traits().id.name;
  }
  /// Whether something fills the output already: its own callback or a declared writer.
  bool is_bound(void const* output) const {
    auto const& entry{output_entry_of("add_callback", output)};
    return has_callback(entry) || has_writer(entry);
  }

  void declare_order(void const* later, void const* earlier) {
    auto const& first{output_entry_of("runs_after", earlier)};
    auto const& second{output_entry_of("runs_after", later)};
    for (auto const* entry : {&first, &second})
      if (!has_callback(*entry))
        throw std::logic_error("runs_after(): '" + key_of(*entry) + "' has no callback of its own to order");
    m_callback_order.emplace_back(first.property, second.property);
  }

  /// Add a lazy reference to another material, resolved at finalize().
  template <typename T>
  material_ref<T, Traits>& add_material_ref(std::string name) {
    auto ptr = std::make_unique<material_ref<T, Traits>>(std::move(name));
    auto& ref = *ptr;
    m_material_refs.push_back(std::move(ptr));
    return ref;
  }

  parameter_handler m_parameter_handler;
  property_registry_type m_property_handler;
  std::string m_name;

private:
  std::vector<std::unique_ptr<input_wire_base>> m_typed_inputs;
  std::vector<std::unique_ptr<material_ref_base<Traits>>> m_material_refs;
  struct output_entry {
    property_base_type const* property;
    snapshot take;
    deviation_probe deviation; ///< copies the value; the returned function gives its relative deviation from the copy
  };
  std::unordered_map<void const*, output_entry> m_outputs; ///< value address -> property
  std::vector<constant_declaration> m_constant_outputs;
  std::unordered_map<property_base_type const*, tensor_symmetry> m_tensor_symmetries;
  std::vector<std::pair<input_wire_base const*, tensor_symmetry*>> m_minor_inputs;
  std::vector<property_base_type const*> m_read_declared; ///< callbacks with declared reads
  std::vector<read_declaration> m_declared_reads;
  std::vector<property_base_type const*> m_stateful;      ///< outputs never constant
  std::vector<property_base_type const*> m_on_demand;     ///< outputs filled only when read
  std::vector<property_base_type const*> m_unread;        ///< on-demand outputs no node reads
  std::vector<system_declaration> m_systems;
  std::vector<std::pair<property_base_type const*, property_base_type const*>> m_written_by, m_callback_order;

  /// The entry of an output of this material; declarations end at finalize(), when the engine reads them.
  output_entry const& output_entry_of(char const* what, void const* output) const {
    if (m_revision)
      throw std::logic_error(std::string{what} + "(): material '" + m_name + "' declares after finalize()");
    auto const it{m_outputs.find(output)};
    if (it == m_outputs.end())
      throw std::logic_error(std::string{what} + "(): material '" + m_name + "' named a value that is not one of its outputs");
    return it->second;
  }
  void check_inputs(char const* what, output_entry const& entry, std::vector<input_wire_base const*>& reads) const {
    std::erase(reads, nullptr); // an absent optional input
    auto const is_input{[this](input_wire_base const* read) {
      return std::ranges::contains(m_typed_inputs, read, [](auto const& input) { return input.get(); });
    }};
    if (!std::ranges::all_of(reads, is_input))
      throw std::logic_error(std::string{what} + "(): '" + key_of(entry) + "' declares a read that is not an input of the material");
  }
  void check_undeclared(char const* what, output_entry const& entry) const {
    if (std::ranges::contains(m_constant_outputs, entry.property, &constant_declaration::output))
      throw std::logic_error(std::string{what} + "(): '" + key_of(entry) + "' is declared twice");
  }
  std::string key_of(output_entry const& entry) const { return m_name + "::" + entry.property->traits().id.name; }
  static bool has_callback(output_entry const& entry) { return static_cast<bool>(entry.property->traits().update); }
  bool has_writer(output_entry const& entry) const {
    return std::ranges::contains(m_written_by, entry.property, &decltype(m_written_by)::value_type::first);
  }
  /// The read declaration of the callback filling `callback`, which partials() and independent_of() follow.
  std::pair<read_declaration*, output_entry const&> declared_read_of(char const* what, void const* callback) {
    auto const& entry{output_entry_of(what, callback)};
    auto const it{std::ranges::find(m_declared_reads, entry.property, &read_declaration::callback)};
    if (it == m_declared_reads.end())
      throw std::logic_error(std::string{what} + "(): '" + key_of(entry) + "' declares partials before its reads");
    return {&*it, entry};
  }
  /// A read of `d` as (input, own output); throws when the callback does not read it.
  template <typename In>
  std::pair<input_wire_base const*, property_base_type const*> read_of(char const* what, read_declaration const& d,
                                                                      output_entry const& entry, In const& read) const {
    if constexpr (std::derived_from<In, input_wire_base>) {
      if (std::ranges::contains(d.inputs, static_cast<input_wire_base const*>(&read)))
        return {&read, nullptr};
    } else if (auto const it{m_outputs.find(&read)};
               it != m_outputs.end() && std::ranges::contains(d.own_reads, it->second.property)) {
      return {nullptr, it->second.property};
    }
    throw std::logic_error(std::string{what} + "(): '" + key_of(entry) + "' names a read its callback does not declare in reads()");
  }
  bool is_independent(property_base_type const* callback, input_wire_base const* input, property_base_type const* own) const {
    return std::ranges::any_of(m_independent, [&](auto const& i) { return i.callback == callback && i.input == input && i.own == own; });
  }

  std::vector<partial_declaration> m_partials;
  std::vector<independent_declaration> m_independent;
  std::vector<property_base_type const*> m_partials_requested; ///< callbacks filling their partials
  std::vector<fill_declaration> m_fills;
  bool m_want_partials{false};
  std::uint8_t m_want_readers{derivatives::every_reader}; ///< the readers the running fill writes for
  bool m_checking_perturbation{false};
  bool m_all_partials{false};
  property_base_type const* m_running{nullptr}; ///< the callback run_callback() runs
  std::size_t* m_revision{nullptr};
  bool const* m_evaluating{nullptr};
  std::vector<property_base_type const*> m_reads_all; ///< callbacks reading every input (declare_reads_all)
};

} // namespace numsim::materials

#endif // MATERIAL_INTERFACE_H
