#ifndef MATERIAL_BASE_H
#define MATERIAL_BASE_H

#include <algorithm>
#include <functional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <numsim-core/input_parameter_controller.h>
#include <numsim-core/wrapper.h>

#include "numsim-materials/core/material_interface.h"
#include "numsim-materials/core/parameter_helpers.h"

namespace numsim::materials {

namespace detail {
template <typename A>
concept pointer_range = std::ranges::range<A const> && std::is_pointer_v<std::ranges::range_value_t<A const>>;

/// The output type behind an add_callback() argument: a reference, a pointer or a range of pointers.
template <typename A>
auto output_of() {
  if constexpr (std::is_pointer_v<A>)
    return std::type_identity<std::remove_cv_t<std::remove_pointer_t<A>>>{};
  else if constexpr (pointer_range<A>)
    return std::type_identity<std::remove_cv_t<std::remove_pointer_t<std::ranges::range_value_t<A const>>>>{};
  else
    return std::type_identity<A>{};
}
template <typename A>
using output_t = typename decltype(output_of<A>())::type;
} // namespace detail

/// CRTP material base — provides parameter validation, output/history
/// property creation with callback binding, and material registration.
template <typename Derived, typename Traits>
class material_base : public material_interface<Traits> {
public:
  using value_type = typename Traits::value_type;
  using property_handler = typename Traits::PropertyHandler;
  using parameter_handler = typename Traits::ParameterHandler;
  using material_handler = typename Traits::MaterialHandler;
  using input_parameter_controller = typename Traits::InputParameterController;

  static constexpr std::size_t Dim{Traits::Dim};

  using base = material_interface<Traits>;

  material_base() = delete;

  material_base(parameter_handler const& parameter,
                property_handler& properties,
                material_handler& /*materials*/)
      : base(checked(parameter), properties)
  {
    // Registration in the material handler happens in object_store::create,
    // AFTER the derived constructor has returned -- see the note there.
  }

  material_base(material_base const&) = delete;
  material_base(material_base&&) = delete;
  virtual ~material_base() = default;
  const material_base& operator=(material_base const&) = delete;

  static inline input_parameter_controller parameters() {
    input_parameter_controller param;
    param.template insert<std::string>("name").template add<is_required>();
    return param;
  }

protected:

  /// Create an output property; add_callback() binds the callback that fills it.
  template<typename T>
  T& add_output(std::string const& property_name) {
    return base::template add_property<T>(property_name);
  }

  /// Create a history output property; add_callback() binds the callback that fills it.
  template<typename T>
  history_property<T>& add_history_output(std::string const& property_name, T initial = T{}) {
    return base::template add_history<T>(property_name, std::move(initial));
  }

  /// As above, stored and rotated by a host as `codec` says (core/history_codec.h).
  template<typename T, typename Codec>
    requires history_codec_for<Codec, T, value_type>
  history_property<T>& add_history_output(std::string const& property_name, Codec codec, T initial = T{}) {
    return base::template add_history<T>(property_name, std::move(initial), codec);
  }

  template<typename T>
  [[deprecated("bind the callback with add_callback(&callback, output).reads(...)")]]
  T& add_output(std::string const& property_name, void (Derived::*callback)()) {
    auto& ref = add_output<T>(property_name);
    if (callback)
      bind_callback(property_name, callback);
    return ref;
  }

  // Deduce the callback type so a numeric zero selects the initial-value overload.
  template<typename T, typename Callback>
    requires (std::is_member_function_pointer_v<Callback> &&
              std::is_convertible_v<Callback, void (Derived::*)()>)
  [[deprecated("bind the callback with add_callback(&callback, output).reads(...)")]]
  history_property<T>& add_history_output(std::string const& property_name, Callback callback, T initial = T{}) {
    auto& ref = add_history_output<T>(property_name, std::move(initial));
    if (callback)
      bind_callback(property_name, static_cast<void (Derived::*)()>(callback));
    return ref;
  }

  /// `output` (as add_output returned it) is a function of the parameters and of the material's inputs only:
  /// once they are constant too (over global edges), the engine computes it once instead of on every update.
  template <detail::verifiable T>
  [[deprecated("declare the reads of the callback filling it: add_callback(...).reads(...)")]]
  void constant_output(T const& output) {
    base::declare_constant(&output, std::nullopt);
  }

  /// As above, reading only `reads` of the inputs.
  template <detail::verifiable T>
  [[deprecated("declare the reads of the callback filling it: add_callback(...).reads(...)")]]
  void constant_output(T const& output, std::vector<input_wire_base const*> reads) {
    base::declare_constant(&output, std::move(reads));
  }

  /// `output` (as add_output or add_history_output returned it), a tensor of rank 2 or 4, has no minor symmetry, as F:
  /// a derivative with respect to it keeps all its entries, and the partials of its readers are checked in all of them.
  template <typename V>
  void unsymmetric_output(V const& output) {
    using value = derivatives::value_of_t<V>;
    static_assert(std::is_same_v<value, tmech::tensor<value_type, Dim, 2>> || std::is_same_v<value, tmech::tensor<value_type, Dim, 4>>,
                  "unsymmetric_output(): a tensor of rank 2 or 4");
    base::declare_unsymmetric(&output);
  }

  /// Declares the admissible tensor space; the rank comes from the output's C++ type.
  template <typename V>
  void output_symmetry(V const& output, tensor_symmetry symmetry) {
    base::declare_tensor_symmetry(&output, symmetry);
  }

  /// A callback bound by add_callback() and the outputs it fills; their constness follows from its reads.
  /// Used in the constructor: the declarations it makes live in the material.
  /// A chain started on a temporary returns a handle by value. A named handle
  /// can be reused by reference while it and the material are alive.
  template <bool Verifiable>
  class callback_handle {
  public:
    explicit callback_handle(material_base& owner) : m_owner(owner) {}

    /// The callback reads the parameters and every input the material has at finalize().
    callback_handle& reads_all_inputs() & {
      m_owner.declare_reads_all(m_outputs, Verifiable);
      return *this;
    }

    callback_handle reads_all_inputs() && {
      reads_all_inputs();
      return std::move(*this);
    }

    [[deprecated("reads_all_inputs(): it declares the reads, constness follows from them")]]
    callback_handle& constant() &
      requires Verifiable
    {
      return reads_all_inputs();
    }

    [[deprecated("reads_all_inputs(): it declares the reads, constness follows from them")]]
    callback_handle constant() &&
      requires Verifiable
    {
      return std::move(*this).reads_all_inputs();
    }

    /// The callback reads the parameters and `reads` only: inputs and outputs of this material, as references,
    /// pointers (null ones skipped) or ranges of pointers. It runs after the writers of the outputs it reads;
    /// its outputs are computed once while all reads are constant.
    template <typename... Reads>
    callback_handle& reads(Reads const&... reads) & {
      std::vector<input_wire_base const*> inputs;
      std::vector<void const*> outputs;
      (sort_read(inputs, outputs, reads), ...);
      m_owner.declare_reads(m_outputs, std::move(inputs), outputs, Verifiable);
      return *this;
    }

    template <typename... Reads>
    callback_handle reads(Reads const&... reads) && {
      this->reads(reads...);
      return std::move(*this);
    }

    /// The callback reruns the callbacks behind these local inputs (update_source()): it runs after whatever
    /// they read globally, as backward_euler after the time step its residual reads. After reads().
    template <typename... Inputs>
    callback_handle& drives(Inputs const&... inputs) & {
      std::vector<input_wire_base const*> driven;
      (collect(driven, inputs), ...);
      m_owner.declare_drives(m_outputs.front(), std::move(driven));
      return *this;
    }

    template <typename... Inputs>
    callback_handle drives(Inputs const&... inputs) && {
      drives(inputs...);
      return std::move(*this);
    }

    /// The callback keeps state of its own or acts outside its outputs (it adds to its last value, records a
    /// row): it runs on every update, however constant its reads are.
    callback_handle& stateful() & {
      m_owner.declare_stateful(m_outputs);
      return *this;
    }

    callback_handle stateful() && {
      stateful();
      return std::move(*this);
    }

    /// These outputs (not the first) are filled only while a node reads them: is_read() tells the callback, and a
    /// direct get() of one that no node reads throws.
    template <typename... Outputs>
    callback_handle& on_demand(Outputs const&... outputs) & {
      std::vector<void const*> named;
      (collect(named, outputs), ...);
      for (auto const* output : named) {
        if (output == m_outputs.front() || !std::ranges::contains(m_outputs, output))
          throw std::logic_error("on_demand(): material '" + m_owner.name() + "' names a value that is not a further output of the callback");
        m_owner.declare_on_demand(output);
      }
      return *this;
    }

    template <typename... Outputs>
    callback_handle on_demand(Outputs const&... outputs) && {
      on_demand(outputs...);
      return std::move(*this);
    }

    /// The callback fills d output / d read for each of `reads` (as in reads()) through partial() while
    /// want_partials() is true. After reads().
    template <typename Output, typename... Reads>
    callback_handle& partials(Output const& output, Reads const&... reads) & {
      (each_read(reads, [&](auto const& read) { m_owner.declare_partial(m_outputs.front(), output, read); }), ...);
      return *this;
    }

    template <typename Output, typename... Reads>
    callback_handle partials(Output const& output, Reads const&... reads) && {
      partials(output, reads...);
      return std::move(*this);
    }

    /// `fill`, a member function, fills the declared partials instead of the callback: the engine calls it only
    /// when a requested derivative reads them, at the values the callback left. After partials().
    callback_handle& fills_partials(void (Derived::*fill)()) & {
      Derived& obj{static_cast<Derived&>(m_owner)};
      m_owner.declare_fill(m_outputs.front(), [&obj, fill] { (obj.*fill)(); });
      return *this;
    }

    callback_handle fills_partials(void (Derived::*fill)()) && {
      fills_partials(fill);
      return std::move(*this);
    }

    /// The outputs of the callback do not depend on `reads`: their partials are zero. After reads().
    template <typename... Reads>
    callback_handle& independent_of(Reads const&... reads) & {
      (each_read(reads, [&](auto const& read) { m_owner.declare_independent(m_outputs.front(), read); }), ...);
      return *this;
    }

    template <typename... Reads>
    callback_handle independent_of(Reads const&... reads) && {
      independent_of(reads...);
      return std::move(*this);
    }

    /// update() reruns the callbacks downstream of a local edge and upstream of `residual` (an output of this
    /// callback) until |residual| <= the parameter `tolerance`; cutback_error after the parameter `max_passes`.
    callback_handle& converges(value_type const& residual, std::string const& tolerance, std::string const& max_passes) & {
      m_owner.declare_converges(m_outputs, residual, m_owner.template get_parameter<value_type>(tolerance),
                                m_owner.template get_parameter<int>(max_passes));
      return *this;
    }

    callback_handle converges(value_type const& residual, std::string const& tolerance, std::string const& max_passes) && {
      converges(residual, tolerance, max_passes);
      return std::move(*this);
    }

  private:
    friend class material_base;
    template <typename A, typename F>
    static void each_read(A const& read, F const& f) {
      if constexpr (std::is_pointer_v<A>) {
        if (read)
          f(*read);
      } else if constexpr (detail::pointer_range<A>) {
        for (auto const* p : read)
          if (p)
            f(*p);
      } else {
        f(read);
      }
    }
    template <typename A>
    static void sort_read(std::vector<input_wire_base const*>& inputs, std::vector<void const*>& outputs, A const& read) {
      if constexpr (std::derived_from<detail::output_t<A>, input_wire_base>)
        collect(inputs, read);
      else
        collect(outputs, read);
    }
    material_base& m_owner;
    std::vector<void const*> m_outputs;
  };

  /// One callback filling several outputs: references to outputs, pointers to them (null ones skipped) or
  /// ranges of such pointers, none with a callback of its own.
  template <typename... Outputs>
  auto add_callback(void (Derived::*callback)(), Outputs const&... outputs) {
    if (!callback)
      throw std::logic_error("add_callback(): material '" + base::m_name + "' bound a null callback");
    Derived& obj{static_cast<Derived&>(*this)};
    return add_callback(std::function<void()>{[&obj, callback] { (obj.*callback)(); }}, outputs...);
  }

  /// A callable may capture a phase index by value to bind separate per-phase callbacks. Captured
  /// references must outlive the material's properties, just as for the member-function overload.
  template <typename... Outputs>
  auto add_callback(std::function<void()> callback, Outputs const&... outputs) {
    callback_handle<(detail::verifiable<detail::output_t<Outputs>> && ...)> handle{*this};
    if (!callback)
      throw std::logic_error("add_callback(): material '" + base::m_name + "' bound a null callback");
    (collect(handle.m_outputs, outputs), ...);
    if (handle.m_outputs.empty())
      throw std::logic_error("add_callback(): material '" + base::m_name + "' bound a callback to no output");
    if (auto const bound{std::ranges::find_if(handle.m_outputs, [this](void const* output) { return base::is_bound(output); })};
        bound != handle.m_outputs.end())
      throw std::logic_error("add_callback(): '" + base::m_name + "::" + base::output_name(*bound) +
                             "' has a callback or a writer already");
    bind_callback(base::output_name(handle.m_outputs.front()), std::move(callback));
    for (auto const* output : handle.m_outputs | std::views::drop(1))
      base::declare_written_by(output, handle.m_outputs.front());
    return handle;
  }

  /// `output` has no callback of its own: the callback of `writer` fills it. Lets the engine skip a constant
  /// callback while another callback of the material keeps running.
  template <typename T, typename U>
  [[deprecated("pass the output to the writer's add_callback(&callback, outputs...)")]]
  void written_by(T const& output, U const& writer) {
    base::declare_written_by(&output, &writer);
  }

  /// The callback of `output` runs after the callback of `earlier` (both outputs of this material).
  template <typename T, typename U>
  [[deprecated("declare the read of the earlier output: add_callback(...).reads(earlier)")]]
  void runs_after(T const& output, U const& earlier) {
    base::declare_order(&output, &earlier);
  }

private:
  /// `parameter` with the defaults applied, checked before the base reads "name": a missing name is listed with the rest.
  static parameter_handler checked(parameter_handler parameter) {
    static auto const check_para{Derived::parameters()};
    try {
      check_material_parameter_keys(check_para, parameter);
      check_parameters(check_para, parameter);
    } catch (std::invalid_argument const& e) {
      if (parameter.contains("name") && parameter.data("name").type() == typeid(std::string))
        throw std::invalid_argument("material '" + parameter.template get<std::string>("name") + "': " + e.what());
      throw;
    }
    return parameter;
  }

  template <typename P, typename A>
  static void collect(std::vector<P>& to, A const& output) {
    if constexpr (std::is_pointer_v<A>) {
      if (output)
        to.push_back(output);
    } else if constexpr (detail::pointer_range<A>) {
      for (auto const* p : output)
        if (p)
          to.push_back(p);
    } else {
      to.push_back(&output);
    }
  }


  /// Bind a member function as the update callback for a property.
  /// The lambda captures a reference to the derived material — the material
  /// must outlive its properties. This is guaranteed by material_context's
  /// member declaration order (m_store destroyed before m_properties).
  void bind_callback(std::string const& property_name, void (Derived::*callback)()) {
    Derived& obj = static_cast<Derived&>(*this);
    bind_callback(property_name, [&obj, callback]() { (obj.*callback)(); });
  }

  void bind_callback(std::string const& property_name, std::function<void()> callback) {
    auto p = base::m_property_handler.find(base::m_name, property_name);
    if (!p) throw std::logic_error("bind_callback(): missing output " + property_name);
    (*p)->traits().update = std::move(callback);
  }
};

} // namespace numsim::materials

#endif // MATERIAL_BASE_H
