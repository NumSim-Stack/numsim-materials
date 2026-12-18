#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_PROBE_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_PROBE_H

#include <any>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <typeindex>
#include <typeinfo>

#include "numsim-materials/core/errors.h"
#include "numsim-materials/core/history_property.h"
#include "numsim-materials/core/property_value.h"
#include "numsim-materials/materials/constant_scalar.h"

namespace numsim::materials::plugin {

inline constexpr char probe_symbol[] = "numsim_materials_plugin_probe";

/// What a plugin hands over so the host can test that both share one C++ runtime and type information, which an
/// address comparison of type information (libc++, a hidden symbol, assumed unique vtables) can break unseen by
/// the stamp. Where type information is compared by name, only tampered probes fail the checks.
template <typename Traits> struct probe_data {
  using tensor2 = tmech::tensor<typename Traits::value_type, Traits::Dim, 2>;

  std::shared_ptr<void> keep; ///< what the material below refers to
  std::unique_ptr<property_base> plain;
  std::unique_ptr<property_base> history;
  material_interface<Traits> *material{};
  void (*throw_cutback)(){};
  void (*throw_fatal)(){};
  /// Casts of objects the host made, done with the plugin's code.
  bool (*accepts)(property_base const *, property_base const *, material_interface<Traits> const *){};
  std::any scalar, text, tensor;
  std::type_index tensor_type{typeid(void)};
  /// &std::cout as the plugin sees it: one address unless the plugin carries its own copy of the standard library.
  void const *runtime{};
};

namespace detail {

template <typename Traits> struct probe_material {
  typename Traits::PropertyHandler properties;
  typename Traits::MaterialHandler materials;
  typename Traits::ParameterHandler parameters;
  std::unique_ptr<constant_scalar<Traits>> material;

  probe_material() {
    parameters.template insert<std::string>("name", "probe");
    parameters.template insert<typename Traits::value_type>("value", 1);
    material = std::make_unique<constant_scalar<Traits>>(parameters, properties, materials);
  }
};

template <typename Traits> property_traits probe_traits() { return property_traits{{"probe", "probe"}, {}, {}}; }

template <typename Traits> bool casts_accept(property_base const *plain, property_base const *history,
                                             material_interface<Traits> const *material) {
  using tensor2 = typename probe_data<Traits>::tensor2;
  return property_value<tensor2>(plain) && dynamic_cast<history_property<tensor2> const *>(history) &&
         dynamic_cast<constant_scalar<Traits> const *>(material);
}

} // namespace detail

/// Plugin side: fills `out` with objects made by this binary's code.
template <typename Traits> void fill_probe(probe_data<Traits> &out) {
  using tensor2 = typename probe_data<Traits>::tensor2;
  using value_type = typename Traits::value_type;
  tensor2 value{};
  value(0, 0) = 2;
  auto holder{std::make_shared<detail::probe_material<Traits>>()};
  out.material = holder->material.get();
  out.keep = std::move(holder);
  out.plain = make_property<tensor2>(value, detail::probe_traits<Traits>());
  out.history = std::make_unique<history_property<tensor2>>(value, value, detail::probe_traits<Traits>());
  out.throw_cutback = [] { throw cutback_error{"probe"}; };
  out.throw_fatal = [] { throw fatal_error{"probe"}; };
  out.accepts = &detail::casts_accept<Traits>;
  out.scalar = value_type{2.5};
  out.text = std::string{"probe"};
  out.tensor = value;
  out.tensor_type = std::type_index{typeid(tensor2)};
  out.runtime = &std::cout;
}

namespace detail {

/// `fn` throws, and what it throws is caught as an `Expected` here.
template <typename Expected> bool throws_a(void (*fn)()) {
  try {
    fn();
  } catch (Expected const &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

} // namespace detail

/// Host side: empty if the plugin's objects behave here as they do there, else which check failed.
template <typename Traits> std::string check_probe(probe_data<Traits> const &p) {
  using tensor2 = typename probe_data<Traits>::tensor2;
  using value_type = typename Traits::value_type;
  if (!p.plain || !p.history || !p.material || !p.throw_cutback || !p.throw_fatal || !p.accepts || !p.runtime)
    return "the probe is incomplete";
  // first: nothing else of a plugin with a runtime of its own can be trusted
  if (p.runtime != &std::cout)
    return "the plugin has its own copy of the C++ standard library (linked statically?)";

  auto const *plain{property_value<tensor2>(p.plain.get())};
  auto const *history{property_value<tensor2>(p.history.get())};
  if (!plain || !history || (*plain)(0, 0) != 2 || (*history)(0, 0) != 2)
    return "a property made by the plugin cannot be cast to its type here (dynamic_cast)";
  if (!dynamic_cast<constant_scalar<Traits> *>(p.material))
    return "a material made by the plugin cannot be cast to its class here (dynamic_cast)";

  if (!detail::throws_a<cutback_error>(p.throw_cutback))
    return "an exception of the plugin is not caught by its class here (cutback_error)";
  if (!detail::throws_a<fatal_error>(p.throw_fatal))
    return "an exception of the plugin is not caught by its class here (fatal_error)";

  if (!std::any_cast<value_type>(&p.scalar) || !std::any_cast<std::string>(&p.text) || !std::any_cast<tensor2>(&p.tensor))
    return "a std::any made by the plugin cannot be read here (any_cast)";
  if (p.tensor_type != std::type_index{typeid(tensor2)})
    return "a std::type_index of the plugin differs from the same type here";

  tensor2 value{};
  value(0, 0) = 2;
  detail::probe_material<Traits> mine;
  auto const traits{detail::probe_traits<Traits>()};
  auto const own_plain{make_property<tensor2>(value, traits)};
  auto const own_history{std::make_unique<history_property<tensor2>>(value, value, traits)};
  if (!p.accepts(own_plain.get(), own_history.get(), mine.material.get()))
    return "the plugin cannot cast a property or material made by this program (dynamic_cast)";
  return {};
}

/// The body of the exported probe function: no exception leaves it.
template <typename Traits> int run_probe(void *host_probe, void (*fill)(probe_data<Traits> &)) noexcept {
  try {
    fill(*static_cast<probe_data<Traits> *>(host_probe));
    return 0;
  } catch (...) {
    return 1;
  }
}

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_PROBE_H
