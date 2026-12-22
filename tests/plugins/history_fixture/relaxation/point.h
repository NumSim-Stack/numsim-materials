#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <utility>

#include <numsim-materials/core/errors.h>
#include <numsim-materials/core/material_base.h>
#include <numsim-materials/core/parameter_helpers.h>

#include "kernel.h"

namespace matlaw_generated_de9f434e9f46e0df {

template <typename Traits>
class material final : public numsim::materials::material_base<material<Traits>, Traits> {
public:
  using base = numsim::materials::material_base<material<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;

  static input_parameter_controller parameters() {
    auto params = base::parameters();
    numsim::materials::optional<std::string>(params, "input_source_strain", std::string{"strain::state"});
    numsim::materials::optional<std::string>(params, "time_source", std::string{"time::state"});
    return params;
  }

  template <typename... Args>
  explicit material(Args &&...args)
      : base(std::forward<Args>(args)...),
        time_(base::template add_input_history<value_type>(source("time_source"))) {
    inputs_[0] = &scalar_input("input_source_strain");
    outputs_[0] = &base::template add_output<value_type>("stress");
    states_[0] = &base::template add_history_output<value_type>("q", static_cast<value_type>(0.125));
    auto callback = base::add_callback(&material::compute, outputs_, states_);
    callback.reads(inputs_, time_);
    callback.partials(*outputs_[0], *inputs_[0]);
  }

private:
  numsim::materials::connection_source source(std::string const &key) const {
    return numsim::materials::connection_source::parse(
        base::template get_parameter<std::string>(key));
  }

  auto &scalar_input(std::string const &key) {
    auto from = source(key);
    return base::template add_input<value_type>(std::move(from.material),
                                                 std::move(from.property));
  }

  void compute() {
    std::array<double, 1> inputs{};
    std::array<double, 1> committed{}, trial{};
    std::array<double, 1> outputs{};
    for (std::size_t i = 0; i < inputs.size(); ++i)
      inputs[i] = static_cast<double>(inputs_[i]->get());
    for (std::size_t i = 0; i < committed.size(); ++i)
      committed[i] = static_cast<double>(states_[i]->old_value());

    auto const dt = static_cast<double>(time_.new_value() - time_.old_value());
    double tangent{};
    try {
      matlaw_generated_de9f434e9f46e0df::evaluate(inputs, committed, dt, outputs, trial, tangent);
    } catch (std::runtime_error const &error) {
      throw numsim::materials::cutback_error(error.what());
    }

    for (std::size_t i = 0; i < trial.size(); ++i)
      states_[i]->new_value() = static_cast<value_type>(trial[i]);
    for (std::size_t i = 0; i < outputs.size(); ++i)
      *outputs_[i] = static_cast<value_type>(outputs[i]);
    if (base::want_partial(*outputs_[0], *inputs_[0]))
      base::partial(*outputs_[0], *inputs_[0]) = static_cast<value_type>(tangent);
  }

  numsim::materials::input_history<value_type> const &time_;
  std::array<numsim::materials::input_property<value_type> const *, 1> inputs_{};
  std::array<value_type *, 1> outputs_{};
  std::array<numsim::materials::history_property<value_type> *, 1> states_{};
};

} // namespace matlaw_generated_de9f434e9f46e0df
