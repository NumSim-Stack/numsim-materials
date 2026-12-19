#ifndef NUMSIM_MATERIALS_SELF_CONSISTENT_KERNEL_H
#define NUMSIM_MATERIALS_SELF_CONSISTENT_KERNEL_H

#include "numsim-materials/core/initial_guess_cache.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/self_consistent_residual.h"
#include "numsim-materials/mean_field/kernel.h"
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace numsim::materials::mean_field {

/// Global homogenisation and local strain localisation use the same private
/// graph. Only phase data cross the kernel boundary, never constitutive history.
template<class Traits>
class self_consistent final : public kernel_base<self_consistent<Traits>, Traits>, public initial_guess_cache {
  using base = kernel_base<self_consistent<Traits>, Traits>;
  using T = typename Traits::value_type;
  using tensor = typename kernel<Traits>::tensor4;
  using params = typename base::parameter_handler;
  using shapes = std::map<std::string, object_spec<params>>;

  class source final : public material_base<source, Traits> {
    using node = material_base<source, Traits>;
  public:
    tensor &C;
    T &fraction;
    template<class... Args>
    explicit source(Args&&... args) : node(std::forward<Args>(args)...),
        C(node::template add_output<tensor>("tangent")), fraction(node::template add_output<T>("volume_fraction")) {}
  };

  // Same system declaration as a deck-defined solver, with a relative
  // convergence measure and a private initial estimate in correction coordinates.
  class solver final : public material_base<solver, Traits>, public system_iteration_control<T> {
    using node = material_base<solver, Traits>;
    system_report report;
    T tolerance;
    int limit;
    tensor const *residual{}, *trial{};
  public:
    history_property<tensor> &correction;
    template<class... Args>
    explicit solver(Args&&... args) : node(std::forward<Args>(args)...),
        tolerance(node::template get_parameter<T>("tolerance")),
        limit(node::template get_parameter<int>("max_iterations") - 1),
        correction(node::template add_history_output<tensor>("correction")) {
      auto const &R = node::template add_input<tensor>("scs", "residual", EdgeKind::Local);
      bool const picard = node::template get_parameter<std::string>("method") == "picard";
      node::output_symmetry(correction, tensor_symmetry::minor);
      node::declare_system(picard ? system_method::picard : system_method::newton, {&correction}, {T{}}, {&R},
                           tolerance, limit, report);
    }
    // The convergence test runs outside the graph callbacks. Bind the
    // published values once, just as the engine binds the packed residual.
    void bind(material_context<Traits> &ctx) {
      residual = &ctx.template get<tensor>("scs", "residual");
      trial = &ctx.template get<tensor>("scs", "tangent");
    }
    T residual_norm() const override { return tmech::norm(*residual) / tmech::norm(effective()); }
    T picard_relaxation() const override { return node::template get_parameter<T>("relaxation"); }
    tensor effective() const { return tensor{*trial - *residual}; }
    static typename base::input_parameter_controller parameters() {
      auto p = node::parameters();
      required<T>(p, "tolerance");
      required<T>(p, "relaxation");
      required<int>(p, "max_iterations");
      required<std::string>(p, "method");
      return p;
    }
  };

  struct graph {
    material_context<Traits> ctx;
    std::vector<source*> phases;
    std::vector<tensor const*> concentrations;
    solver *system{};
    std::optional<tensor> previous;

    graph(std::vector<std::string> const &names, params const &options) {
      params scs;
      shapes geometry;
      std::vector<std::string> ids;
      auto const &all = options.template get<shapes>("shapes");
      for (auto const &name : names) {
        auto const it = all.find(name);
        if (it == all.end())
          throw std::invalid_argument("self_consistent: no shape for phase '" + name + "'");
        // Outer phase names can coincide with private graph node names.
        ids.push_back("phase_" + std::to_string(ids.size()));
        geometry.emplace(ids.back(), it->second);
        params p;
        p.template insert<std::string>("name", ids.back());
        phases.push_back(&ctx.template create<source>(p));
      }
      scs.template insert<std::string>("name", "scs");
      scs.template insert<std::string>("unknown_source", "solver::correction");
      scs.template insert<std::vector<std::string>>("phases", ids);
      scs.template insert<shapes>("shapes", std::move(geometry));
      for (auto key : {"reference", "quadrature", "azimuth_mapping"})
        scs.template insert<std::string>(key, options.template get<std::string>(key));
      for (auto key : {"quadrature_order", "lebedev_degree"})
        scs.template insert<int>(key, options.template get<int>(key));
      if (options.template get<std::string>("method") == "picard")
        ctx.template create<self_consistent_residual<Traits, false>>(scs);
      else
        ctx.template create<self_consistent_residual<Traits>>(scs);
      params solve;
      solve.template insert<std::string>("name", "solver");
      solve.template insert<std::string>("method", options.template get<std::string>("method"));
      solve.template insert<int>("max_iterations", options.template get<int>("max_iterations"));
      for (auto key : {"tolerance", "relaxation"})
        solve.template insert<T>(key, options.template get<T>(key));
      system = &ctx.template create<solver>(solve);
      ctx.finalize();
      system->bind(ctx);
      for (auto const &id : ids)
        concentrations.push_back(&ctx.template get<tensor>("scs", "concentration_" + id));
    }

    void evaluate(std::span<phase_view<T> const> inputs, std::span<tensor> out) {
      tensor voigt;
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (!inputs[i].tangent)
          throw std::invalid_argument("self_consistent: missing phase tangent at index " + std::to_string(i));
        phases[i]->C = *inputs[i].tangent;
        phases[i]->fraction = inputs[i].fraction;
        voigt += inputs[i].fraction * *inputs[i].tangent;
      }
      // A changed phase tangent changes the Voigt origin. Only retain a
      // converged absolute stiffness, even if an intervening solve fails.
      system->correction.old_value() = previous ? tensor{*previous - voigt} : tensor{};
      try {
        ctx.update();
      } catch (...) {
        ctx.revert();
        throw;
      }
      previous = system->effective();
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = *concentrations[i];
    }
  };
  std::unique_ptr<graph> m_graph;

public:
  using spec = object_spec<params>;
  using reference_medium = mean_field::reference_medium;
  explicit self_consistent(params p) : base(std::move(p)) {
    (void)self_consistent_options::read(base::settings());
    auto const &method = base::template get<std::string>("method");
    if (method != "picard" && method != "newton")
      throw std::invalid_argument("self_consistent: method must be picard or newton");
    auto const relaxation = base::template get<T>("relaxation");
    auto const tolerance = base::template get<T>("tolerance");
    if (!(relaxation > 0 && relaxation <= 1))
      throw std::invalid_argument("self_consistent: relaxation must lie in (0, 1]");
    if (!(tolerance > 0) || !std::isfinite(tolerance))
      throw std::invalid_argument("self_consistent: tolerance must be positive");
    if (base::template get<int>("max_iterations") < 1)
      throw std::invalid_argument("self_consistent: max_iterations must be at least one");
  }

  static typename base::input_parameter_controller parameters() {
    auto p = base::parameters();
    required<shapes>(p, "shapes");
    self_consistent_options::declare(p);
    optional<std::string>(p, "method", std::string{"picard"});
    optional<T>(p, "relaxation", T{0.5});
    optional<T>(p, "tolerance", T{1e-10});
    optional<int>(p, "max_iterations", 100);
    return p;
  }

  [[nodiscard]] kernel_needs needs() const noexcept override { return {true, false}; }
  void discard_initial_guess() noexcept override {
    if (m_graph)
      m_graph->previous.reset();
  }
  void bind(std::vector<std::string> const &names) override {
    m_graph = std::make_unique<graph>(names, base::settings());
  }
  void concentrations(std::span<phase_view<T> const> phases, std::span<tensor> out) override {
    if (!m_graph || m_graph->phases.size() != phases.size() || out.size() != phases.size())
      throw std::logic_error("self_consistent: bind() matching input and output phase counts first");
    m_graph->evaluate(phases, out);
  }
};

} // namespace numsim::materials::mean_field
#endif
