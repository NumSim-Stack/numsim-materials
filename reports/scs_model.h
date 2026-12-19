#pragma once
// Shared validation and benchmark fixture. All SCS values, linearizations and solves use the production graph.
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/phase.h"
#include "numsim-materials/materials/self_consistent_residual.h"
#include "numsim-materials/solvers/system.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace scs_study {
namespace nm = numsim::materials;
using traits = nm::material_policy_default;
using context = nm::material_context<traits>;
using params = traits::ParameterHandler;
using spec = nm::object_spec<params>;
using tensor = tmech::tensor<double, 3, 4>;
using jacobian = tmech::tensor<double, 3, 8>;
using column = std::array<double, 36>;
using matrix = std::array<double, 36 * 36>;
inline const nm::tensor_space<double, 3> space({4, nm::tensor_symmetry::minor});
constexpr double tolerance = 1e-11;
constexpr int order = 12;

inline column pack(tensor const &x) {
  column c{};
  space.pack(x.raw_data(), c.data());
  return c;
}

inline double norm_inf(tensor const &r) {
  double result = 0;
  for (auto v : pack(r)) {
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite SCS residual");
    result = std::max(result, std::abs(v));
  }
  return result;
}

// Fixed isotropic phases. The two independent fraction outputs serve as derivative seeds.
class source final : public nm::material_base<source, traits> {
  using base = nm::material_base<source, traits>;

public:
  tensor &C;
  double &fraction;
  template <class... Args>
  explicit source(Args &&...args)
      : base(std::forward<Args>(args)...), C(add_output<tensor>("tangent")), fraction(add_output<double>("value")) {}
};

// Prescribe a trial correction when checking the residual as a function of U before solving.
class prescribed final : public nm::material_base<prescribed, traits> {
  using base = nm::material_base<prescribed, traits>;

public:
  tensor &U;
  template <class... Args>
  explicit prescribed(Args &&...args) : base(std::forward<Args>(args)...), U(add_output<tensor>("correction")) {}
};

// Only trace runs insert this identity between the residual and the solver.
class monitor final : public nm::material_base<monitor, traits> {
  using base = nm::material_base<monitor, traits>;
  tensor &r;
  nm::input_property<tensor, nm::property_traits> const &input;

public:
  std::vector<double> history;
  template <class... Args>
  explicit monitor(Args &&...args)
      : base(std::forward<Args>(args)...), r(add_output<tensor>("value")), input(add_input<tensor>("scs", "residual")) {
    add_callback(&monitor::record, r).reads(input).partials(r, input);
  }
  void record() {
    r = input.get();
    history.push_back(norm_inf(r));
    if (want_partials())
      space.identity(partial(r, input).raw_data());
  }
};

struct sample {
  std::string reference;
  double ratio = 4;
  double contrast = 10;
  double fraction = 0.3;
};

struct model {
  context ctx;
  nm::residual_system<traits> *solver{};
  monitor *trace{};
  prescribed *trial{};

  template <class M> M &add(std::string name, params p = {}) {
    p.insert<std::string>("name", std::move(name));
    return ctx.create<M>(p);
  }

  model(sample const &s, std::string method, bool record = false) {
    for (bool inclusion : {false, true}) {
      std::string name = inclusion ? "inclusion" : "matrix";
      auto &src = add<source>(name + "_source");
      double const stiffness = inclusion ? s.contrast : 1.;
      src.C = nm::isotropic_stiffness<double, 3>(3 * stiffness, stiffness);
      src.fraction = inclusion ? s.fraction : 1 - s.fraction;
      params p;
      p.insert<std::string>("tangent_source", name + "_source");
      p.insert<std::string>("fraction_source", name + "_source");
      add<nm::phase<traits>>(name, std::move(p));
    }
    params geometry, scs;
    geometry.insert<double>("aspect_ratio", double(s.ratio));
    scs.insert<std::map<std::string, spec>>("shapes", {{"matrix", {"sphere", {}}}, {"inclusion", {"spheroid", geometry}}});
    scs.insert<std::vector<std::string>>("phases", {"matrix", "inclusion"});
    scs.insert<std::string>("unknown_source", "solver::correction");
    scs.insert<std::string>("reference", std::string(s.reference));
    scs.insert<std::string>("quadrature", "legendre");
    scs.insert<int>("quadrature_order", int(order));
    scs.insert<double>("scale", 10.);
    add<nm::self_consistent_residual<traits>>("scs", std::move(scs));
    if (method == "prescribed") {
      trial = &add<prescribed>("solver");
    } else {
      if (record)
        trace = &add<monitor>("trace");
      params p;
      p.insert<std::vector<nm::system_unknown>>("unknowns", {{"correction", nm::unknown_kind::sym_tensor4}});
      p.insert<std::vector<nm::system_equation>>("equations", {{record ? "trace::value" : "scs::residual", "correction"}});
      p.insert<std::string>("method", std::move(method));
      p.insert<double>("tolerance", double(tolerance));
      p.insert<int>("max_iter", 300);
      solver = &add<nm::residual_system<traits>>("solver", std::move(p));
    }
    ctx.finalize();
  }

  tensor stiffness() { return ctx.get<tensor>("scs", "tangent"); }
  tensor residual() { return ctx.get<tensor>("scs", "residual"); }
  tensor sensitivity() {
    tensor const inclusion = ctx.derivative<tensor>("scs", "tangent", "inclusion_source", "value");
    return tensor{inclusion - ctx.derivative<tensor>("scs", "tangent", "matrix_source", "value")};
  }
};

} // namespace scs_study
