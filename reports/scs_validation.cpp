// Report-only instrumentation. All SCS values, linearizations and solves use the production graph.
#include "numsim-materials/core/elastic_constants.h"
#include "numsim-materials/core/material_context.h"
#include "numsim-materials/materials/phase.h"
#include "numsim-materials/materials/self_consistent_residual.h"
#include "numsim-materials/solvers/system.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace nm = numsim::materials;
using traits = nm::material_policy_default;
using context = nm::material_context<traits>;
using params = traits::ParameterHandler;
using spec = nm::object_spec<params>;
using tensor = tmech::tensor<double, 3, 4>;
using jacobian = tmech::tensor<double, 3, 8>;
using json = nlohmann::json;
using column = std::array<double, 36>;
using matrix = std::array<double, 36 * 36>;
const nm::tensor_space<double, 3> space({4, nm::tensor_symmetry::minor});
constexpr double tolerance = 1e-11;
constexpr int order = 12;

column pack(tensor const &x) {
  column c{};
  space.pack(x.raw_data(), c.data());
  return c;
}

double norm_inf(tensor const &r) {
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

json gradient(sample const &s, tensor const &U) {
  model analytic(s, "prescribed"), probe(s, "prescribed");
  analytic.trial->U = U;
  analytic.ctx.update();
  matrix J{}, dP{};
  auto const &d = analytic.ctx.derivative<jacobian>("scs", "residual", "solver", "correction");
  space.pack_derivative(space, d.raw_data(), J.data());
  auto const &hill = analytic.ctx.derivative<jacobian>("scs", "polarisation_inclusion", "solver", "correction");
  space.pack_derivative(space, hill.raw_data(), dP.data());
  json result{{"analytical", J}, {"hill", dP}, {"residual", norm_inf(analytic.residual())}};
  auto evaluate = [&](tensor const &x) {
    probe.trial->U = x;
    probe.ctx.update();
    return std::pair{pack(probe.residual()), pack(probe.ctx.get<tensor>("scs", "polarisation_inclusion"))};
  };
  for (int exponent = -1; exponent >= -10; --exponent) {
    double const h = std::pow(10., exponent);
    matrix fd{}, hill_fd{};
    for (std::size_t j = 0; j < 36; ++j) {
      column unit{};
      unit[j] = 1;
      tensor H;
      space.unpack(unit.data(), H.raw_data());
      auto const plus = evaluate(tensor{U + h * H});
      auto const minus = evaluate(tensor{U - h * H});
      for (std::size_t i = 0; i < 36; ++i) {
        fd[i + 36 * j] = (plus.first[i] - minus.first[i]) / (2 * h);
        hill_fd[i + 36 * j] = (plus.second[i] - minus.second[i]) / (2 * h);
      }
    }
    result["steps"].push_back({{"h", h}, {"central", fd}, {"hill", hill_fd}});
  }
  return result;
}

tensor solve(sample const &s) {
  model m(s, "newton");
  m.ctx.update();
  return m.stiffness();
}

json study(std::string const &reference, int repeats) {
  sample const baseline{reference};
  json data;
  for (std::string method : {"newton", "picard"}) {
    model m(baseline, method, true);
    m.ctx.update();
    data["trace"][method] = {{"history", m.trace->history}, {"iterations", m.solver->iterations()}, {"C", pack(m.stiffness())}};
    if (method == "newton")
      data["gradient"] = gradient(baseline, m.ctx.get<tensor>("solver", "correction"));
  }
  constexpr double delta = 1e-4;
  for (int i = 1; i <= 12; ++i) {
    auto s = baseline;
    s.fraction = 0.05 * i;
    model m(s, "newton");
    m.ctx.update();
    auto const a = m.sensitivity();
    auto plus = s, minus = s;
    plus.fraction += delta;
    minus.fraction -= delta;
    tensor const fd = (solve(plus) - solve(minus)) / (2 * delta);
    auto const C = m.stiffness();
    data["fraction"].push_back(
        {{"f", s.fraction}, {"axial", C(0, 0, 0, 0)}, {"transverse", C(1, 1, 1, 1)}, {"analytical", pack(a)}, {"central", pack(fd)}});
  }
  for (std::string method : {"newton", "picard"}) {
    for (double contrast : {2., 4., 6., 10., 15., 20.}) {
      auto s = baseline;
      s.contrast = contrast;
      model m(s, method);
      m.ctx.update();
      std::vector<double> ms;
      for (int i = 0; i < repeats; ++i) {
        auto const start = std::chrono::steady_clock::now();
        m.ctx.update();
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
      }
      data["runtime"][method].push_back(
          {{"contrast", contrast}, {"ms", ms}, {"iterations", m.solver->iterations()}, {"C", pack(m.stiffness())}});
    }
    for (double ratio : {0.25, 0.5, 1., 2., 4., 6., 8., 10.}) {
      auto s = baseline;
      s.ratio = ratio;
      model m(s, method);
      m.ctx.update();
      data["geometry"][method].push_back({{"ratio", ratio}, {"iterations", m.solver->iterations()}, {"C", pack(m.stiffness())}});
    }
  }
  return data;
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 2 && argc != 3)
    throw std::invalid_argument("usage: scs_validation data.json [timing_repeats]");
  int const repeats = argc == 3 ? std::stoi(argv[2]) : 5;
  if (repeats < 1)
    throw std::invalid_argument("positive timing repeat count required");
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(argv[1]);
  json data{{"order", order}, {"tolerance", tolerance}, {"repeats", repeats}};
  for (std::string ref : {"anisotropic", "isotropised"}) {
    std::cerr << "Evaluating " << ref << '\n';
    data[ref] = study(ref, repeats);
  }
  out << data << '\n';
  out.close();
  return 0;
} catch (std::exception const &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
