#include "scs_model.h"
#include <charconv>
#include <chrono>
#include <string_view>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace {
using namespace scs_study;
using json = nlohmann::json;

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
  int repeats = 5;
  if (argc == 3) {
    std::string_view const arg{argv[2]};
    auto const [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), repeats);
    if (error != std::errc{} || end != arg.data() + arg.size() || repeats < 1)
      throw std::invalid_argument("positive integer timing repeat count required");
  }
  json data{{"isotropised_model", "analytical_eshelby"}, {"order", order}, {"tolerance", tolerance}, {"repeats", repeats}};
  for (std::string ref : {"anisotropic", "isotropised"}) {
    std::cerr << "Evaluating " << ref << '\n';
    data[ref] = study(ref, repeats);
  }
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(argv[1]);
  out << data << '\n';
  out.close();
  return 0;
} catch (std::exception const &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
