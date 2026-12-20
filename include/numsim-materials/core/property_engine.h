#ifndef PROPERTY_ENGINE_H
#define PROPERTY_ENGINE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <print>
#include <queue>
#include <ranges>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include "numsim-materials/core/derivative_kernels.h"
#include "numsim-materials/core/derivatives.h"
#include "numsim-materials/core/errors.h"
#include "numsim-materials/core/initial_guess_cache.h"
#include "numsim-materials/core/property_traits.h"
#include "numsim-materials/core/property.h"
#include "numsim-materials/core/history_property.h"
#include "numsim-materials/core/material_interface.h"

namespace numsim::materials {

/// How an edge entered the graph; local edges are kept but not sorted.
enum class edge_kind { dependency, input, declared_read, drives, material_ref, callback_order, written_by, local };

constexpr std::string_view to_string(edge_kind kind) noexcept {
  switch (kind) {
  case edge_kind::dependency: return "dependency";
  case edge_kind::input: return "input";
  case edge_kind::declared_read: return "declared read";
  case edge_kind::drives: return "drives";
  case edge_kind::material_ref: return "material_ref";
  case edge_kind::callback_order: return "callback order";
  case edge_kind::written_by: return "written_by";
  case edge_kind::local: return "local";
  }
  return "?";
}

struct graph_edge {
  const property_base* from;
  const property_base* to;
  edge_kind kind;
};

struct graph_node {
  const property_base* property;
  bool history{false};
  bool constant{false};
  bool stateful{false};
  bool routed{false};   ///< filled by its writer's callback
  bool callback{false}; ///< has a callback of its own
};

/// The finalized graph: nodes in execution order; edges are the sorted global ones, then the sorted local ones.
struct property_graph {
  std::vector<graph_node> nodes;
  std::vector<graph_edge> edges;
};

template <typename Traits>
class property_engine;

/// Old and new value of every history property of one context at one moment, as bytes in the engine's order.
template <typename Traits>
class history_checkpoint {
  friend class property_engine<Traits>;
  std::vector<std::string> m_bytes;
  const property_engine<Traits>* m_owner{nullptr};
};

/// Manages the property dependency graph, topological sort, and execution.
template<typename Traits>
class property_engine {
public:
  using property_handler = typename Traits::PropertyHandler;
  using material_interface_type = material_interface<Traits>;

  property_engine() = default;

  /// Build the execution order from the property registry and material interfaces.
  void build(property_handler& properties,
             const std::vector<material_interface_type*>& interfaces) {
    std::ranges::for_each(interfaces, &material_interface_type::resolve_all_inputs);
    std::ranges::for_each(interfaces, &material_interface_type::check_reads);
    auto const writers{collect_writers(interfaces)};
    compute_execution_order(properties, interfaces, writers);
    collect_host_bound(interfaces, writers);
    m_stateful.clear();
    for (auto const* mat : interfaces)
      m_stateful.insert(mat->stateful_outputs().begin(), mat->stateful_outputs().end());
    mark_unread(interfaces);
    collect_history_properties(properties);
    collect_tensor_spaces(interfaces);
    form_groups(interfaces);
    find_constants(interfaces, writers);
    if constexpr (NUMSIM_MATERIALS_DEBUG_CHECKS)
      track_reads(interfaces);
    route_to_writers(interfaces);
    index_partials(interfaces);
    plan_systems();
    m_initial_guesses.clear();
    for (auto* mat : interfaces)
      if (auto* cache = dynamic_cast<initial_guess_cache*>(mat))
        m_initial_guesses.push_back(cache);
  }

  /// Run the callbacks still to run, in topological order: a constant one only until it has run. A residual system
  /// (solvers/system.h, callback_handle::converges) is solved between what it reads and the rest.
  void update() {
    guarded("update", [this] {
      refresh_constants();
      if (m_verify)
        std::ranges::for_each(m_retired, [this](property_base* prop) { verify(prop); });
      for (auto const& s : m_stages)
        s.system ? solve(*s.system, s.callbacks) : run(s.callbacks);
      retire([](property_base*) { return true; });
      m_evaluated = true;
      m_failure = failure::none;
    });
  }

  /// Update a single property and all its upstream dependencies.
  /// Properties in @p exclude are skipped during evaluation.
  void update_property(const std::string& material, const std::string& property,
                       const std::unordered_set<const property_base*>& exclude = {}) {
    auto* target = find_in_graph(material, property);
    // Returning quietly here made a typo indistinguishable from a property that
    // legitimately never changes: the driver asks for an update, gets no error,
    // and reads a stale value for the rest of the analysis.
    if (!target)
      throw std::runtime_error(
          "update_property(): property '" + material + "::" + property +
          "' is not in the graph. Check the material and property names, and "
          "that the material publishes this property.");
    update_property(target, exclude);
  }

  /// Update a single property (by pointer) and all its upstream dependencies.
  /// From a callback, a reevaluation: every upstream callback runs, constants included,
  /// and the running update keeps its state.
  void update_property(const property_base* target,
                       const std::unordered_set<const property_base*>& exclude = {}) {
    auto const& subgraph{upstream_of(target)};
    auto const runs{[&](property_base* prop) { return subgraph.contains(prop) && !exclude.contains(prop); }};
    if (m_running) {
      for (auto* prop : m_callbacks | std::views::filter(runs))
        prop->traits().update();
      return;
    }
    guarded("update_property", [&] {
      refresh_constants();
      if (m_verify)
        for (auto* prop : m_retired | std::views::filter(runs))
          verify(prop);
      for (auto const& s : m_stages) {
        if (!s.system || s.system->unknowns.empty()) { // a converges() group runs once, as a member asked for directly
          for (auto* prop : s.callbacks | std::views::filter(runs))
            prop->traits().update();
        } else if (std::ranges::any_of(s.callbacks, runs) || std::ranges::any_of(s.system->unknowns, runs)) {
          auto const members{s.callbacks | std::views::filter([&](auto* prop) { return !exclude.contains(prop); }) | std::ranges::to<std::vector>()};
          solve(*s.system, members);
        }
      }
      retire(runs);
    });
  }

  /// A property computed once: declared reads that are all constant, with a value that can be compared.
  bool is_constant(const property_base* prop) const { return m_constant.contains(prop); }

  /// Bumped by every write outside the graph (set_parameter, get_mutable): constants are recomputed.
  std::size_t* revision() noexcept { return m_revision.get(); }

  /// Rerun the constant callbacks on every update and throw when an output changes (on with NUMSIM_MATERIALS_DEBUG_CHECKS).
  void verify_constants(bool on) noexcept { m_verify = on; }

  /// Throw when a callback reads an input it did not declare (compiled in with NUMSIM_MATERIALS_DEBUG_CHECKS).
  void check_reads(bool on) noexcept { *m_check_reads = on; }

  /// Off: every callback runs on every update, the constant ones too.
  void fold_constants(bool on) noexcept {
    m_fold = on;
    reactivate();
  }

  void commit() {
    check_not_failed("commit");
    for (auto* hp : m_history_properties)
      hp->commit();
  }

  /// Host resets can switch integration points even when no history is stored.
  void discard_initial_guesses() noexcept {
    for (auto* cache : m_initial_guesses)
      cache->discard_initial_guess();
  }

  /// The caller fails the last update (an unconverged residual): no commit() or checkpoint() until revert(),
  /// restore() or a successful update().
  void mark_failed() noexcept {
    if (!failed())
      m_failure = failure::rejected;
    m_evaluated = false;
  }

  /// An update or history reload failed, or the caller rejected the trial.
  [[nodiscard]] bool failed() const noexcept { return m_failure != failure::none; }

  /// Restores the history and clears a failed update.
  void revert() {
    check_history_intact("revert");
    discard_initial_guesses();
    m_failure = failure::none;
    for (auto* hp : m_history_properties)
      hp->revert();
  }

  /// revert() of the histories a callback fills: host-bound ones keep their new value.
  void revert_produced() {
    check_history_intact("revert");
    discard_initial_guesses();
    m_failure = failure::none;
    for (auto* hp : m_history_properties)
      if (!m_host_bound.contains(hp))
        hp->revert();
  }

  /// Filled by no callback: the host sets it (bind(), get_mutable()) and update() leaves it alone.
  bool host_bound(const property_base* prop) const { return m_host_bound.contains(prop); }

  /// Whether `input` is upstream of `output` (or is it).
  bool depends_on(const property_base* output, const property_base* input) const {
    return upstream_of(output).contains(const_cast<property_base*>(input));
  }

  /// The history now, both values: restore() returns to it after any number of commits. Only history properties are
  /// saved; state a material keeps outside them across calls is not restored.
  history_checkpoint<Traits> checkpoint() const {
    check_not_failed("checkpoint");
    history_checkpoint<Traits> cp;
    cp.m_owner = this;
    cp.m_bytes.reserve(m_history_properties.size());
    for (auto const* hp : m_history_properties) {
      std::ostringstream out;
      hp->serialize(out);
      cp.m_bytes.push_back(std::move(out).str());
    }
    return cp;
  }

  /// Back to a checkpoint of this engine; clears a failed update like revert().
  void restore(history_checkpoint<Traits> const& cp) {
    if (cp.m_owner != this)
      throw std::logic_error("restore(): the checkpoint was taken from another context");
    if (cp.m_bytes.size() != m_history_properties.size())
      throw std::logic_error("restore(): the checkpoint holds a different number of history properties");
    reload([&] {
      for (auto const& [hp, bytes] : std::views::zip(m_history_properties, cp.m_bytes)) {
        std::istringstream in{bytes};
        hp->deserialize(in);
      }
    });
  }

  /// Runs `load` over the history: a throw leaves it partly restored and failed, success clears a failure.
  template <typename Load>
  void reload(Load&& load) {
    discard_initial_guesses();
    m_failure = failure::reload;
    m_evaluated = false;
    load();
    m_failure = failure::none;
  }

  /// Throws when failed(): the context holds no trial to accept.
  void check_not_failed(char const* what) const {
    check_history_intact(what);
    if (m_failure == failure::update)
      throw std::logic_error(std::string{what} + "(): the last update threw, the context is partly updated: revert() first");
    if (m_failure == failure::rejected)
      throw std::logic_error(std::string{what} + "(): the last update did not converge: revert() first");
  }

  property_base* find_property(property_handler& properties,
                               const std::string& material,
                               const std::string& property) {
    auto it = properties.data().find(material);
    if (it == properties.data().end()) return nullptr;
    auto jt = it->second.find(property);
    return jt != it->second.end() ? jt->second.get() : nullptr;
  }

  /// Read-only access to a property value.
  /// Handles both regular properties and history properties (returns new_value).
  template<typename T>
  const T& get(property_handler& properties,
               const std::string& material, const std::string& prop_name) {
    auto* p = find_property(properties, material, prop_name);
    if (!p)
      throw std::runtime_error("property_engine::get(): property '" +
                               material + "::" + prop_name + "' not found");
    if (m_unread.contains(p))
      throw std::logic_error("property_engine::get(): '" + material + "::" + prop_name +
                             "' is computed on demand and no material reads it");
    if (auto* typed = dynamic_cast<const numsim_core::property<T, property_traits>*>(p))
      return typed->get();
    if (auto* hist = dynamic_cast<const numsim_core::history_property<T, property_traits>*>(p))
      return hist->new_value();
    throw std::runtime_error("property_engine::get(): type mismatch for '" +
                             material + "::" + prop_name + "'");
  }

  /// Assign a host-bound property and invalidate folded callbacks on each write.
  template<typename T>
  void set_external(property_handler& properties, const std::string& material,
                    const std::string& name, const T& value) {
    if (m_running)
      throw std::logic_error("set_external(): called during evaluation");
    auto* prop = find_property(properties, material, name);
    if (!prop || !host_bound(prop))
      throw std::invalid_argument("set_external(): '" + material + "::" + name + "' is not host-bound");
    auto* target = mutable_value<T>(prop);
    if (!target)
      throw std::invalid_argument("set_external(): type mismatch for '" + material + "::" + name + "'");
    *target = value;
    ++*m_revision;
  }

  bool const* running_flag() const noexcept { return &m_running; }

  /// Mutable access to a property value — bypasses the property graph.
  /// Handles both regular properties and history properties (returns new_value).
  template<typename T>
  T& get_mutable(property_handler& properties,
                 const std::string& material, const std::string& prop_name) {
    auto* p = find_property(properties, material, prop_name);
    if (!p)
      throw std::runtime_error("property_engine::get_mutable(): property '" +
                               material + "::" + prop_name + "' not found");
    if (auto* value = mutable_value<T>(p)) {
      ++*m_revision; // the caller may write anything, a constant included
      return *value;
    }
    throw std::runtime_error("property_engine::get_mutable(): type mismatch for '" +
                             material + "::" + prop_name + "'");
  }

  const std::vector<property_base*>& property_execution_order() const noexcept {
    return m_property_execution_order;
  }

  const std::vector<material_interface_type*>& execution_order() const noexcept {
    return m_execution_order;
  }

  /// Nodes with their flags and every edge with its kind (after build()).
  property_graph graph() const {
    property_graph g{{}, m_edges};
    for (auto const* prop : m_property_execution_order)
      g.nodes.push_back({prop, prop->is_history(), is_constant(prop), m_stateful.contains(prop), m_routed.contains(prop),
                         has_callback(prop) && !m_routed.contains(prop)});
    return g;
  }

  /// d target / d seed as R (rank(target) + rank(seed), a scalar for two scalars), filled by differentiate().
  /// Resolved once: a path from the seed to the target through a callback without the partial it needs throws.
  /// On an evaluated context the callbacks on the path run once more and fill the result at once.
  template <typename R>
    requires derivatives::derivative_value<R, typename Traits::value_type, Traits::Dim>
  const R& derivative(const property_base* target, const property_base* seed) {
    using slot_type = derivatives::derivative_slot<value_type, Traits::Dim, R>;
    auto const what{[&] { return "derivative(): d '" + prop_key(target->traits().id) + "' / d '" + prop_key(seed->traits().id) + "'"; }};
    if (m_running)
      throw std::logic_error(what() + ": called from a callback");
    if (auto const it{std::ranges::find_if(m_plans, [&](auto const& p) { return p.targets.front() == target && p.seed == seed; })};
        it != m_plans.end()) {
      if (auto* slot{dynamic_cast<slot_type*>(it->slot.get())})
        return slot->value;
      throw std::logic_error(what() + " is requested as another type already");
    }
    auto const target_rank{derivatives::property_rank<value_type, Traits::Dim>(*target)};
    auto const seed_rank{derivatives::property_rank<value_type, Traits::Dim>(*seed)};
    if (!target_rank || !seed_rank)
      throw std::logic_error(what() + ": both must be scalars or tensors of rank 2 or 4, symmetric or declared unsymmetric_output()");
    if (*target_rank + *seed_rank != derivatives::rank_of<R>())
      throw std::logic_error(std::format("{} has rank {}, the requested type rank {}", what(), *target_rank + *seed_rank,
                                         derivatives::rank_of<R>()));
    auto plan{plan_derivative(target, seed, *seed_rank, what())};
    if (auto const n{plan.target_nodes.front()}; n && plan.ranks[*n] != *target_rank)
      throw std::logic_error(std::format("{}: the plan's target has rank {}, the property {}", what(), plan.ranks[*n], *target_rank));
    auto slot{std::make_unique<slot_type>()};
    compile(plan, slot.get());
    auto& value{slot->value};
    plan.slot = std::move(slot);
    for (auto const& step : plan.steps) {
      step.material->request_partials(step.callback, true);
      step.material->request_partial(step.block);
      if (auto* fill{step.material->fill_of(step.callback)}; fill && !std::ranges::contains(plan.fills, fill, &fill_ref::second))
        plan.fills.emplace_back(step.material, fill);
    }
    m_plans.push_back(std::move(plan));
    reactivate(); // a constant callback fills its partials once more
    if (m_evaluated)
      fill_now(m_plans.back());
    return value;
  }

  /// Whether `seed` is upstream of `target` (or the target itself): a derivative of one by the other can be non-zero.
  /// Without a path derivative() stays zero.
  bool has_path(const property_base* target, const property_base* seed) const {
    return upstream_of(target).contains(const_cast<property_base*>(seed));
  }

  /// Accumulates the requested derivatives from the partials the last update filled: D[out] += P * D[in], through a
  /// residual system by the implicit function theorem.
  void differentiate() {
    if (m_plans.empty())
      return;
    guarded("differentiate", [&] {
      for (auto& plan : m_plans)
        for (auto& [mat, fill] : plan.fills)
          mat->fill_partials(*fill);
      for (auto& plan : m_plans)
        finish(plan);
    });
  }

  void dump() const {
    std::println(stderr, "=== Property execution order ({} properties) ===",
                 m_property_execution_order.size());
    for (auto* prop : m_property_execution_order)
      std::println(stderr, "  {}::{}{}{}", prop->traits().id.owner, prop->traits().id.name,
                   m_routed.contains(prop) ? " (by its writer)" : prop->traits().update ? "" : " (no callback)", is_constant(prop) ? " (constant)" : "");
  }

private:
  template<typename T>
  static T* mutable_value(property_base* property) {
    if (auto* value = dynamic_cast<numsim_core::property<T, property_traits>*>(property))
      return &value->get();
    if (auto* history = dynamic_cast<numsim_core::history_property<T, property_traits>*>(property))
      return &history->new_value();
    return nullptr;
  }

  static std::string prop_key(const property_id& id) {
    return id.owner + "::" + id.name;
  }

  /// Lookup a property in the pointer-based graph (no string allocation).
  property_base* find_in_graph(const std::string& material, const std::string& property) const {
    auto key = material + "::" + property;
    auto it = m_key_to_prop.find(key);
    return it != m_key_to_prop.end() ? it->second : nullptr;
  }

  using writers_map = std::unordered_map<const property_base*, std::vector<const property_base*>>;
  using writers_by_material = std::unordered_map<const material_interface_type*, writers_map>;

  void compute_execution_order(property_handler& properties,
                                const std::vector<material_interface_type*>& interfaces,
                                const writers_by_material& writers) {
    // --- Build phase uses strings (runs once at finalize) ---
    std::unordered_map<std::string, property_base*> key_to_prop;
    std::unordered_map<std::string, int> indegree;
    std::unordered_map<std::string, std::vector<std::string>> str_edges;
    std::unordered_map<std::string, std::vector<std::string>> str_reverse_edges;

    for (auto& [owner, props] : properties.data()) {
      for (auto& [name, prop] : props) {
        auto key = owner + "::" + name;
        key_to_prop[key] = prop.get();
        indegree.try_emplace(key, 0);
        str_edges.try_emplace(key);
        str_reverse_edges.try_emplace(key);
      }
    }

    // edges keep the first kind seen; local edges are recorded but take no part in the sort
    std::map<std::pair<std::string, std::string>, edge_kind> str_kinds;
    std::map<std::pair<std::string, std::string>, edge_kind> str_local;
    auto add_edge = [&](const std::string& from, const std::string& to, edge_kind kind) {
      auto& adj = str_edges[from];
      if (!std::ranges::contains(adj, to)) {
        adj.push_back(to);
        str_reverse_edges[to].push_back(from);
        str_kinds.try_emplace({from, to}, kind);
        indegree[to]++;
      }
    };

    for (auto& [owner, props] : properties.data()) {
      for (auto& [name, prop] : props) {
        auto this_key = owner + "::" + name;
        for (auto& dep : prop->traits().input_dependencies) {
          auto dep_key = dep.id.owner + "::" + dep.id.name;
          if (!key_to_prop.contains(dep_key))
            continue;
          if (dep.kind == EdgeKind::Global)
            add_edge(dep_key, this_key, edge_kind::dependency);
          else
            str_local.try_emplace({dep_key, this_key}, edge_kind::local);
        }
      }
    }

    std::unordered_map<std::string, material_interface_type*> by_name;
    for (auto* mat : interfaces)
      by_name[std::string(mat->name())] = mat;

    // Inputs go to their reader callbacks. A callback without a read declaration keeps its conservative input set.
    auto const add_input_edge{[&](input_wire_base const* input, const property_base* to, edge_kind kind) {
      auto const src_key{input->source_owner() + "::" + input->source_name()};
      auto const dst_key{prop_key(to->traits().id)};
      if (!key_to_prop.contains(src_key) || src_key == dst_key)
        return;
      if (input->edge_kind() == EdgeKind::Global)
        add_edge(src_key, dst_key, kind);
      else if (kind == edge_kind::declared_read || kind == edge_kind::input)
        str_local.try_emplace({src_key, dst_key}, edge_kind::local);
    }};
    for (auto* mat : interfaces) {
      std::unordered_set<const property_base*> declared;
      for (auto const& d : mat->declared_reads()) {
        declared.insert(d.outputs.begin(), d.outputs.end());
        for (auto const* input : d.inputs)
          add_input_edge(input, d.callback, edge_kind::declared_read);
      }
      for (auto* prop : mat->get_property_registry().produced_properties())
        if (has_callback(prop) && !declared.contains(prop))
          for (auto const& input : mat->typed_inputs())
            add_input_edge(input.get(), prop, edge_kind::input);
      // The residual system writes its unknowns without property callbacks.
      for (auto const& system : mat->systems())
        for (auto const* unknown : system.unknowns)
          for (auto const* residual : system.residuals)
            add_input_edge(residual, unknown, edge_kind::input);
    }

    // dependencies outside the inputs: what a driven callback reads globally, and the material behind a
    // material_ref; reads of the material's own outputs order nothing there (it fills them itself)
    auto const add_outside_edge{[&](const material_interface_type& mat, input_wire_base const* input, const property_base* to,
                                     edge_kind kind) {
      if (input->source_owner() != mat.name())
        add_input_edge(input, to, kind);
    }};
    for (auto* mat : interfaces)
      for (auto const& d : mat->declared_reads())
        for (auto const* driven : d.drives)
          if (auto const it{by_name.find(driven->source_owner())}; it != by_name.end())
            for (auto const* read : reads_of(*it->second, driven->source_name()))
              add_outside_edge(*mat, read, d.callback, edge_kind::drives);
    for (auto* mat : interfaces)
      for (auto const& target_name : mat->material_ref_targets())
        if (auto const it{by_name.find(target_name)}; it != by_name.end()) {
          auto const& target{*it->second};
          for (auto const* callback : callbacks_of(*mat)) {
            for (auto const& input : target.typed_inputs())
              add_outside_edge(*mat, input.get(), callback, edge_kind::material_ref); // what the target reads, the referencing callbacks read
            auto const reads{reads_of(*mat, callback->traits().id.name)};
            for (auto const* out : bare_outputs(target)) // filled by the referencing callbacks, unless one reads it
              if (std::ranges::none_of(reads, [&](auto const* read) {
                    return read->source_owner() == target.name() && read->source_name() == out->traits().id.name;
                  }))
                add_edge(prop_key(callback->traits().id), prop_key(out->traits().id), edge_kind::material_ref);
          }
        }

    // within a material: declared callback order, and an output without a callback after its writers
    for (auto* mat : interfaces) {
      for (auto const& [earlier, later] : mat->callback_order())
        add_edge(prop_key(earlier->traits().id), prop_key(later->traits().id), edge_kind::callback_order);
      for (auto const& [output, by] : writers.at(mat))
        for (auto const* writer : by)
          add_edge(prop_key(writer->traits().id), prop_key(output->traits().id), edge_kind::written_by);
    }

    // --- Topological sort, ties broken by creation order, then key: the order does not depend on hashing ---
    std::unordered_map<std::string, std::size_t> created;
    for (std::size_t i{0}; i < interfaces.size(); ++i)
      created.emplace(interfaces[i]->name(), i);
    auto const rank{[&](std::string const& key) {
      auto const it{created.find(key.substr(0, key.find("::")))};
      return std::pair{it != created.end() ? it->second : interfaces.size(), key};
    }};
    std::set<std::pair<std::size_t, std::string>> ready;
    for (auto& [key, deg] : indegree)
      if (deg == 0) ready.insert(rank(key));

    m_property_execution_order.clear();
    std::unordered_set<std::string> visited_materials;
    m_execution_order.clear();

    while (!ready.empty()) {
      auto key = std::move(ready.extract(ready.begin()).value().second);
      if (auto it = key_to_prop.find(key); it != key_to_prop.end())
        m_property_execution_order.push_back(it->second);

      auto dot = key.find("::");
      auto mat_name = key.substr(0, dot);
      if (by_name.contains(mat_name) && !visited_materials.contains(mat_name)) {
        visited_materials.insert(mat_name);
        m_execution_order.push_back(by_name[mat_name]);
      }

      for (auto& next : str_edges[key])
        if (--indegree[next] == 0)
          ready.insert(rank(next));
    }

    if (m_property_execution_order.size() != key_to_prop.size()) {
      std::set<std::string> left;
      for (auto const& [key, deg] : indegree)
        if (deg > 0) left.insert(key);
      throw std::runtime_error("Circular dependency in property graph: " + describe_cycle(find_cycle(left, str_edges), str_kinds));
    }

    // --- Convert to pointer-based structures for runtime ---
    m_key_to_prop = std::move(key_to_prop);
    m_reverse_edges.clear();
    for (auto& [key, upstreams] : str_reverse_edges) {
      auto* prop = m_key_to_prop[key];
      auto& ptr_upstreams = m_reverse_edges[prop];
      for (auto& up_key : upstreams)
        ptr_upstreams.push_back(m_key_to_prop[up_key]);
    }
    m_upstream.clear();
    m_edges.clear();
    for (auto const* kinds : {&str_kinds, &str_local})
      for (auto const& [ends, kind] : *kinds)
        m_edges.push_back({m_key_to_prop.at(ends.first), m_key_to_prop.at(ends.second), kind});
  }

  /// An on-demand output is read when an edge leaves it; a written_by edge leaves the writer, not the output.
  void mark_unread(const std::vector<material_interface_type*>& interfaces) {
    m_unread.clear();
    for (auto* mat : interfaces) {
      std::vector<const property_base*> unread;
      for (auto const* output : mat->on_demand_outputs())
        if (std::ranges::none_of(m_edges, [output](auto const& e) { return e.from == output && e.kind != edge_kind::written_by; }))
          unread.push_back(output);
      m_unread.insert(unread.begin(), unread.end());
      mat->set_unread(std::move(unread));
    }
  }

  /// One cycle among the nodes the sort could not place (each lies on a cycle or behind one), starting at its smallest key.
  static std::vector<std::string> find_cycle(std::set<std::string> const& left,
                                             std::unordered_map<std::string, std::vector<std::string>> const& edges) {
    std::unordered_map<std::string, int> state; // 1: on the path, 2: done
    std::vector<std::string> path;
    std::vector<std::string> cycle;
    auto const visit{[&](auto const& self, std::string const& key) -> bool {
      state[key] = 1;
      path.push_back(key);
      for (auto const& next : edges.at(key)) {
        if (!left.contains(next) || state[next] == 2)
          continue;
        if (state[next] == 1) {
          cycle.assign(std::ranges::find(path, next), path.end());
          return true;
        }
        if (self(self, next))
          return true;
      }
      state[key] = 2;
      path.pop_back();
      return false;
    }};
    for (auto const& key : left)
      if (state[key] == 0 && visit(visit, key))
        break;
    std::ranges::rotate(cycle, std::ranges::min_element(cycle));
    return cycle;
  }

  static std::string describe_cycle(std::vector<std::string> const& cycle,
                                    std::map<std::pair<std::string, std::string>, edge_kind> const& kinds) {
    std::string out{cycle.empty() ? std::string{} : cycle.front()};
    for (std::size_t i{0}; i < cycle.size(); ++i) {
      auto const& to{cycle[(i + 1) % cycle.size()]};
      out += " -[" + std::string{to_string(kinds.at({cycle[i], to}))} + "]-> " + to;
    }
    if (out.contains(to_string(edge_kind::callback_order)))
      out += " (callback order: a read of the material's own output)";
    return out;
  }

  /// The inputs behind the callback that fills material::property: its declared reads, else every input.
  static std::vector<const input_wire_base*> reads_of(const material_interface_type& mat, const std::string& property) {
    for (auto const& d : mat.declared_reads())
      if (std::ranges::any_of(d.outputs, [&](auto const* out) { return out->traits().id.name == property; }))
        return d.inputs;
    return mat.all_inputs();
  }

  /// The outputs with no callback of their own and no declared writer.
  static std::vector<const property_base*> bare_outputs(const material_interface_type& mat) {
    auto const written{mat.written_outputs() | std::views::keys};
    return mat.get_property_registry().produced_properties() | std::views::filter([&](const property_base* prop) {
             return !has_callback(prop) && !std::ranges::contains(written, prop);
           }) |
           std::ranges::to<std::vector<const property_base*>>();
  }

  static std::vector<const property_base*> callbacks_of(const material_interface_type& mat) {
    return mat.get_property_registry().produced_properties() | std::views::filter(has_callback) |
           std::ranges::to<std::vector<const property_base*>>();
  }

  static bool has_callback(const property_base* prop) { return static_cast<bool>(prop->traits().update); }

  /// Per material, its outputs without a callback -> the callbacks that may write them: the declared writer
  /// (written_by), else every callback of the material.
  static writers_by_material collect_writers(const std::vector<material_interface_type*>& interfaces) {
    writers_by_material result;
    for (auto const* mat : interfaces) {
      auto& writers{result[mat]};
      auto const& props{mat->get_property_registry().produced_properties()};
      auto const callbacks{callbacks_of(*mat)};
      for (auto const* prop : props | std::views::filter(std::not_fn(has_callback)))
        writers[prop] = callbacks;
      for (auto const& [output, by] : mat->written_outputs())
        writers[output] = {by};
    }
    return result;
  }

  /// Constant: declared, not history, every read a global edge from a constant or a constant output of its material. A constant callback runs once
  /// when every output it may write is constant.
  void find_constants(const std::vector<material_interface_type*>& interfaces, const writers_by_material& writers) {
    std::unordered_map<const property_base*, std::pair<const material_interface_type*, const declaration*>> declared;
    for (auto const* mat : interfaces)
      for (auto const& d : mat->constant_outputs())
        declared[d.output] = {mat, &d};
    auto const reads_constant{[&](const input_wire_base* read) {
      if (read->edge_kind() != EdgeKind::Global)
        return false;
      auto* source = find_in_graph(read->source_owner(), read->source_name());
      return source && m_constant.contains(source);
    }};
    auto const is_constant{[&](const property_base* prop) {
      auto const it{declared.find(prop)};
      if (it == declared.end() || prop->is_history())
        return false;
      auto const& [mat, d]{it->second};
      auto const own_constant{[&](const property_base* read) { return m_constant.contains(read); }};
      // a target is constant when everything it holds is: no history, no state, no bare or undecided output
      auto const targets_constant{std::ranges::all_of(mat->material_ref_targets(), [&](std::string const& name) {
        auto const target{std::ranges::find(interfaces, name, &material_interface_type::name)};
        return target == interfaces.end() ||
               (std::ranges::all_of((*target)->all_inputs(), reads_constant) &&
                std::ranges::all_of((*target)->get_property_registry().produced_properties(),
                                    [&](const property_base* out) { return m_constant.contains(out); }));
      })};
      return targets_constant && std::ranges::all_of(d->own_reads, own_constant) &&
             std::ranges::all_of(d->reads, reads_constant);
    }};
    // in topological order, so every read is decided before its consumer
    m_constant.clear();
    std::ranges::copy_if(m_property_execution_order, std::inserter(m_constant, m_constant.end()), is_constant);

    m_once.clear();
    m_checks.clear();
    for (auto const* mat : interfaces) {
      auto const& mat_writers{writers.at(mat)};
      auto const writes_constants{[&](const property_base* callback) {
        return std::ranges::all_of(mat_writers, [&](auto const& w) {
          return m_constant.contains(w.first) || !std::ranges::contains(w.second, callback);
        });
      }};
      auto const outputs{mat->constant_outputs() | std::views::filter([&](auto const& d) { return m_constant.contains(d.output); }) |
                         std::views::transform([](auto const& d) { return &d; }) | std::ranges::to<std::vector>()};
      for (auto const* prop : mat->get_property_registry().produced_properties())
        if (prop->traits().update && m_constant.contains(prop) && writes_constants(prop)) {
          m_once.insert(prop);
          m_checks[prop] = {mat, outputs};
        }
    }
    m_callbacks = m_property_execution_order | std::views::filter(has_callback) | std::ranges::to<std::vector>();
    reactivate();
  }

  // A partial reload can overwrite old values too, so reverting the trial cannot repair it.
  void check_history_intact(char const* what) const {
    if (m_failure == failure::reload)
      throw std::logic_error(std::string{what} + "(): incomplete history, restore a valid checkpoint first");
  }

  /// Runs `run` as the update in progress; an exception from it leaves the context failed until revert().
  template <typename Run>
  void guarded(char const* what, Run&& run) {
    if (m_running)
      throw std::logic_error(std::string{what} + "(): called from a callback; a callback reevaluates with update_property()");
    check_history_intact(what);
    if (m_failure == failure::update)
      throw std::logic_error(std::string{what} + "(): the last update threw, the context is partly updated: revert() first");
    m_running = true;
    try {
      run();
    } catch (...) {
      m_running = false;
      m_failure = failure::update;
      m_evaluated = false;
      throw;
    }
    m_running = false;
  }

  /// Every callback runs again, the constant ones once more.
  void reactivate() {
    m_active = m_callbacks;
    m_retired.clear();
    distribute();
  }

  void refresh_constants() {
    if (*m_revision != m_seen_revision) {
      for (auto const& s : m_systems)
        check_settings(*s); // set_parameter() may have changed them
      reactivate();
      m_seen_revision = *m_revision;
    }
  }

  /// Moves the once-callbacks that `ran` out of the loop; only after reactivate() is there any left.
  template <typename Ran>
  void retire(Ran const& ran) {
    if (!m_fold || m_retired.size() == m_once.size())
      return;
    auto const done{std::ranges::stable_partition(m_active, [&](property_base* prop) {
      return !(m_once.contains(prop) && ran(prop));
    })};
    m_retired.insert(m_retired.end(), done.begin(), done.end());
    m_active.erase(done.begin(), done.end());
    distribute();
  }

  /// Reruns a constant callback and throws when one of its material's constant outputs changes.
  void verify(property_base* prop) {
    auto const& [mat, outputs]{m_checks.at(prop)};
    auto const checks{outputs | std::views::transform([](auto const* d) { return d->take(); }) | std::ranges::to<std::vector>()};
    auto const* fill{mat->fill_of(prop)};
    auto const filled{fill ? fill->filled : std::uint8_t{0}};
    prop->traits().update();
    if (fill)
      fill->filled = filled; // the outputs are checked unchanged below, so are the partials
    for (auto const& [check, d] : std::views::zip(checks, outputs))
      if (auto const verdict{check()}; verdict != detail::verdict::same)
        throw std::logic_error("verify_constants(): '" + mat->name() + "::" + d->output->traits().id.name + "' " +
                               (verdict == detail::verdict::not_finite
                                    ? "is not finite"
                                    : "changed although constant: it reads more than its parameters and declared inputs"));
  }

  /// Wraps every callback in a scope of the inputs it declared (none: untracked), so a nested callback a solver
  /// reruns is checked against its own declaration; throws after a callback that read an undeclared input.
  void track_reads(const std::vector<material_interface_type*>& interfaces) {
    std::unordered_map<const property_base*, std::vector<const input_wire_base*>> declared;
    for (auto const* mat : interfaces)
      for (auto const& d : mat->declared_reads()) {
        auto& allowed{declared[d.callback] = d.inputs};
        for (auto const& target : mat->material_ref_targets())
          if (auto const it{std::ranges::find(interfaces, target, &material_interface_type::name)}; it != interfaces.end())
            std::ranges::copy((*it)->all_inputs(), std::back_inserter(allowed));
      }
    for (auto* prop : m_callbacks) {
      if (!m_tracked.insert(prop).second)
        continue;
      auto const it{declared.find(prop)};
      auto reads{it != declared.end() ? std::optional{std::move(it->second)} : std::nullopt};
      auto& update{prop->traits().update};
      update = [inner = std::move(update), reads = std::move(reads), on = m_check_reads.get(), key = prop_key(prop->traits().id)] {
        detail::read_scope scope{*on && reads ? &*reads : nullptr};
        struct restore {
          detail::read_scope* outer;
          ~restore() { detail::current_reads = outer; }
        } const guard{std::exchange(detail::current_reads, &scope)};
        inner();
        if (scope.undeclared)
          throw std::logic_error("reads(): '" + key + "' reads '" + scope.undeclared->source_owner() + "::" +
                                 scope.undeclared->source_name() + "', an input it did not declare");
      };
    }
  }
  std::unordered_set<const property_base*> m_tracked; ///< callbacks wrapped by track_reads()

  void collect_history_properties(property_handler& properties) {
    m_history_properties = properties.data() | std::views::values | std::views::join | std::views::values |
                           std::views::transform([](auto const& prop) { return prop.get(); }) |
                           std::views::filter([](auto const* prop) { return prop->is_history(); }) | std::ranges::to<std::vector>();
  }

  /// The outputs with no callback, no writer and no material_ref filling them.
  void collect_host_bound(const std::vector<material_interface_type*>& interfaces, const writers_by_material& writers) {
    m_host_bound.clear();
    for (auto const* mat : interfaces)
      for (auto const& [prop, by] : writers.at(mat))
        if (by.empty() && std::ranges::none_of(m_edges, [prop](graph_edge const& e) {
              return e.to == prop && e.kind == edge_kind::material_ref;
            }))
          m_host_bound.insert(prop);
  }
  std::unordered_set<const property_base*> m_host_bound;

  /// An output filled by another output's callback (an add_callback group, written_by) reruns that callback when
  /// asked for directly (update_source()); the update loop runs only the writer.
  void route_to_writers(const std::vector<material_interface_type*>& interfaces) {
    for (auto const* mat : interfaces)
      for (auto const& [output, by] : mat->written_outputs()) {
        auto* routed{find_in_graph(mat->name(), output->traits().id.name)};
        auto* writer{find_in_graph(mat->name(), by->traits().id.name)};
        m_routed.insert(routed);
        routed->traits().update = [writer] { writer->traits().update(); };
      }
  }
  std::unordered_set<const property_base*> m_routed; ///< outputs whose update reruns their writer

  using value_type = typename Traits::value_type;
  using matrix = Eigen::Matrix<value_type, Eigen::Dynamic, Eigen::Dynamic>;
  using column_vector = Eigen::Matrix<value_type, Eigen::Dynamic, 1>;
  using tensor2 = tmech::tensor<value_type, Traits::Dim, 2>;
  using tensor4 = tmech::tensor<value_type, Traits::Dim, 4>;
  using space = tensor_space<value_type, Traits::Dim>;
  using system_declaration = typename material_interface_type::system_declaration;
  struct system_stage;
  /// A scalar or a tensor in its declared space that a system reads or writes, by address: properties keep theirs.
  struct value_ref {
    value_type* scalar{nullptr};
    value_type* data{nullptr};
    space layout{};
    void pack(value_type* out) const { layout.pack(data, out); }
    void unpack(value_type const* in) const { layout.unpack(in, data); }
  };

  /// Callbacks run in sequence (no system) or as a residual system's members until it converges.
  struct stage {
    system_stage* system{nullptr};
    std::vector<property_base*> callbacks; ///< the active ones, in topological order
  };

  static void run(std::vector<property_base*> const& callbacks) {
    for (auto* prop : callbacks)
      prop->traits().update();
  }

  /// Throws when tolerance or max_iter (max_passes) of a system is unusable (NaN included).
  static void check_settings(system_stage const& s) {
    auto const converges{s.declared->own_residual != nullptr};
    if (!(*s.declared->tolerance >= 0) || *s.declared->max_iter < (converges ? 1 : 0))
      throw std::invalid_argument(describe(s) + " needs a tolerance >= 0 and " + (converges ? "max_passes >= 1" : "max_iter >= 0"));
  }

  /// Sets the unknowns, reruns the members and gathers the residuals until the residual norm <= tolerance (a non-finite residual never
  /// converges); max_iter counts the updates of the unknowns, converges() counts passes.
  void solve(system_stage& s, std::vector<property_base*> const& callbacks) {
    if (s.scalar)
      return solve_scalar(s, callbacks);
    auto const& d{*s.declared};
    auto const limit{d.own_residual ? *d.max_iter - 1 : *d.max_iter};
    start(s);
    for (int it{0};; ++it) {
      if (d.report)
        d.report->iterations = it;
      scatter(s, s.x);
      run(callbacks);
      gather(s, s.R);
      auto const norm{!s.R.allFinite() ? std::numeric_limits<value_type>::quiet_NaN()
                      : s.control ? s.control->residual_norm() : s.R.template lpNorm<Eigen::Infinity>()};
      if (norm >= 0 && std::isfinite(norm) && norm <= *d.tolerance)
        return;
      if (it >= limit || norm < 0 || !std::isfinite(norm))
        throw cutback_error(d.own_residual ? std::format("'{}' did not reach {:g} in {} pass{} (last {:g})", s.name, *d.tolerance, it + 1,
                                                         it == 0 ? "" : "es", norm)
                                           : std::format("system '{}' did not reach {:g} in {} iteration{} (last |R| {:g})", s.name,
                                                         *d.tolerance, it, it == 1 ? "" : "s", norm));
      step(s, callbacks, it);
    }
  }

  /// One update of the unknowns from the residual at x.
  void step(system_stage& s, std::vector<property_base*> const& callbacks, int it) {
    switch (s.declared->method) {
    case system_method::picard:
      if (s.width > 0)
        s.x -= s.relaxation * s.R;
      return;
    case system_method::newton: jacobian(s); break;
    case system_method::newton_fd: jacobian_by_differences(s, callbacks); break;
    }
    if (!s.J.allFinite())
      throw cutback_error(std::format("system '{}': non-finite Jacobian at iteration {}", s.name, it));
    s.lu.compute(s.J);
    s.dx = s.lu.solve(s.R);
    if (!s.dx.allFinite())
      throw cutback_error(std::format("system '{}': the Jacobian is singular at iteration {}", s.name, it));
    s.x -= s.dx;
  }

  /// solve() for one scalar unknown and one scalar residual, in plain arithmetic: J is the residual's own partial
  /// when it reads the unknown directly, else from the Jacobian's plan.
  void solve_scalar(system_stage& s, std::vector<property_base*> const& callbacks) {
    auto const& d{*s.declared};
    auto& u{*s.unknown_values.front().scalar};
    auto const& r{*s.residual_values.front().scalar};
    auto x{s.unknowns.front()->is_history() ? *s.unknown_old.front().scalar : static_cast<value_type>(d.seeds.front())};
    for (int it{0};; ++it) {
      if (d.report)
        d.report->iterations = it;
      u = x;
      run(callbacks);
      auto const R{r};
      auto const norm{s.control && std::isfinite(R) ? s.control->residual_norm() : std::abs(R)};
      if (norm >= 0 && norm <= *d.tolerance && std::isfinite(norm))
        return;
      if (it >= *d.max_iter || norm < 0 || !std::isfinite(norm))
        throw cutback_error(std::format("system '{}' did not reach {:g} in {} iteration{} (last |R| {:g})", s.name, *d.tolerance, it,
                                        it == 1 ? "" : "s", norm));
      auto dx{s.relaxation * R};
      if (d.method == system_method::newton) {
        auto const J{s.dr_dx ? (fill_jacobian(s), *s.dr_dx) : (jacobian(s), s.J(0, 0))};
        if (!std::isfinite(J) || J == 0)
          throw cutback_error(std::format("system '{}': the Jacobian is singular at iteration {}", s.name, it));
        dx = R / J;
      } else if (d.method == system_method::newton_fd) {
        auto const h{std::sqrt(std::numeric_limits<value_type>::epsilon()) * (x != 0 ? std::abs(x) : value_type{1})};
        auto const xh{x + h};
        u = xh;
        try {
          run(callbacks);
        } catch (...) {
          u = x;
          throw;
        }
        auto const J{(r - R) / (xh - x)};
        u = x;
        if (!std::isfinite(J) || J == 0)
          throw cutback_error(std::format("system '{}': the Jacobian is singular at iteration {}", s.name, it));
        dx = R / J;
      }
      if (!std::isfinite(dx))
        throw cutback_error(std::format("system '{}': the Jacobian is singular at iteration {}", s.name, it));
      x -= dx;
    }
  }

  /// The members filling their partials on request fill J's blocks at the x they last ran at.
  void fill_jacobian(system_stage& s) {
    for (auto& [mat, fill] : s.jacobian->fills)
      mat->fill_partials(*fill, derivatives::jacobian_reader);
  }

  /// J = dR/dx from the partials the members filled at x.
  void jacobian(system_stage& s) {
    fill_jacobian(s);
    auto& plan{*s.jacobian};
    accumulate(plan);
    s.J.setZero(s.height, s.width);
    for (std::size_t i{0}; i < s.residuals.size(); ++i)
      if (auto const node{plan.target_nodes[i]})
        for (std::size_t j{0}; j < s.unknowns.size(); ++j)
          if (auto* d{plan.D[*node][j]})
            pack_block(s.J, s.rows[i], s.columns[j], s.residual_values[i].layout, s.unknown_values[j].layout, d->data());
  }

  /// Coordinate representation E_out^T J E_in of a derivative block.
  static void pack_block(matrix& m, Eigen::Index row, Eigen::Index col, space const& out, space const& in, value_type const* d) {
    out.pack_derivative(in, d, &m(row, col), static_cast<std::size_t>(m.outerStride()));
  }

  /// J by forward differences, one independent component of x at a time, with a step relative to the size of x (1 when
  /// x is zero); the unknowns are back at x afterwards, also when a member throws.
  void jacobian_by_differences(system_stage& s, std::vector<property_base*> const& callbacks) {
    s.J.resize(s.height, s.width);
    auto& x{s.x_fd};
    auto& R{s.R_fd};
    x = s.x;
    auto const norm{s.x.template lpNorm<Eigen::Infinity>()};
    auto const scale{norm > 0 ? norm : value_type{1}};
    try {
      for (Eigen::Index j{0}; j < s.width; ++j) {
        auto const h{std::sqrt(std::numeric_limits<value_type>::epsilon()) * std::max(std::abs(s.x[j]), scale)};
        x[j] = s.x[j] + h;
        scatter(s, x);
        run(callbacks);
        gather(s, R);
        s.J.col(j) = (R - s.R) / (x[j] - s.x[j]);
        x[j] = s.x[j];
      }
    } catch (...) {
      scatter(s, s.x);
      throw;
    }
    scatter(s, s.x);
  }

  /// x from the seeds, a history unknown from its value at the end of the last step.
  void start(system_stage& s) {
    s.x.setZero(s.width);
    for (std::size_t i{0}; i < s.unknowns.size(); ++i)
      if (s.unknowns[i]->is_history())
        s.unknown_old[i].pack(s.x.data() + s.columns[i]);
      else if (s.ranks[i] == 0)
        s.x[s.columns[i]] = s.declared->seeds[i];
  }

  void scatter(system_stage& s, column_vector const& x) {
    for (std::size_t i{0}; i < s.unknowns.size(); ++i)
      s.unknown_values[i].unpack(x.data() + s.columns[i]);
  }

  void gather(system_stage& s, column_vector& R) {
    for (std::size_t i{0}; i < s.residuals.size(); ++i)
      s.residual_values[i].pack(R.data() + s.rows[i]);
  }

  /// The value of `prop` (rank 0, 2 or 4) by address, resolved once; `old`: a history property's old value.
  value_ref value_of(property_base& prop, std::size_t rank, bool old) const {
    auto const value{[&]<typename V>(std::type_identity<V>) -> V& {
      if (old) return dynamic_cast<numsim_core::history_property<V, property_traits>&>(prop).old_value();
      return derivatives::value_in<V>(prop);
    }};
    auto layout{space_of(&prop, rank)};
    if (rank == 0) {
      auto* ptr{&value(std::type_identity<value_type>{})};
      return {ptr, ptr, std::move(layout)};
    }
    if (rank == 2) return {nullptr, value(std::type_identity<tensor2>{}).raw_data(), std::move(layout)};
    return {nullptr, value(std::type_identity<tensor4>{}).raw_data(), std::move(layout)};
  }

  void collect_tensor_spaces(const std::vector<material_interface_type*>& interfaces) {
    m_symmetries.clear();
    for (auto const* mat : interfaces)
      for (auto const& [output, symmetry] : mat->tensor_symmetries())
        m_symmetries.emplace(find_in_graph(mat->name(), output->traits().id.name), symmetry);
    for (auto const* mat : interfaces)
      for (auto const& [input, resolved] : mat->minor_inputs()) {
        auto const* prop = find_in_graph(input->source_owner(), input->source_name());
        auto const symmetry = space_of(prop, 4).descriptor().symmetry;
        if (symmetry != tensor_symmetry::minor && symmetry != tensor_symmetry::minor_major)
          throw std::invalid_argument(mat->name() + ": " + prop_key(prop->traits().id) + " requires minor symmetry");
        if (resolved) *resolved = symmetry;
      }
  }
  space space_of(property_base const* prop, std::size_t rank) const {
    auto const it{m_symmetries.find(prop)};
    return space{{rank, rank == 0 ? tensor_symmetry::none : it == m_symmetries.end() ? tensor_symmetry::minor : it->second}};
  }
  std::unordered_map<const property_base*, tensor_symmetry> m_symmetries;

  /// A declaration with its properties: the unknowns and residuals in their declared coordinates.
  std::unique_ptr<system_stage> make_system(const material_interface_type& mat, const system_declaration& d) {
    auto s{std::make_unique<system_stage>()};
    s->declared = &d;
    if (auto const *control = dynamic_cast<system_iteration_control<value_type> const *>(&mat)) {
      if (mat.systems().size() != 1 || d.unknowns.empty())
        throw std::invalid_argument("system_iteration_control requires one system with unknowns");
      s->control = control;
      if (d.method == system_method::picard) {
        s->relaxation = control->picard_relaxation();
        if (!(s->relaxation > 0 && s->relaxation <= 1))
          throw std::invalid_argument("system: Picard relaxation must lie in (0, 1]");
      }
    }
    s->name = d.own_residual ? prop_key(d.own_residual->traits().id) : mat.name();
    auto const rank{[&](property_base* prop) {
      auto const r{derivatives::property_rank<value_type, Traits::Dim>(*prop)};
      if (!r || *r > 4)
        throw std::logic_error(describe(*s) + ": '" + prop_key(prop->traits().id) + "' is neither a scalar nor a rank-2 or rank-4 tensor");
      return *r;
    }};
    for (auto const* unknown : d.unknowns) {
      s->unknowns.push_back(find_in_graph(mat.name(), unknown->traits().id.name));
      s->ranks.push_back(rank(s->unknowns.back()));
      s->columns.push_back(s->width);
      s->width += static_cast<Eigen::Index>(space_of(s->unknowns.back(), s->ranks.back()).width());
    }
    if (d.own_residual)
      s->residuals.push_back(find_in_graph(mat.name(), d.own_residual->traits().id.name));
    for (auto const* input : d.residuals)
      s->residuals.push_back(find_in_graph(input->source_owner(), input->source_name()));
    for (auto* residual : s->residuals) {
      s->residual_ranks.push_back(rank(residual));
      s->rows.push_back(s->height);
      s->height += static_cast<Eigen::Index>(space_of(residual, s->residual_ranks.back()).width());
    }
    for (std::size_t i{0}; i < s->unknowns.size(); ++i) {
      s->unknown_values.push_back(value_of(*s->unknowns[i], s->ranks[i], false));
      s->unknown_old.push_back(s->unknowns[i]->is_history() ? value_of(*s->unknowns[i], s->ranks[i], true) : value_ref{});
    }
    for (std::size_t i{0}; i < s->residuals.size(); ++i)
      s->residual_values.push_back(value_of(*s->residuals[i], s->residual_ranks[i], false));
    if (s->width != 0 && s->width != s->height)
      throw std::logic_error(describe(*s) + ": unknown and residual tensor spaces have different dimensions (" +
                             prop_key(s->unknowns.front()->traits().id) + ", " + prop_key(s->residuals.front()->traits().id) + ")");
    if (d.method == system_method::picard)
      for (std::size_t i = 0; i < s->unknowns.size(); ++i)
        if (s->unknown_values[i].layout.descriptor() != s->residual_values[i].layout.descriptor())
          throw std::logic_error(describe(*s) + ": Picard needs matching tensor spaces for " +
                                 prop_key(s->unknowns[i]->traits().id) + " and " + prop_key(s->residuals[i]->traits().id));
    s->scalar = s->unknown_values.size() == 1 && s->residual_values.size() == 1 &&
                s->unknown_values.front().scalar && s->residual_values.front().scalar;
    s->R.resize(s->height);
    s->R_fd.resize(s->height);
    s->dx.resize(s->width);
    s->x_fd.resize(s->width);
    return s;
  }

  static std::string describe(system_stage const& s) {
    return s.declared->own_residual ? "converges(): '" + s.name + "'" : "system '" + s.name + "'";
  }

  /// Per system, by residual order. The members of a system with unknowns are the callbacks downstream of its
  /// unknowns and upstream of its residuals. converges(): the callbacks on a path from the consumer Q of a closed
  /// local edge P->Q (P downstream of Q, upstream of the residual) to the residual; its group must not share a
  /// callback with an earlier one (nested loops). Each stage runs after the callbacks it reads, before the rest;
  /// a system with unknowns shares no member.
  void form_groups(const std::vector<material_interface_type*>& interfaces) {
    m_systems.clear();
    for (auto const* mat : interfaces)
      for (auto const& d : mat->systems())
        m_systems.push_back(make_system(*mat, d));
    auto const position{[this](auto const& s) {
      return std::ranges::min(s->residuals | std::views::transform([this](auto const* r) {
                                return std::ranges::find(m_property_execution_order, r) - m_property_execution_order.begin();
                              }));
    }};
    std::ranges::stable_sort(m_systems, {}, position);

    std::unordered_map<const property_base*, std::vector<const property_base*>> downstream_edges;
    std::unordered_map<const property_base*, std::vector<const property_base*>> writers_of;
    for (auto const& e : m_edges) {
      if (e.kind != edge_kind::local)
        downstream_edges[e.from].push_back(e.to);
      if (e.kind == edge_kind::written_by)
        writers_of[e.to].push_back(e.from);
    }
    // the callbacks that fill a property: itself, or its writers
    auto const callbacks_filling{[&](const property_base* prop) {
      return has_callback(prop) ? std::vector{prop} : writers_of[prop];
    }};
    std::unordered_map<const property_base*, std::unordered_set<const property_base*>> reach_cache;
    auto const reach{[&](const property_base* from) -> const std::unordered_set<const property_base*>& {
      if (auto const it{reach_cache.find(from)}; it != reach_cache.end())
        return it->second;
      std::unordered_set<const property_base*> seen{from};
      std::vector<const property_base*> todo{from};
      while (!todo.empty()) {
        auto const* prop{todo.back()};
        todo.pop_back();
        for (auto const* next : downstream_edges[prop])
          if (seen.insert(next).second)
            todo.push_back(next);
      }
      return reach_cache.emplace(from, std::move(seen)).first->second;
    }};
    auto const callbacks{m_property_execution_order | std::views::filter(has_callback) | std::ranges::to<std::vector>()};
    std::unordered_map<const property_base*, system_stage*> member_of;
    std::vector<std::pair<system_stage*, std::vector<property_base*>>> groups;
    for (auto const& owned_system : m_systems) {
      auto& s{*owned_system};
      auto const converges{s.declared->own_residual != nullptr};
      auto const loop{s.unknowns.empty()}; // converges(), or picard iterating a local loop
      check_settings(s);
      std::unordered_set<const property_base*> upstream;
      for (auto const* residual : s.residuals)
        upstream.insert(upstream_of(residual).begin(), upstream_of(residual).end());
      std::unordered_set<const property_base*> path;
      std::unordered_set<const system_stage*> owners; // earlier groups whose loops this residual also sees
      auto const converging_owner{[&](const property_base* prop) {
        auto const it{member_of.find(prop)};
        return it != member_of.end() && it->second->unknowns.empty() ? it->second : nullptr;
      }};
      if (!loop) {
        std::vector<const property_base*> todo{s.unknowns.begin(), s.unknowns.end()};
        while (!todo.empty()) {
          auto const* prop{todo.back()};
          todo.pop_back();
          for (auto const* next : downstream_edges[prop])
            if (path.insert(next).second)
              todo.push_back(next);
        }
      } else
        for (auto const& e : m_edges) {
          if (e.kind != edge_kind::local)
            continue;
          auto const producers{callbacks_filling(e.from)};
          for (auto const* q : callbacks_filling(e.to)) {
            auto const closing{std::ranges::find_if(producers, [&](auto const* p) { return upstream.contains(p) && reach(q).contains(p); })};
            if (closing == producers.end())
              continue;
            // the callbacks of the loop q ... p
            auto const body{callbacks | std::views::filter([&](auto const* prop) { return reach(q).contains(prop) && reach(prop).contains(*closing); }) |
                            std::ranges::to<std::vector<const property_base*>>()};
            auto const owned{std::ranges::count_if(body, [&](auto const* prop) { return converging_owner(prop) != nullptr; })};
            if (owned == static_cast<std::ptrdiff_t>(body.size())) { // the loop of an earlier group
              owners.insert(converging_owner(body.front()));
              continue;
            }
            if (owned != 0) {
              auto const* other{converging_owner(*std::ranges::find_if(body, [&](auto const* prop) { return converging_owner(prop) != nullptr; }))};
              throw std::logic_error((converges ? "converges(): the loop " : "system '" + s.name + "': the loop ") + prop_key((*closing)->traits().id) +
                                     " -> " + prop_key(q->traits().id) + (converges ? " of '" + s.name + "'" : std::string{}) +
                                     " runs through the iteration group of '" + other->name + "': nested loops are not supported");
            }
            path.insert(reach(q).begin(), reach(q).end());
          }
        }
      std::vector<property_base*> members;
      for (auto* prop : callbacks) {
        if (!upstream.contains(prop) || !path.contains(prop))
          continue;
        if (auto const it{member_of.find(prop)}; it != member_of.end()) {
          if (!s.unknowns.empty() || !it->second->unknowns.empty())
            throw std::logic_error(describe(s) + ": '" + prop_key(prop->traits().id) + "' is a member of " + describe(*it->second) +
                                   " too; systems are disjoint");
          continue;
        }
        if (m_stateful.contains(prop))
          throw std::logic_error(converges ? "converges(): '" + prop_key(prop->traits().id) +
                                                 "' is stateful() and inside the iteration group of '" + s.name +
                                                 "'; a pass must not count or record"
                                           : describe(s) + ": '" + prop_key(prop->traits().id) +
                                                 "' is stateful() and between its unknowns and residuals; a pass must not count or record");
        members.push_back(prop);
      }
      if (members.empty())
        throw std::logic_error(!loop ? describe(s) + ": no callback lies between its unknowns and its residuals"
                                     : describe(s) + " " +
                                                (owners.empty() ? std::string{"has no closed local loop behind it: nothing to iterate (a local edge whose producer is "
                                                                              "downstream of its consumer and upstream of the residual)"}
                                                                : "iterates no loop outside the group of '" + (*owners.begin())->name +
                                                                      "': one residual per group"));
      s.members.assign(members.begin(), members.end());
      for (auto* prop : members)
        member_of.emplace(prop, &s);
      for (auto const* unknown : s.unknowns)
        member_of.emplace(unknown, &s); // what reads an unknown waits for its system
      groups.emplace_back(&s, std::move(members));
    }

    // each system after the systems it reads; before it, the callbacks it reads that have not run yet
    m_stages.clear();
    m_stage_of.clear();
    std::unordered_set<const system_stage*> placed;
    auto const place{[&](auto&& props, system_stage* system) {
      for (auto* prop : props)
        m_stage_of[prop] = m_stages.size();
      m_stages.push_back({system, {}});
      if (system)
        placed.insert(system);
    }};
    while (!groups.empty()) {
      auto const reads{[&](auto const& group) {
        std::unordered_set<const property_base*> all;
        for (auto const* member : group.second)
          all.insert(upstream_of(member).begin(), upstream_of(member).end());
        return all;
      }};
      auto const next{std::ranges::find_if(groups, [&](auto const& group) {
        return std::ranges::none_of(reads(group), [&](auto const* prop) {
          auto const it{member_of.find(prop)};
          return it != member_of.end() && it->second != group.first && !placed.contains(it->second);
        });
      })};
      if (next == groups.end())
        throw std::logic_error(groups.front().first->declared->own_residual && groups.back().first->declared->own_residual
                                   ? "converges(): the iteration groups of '" + groups.front().first->name + "' and '" +
                                         groups.back().first->name + "' read each other"
                                   : describe(*groups.front().first) + " and " + describe(*groups.back().first) + " read each other");
      auto const before{reads(*next)};
      place(callbacks | std::views::filter([&](auto const* prop) {
              return before.contains(prop) && !member_of.contains(prop) && !m_stage_of.contains(prop);
            }),
            nullptr);
      place(next->second, next->first);
      groups.erase(next);
    }
    place(callbacks | std::views::filter([&](auto const* prop) { return !m_stage_of.contains(prop); }), nullptr);
  }

  /// The active callbacks into their stages.
  void distribute() {
    for (auto& s : m_stages)
      s.callbacks.clear();
    for (auto* prop : m_active)
      m_stages[m_stage_of.at(prop)].callbacks.push_back(prop);
  }

  std::vector<stage> m_stages;                                      ///< in execution order
  std::unordered_map<const property_base*, std::size_t> m_stage_of; ///< callback -> its stage

  /// The upstream set of a property, computed once per finalize().
  const std::unordered_set<property_base*>& upstream_of(const property_base* target) const {
    if (auto const it{m_upstream.find(target)}; it != m_upstream.end())
      return it->second;
    return m_upstream.emplace(target, collect_upstream(target)).first->second;
  }

  /// Collect all upstream dependencies of a property (pointer-based, no string allocation).
  std::unordered_set<property_base*> collect_upstream(const property_base* target) const {
    std::unordered_set<property_base*> result;
    std::queue<const property_base*> queue;
    std::unordered_set<const property_base*> visited;

    queue.push(target);
    visited.insert(target);

    while (!queue.empty()) {
      auto* current = queue.front();
      queue.pop();
      result.insert(const_cast<property_base*>(current));
      if (auto rit = m_reverse_edges.find(const_cast<property_base*>(current));
          rit != m_reverse_edges.end())
        for (auto* upstream : rit->second)
          if (!visited.contains(upstream)) {
            visited.insert(upstream);
            queue.push(upstream);
          }
    }
    return result;
  }

  // --- derivatives (#217) ---
  using read_declaration = typename material_interface_type::read_declaration;

  using fill_ref = std::pair<material_interface_type*, typename material_interface_type::fill_declaration const*>;
  struct derivative_step {
    std::size_t out, in; ///< nodes of the plan
    derivatives::partial_block<value_type> const* block;
    material_interface_type* material;
    const property_base* callback;
  };
  /// One tmech product of a plan: out = or += P * in; `in` is unused from a seed.
  struct derivative_op {
    derivatives::step_kernel<value_type> kernel;
    void const* P;
    void const* in;
    void* out;
    void* scratch{nullptr};
  };
  using value_holder = derivatives::value_holder<value_type>;
  /// A residual system a derivative passes: its unknowns are the seeds from `first_seed` on, its residuals the
  /// targets from `first_target` on; fold() applies the implicit function theorem to them.
  struct system_fold {
    system_stage* system{nullptr};
    std::size_t first_seed{0}, first_target{0};
    std::vector<std::size_t> nodes; ///< read after this fold: the target and the residuals of the later systems
    std::vector<std::unique_ptr<value_holder>> dx; ///< dx/dp per unknown
    derivatives::scale_kernel<value_type> scale{nullptr}; ///< of a scalar system: dx/dp = -(1 / J) B
    matrix J, B, dx_dp;             ///< in tensor-space coordinates for the LU, unless the system is scalar
    Eigen::PartialPivLU<matrix> lu;
    std::vector<derivative_op> ops; ///< D[node][p] += D[node][x] dx/dp
  };
  /// D[k][j] = d node k / d seed j in full notation over the nodes between the seeds and the targets, in topological
  /// order; seed j is node j.
  struct derivative_plan {
    const property_base* seed{nullptr}; ///< of a requested derivative, whose target is targets.front()
    std::vector<const property_base*> targets;
    std::vector<std::optional<std::size_t>> target_nodes;
    std::vector<std::size_t> seed_ranks;
    std::optional<space> seed_space; ///< only a requested derivative needs a seed projector
    std::vector<std::size_t> ranks;          ///< per node
    std::vector<std::vector<value_holder*>> D; ///< null: zero
    std::vector<std::unique_ptr<value_holder>> values;
    std::array<std::unique_ptr<value_holder>, 5> scratch; ///< per rank / 2, shared by the ops
    std::vector<derivative_step> steps; ///< in topological order of their outputs
    std::vector<derivative_op> ops;     ///< the steps per seed; the first into a D assigns it
    std::vector<value_holder*> zeroed; ///< D written by folds only
    std::vector<system_fold> folds;     ///< in the order of the systems' stages
    std::unique_ptr<derivatives::derivative_slot_base<value_type>> slot;
    std::vector<fill_ref> fills; ///< of the steps' callbacks that fill their partials on request
  };

  /// A declared system as update() solves it, in tensor-space coordinates: unknown i in the columns from columns[i],
  /// its residual in the rows from rows[i].
  struct system_stage {
    const system_declaration* declared{nullptr};
    system_iteration_control<value_type> const* control{nullptr};
    value_type relaxation{1};
    std::string name; ///< the system's, or the residual's for converges()
    std::vector<property_base*> unknowns, residuals;
    std::vector<const property_base*> members; ///< the callbacks it reruns, from finalize()
    std::vector<std::size_t> ranks, residual_ranks;
    std::vector<Eigen::Index> columns, rows;
    std::vector<value_ref> unknown_values, unknown_old, residual_values; ///< resolved by make_system()
    Eigen::Index width{0}, height{0};
    column_vector x, R;
    column_vector dx, x_fd, R_fd; ///< scratch of step() and newton_fd, sized once
    matrix J;
    Eigen::PartialPivLU<matrix> lu;
    std::optional<derivative_plan> jacobian; ///< newton: J from the partials, the unknowns as seeds
    bool scalar{false};                      ///< one scalar unknown, one scalar residual: solve_scalar()
    value_type const* dr_dx{nullptr};        ///< scalar newton: J, when the residual reads the unknown directly
  };
  std::vector<std::unique_ptr<system_stage>> m_systems;

  /// D from the partials, folded through the systems it passes; the target's D is the slot's value.
  void finish(derivative_plan& plan) {
    try {
      accumulate(plan);
      fold(plan);
      // A chain D times the seed projector E E^T needs just one projection
      // at its public boundary. LU blocks already apply E when packing.
      auto const target{plan.target_nodes.front()};
      auto const& seed{*plan.seed_space};
      if (target && *target != 0 && seed.width() != seed.size()) {
        auto* row{plan.slot->data()};
        std::array<value_type, derivatives::full_size<Traits::Dim>(4)> packed;
        for (auto n{derivatives::full_size<Traits::Dim>(plan.ranks[*target])}; n != 0; --n, row += seed.size()) {
          seed.pack(row, packed.data());
          seed.unpack(packed.data(), row);
        }
      }
    } catch (...) {
      if (plan.slot) // no half-folded derivative
        plan.slot->fill(std::numeric_limits<value_type>::quiet_NaN());
      throw;
    }
  }

  /// Reruns the callbacks of a new plan at the values held, or fills their partials when they fill them on request,
  /// and accumulates it. A stateful callback is not rerun: its partials come with the next update().
  void fill_now(derivative_plan& plan) {
    auto const reruns{[&](auto const* prop) {
      return std::ranges::any_of(plan.steps, [&](auto const& step) { return step.callback == prop; }) &&
             !std::ranges::any_of(plan.fills, [&](auto const& f) { return f.second->callback == prop; });
    }};
    if (std::ranges::any_of(m_callbacks, [&](auto const* prop) { return reruns(prop) && m_stateful.contains(prop); }))
      return;
    guarded("derivative", [&] {
      for (auto* prop : m_callbacks | std::views::filter(reruns))
        prop->traits().update();
      for (auto& [mat, fill] : plan.fills) {
        fill->filled = 0; // the new plan may read blocks the last fill skipped
        mat->fill_partials(*fill);
      }
      finish(plan);
    });
  }

  /// Indexes the declared reads by output and runs every callback declaring partials with want_partials() as requested.
  void index_partials(const std::vector<material_interface_type*>& interfaces) {
    m_plans.clear();
    m_read_declarations.clear();
    for (auto* mat : interfaces) {
      for (auto const& d : mat->declared_reads())
        for (auto const* out : d.outputs)
          m_read_declarations.emplace(out, std::pair{mat, &d});
      for (auto const& p : mat->partials())
        if (auto* prop{find_in_graph(mat->name(), p.callback->traits().id.name)}; m_partials_wrapped.insert(prop).second) {
          auto& update{prop->traits().update};
          update = [inner = std::move(update), mat, callback = p.callback, fill = mat->fill_of(p.callback)] {
            mat->run_callback(callback, inner, fill);
          };
        }
    }
  }

  /// Per system, its structural zero blocks (no path from the unknown to the residual) and, for newton, the plan
  /// of J = dR/dx; members with a fill (fills_partials()) fill only J's blocks, before a Newton step.
  void plan_systems() {
    for (auto& owned : m_systems) {
      auto& s{*owned};
      if (auto* report{s.declared->report}) {
        report->zero_blocks.clear();
        report->planned = true;
        for (std::size_t i{0}; i < s.residuals.size(); ++i)
          for (std::size_t j{0}; j < s.unknowns.size(); ++j)
            if (!upstream_of(s.residuals[i]).contains(s.unknowns[j]))
              report->zero_blocks.emplace_back(i, j);
      }
      if (s.declared->method != system_method::newton)
        continue;
      std::unordered_set<property_base*> up;
      std::vector<std::pair<const property_base*, std::size_t>> seeds;
      for (auto const* residual : s.residuals)
        up.insert(upstream_of(residual).begin(), upstream_of(residual).end());
      for (std::size_t j{0}; j < s.unknowns.size(); ++j)
        seeds.emplace_back(s.unknowns[j], s.ranks[j]);
      s.jacobian = plan_columns(std::vector<const property_base*>(s.residuals.begin(), s.residuals.end()), seeds, up, describe(s) + ": its Jacobian");
      compile(*s.jacobian, nullptr);
      for (auto const& step : s.jacobian->steps) {
        step.material->request_partials(step.callback, true);
        step.material->request_partial(step.block, derivatives::jacobian_reader);
        if (auto* fill{step.material->fill_of(step.callback)}; fill && !std::ranges::contains(s.jacobian->fills, fill, &fill_ref::second))
          s.jacobian->fills.emplace_back(step.material, fill);
      }
      auto const& steps{s.jacobian->steps};
      if (s.scalar && steps.size() == 1 && steps.front().in == 0 && s.jacobian->target_nodes.front() == steps.front().out)
        s.dr_dx = steps.front().block->scalar();
    }
  }

  /// d target / d seed: the systems whose unknowns the target reads (also through another system) add their
  /// unknowns as seeds and their residuals as targets, so fold() can apply the implicit function theorem.
  derivative_plan plan_derivative(const property_base* target, const property_base* seed, std::size_t seed_rank, std::string const& what) {
    auto up{upstream_of(target)};
    std::vector<system_stage*> passed;
    for (bool grown{true}; grown;) {
      grown = false;
      for (auto const& st : m_stages) {
        auto* s{st.system};
        if (s && !std::ranges::contains(passed, s) && !std::ranges::contains(s->unknowns, seed) &&
            std::ranges::any_of(s->unknowns, [&](auto* u) { return up.contains(u); })) {
          passed.push_back(s);
          grown = true;
          for (auto const* residual : s->residuals)
            up.insert(upstream_of(residual).begin(), upstream_of(residual).end());
        }
      }
    }
    if (!up.contains(const_cast<property_base*>(seed)))
      passed.clear();
    auto const stage_index{[this](system_stage* s) { return std::ranges::find(m_stages, s, &stage::system) - m_stages.begin(); }};
    std::ranges::sort(passed, {}, stage_index);
    for (auto const* s : passed)
      if (std::ranges::contains(s->members, seed) ||
          std::ranges::any_of(m_edges, [&](auto const& e) { return e.kind == edge_kind::written_by && e.to == seed && std::ranges::contains(s->members, e.from); }))
        throw std::logic_error(what + ": '" + prop_key(seed->traits().id) + "' is rerun by " + describe(*s) +
                               " and solved again; seed an input of the system or its unknown instead");

    std::vector<const property_base*> targets{target};
    std::vector<std::pair<const property_base*, std::size_t>> seeds{{seed, seed_rank}};
    auto layout{space_of(seed, seed_rank)};
    std::vector<system_fold> folds;
    for (auto* s : passed) {
      system_fold f;
      f.system = s;
      f.first_seed = seeds.size();
      f.first_target = targets.size();
      for (std::size_t j{0}; j < s->unknowns.size(); ++j) {
        f.dx.push_back(derivatives::make_value<value_type, Traits::Dim>(s->ranks[j] + seed_rank));
        seeds.emplace_back(s->unknowns[j], s->ranks[j]);
      }
      if (s->scalar)
        f.scale = derivatives::scale_kernel_for<value_type, Traits::Dim>(seed_rank);
      if (!s->scalar) {
        auto const p{static_cast<Eigen::Index>(layout.width())};
        f.J = matrix::Zero(s->height, s->width);
        f.B = matrix::Zero(s->height, p);
        f.dx_dp = matrix::Zero(s->width, p);
      }
      folds.push_back(std::move(f));
      targets.insert(targets.end(), s->residuals.begin(), s->residuals.end());
    }
    auto plan{plan_columns(std::move(targets), seeds, up, what)};
    plan.seed = seed;
    plan.seed_space.emplace(std::move(layout));
    plan.folds = std::move(folds);
    for (auto& f : plan.folds) {
      auto const later{f.first_target + f.system->residuals.size()};
      for (std::size_t i{0}; i < plan.target_nodes.size(); ++i)
        if (auto const n{plan.target_nodes[i]}; n && (i == 0 || i >= later) && !std::ranges::contains(f.nodes, *n))
          f.nodes.push_back(*n);
    }
    return plan;
  }


  /// D = d node / d seeds over `up`: seed k is the identity in its own columns. Every node a seed reaches needs
  /// the partial of each read that carries one, declared or declared zero (independent_of()).
  derivative_plan plan_columns(std::vector<const property_base*> targets, std::vector<std::pair<const property_base*, std::size_t>> const& seeds,
                               std::unordered_set<property_base*> const& up, std::string const& what) {
    derivative_plan plan;
    plan.targets = std::move(targets);
    std::unordered_map<const property_base*, std::size_t> node;
    std::unordered_map<const property_base*, const property_base*> via; ///< the read each node is first reached over
    for (auto const& [seed, rank] : seeds) {
      node.emplace(seed, plan.seed_ranks.size());
      plan.seed_ranks.push_back(rank);
    }
    plan.ranks = plan.seed_ranks;
    for (auto const* prop : m_property_execution_order | std::views::filter([&](auto* p) { return up.contains(p) && !node.contains(p); })) {
      std::vector<const property_base*> reached;
      if (auto const edges{m_reverse_edges.find(const_cast<property_base*>(prop))}; edges != m_reverse_edges.end())
        std::ranges::copy_if(edges->second, std::back_inserter(reached), [&](auto const* src) { return node.contains(src); });
      if (reached.empty())
        continue;
      auto const declared{m_read_declarations.find(prop)};
      if (declared == m_read_declarations.end())
        throw missing_partial(what, plan.targets, reached.front(), prop, via, "its callback declares no reads");
      auto* mat{declared->second.first};
      auto const& d{*declared->second.second};
      std::vector<derivative_step> steps;
      std::vector<const property_base*> sources;
      std::size_t rank{0};
      auto const take{[&](input_wire_base const* input, const property_base* own, const property_base* src) {
        sources.push_back(src);
        if (!node.contains(src))
          return;
        auto const same_read{[&](auto const& p) { return p.input == input && p.own == own; }};
        auto const& partials{mat->partials()};
        if (auto const p{std::ranges::find_if(partials, [&](auto const& q) { return q.output == prop && same_read(q); })};
            p != partials.end()) {
          steps.push_back({0, node.at(src), p->block.get(), mat, p->callback});
          rank = p->block->out_rank();
          via.try_emplace(prop, src);
        } else if (!std::ranges::any_of(mat->independent_reads(), [&](auto const& i) { return i.callback == d.callback && same_read(i); })) {
          throw missing_partial(what, plan.targets, src, prop, via, "its callback declares neither partials() nor independent_of() for that read");
        }
      }};
      for (auto const* input : d.inputs)
        if (input->edge_kind() == EdgeKind::Global)
          if (auto const* src{find_in_graph(input->source_owner(), input->source_name())})
            take(input, nullptr, src);
      for (auto const* own : d.own_reads)
        take(nullptr, own, own);
      for (auto const* src : reached)
        if (!std::ranges::contains(sources, src) && !std::ranges::contains(d.outputs, src))
          throw missing_partial(what, plan.targets, src, prop, via, "it is reached over a '" + std::string{to_string(kind_of(src, prop))} +
                                                                        "' edge, not a declared read, which carries no partials");
      if (steps.empty())
        continue;
      auto const index{plan.ranks.size()};
      plan.ranks.push_back(rank);
      for (auto const& step : steps)
        plan.steps.push_back({index, step.in, step.block, step.material, step.callback});
      node.emplace(prop, index);
    }
    for (auto const* target : plan.targets) {
      auto const it{node.find(target)};
      plan.target_nodes.push_back(it != node.end() ? std::optional{it->second} : std::nullopt);
    }
    // only steps toward a target: another output of the same callback (stress beside a residual) leads nowhere
    std::vector<char> needed(plan.ranks.size(), 0);
    for (auto const& t : plan.target_nodes)
      if (t)
        needed[*t] = 1;
    for (auto it{plan.steps.rbegin()}; it != plan.steps.rend(); ++it)
      if (needed[it->out])
        needed[it->in] = 1;
    std::erase_if(plan.steps, [&](auto const& step) { return !needed[step.out]; });
    return plan;
  }

  /// Allocates the D a plan writes (the requested target's in `target`, the slot's value) and lists its ops: per
  /// step and seed reaching its read, D[out] = or += P D[in], straight from P when the read is that seed.
  void compile(derivative_plan& plan, value_holder* target) {
    auto const seeds{plan.seed_ranks.size()};
    auto const nodes{plan.ranks.size()};
    check_ranks(plan);
    plan.D.assign(nodes, std::vector<value_holder*>(seeds, nullptr));
    auto const scratch{[&](std::size_t a, std::size_t b, std::size_t s, bool assign) -> void* {
      if (!derivatives::needs_scratch(a, b, s, assign))
        return nullptr;
      auto& value{plan.scratch[(a + s) / 2]};
      if (!value)
        value = derivatives::make_value<value_type, Traits::Dim>(a + s);
      return value->object();
    }};
    auto const target_node{target ? plan.target_nodes.front() : std::nullopt};
    auto const buffer{[&](std::size_t k, std::size_t j) {
      if (!plan.D[k][j]) {
        if (target_node == k && j == 0) {
          plan.D[k][j] = target;
        } else {
          plan.values.push_back(derivatives::make_value<value_type, Traits::Dim>(plan.ranks[k] + plan.seed_ranks[j]));
          plan.D[k][j] = plan.values.back().get();
        }
      }
      return plan.D[k][j];
    }};
    std::vector<std::vector<char>> reached(nodes, std::vector<char>(seeds, 0)), written(nodes, std::vector<char>(seeds, 0));
    for (std::size_t j{0}; j < seeds; ++j) // the seeds' own D: the identity
      reached[j][j] = written[j][j] = 1;
    for (auto const& step : plan.steps)
      for (std::size_t j{0}; j < seeds; ++j) {
        if (!reached[step.in][j])
          continue;
        bool const assign{!written[step.out][j]};
        reached[step.out][j] = written[step.out][j] = 1;
        auto const a{plan.ranks[step.out]}, s{plan.seed_ranks[j]};
        auto* out{buffer(step.out, j)};
        if (step.in == j)
          plan.ops.push_back({derivatives::seed_kernel_for<value_type, Traits::Dim>(a, s, assign), step.block->object(), nullptr, out->object()});
        else
          plan.ops.push_back({derivatives::step_kernel_for<value_type, Traits::Dim>(a, plan.ranks[step.in], s, assign), step.block->object(),
                              plan.D[step.in][j]->object(), out->object(), scratch(a, plan.ranks[step.in], s, assign)});
      }
    auto const zeroed{[&](std::size_t k) { // D[k][p] written by a fold, maybe by no op
      auto* d{buffer(k, 0)};
      if (!written[k][0]) {
        written[k][0] = 1;
        plan.zeroed.push_back(d);
      }
      return d;
    }};
    for (auto& f : plan.folds) {
      auto const& s{*f.system};
      for (std::size_t i{0}; i < s.residuals.size(); ++i)
        if (auto const r{plan.target_nodes[f.first_target + i]}) {
          zeroed(*r);
          for (std::size_t u{0}; u < s.unknowns.size(); ++u)
            if (!plan.D[*r][f.first_seed + u]) // no path from the unknown: a zero block of J
              buffer(*r, f.first_seed + u); // zero from make_value
        }
      for (auto const k : f.nodes)
        for (std::size_t u{0}; u < s.unknowns.size(); ++u) {
          auto const j{f.first_seed + u};
          // The unknown itself takes the already unpacked dx/dp directly.
          if (k == j) {
            f.ops.push_back({derivatives::seed_kernel_for<value_type, Traits::Dim>(s.ranks[u], plan.seed_ranks[0], false),
                             f.dx[u]->object(), nullptr, zeroed(k)->object()});
            continue;
          }
          auto* dx{reached[k][j] ? plan.D[k][j] : nullptr};
          if (!dx)
            continue;
          f.ops.push_back({derivatives::step_kernel_for<value_type, Traits::Dim>(plan.ranks[k], s.ranks[u], plan.seed_ranks[0], false),
                           dx->object(), f.dx[u]->object(), zeroed(k)->object(), scratch(plan.ranks[k], s.ranks[u], plan.seed_ranks[0], false)});
        }
    }
    if (target_node == 0) // the seed itself: its identity, written into the target
      plan.seed_space->identity(buffer(0, 0)->data());
  }

  /// The ranks the kernels cast the values to: each partial's against its nodes, each system's against its seeds.
  static void check_ranks(derivative_plan const& plan) {
    auto const mismatch{[](std::string const& what, std::size_t has, std::size_t plan_rank) {
      return std::logic_error(std::format("derivative plan: {} has rank {}, its node rank {}", what, has, plan_rank));
    }};
    for (auto const& step : plan.steps) {
      if (step.block->out_rank() != plan.ranks[step.out])
        throw mismatch("the output of a partial", step.block->out_rank(), plan.ranks[step.out]);
      if (step.block->in_rank() != plan.ranks[step.in])
        throw mismatch("the read of a partial", step.block->in_rank(), plan.ranks[step.in]);
    }
    for (auto const& f : plan.folds) {
      auto const& s{*f.system};
      for (std::size_t u{0}; u < s.unknowns.size(); ++u)
        if (s.ranks[u] != plan.seed_ranks[f.first_seed + u])
          throw mismatch("an unknown", s.ranks[u], plan.seed_ranks[f.first_seed + u]);
      for (std::size_t i{0}; i < s.residuals.size(); ++i)
        if (auto const n{plan.target_nodes[f.first_target + i]}; n && s.residual_ranks[i] != plan.ranks[*n])
          throw mismatch("a residual", s.residual_ranks[i], plan.ranks[*n]);
    }
  }

  /// The ops of a plan, after zeroing the D only folds write.
  static void accumulate(derivative_plan& plan) {
    for (auto* d : plan.zeroed)
      d->zero();
    for (auto const& op : plan.ops)
      op.kernel(op.P, op.in, op.out, op.scratch);
  }

  /// Per system passed, at its converged point R(x, p) = 0: dx/dp = -J^-1 B with J = dR/dx and B = dR/dp, then
  /// D[node][p] += D[node][x] dx/dp for the nodes read later. A scalar system divides; others solve in tensor-space
  /// components. A singular J throws a cutback_error.
  static void fold(derivative_plan& plan) {
    auto const p_rank{plan.seed_ranks[0]};
    for (auto& f : plan.folds) {
      auto const& s{*f.system};
      auto const singular{[&] { return cutback_error(std::format("derivative(): system '{}' has a singular Jacobian at its converged point", s.name)); }};
      if (s.scalar) {
        auto const node{plan.target_nodes[f.first_target]};
        if (!node)
          throw singular();
        auto& dx{*f.dx.front()};
        auto const J{*plan.D[*node][f.first_seed]->data()};
        if (!std::isfinite(J) || J == 0)
          throw singular();
        f.scale(value_type{-1} / J, plan.D[*node][0]->object(), dx.object());
        if (!std::all_of(dx.data(), dx.data() + derivatives::full_size<Traits::Dim>(p_rank), [](value_type v) { return std::isfinite(v); }))
          throw singular();
      } else {
        f.J.setZero();
        f.B.setZero();
        for (std::size_t i{0}; i < s.residuals.size(); ++i)
          if (auto const node{plan.target_nodes[f.first_target + i]}) {
            for (std::size_t u{0}; u < s.unknowns.size(); ++u)
              pack_block(f.J, s.rows[i], s.columns[u], s.residual_values[i].layout, s.unknown_values[u].layout, plan.D[*node][f.first_seed + u]->data());
            pack_block(f.B, s.rows[i], 0, s.residual_values[i].layout, *plan.seed_space, plan.D[*node][0]->data());
          }
        if (!f.J.allFinite())
          throw singular();
        f.lu.compute(f.J);
        f.dx_dp = f.lu.solve(f.B);
        if (!f.dx_dp.allFinite())
          throw singular();
        f.dx_dp = -f.dx_dp;
        for (std::size_t u{0}; u < s.unknowns.size(); ++u) {
          auto const& layout{s.unknown_values[u].layout};
          layout.unpack_derivative(*plan.seed_space, &f.dx_dp(s.columns[u], 0), f.dx[u]->data(),
                                   static_cast<std::size_t>(f.dx_dp.outerStride()));
        }
      }
      for (auto const& op : f.ops)
        op.kernel(op.P, op.in, op.out, op.scratch);
    }
  }

  edge_kind kind_of(const property_base* from, const property_base* to) const {
    auto const it{std::ranges::find_if(m_edges, [&](auto const& e) { return e.from == from && e.to == to; })};
    return it != m_edges.end() ? it->kind : edge_kind::dependency;
  }

  /// Names the path seed -> ... -> from -> at -> ... -> target in the error, toward the first target behind `at`.
  std::logic_error missing_partial(std::string const& what, std::vector<const property_base*> const& targets, const property_base* from,
                                   const property_base* at, const std::unordered_map<const property_base*, const property_base*>& via,
                                   const std::string& why) const {
    std::vector<const property_base*> path{from, at};
    for (auto it{via.find(from)}; it != via.end(); it = via.find(it->second))
      path.insert(path.begin(), it->second);
    auto const target{std::ranges::find_if(targets, [&](auto const* t) { return upstream_of(t).contains(const_cast<property_base*>(at)); })};
    if (target != targets.end()) {
      auto const& up{upstream_of(*target)};
      for (auto const* p{at}; p != *target;) { // any edge into the target's upstream leads on to the target
        auto const next{std::ranges::find_if(m_edges, [&](auto const& e) {
          return e.from == p && e.kind != edge_kind::local && up.contains(const_cast<property_base*>(e.to));
        })};
        if (next == m_edges.end())
          break;
        path.push_back(p = next->to);
      }
    }
    std::string text;
    for (auto const* p : path)
      text += (text.empty() ? "" : " -> ") + prop_key(p->traits().id);
    return std::logic_error(what + " passes '" + prop_key(at->traits().id) + "' from '" + prop_key(from->traits().id) + "', but " + why +
                            "; path " + text);
  }

  std::vector<derivative_plan> m_plans;
  std::unordered_map<const property_base*, std::pair<material_interface_type*, const read_declaration*>> m_read_declarations;
  std::unordered_set<const property_base*> m_partials_wrapped; ///< callbacks wrapped by index_partials()

  std::vector<material_interface_type*> m_execution_order;
  std::vector<property_base*> m_property_execution_order;
  std::unordered_map<std::string, property_base*> m_key_to_prop;  // for string-based find
  std::unordered_map<property_base*, std::vector<property_base*>> m_reverse_edges;  // pointer-based
  std::vector<graph_edge> m_edges;                                               ///< global edges sorted by key, then local ones sorted by key
  mutable std::unordered_map<const property_base*, std::unordered_set<property_base*>> m_upstream; ///< upstream_of() cache
  std::unordered_set<const property_base*> m_unread;                             ///< on-demand outputs no material reads
  std::unordered_set<const property_base*> m_stateful;                           ///< outputs declared stateful()
  std::vector<initial_guess_cache*> m_initial_guesses;
  std::vector<property_base*> m_history_properties;
  using declaration = typename material_interface_type::constant_declaration;
  std::unordered_set<const property_base*> m_constant;
  std::unordered_set<const property_base*> m_once; ///< callbacks run once
  std::vector<property_base*> m_callbacks;          ///< every callback, in topological order
  std::vector<property_base*> m_active;             ///< ... still to run on every update
  std::vector<property_base*> m_retired;            ///< ... constant and done: verified in debug builds
  std::unique_ptr<std::size_t> m_revision{std::make_unique<std::size_t>(0)}; ///< stable address for the materials
  std::size_t m_seen_revision{0};
  /// once-callback -> its material and that material's constant outputs, for verify()
  std::unordered_map<const property_base*, std::pair<const material_interface_type*, std::vector<const declaration*>>> m_checks;
  bool m_verify{NUMSIM_MATERIALS_DEBUG_CHECKS != 0};
  bool m_fold{true};
  bool m_running{false}; ///< an update is in progress
  bool m_evaluated{false}; ///< an update() ran to its end since the last failure
  enum class failure { none, rejected, update, reload };
  failure m_failure{failure::none};
  std::unique_ptr<bool> m_check_reads{std::make_unique<bool>(true)}; ///< stable address for the wrapped callbacks
};

} // namespace numsim::materials

#endif // PROPERTY_ENGINE_H
