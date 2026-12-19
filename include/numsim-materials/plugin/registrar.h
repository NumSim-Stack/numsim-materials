#ifndef NUMSIM_MATERIALS_PLUGIN_REGISTRAR_H
#define NUMSIM_MATERIALS_PLUGIN_REGISTRAR_H

#include "numsim-materials/core/register_type.h"
#include <algorithm>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "numsim-materials/core/object_store.h"

namespace numsim::materials::plugin {

/// What a plugin registers its materials with. The host owns it, runs the plugin's entry point against it,
/// then checks the names and registers them in its own factory.
template <typename Traits> class registrar {
public:
  using factory_type = typename object_store<Traits>::factory_type;

  /// Offer `Material` under `name`.
  template <typename Material> registrar &add(std::string name) {
    if (name.empty())
      throw std::invalid_argument{"a material needs a name"};
    m_entries.emplace_back(std::move(name),
                           [](factory_type &f, std::string const &n) { numsim::materials::register_type_checked<Material>(f, n); });
    return *this;
  }

  /// The first name that is registered twice, in `factory` or by this plugin; empty if none.
  std::string conflict(factory_type const &factory) const {
    for (auto it{m_entries.begin()}; it != m_entries.end(); ++it)
      if (factory.contains(it->first) ||
          std::any_of(m_entries.begin(), it, [&](auto const &e) { return e.first == it->first; }))
        return it->first;
    return {};
  }

  /// Registers every offered name; call only after conflict() returned empty. The factory cannot undo an
  /// insertion, so an exception (out of memory) leaves the names before it registered.
  void commit(factory_type &factory) const {
    for (auto const &[name, add_to] : m_entries)
      add_to(factory, name);
  }

  std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(m_entries.size());
    for (auto const &e : m_entries)
      out.push_back(e.first);
    return out;
  }

  /// Entry-point side: the message of an exception the registration code threw.
  void set_failure(std::string message) { m_failure = std::move(message); }
  std::string const &failure() const noexcept { return m_failure; }

private:
  std::vector<std::pair<std::string, std::function<void(factory_type &, std::string const &)>>> m_entries;
  std::string m_failure;
};

/// The body of the exported registration function: no exception crosses the library boundary, and none
/// escapes the handlers (storing the message can run out of memory too).
template <typename Traits>
int run_registration(void *host_registrar, void (*body)(registrar<Traits> &)) noexcept {
  auto &r{*static_cast<registrar<Traits> *>(host_registrar)};
  try {
    body(r);
    return 0;
  } catch (std::exception const &e) {
    try {
      r.set_failure(e.what());
      return 1;
    } catch (...) {
      return 1;
    }
  } catch (...) {
    try {
      r.set_failure("unknown exception");
    } catch (...) {
    }
  }
  return 1;
}

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_REGISTRAR_H
