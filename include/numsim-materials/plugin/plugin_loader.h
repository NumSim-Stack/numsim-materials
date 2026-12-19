#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "numsim-materials/core/traits.h"
#include "numsim-materials/plugin/dynamic_library.h"
#include "numsim-materials/plugin/plugin_abi.h"
#include "numsim-materials/plugin/plugin_probe.h"
#include "numsim-materials/plugin/registrar.h"
#include "numsim-materials/plugin/stamp_check.h"

namespace numsim::materials::plugin {

class loaded_plugin;
template <typename Traits = material_policy_default> loaded_plugin load_plugin(std::filesystem::path const &);
namespace detail {
template <typename Traits> loaded_plugin load_plugin_impl(std::filesystem::path const &);
}

/// A plugin that is loaded and has registered its materials. Copies share one record; destroying a copy
/// does not unload anything: a plugin stays mapped until the process ends, because the materials it made
/// run its code.
class loaded_plugin {
public:
  std::filesystem::path const &path() const noexcept { return m_state->path; }
  /// The material names the plugin registered.
  std::vector<std::string> const &materials() const noexcept { return m_state->materials; }

private:
  struct state {
    std::filesystem::path path;
    std::string traits;
    detail::file_key key;
    std::vector<std::string> materials;
    detail::dynamic_library library;
  };
  template <typename Traits> friend loaded_plugin detail::load_plugin_impl(std::filesystem::path const &);

  explicit loaded_plugin(std::shared_ptr<state> s) noexcept : m_state{std::move(s)} {}
  std::shared_ptr<state> m_state;
};

namespace detail {

/// A file this binary mapped: where, and what it looked like then.
struct mapped_file {
  std::filesystem::path path;
  file_key key;
};

/// The plugins loaded by this binary, and every file it mapped, loaded or refused. Every binary (executable or
/// shared library) that instantiates the loader may share these lists with the others, as the platform's loader
/// merges the statics of inline functions or not: load every plugin from one binary.
struct loaded_registry {
  std::mutex mutex;
  std::vector<loaded_plugin> plugins;
  std::vector<mapped_file> mapped;

  static loaded_registry &instance() {
    static loaded_registry registry;
    return registry;
  }
};

/// A path as UTF-8 text for messages; never throws.
inline std::string display(std::filesystem::path const &p) noexcept {
  try {
    auto const text{p.u8string()};
    return {text.begin(), text.end()};
  } catch (...) {
    return "<path not representable as text>";
  }
}

template <typename T> T *entry_point(dynamic_library const &lib, char const *name) noexcept {
  return reinterpret_cast<T *>(lib.symbol(name));
}

/// Runs `fn`; whatever it throws that is no plugin::error becomes a load_error.
template <typename Fn> auto as_plugin_error(std::filesystem::path const &file, Fn &&fn) {
  try {
    return fn();
  } catch (error const &) {
    throw;
  } catch (std::exception const &e) {
    throw load_error{display(file), std::string{"failed: "} + e.what()};
  }
}

/// Where a taken name comes from, for the message.
template <typename Factory> std::string owner_of(std::string const &name, loaded_registry const &registry,
                                                  Factory const &factory) {
  if (!factory.contains(name))
    return "the plugin offers it twice";
  for (auto const &known : registry.plugins)
    for (auto const &m : known.materials())
      if (m == name)
        return "registered by the plugin '" + display(known.path()) + "'";
  return "registered in the program (built in)";
}

template <typename Traits> loaded_plugin load_plugin_impl(std::filesystem::path const &file) {
  using factory_type = typename object_store<Traits>::factory_type;
  std::error_code ec;
  auto const canonical{std::filesystem::canonical(file, ec)};
  if (ec) {
    if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory)
      throw file_not_found_error{display(file), "file not found"};
    throw load_error{display(file), ec.message()};
  }
  auto const text{display(canonical)};

  auto &registry{loaded_registry::instance()};
  std::lock_guard lock{registry.mutex};
  stamp_storage<Traits> const ours_storage;
  stamp const &ours{ours_storage.value};

  // A mapped file is never unloaded, and the system hands out the mapped image for a path or a file it knows: a
  // file rebuilt in place would silently run its old code.
  auto const now{file_key::of(canonical)};
  for (auto const &m : registry.mapped)
    if ((m.path == canonical || m.key.same_file(now)) && m.key != now)
      throw load_error{text, "the file changed after this program mapped it, and a mapped library is never "
                             "unloaded: restart the program, or load the new build from another path"};

  for (auto const &known : registry.plugins)
    if (known.m_state->key.same_file(now)) {
      if (known.m_state->traits != ours.traits)
        throw abi_mismatch_error{text, "already loaded for the traits policy '" + known.m_state->traits + "'"};
      return known;
    }

  registry.mapped.reserve(registry.mapped.size() + 1);
  auto library{[&] {
    try {
      return dynamic_library::open(canonical);
    } catch (std::exception const &e) {
      throw load_error{text, e.what()};
    }
  }()};

  if (std::none_of(registry.mapped.begin(), registry.mapped.end(), [&](auto const &m) { return m.path == canonical; }))
    registry.mapped.push_back({canonical, now});

  using stamp_fn = stamp const *() noexcept;
  using probe_fn = int(void *) noexcept;
  using register_fn = int(void *) noexcept;
  auto *const stamp_of{entry_point<stamp_fn>(library, stamp_symbol)};
  auto *const register_in{entry_point<register_fn>(library, register_symbol)};
  if (!stamp_of || !register_in)
    throw not_a_plugin_error{text, std::string{"exports no '"} + (stamp_of ? register_symbol : stamp_symbol) +
                                       "'; build it with NUMSIM_MATERIALS_PLUGIN"};
  check_stamp(stamp_of(), ours, text);

  auto *const probe_in{entry_point<probe_fn>(library, probe_symbol)};
  if (!probe_in)
    throw not_a_plugin_error{text, std::string{"exports no '"} + probe_symbol +
                                       "'; build it with NUMSIM_MATERIALS_PLUGIN"};
  {
    probe_data<Traits> probe;
    if (probe_in(&probe) != 0)
      throw abi_mismatch_error{text, "its type probe could not run"};
    if (auto const failure{check_probe(probe)}; !failure.empty())
      throw abi_mismatch_error{text, "this plugin and this program do not share type information (" + failure +
                                         "); build both with the numsim-materials CMake targets, see docs/plugins.md"};
  }

  registrar<Traits> offered;
  if (register_in(&offered) != 0)
    throw registration_error{text, "registration failed: " +
                                       (offered.failure().empty() ? std::string{"no message"} : offered.failure())};
  auto &factory{factory_type::instance()};
  if (auto const taken{offered.conflict(factory)}; !taken.empty())
    throw name_conflict_error{text, "material '" + taken + "' is already registered: " +
                                        owner_of(taken, registry, factory)};

  // Everything that can fail but the registration itself comes first; the list has room for the record.
  registry.plugins.reserve(registry.plugins.size() + 1);
  loaded_plugin loaded{std::make_shared<loaded_plugin::state>(
      loaded_plugin::state{canonical, ours.traits, now, offered.names(), std::move(library)})};
  try {
    offered.commit(factory);
  } catch (std::exception const &e) {
    throw registration_error{text, std::string{"adding its materials failed, some may be registered: "} +
                                       e.what()};
  }
  registry.plugins.push_back(loaded);
  return loaded;
}

} // namespace detail

/// Loads the plugin `file`, checks its stamp and probe and registers its materials in the factory of `Traits`; a
/// file loaded already returns its first record. Throws a plugin::error for every failure. Not thread-safe against
/// the factory, nor for use from a static initialiser or a plugin's registration code (docs/plugins.md).
template <typename Traits> loaded_plugin load_plugin(std::filesystem::path const &file) {
  return detail::as_plugin_error(file, [&] { return detail::load_plugin_impl<Traits>(file); });
}

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H
