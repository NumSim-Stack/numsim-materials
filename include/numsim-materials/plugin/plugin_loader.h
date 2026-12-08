#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H

#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "numsim-materials/core/traits.h"
#include "numsim-materials/plugin/dynamic_library.h"
#include "numsim-materials/plugin/plugin_abi.h"

namespace numsim::materials::plugin {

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
    std::vector<std::string> materials;
    detail::dynamic_library library;
  };
  template <typename Traits>
  friend loaded_plugin load_plugin(typename object_store<Traits>::factory_type &, std::filesystem::path const &);

  explicit loaded_plugin(std::shared_ptr<state> s) noexcept : m_state{std::move(s)} {}
  std::shared_ptr<state> m_state;
};

namespace detail {

/// What has been loaded in this process, by canonical path.
struct loaded_registry {
  std::mutex mutex;
  std::map<std::filesystem::path, loaded_plugin> plugins;

  static loaded_registry &instance() {
    static loaded_registry registry;
    return registry;
  }
};

template <typename T> T *entry_point(dynamic_library const &lib, char const *name) noexcept {
  return reinterpret_cast<T *>(lib.symbol(name));
}

inline char const *text_of(char const *s) noexcept { return s ? s : "?"; }

inline std::string describe(stamp const &s) {
  return std::string{"build '"} + text_of(s.build) + "', traits '" + text_of(s.traits) + "'";
}

/// Throws abi_mismatch unless the plugin was built exactly like the host.
inline void check_stamp(stamp const *theirs, stamp const &ours, std::string const &path) {
  const auto mismatch = [&](std::string const &what) {
    return error{error_kind::abi_mismatch, path, what};
  };
  if (!theirs)
    throw error{error_kind::not_a_plugin, path, "its stamp function returned null"};
  // the first two members are the same in every ABI version
  std::uint32_t their_version{};
  std::memcpy(&their_version, reinterpret_cast<char const *>(theirs) + sizeof(std::uint32_t), sizeof their_version);
  if (their_version != ours.abi_version)
    throw mismatch("built for plugin ABI version " + std::to_string(their_version) + ", this program loads version " +
                   std::to_string(ours.abi_version));
  if (theirs->struct_size != ours.struct_size)
    throw mismatch("its stamp has another size");
  if (std::strcmp(text_of(theirs->build), ours.build) != 0)
    throw mismatch(std::string{"built with '"} + text_of(theirs->build) + "', this program with '" + ours.build + "'");
  if (std::strcmp(text_of(theirs->traits), ours.traits) != 0)
    throw mismatch(std::string{"built for the traits policy '"} + text_of(theirs->traits) +
                   "', this program uses '" + ours.traits + "'");
  if (theirs->interface_size != ours.interface_size || theirs->factory_size != ours.factory_size)
    throw mismatch("the material interface or factory have another layout: " + describe(*theirs) +
                   " against " + describe(ours));
}

} // namespace detail

/// Loads the plugin `file` and registers its materials in `factory`.
///
/// The check order: file exists, the system loads it, it exports the plugin entry points, its stamp equals
/// the host's (library ABI version, compiler, standard library, sanitizer, traits policy), its registration
/// code runs, none of its names is taken. A name conflict leaves `factory` unchanged. Loading a plugin that is
/// loaded already returns the first record and registers nothing. Not for use from a static initialiser.
///
/// Throws plugin::error.
template <typename Traits>
loaded_plugin load_plugin(typename object_store<Traits>::factory_type &factory, std::filesystem::path const &file) {
  std::error_code ec;
  auto const canonical{std::filesystem::canonical(file, ec)};
  if (ec)
    throw error{error_kind::file_not_found, file.string(), "file not found"};
  auto const text{canonical.string()};

  auto &registry{detail::loaded_registry::instance()};
  std::lock_guard lock{registry.mutex};
  stamp const ours{make_stamp<Traits>()};

  if (auto const it{registry.plugins.find(canonical)}; it != registry.plugins.end()) {
    if (it->second.m_state->traits != ours.traits)
      throw error{error_kind::abi_mismatch, text,
                  std::string{"already loaded for the traits policy '"} + it->second.m_state->traits + "'"};
    return it->second;
  }

  auto library{[&] {
    try {
      return detail::dynamic_library::open(canonical);
    } catch (std::exception const &e) {
      throw error{error_kind::load_failed, text, e.what()};
    }
  }()};

  using stamp_fn = stamp const *() noexcept;
  using register_fn = int(void *) noexcept;
  auto *const stamp_of{detail::entry_point<stamp_fn>(library, stamp_symbol)};
  auto *const register_in{detail::entry_point<register_fn>(library, register_symbol)};
  if (!stamp_of || !register_in)
    throw error{error_kind::not_a_plugin, text,
                std::string{"exports no '"} + (stamp_of ? register_symbol : stamp_symbol) +
                    "'; build it with NUMSIM_MATERIALS_PLUGIN"};
  detail::check_stamp(stamp_of(), ours, text);

  registrar<Traits> offered;
  if (register_in(&offered) != 0)
    throw error{error_kind::registration_failed, text, "registration failed: " + offered.failure()};
  if (auto const taken{offered.conflict(factory)}; !taken.empty())
    throw error{error_kind::name_conflict, text,
                "material '" + taken + "' is already registered (built in, or by another plugin)"};
  offered.commit(factory);

  loaded_plugin loaded{std::make_shared<loaded_plugin::state>(
      loaded_plugin::state{canonical, ours.traits, offered.names(), std::move(library)})};
  registry.plugins.emplace(canonical, loaded);
  return loaded;
}

/// Loads `file` into the process-wide factory of `Traits`, the one create_from_json() reads.
template <typename Traits = material_policy_default>
loaded_plugin load_plugin(std::filesystem::path const &file) {
  return load_plugin<Traits>(object_store<Traits>::factory_type::instance(), file);
}

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H
