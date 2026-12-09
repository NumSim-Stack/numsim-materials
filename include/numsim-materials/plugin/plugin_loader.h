#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H

#include <cstring>
#include <system_error>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "numsim-materials/core/traits.h"
#include "numsim-materials/plugin/dynamic_library.h"
#include "numsim-materials/plugin/plugin_abi.h"
#include "numsim-materials/plugin/plugin_probe.h"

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
    std::vector<std::string> materials;
    detail::dynamic_library library;
  };
  template <typename Traits> friend loaded_plugin detail::load_plugin_impl(std::filesystem::path const &);

  explicit loaded_plugin(std::shared_ptr<state> s) noexcept : m_state{std::move(s)} {}
  std::shared_ptr<state> m_state;
};

namespace detail {

/// The plugins loaded by this binary. Every binary (executable or shared library) that instantiates the
/// loader has its own list.
struct loaded_registry {
  std::mutex mutex;
  std::vector<loaded_plugin> plugins;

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

inline char const *text_of(char const *s) noexcept { return s ? s : "?"; }

/// The entries of the two layout tables that differ, as text; empty if the tables agree.
inline std::string layout_difference(stamp const &theirs, stamp const &ours) {
  if (theirs.layout_count != ours.layout_count || !theirs.layout)
    return "the plugin lists " + std::to_string(theirs.layout_count) + " layout entries, this program " +
           std::to_string(ours.layout_count);
  std::string out;
  for (std::uint64_t i{0}; i < ours.layout_count; ++i) {
    auto const &a{theirs.layout[i]};
    auto const &b{ours.layout[i]};
    if (std::strcmp(text_of(a.name), b.name) != 0)
      out += "entry " + std::to_string(i) + " is '" + text_of(a.name) + "' in the plugin, '" + b.name + "' here; ";
    else if (a.size != b.size || a.align != b.align)
      out += std::string{b.name} + " is " + std::to_string(a.size) + " bytes aligned to " + std::to_string(a.align) +
             " in the plugin, " + std::to_string(b.size) + " bytes aligned to " + std::to_string(b.align) + " here; ";
  }
  if (!out.empty())
    out.resize(out.size() - 2);
  return out;
}

/// Throws abi_mismatch unless the plugin was built exactly like the host. The version comes first: nothing else
/// of a stamp of another version can be read.
inline void check_stamp(stamp const *theirs, stamp const &ours, std::string const &path) {
  auto const mismatch = [&](std::string const &what) { return error{error_kind::abi_mismatch, path, what}; };
  if (!theirs)
    throw error{error_kind::not_a_plugin, path, "its stamp function returned null"};
  std::uint32_t their_version{};
  std::memcpy(&their_version, reinterpret_cast<char const *>(theirs) + sizeof(std::uint32_t), sizeof their_version);
  if (their_version != ours.abi_version)
    throw mismatch("built for plugin ABI version " + std::to_string(their_version) + ", this program loads version " +
                   std::to_string(ours.abi_version));
  if (theirs->struct_size != ours.struct_size)
    throw mismatch("its stamp has another size");
  if (theirs->interface_version != ours.interface_version)
    throw mismatch("built for plugin interface version " + std::to_string(theirs->interface_version) +
                   ", this program has version " + std::to_string(ours.interface_version) +
                   " (the material interface or the property classes differ)");
  if (std::strcmp(text_of(theirs->build), ours.build) != 0)
    throw mismatch(std::string{"built with '"} + text_of(theirs->build) + "', this program with '" + ours.build + "'");
  if (std::strcmp(text_of(theirs->versions), ours.versions) != 0)
    throw mismatch(std::string{"built against ("} + text_of(theirs->versions) + "), this program against (" +
                   ours.versions + ")");
  if (std::strcmp(text_of(theirs->traits), ours.traits) != 0)
    throw mismatch(std::string{"built for the traits policy '"} + text_of(theirs->traits) +
                   "', this program uses '" + ours.traits + "'");
  if (auto const difference{layout_difference(*theirs, ours)}; !difference.empty())
    throw mismatch("a type that crosses the boundary has another layout: " + difference);
}

} // namespace detail

namespace detail {

template <typename Traits> loaded_plugin load_plugin_impl(std::filesystem::path const &file) {
  using factory_type = typename object_store<Traits>::factory_type;
  std::error_code ec;
  auto const canonical{std::filesystem::canonical(file, ec)};
  if (ec)
    throw error{ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory
                    ? error_kind::file_not_found
                    : error_kind::load_failed,
                display(file), ec == std::errc::no_such_file_or_directory ? "file not found" : ec.message()};
  auto const text{display(canonical)};

  auto &registry{loaded_registry::instance()};
  std::lock_guard lock{registry.mutex};
  stamp_storage<Traits> const ours_storage;
  stamp const &ours{ours_storage.value};

  for (auto const &known : registry.plugins)
    if (std::error_code same_ec; std::filesystem::equivalent(known.m_state->path, canonical, same_ec)) {
      if (known.m_state->traits != ours.traits)
        throw error{error_kind::abi_mismatch, text,
                    "already loaded for the traits policy '" + known.m_state->traits + "'"};
      return known;
    }

  auto library{[&] {
    try {
      return dynamic_library::open(canonical);
    } catch (std::exception const &e) {
      throw error{error_kind::load_failed, text, e.what()};
    }
  }()};

  using stamp_fn = stamp const *() noexcept;
  using probe_fn = int(void *) noexcept;
  using register_fn = int(void *) noexcept;
  auto *const stamp_of{entry_point<stamp_fn>(library, stamp_symbol)};
  auto *const register_in{entry_point<register_fn>(library, register_symbol)};
  if (!stamp_of || !register_in)
    throw error{error_kind::not_a_plugin, text,
                std::string{"exports no '"} + (stamp_of ? register_symbol : stamp_symbol) +
                    "'; build it with NUMSIM_MATERIALS_PLUGIN"};
  check_stamp(stamp_of(), ours, text);

  auto *const probe_in{entry_point<probe_fn>(library, probe_symbol)};
  if (!probe_in)
    throw error{error_kind::not_a_plugin, text,
                std::string{"exports no '"} + probe_symbol + "'; build it with NUMSIM_MATERIALS_PLUGIN"};
  {
    probe_data<Traits> probe;
    if (probe_in(&probe) != 0)
      throw error{error_kind::abi_mismatch, text, "its type probe could not run"};
    if (auto const failure{check_probe(probe)}; !failure.empty())
      throw error{error_kind::abi_mismatch, text,
                  "this plugin and this program do not share type information (" + failure +
                      "); build both with the numsim-materials CMake targets, see docs/plugins.md"};
  }

  registrar<Traits> offered;
  if (register_in(&offered) != 0)
    throw error{error_kind::registration_failed, text,
                "registration failed: " + (offered.failure().empty() ? std::string{"no message"} : offered.failure())};
  auto &factory{factory_type::instance()};
  if (auto const taken{offered.conflict(factory)}; !taken.empty())
    throw error{error_kind::name_conflict, text,
                "material '" + taken + "' is already registered (built in, or by another plugin)"};

  // Everything that can fail but the registration itself comes first; the list has room for the record.
  registry.plugins.reserve(registry.plugins.size() + 1);
  loaded_plugin loaded{std::make_shared<loaded_plugin::state>(
      loaded_plugin::state{canonical, ours.traits, offered.names(), std::move(library)})};
  try {
    offered.commit(factory);
  } catch (std::exception const &e) {
    throw error{error_kind::registration_failed, text,
                std::string{"adding its materials failed, some may be registered: "} + e.what()};
  }
  registry.plugins.push_back(loaded);
  return loaded;
}

} // namespace detail

/// Loads the plugin `file` and registers its materials in the process-wide factory of `Traits`, the one
/// create_from_json() reads.
///
/// The steps: the file exists, the system loads it, it exports the plugin entry points, its stamp equals the
/// host's (library and interface versions, compiler, standard library, sanitizer, traits policy, layout of the
/// types that cross), a probe shows that casts, exceptions, std::any and type indices work between the two
/// (see docs/plugins.md), its registration code runs, no name is taken. A name conflict leaves the factory
/// unchanged. A file that is loaded already (the same file under another path or a hard link) returns the first
/// record and registers nothing; a copy of the file is another file and its names conflict.
///
/// The system runs the static initialisers of the library when it maps it, before the stamp can be checked.
///
/// Not thread-safe against the factory: load every plugin before several threads use the factory. Not for use
/// from a static initialiser.
///
/// Throws plugin::error, for every failure.
template <typename Traits> loaded_plugin load_plugin(std::filesystem::path const &file) {
  try {
    return detail::load_plugin_impl<Traits>(file);
  } catch (error const &) {
    throw;
  } catch (std::exception const &e) {
    throw error{error_kind::load_failed, detail::display(file), std::string{"failed: "} + e.what()};
  }
}

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_LOADER_H
