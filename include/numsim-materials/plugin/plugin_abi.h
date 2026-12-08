#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_ABI_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_ABI_H

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <vector>

#include "numsim-materials/core/object_store.h"

// What host and plugin share. A plugin never touches the host's factory singleton: the host hands it a
// registrar, and the host registers what the registrar collected. Nothing here depends on symbols being
// merged between the two binaries, so it works with hidden visibility and on Windows.

#if defined(_WIN32)
#define NUMSIM_MATERIALS_PLUGIN_EXPORT __declspec(dllexport)
#else
#define NUMSIM_MATERIALS_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#define NUMSIM_MATERIALS_STRINGIZE_IMPL(x) #x
#define NUMSIM_MATERIALS_STRINGIZE(x) NUMSIM_MATERIALS_STRINGIZE_IMPL(x)

#if defined(__clang__)
#define NUMSIM_MATERIALS_BUILD_COMPILER "clang-" NUMSIM_MATERIALS_STRINGIZE(__clang_major__)
#elif defined(__GNUC__)
#define NUMSIM_MATERIALS_BUILD_COMPILER "gcc-" NUMSIM_MATERIALS_STRINGIZE(__GNUC__)
#elif defined(_MSC_VER)
#define NUMSIM_MATERIALS_BUILD_COMPILER "msvc-" NUMSIM_MATERIALS_STRINGIZE(_MSC_VER)
#else
#define NUMSIM_MATERIALS_BUILD_COMPILER "unknown-compiler"
#endif

#if defined(_LIBCPP_VERSION)
#define NUMSIM_MATERIALS_BUILD_STDLIB " libc++-" NUMSIM_MATERIALS_STRINGIZE(_LIBCPP_VERSION)
#elif defined(_GLIBCXX_USE_CXX11_ABI)
#define NUMSIM_MATERIALS_BUILD_STDLIB " libstdc++-abi" NUMSIM_MATERIALS_STRINGIZE(_GLIBCXX_USE_CXX11_ABI)
#elif defined(_MSVC_STL_VERSION)
#define NUMSIM_MATERIALS_BUILD_STDLIB " msvc-stl-" NUMSIM_MATERIALS_STRINGIZE(_MSVC_STL_VERSION)
#else
#define NUMSIM_MATERIALS_BUILD_STDLIB " unknown-stdlib"
#endif

#if defined(__has_feature)
#define NUMSIM_MATERIALS_HAS_FEATURE(x) __has_feature(x)
#else
#define NUMSIM_MATERIALS_HAS_FEATURE(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || NUMSIM_MATERIALS_HAS_FEATURE(address_sanitizer)
#define NUMSIM_MATERIALS_BUILD_SANITIZER " asan"
#elif defined(__SANITIZE_THREAD__) || NUMSIM_MATERIALS_HAS_FEATURE(thread_sanitizer)
#define NUMSIM_MATERIALS_BUILD_SANITIZER " tsan"
#else
#define NUMSIM_MATERIALS_BUILD_SANITIZER ""
#endif

#if defined(_GLIBCXX_DEBUG) || defined(_GLIBCXX_ASSERTIONS) || defined(_DEBUG) || defined(_LIBCPP_HARDENING_MODE)
#define NUMSIM_MATERIALS_BUILD_STDLIB_CHECKS " stdlib-checks"
#else
#define NUMSIM_MATERIALS_BUILD_STDLIB_CHECKS ""
#endif

namespace numsim::materials::plugin {

/// Raised whenever a plugin cannot be loaded; kind() says which step failed.
enum class error_kind {
  file_not_found,      ///< no such file
  load_failed,         ///< the operating system refused to load it
  not_a_plugin,        ///< it loaded, but exports no plugin entry point
  abi_mismatch,        ///< built for another library version, compiler, runtime or traits policy
  name_conflict,       ///< a material name is already registered
  registration_failed  ///< the plugin's own registration code threw
};

class error : public std::runtime_error {
public:
  error(error_kind kind, std::string path, std::string const &message)
      : std::runtime_error{"plugin '" + path + "': " + message}, m_kind{kind}, m_path{std::move(path)} {}
  error_kind kind() const noexcept { return m_kind; }
  std::string const &path() const noexcept { return m_path; }

private:
  error_kind m_kind;
  std::string m_path;
};

/// Bumped whenever the stamp, the registrar or the entry points change incompatibly.
inline constexpr std::uint32_t abi_version = 1;

inline constexpr char stamp_symbol[] = "numsim_materials_plugin_stamp";
inline constexpr char register_symbol[] = "numsim_materials_plugin_register";

/// Plain data a plugin exports. The host reads struct_size and abi_version first and trusts the rest only
/// when both agree.
struct stamp {
  std::uint32_t struct_size;
  std::uint32_t abi_version;
  char const *build;            ///< compiler, standard library, sanitizer, read checks
  char const *traits;           ///< name of the Traits type
  std::uint64_t interface_size; ///< sizeof(material_interface<Traits>)
  std::uint64_t factory_size;   ///< sizeof of the host's factory type
};

template <typename Traits> stamp make_stamp() noexcept {
  using store = object_store<Traits>;
  return {static_cast<std::uint32_t>(sizeof(stamp)),
          abi_version,
          NUMSIM_MATERIALS_BUILD_COMPILER NUMSIM_MATERIALS_BUILD_STDLIB NUMSIM_MATERIALS_BUILD_SANITIZER
              NUMSIM_MATERIALS_BUILD_STDLIB_CHECKS " checks=" NUMSIM_MATERIALS_STRINGIZE(NUMSIM_MATERIALS_DEBUG_CHECKS),
          typeid(Traits).name(),
          sizeof(typename store::material_interface_type),
          sizeof(typename store::factory_type)};
}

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
                           [](factory_type &f, std::string const &n) { f.template register_type<Material>(n); });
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

  /// Registers every offered name; call only after conflict() returned empty.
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

/// The body of the exported registration function: no exception crosses the library boundary.
template <typename Traits>
int run_registration(void *host_registrar, void (*body)(registrar<Traits> &)) noexcept {
  auto &r{*static_cast<registrar<Traits> *>(host_registrar)};
  try {
    body(r);
    return 0;
  } catch (std::exception const &e) {
    r.set_failure(e.what());
  } catch (...) {
    r.set_failure("unknown exception");
  }
  return 1;
}

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_ABI_H
