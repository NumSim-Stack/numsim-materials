#ifndef NUMSIM_MATERIALS_PLUGIN_PLUGIN_ABI_H
#define NUMSIM_MATERIALS_PLUGIN_PLUGIN_ABI_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

#include "numsim-materials/core/errors.h"
#include "numsim-materials/core/history_property.h"
#include "numsim-materials/core/object_store.h"
#include "numsim-materials/plugin/plugin_probe.h"
#include "numsim-materials/plugin/registrar.h"

#define NUMSIM_MATERIALS_STRINGIZE_IMPL(x) #x
#define NUMSIM_MATERIALS_STRINGIZE(x) NUMSIM_MATERIALS_STRINGIZE_IMPL(x)

#if __has_include("numsim-materials/version.h")
#include "numsim-materials/version.h"
#endif
#ifndef NUMSIM_MATERIALS_VERSION
#define NUMSIM_MATERIALS_VERSION "unknown"
#define NUMSIM_MATERIALS_CORE_VERSION "unknown"
#endif
// tmech's version is read from the headers this file was compiled against, not from what CMake saw at install time.
#if defined(TMECH_VERSION_MAJOR) && defined(TMECH_VERSION_MINOR) && defined(TMECH_VERSION_PATCH)
#define NUMSIM_MATERIALS_TMECH_VERSION                                                                                 \
  NUMSIM_MATERIALS_STRINGIZE(TMECH_VERSION_MAJOR) "." NUMSIM_MATERIALS_STRINGIZE(TMECH_VERSION_MINOR)                  \
  "." NUMSIM_MATERIALS_STRINGIZE(TMECH_VERSION_PATCH)
#else
#define NUMSIM_MATERIALS_TMECH_VERSION "unknown"
#endif

// What a plugin exports for its host to check. Nothing here depends on symbols being merged between the two
// binaries, so it works with hidden visibility and on Windows.

#if defined(_WIN32)
#define NUMSIM_MATERIALS_PLUGIN_EXPORT __declspec(dllexport)
#else
#define NUMSIM_MATERIALS_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

// Compiler. MSVC 19.0x to 19.4x (Visual Studio 2015 to 2022) share one binary interface, the v14x toolsets.
#if defined(__clang__)
#define NUMSIM_MATERIALS_BUILD_COMPILER "clang-" NUMSIM_MATERIALS_STRINGIZE(__clang_major__)
#elif defined(__GNUC__)
#define NUMSIM_MATERIALS_BUILD_COMPILER "gcc-" NUMSIM_MATERIALS_STRINGIZE(__GNUC__)
#elif defined(_MSC_VER) && _MSC_VER >= 1900 && _MSC_VER < 2000
#define NUMSIM_MATERIALS_BUILD_COMPILER "msvc-v14x"
#elif defined(_MSC_VER)
#define NUMSIM_MATERIALS_BUILD_COMPILER "msvc-" NUMSIM_MATERIALS_STRINGIZE(_MSC_VER)
#else
#define NUMSIM_MATERIALS_BUILD_COMPILER "unknown-compiler"
#endif

// Standard library, and the settings of it that change a class layout.
#if defined(_LIBCPP_VERSION)
#ifdef _LIBCPP_ABI_VERSION
#define NUMSIM_MATERIALS_BUILD_STDLIB " libc++-abi" NUMSIM_MATERIALS_STRINGIZE(_LIBCPP_ABI_VERSION)
#else
#define NUMSIM_MATERIALS_BUILD_STDLIB " libc++"
#endif
#elif defined(_GLIBCXX_USE_CXX11_ABI)
#ifdef _GLIBCXX_DEBUG
#define NUMSIM_MATERIALS_BUILD_STDLIB_DEBUG " glibcxx-debug"
#else
#define NUMSIM_MATERIALS_BUILD_STDLIB_DEBUG ""
#endif
#define NUMSIM_MATERIALS_BUILD_STDLIB \
  " libstdc++-abi" NUMSIM_MATERIALS_STRINGIZE(_GLIBCXX_USE_CXX11_ABI) NUMSIM_MATERIALS_BUILD_STDLIB_DEBUG
#elif defined(_MSVC_STL_VERSION)
#ifdef _DLL
#define NUMSIM_MATERIALS_BUILD_CRT "dll"
#else
#define NUMSIM_MATERIALS_BUILD_CRT "static"
#endif
#ifdef _DEBUG
#define NUMSIM_MATERIALS_BUILD_CRT_DEBUG " debug-crt"
#else
#define NUMSIM_MATERIALS_BUILD_CRT_DEBUG ""
#endif
#define NUMSIM_MATERIALS_BUILD_STDLIB                                                                                  \
  " msvc-stl crt-" NUMSIM_MATERIALS_BUILD_CRT NUMSIM_MATERIALS_BUILD_CRT_DEBUG                                           \
  " iterator-debug-" NUMSIM_MATERIALS_STRINGIZE(_ITERATOR_DEBUG_LEVEL)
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
#elif NUMSIM_MATERIALS_HAS_FEATURE(memory_sanitizer)
#define NUMSIM_MATERIALS_BUILD_SANITIZER " msan"
#else
#define NUMSIM_MATERIALS_BUILD_SANITIZER ""
#endif

// Clang casts to a final class by comparing vtable addresses: it must not assume them unique (see docs/plugins.md).
#if defined(NUMSIM_MATERIALS_NO_UNIQUE_VTABLES)
#define NUMSIM_MATERIALS_BUILD_VTABLES ""
#elif defined(__clang__)
#define NUMSIM_MATERIALS_BUILD_VTABLES " unique-vtables-assumed"
#else
#define NUMSIM_MATERIALS_BUILD_VTABLES ""
#endif

namespace numsim::materials::plugin {

/// Raised whenever a plugin cannot be loaded; the class derived from it says which step failed.
class NUMSIM_MATERIALS_EXCEPTION_API error : public std::runtime_error {
public:
  error(std::string path, std::string const &message)
      : std::runtime_error{"plugin '" + path + "': " + message}, m_path{std::move(path)} {}
  std::string const &path() const noexcept { return m_path; }

private:
  std::string m_path;
};

/// No such file.
class NUMSIM_MATERIALS_EXCEPTION_API file_not_found_error : public error {
public:
  using error::error;
};

/// The operating system refused to load it, or the file changed after it was mapped.
class NUMSIM_MATERIALS_EXCEPTION_API load_error : public error {
public:
  using error::error;
};

/// It loaded, but exports no plugin entry point.
class NUMSIM_MATERIALS_EXCEPTION_API not_a_plugin_error : public error {
public:
  using error::error;
};

/// Built for another library version, compiler, runtime, layout or traits policy, or the probe failed.
class NUMSIM_MATERIALS_EXCEPTION_API abi_mismatch_error : public error {
public:
  using error::error;
};

/// A material name is already registered.
class NUMSIM_MATERIALS_EXCEPTION_API name_conflict_error : public error {
public:
  using error::error;
};

/// The plugin's own registration code threw, or adding its materials failed.
class NUMSIM_MATERIALS_EXCEPTION_API registration_error : public error {
public:
  using error::error;
};

/// Bumped whenever the stamp, the registrar, the probe_data or the entry points change incompatibly. The
/// static_assert on the stamp's layout below is the reminder; a change of the members of registrar or probe_data
/// (the layout table lists their sizes, which catches most) or of an entry point's meaning has to be remembered.
inline constexpr std::uint32_t abi_version = 1;

/// Bumped by hand whenever anything a plugin and its host share (material_interface, material_base, the property
/// classes) changes in a way the layout table cannot see, such as a new virtual function; it tells two commits of
/// one library version apart.
inline constexpr std::uint32_t interface_version = 1;

inline constexpr char stamp_symbol[] = "numsim_materials_plugin_stamp";
inline constexpr char register_symbol[] = "numsim_materials_plugin_register";

/// One type whose size and alignment host and plugin must agree on.
struct layout_entry {
  char const *name;
  std::uint64_t size;
  std::uint64_t align;
};

/// Plain data a plugin exports. The host reads abi_version first, then struct_size, and trusts the rest only
/// when both agree.
struct stamp {
  std::uint32_t struct_size;
  std::uint32_t abi_version;
  std::uint32_t interface_version;
  std::uint32_t reserved;       ///< zero
  char const *build;             ///< compiler, standard library, sanitizer, read checks
  char const *traits;            ///< name of the Traits type
  char const *versions;          ///< numsim-materials, numsim-core and tmech versions
  layout_entry const *layout;    ///< the types that cross the boundary
  std::uint64_t layout_count;
};

// Changing the stamp needs a new abi_version; this fails on the platforms with 64-bit pointers, which all share this layout.
static_assert(sizeof(void *) != 8 ||
                  (sizeof(layout_entry) == 24 && sizeof(stamp) == 56 && offsetof(stamp, abi_version) == 4 &&
                   offsetof(stamp, interface_version) == 8 && offsetof(stamp, build) == 16 &&
                   offsetof(stamp, traits) == 24 && offsetof(stamp, versions) == 32 &&
                   offsetof(stamp, layout) == 40 && offsetof(stamp, layout_count) == 48),
              "the plugin stamp changed: bump plugin::abi_version and update this check");

template <typename T> constexpr layout_entry entry_of(char const *name) noexcept {
  return {name, sizeof(T), alignof(T)};
}

/// The types the host and a plugin pass across: tmech tensors (their alignment follows the SIMD width the
/// translation unit was built for), the material interface, the properties, the handlers, the registry, the
/// registrar and the probe.
inline constexpr std::size_t layout_entry_count{17};

template <typename Traits> constexpr auto layout_of() noexcept {
  using store = object_store<Traits>;
  using value_type = typename Traits::value_type;
  constexpr std::size_t dim{Traits::Dim};
  using t1 = tmech::tensor<value_type, dim, 1>;
  using t2 = tmech::tensor<value_type, dim, 2>;
  using t3 = tmech::tensor<value_type, dim, 3>;
  using t4 = tmech::tensor<value_type, dim, 4>;
  return std::array<layout_entry, layout_entry_count>{
      entry_of<value_type>("value_type"),
      entry_of<t1>("tensor rank 1"),
      entry_of<t2>("tensor rank 2"),
      entry_of<t3>("tensor rank 3"),
      entry_of<t4>("tensor rank 4"),
      entry_of<property<t2>>("property<tensor rank 2>"),
      entry_of<history_property<t2>>("history_property<tensor rank 2>"),
      entry_of<typename store::material_interface_type>("material_interface"),
      entry_of<typename Traits::PropertyHandler>("PropertyHandler"),
      entry_of<typename Traits::ParameterHandler>("ParameterHandler"),
      entry_of<typename Traits::MaterialHandler>("MaterialHandler"),
      entry_of<typename Traits::InputParameterController>("InputParameterController"),
      entry_of<typename store::factory_type>("factory"),
      entry_of<std::string>("std::string"),
      entry_of<std::function<void()>>("std::function"),
      entry_of<registrar<Traits>>("registrar"),
      entry_of<probe_data<Traits>>("probe_data")};
}

/// A stamp with the table it points to. Keep it in an object of your own (a plugin: a static local of its
/// non-inline entry point): a static inside an inline function would be merged between binaries by some
/// loaders (GCC's unique symbols), and a plugin built for another SIMD width would read the host's table.
template <typename Traits> struct stamp_storage {
  std::array<layout_entry, layout_entry_count> table{layout_of<Traits>()};
  stamp value{make_stamp_of(table)};

  stamp_storage() = default;
  stamp_storage(stamp_storage const &) = delete;
  stamp_storage &operator=(stamp_storage const &) = delete;

private:
  static stamp make_stamp_of(std::array<layout_entry, layout_entry_count> const &layout) noexcept {
    return {static_cast<std::uint32_t>(sizeof(stamp)),
            abi_version,
            interface_version,
            0,
            NUMSIM_MATERIALS_BUILD_COMPILER NUMSIM_MATERIALS_BUILD_STDLIB NUMSIM_MATERIALS_BUILD_SANITIZER
                NUMSIM_MATERIALS_BUILD_VTABLES " checks=" NUMSIM_MATERIALS_STRINGIZE(NUMSIM_MATERIALS_DEBUG_CHECKS),
            typeid(Traits).name(),
            "numsim-materials " NUMSIM_MATERIALS_VERSION ", numsim-core " NUMSIM_MATERIALS_CORE_VERSION
            ", tmech " NUMSIM_MATERIALS_TMECH_VERSION,
            layout.data(),
            layout.size()};
  }
};

} // namespace numsim::materials::plugin

#endif // NUMSIM_MATERIALS_PLUGIN_PLUGIN_ABI_H
