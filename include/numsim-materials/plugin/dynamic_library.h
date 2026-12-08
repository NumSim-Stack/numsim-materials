#ifndef NUMSIM_MATERIALS_PLUGIN_DYNAMIC_LIBRARY_H
#define NUMSIM_MATERIALS_PLUGIN_DYNAMIC_LIBRARY_H

#include <filesystem>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace numsim::materials::plugin::detail {

/// A shared library mapped into the process. The only platform-specific code of the plugin loader.
/// There is deliberately no unload: objects made by a plugin hold its code.
class dynamic_library {
public:
  /// Throws std::runtime_error with the operating system's message.
  static dynamic_library open(std::filesystem::path const &file) {
#if defined(_WIN32)
    HMODULE const h{::LoadLibraryExW(
        file.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)};
    if (!h)
      throw std::runtime_error{"LoadLibrary failed: " + last_error()};
#else
    void *const h{::dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL)};
    if (!h) {
      char const *const why{::dlerror()};
      throw std::runtime_error{why ? why : "dlopen failed"};
    }
#endif
    return dynamic_library{h};
  }

  /// The address of an exported symbol, null if there is none.
  void *symbol(char const *name) const noexcept {
#if defined(_WIN32)
    return reinterpret_cast<void *>(::GetProcAddress(static_cast<HMODULE>(m_handle), name));
#else
    return ::dlsym(m_handle, name);
#endif
  }

private:
  explicit dynamic_library(void *handle) noexcept : m_handle{handle} {}

#if defined(_WIN32)
  static std::string last_error() {
    DWORD const code{::GetLastError()};
    char *text{nullptr};
    DWORD const n{::FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                       FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, code, 0, reinterpret_cast<char *>(&text), 0, nullptr)};
    std::string message{text ? std::string{text, n} : "error " + std::to_string(code)};
    if (text)
      ::LocalFree(text);
    while (!message.empty() && (message.back() == '\n' || message.back() == '\r' || message.back() == ' '))
      message.pop_back();
    return message;
  }
#endif

  void *m_handle;
};

} // namespace numsim::materials::plugin::detail

#endif // NUMSIM_MATERIALS_PLUGIN_DYNAMIC_LIBRARY_H
