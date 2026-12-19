#ifndef NUMSIM_MATERIALS_PLUGIN_DYNAMIC_LIBRARY_H
#define NUMSIM_MATERIALS_PLUGIN_DYNAMIC_LIBRARY_H

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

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
#include <sys/stat.h>
#endif

namespace numsim::materials::plugin::detail {

/// What tells a file apart: which file it is (device and file number) and what it holds (size, modification time).
/// It can mislead: overlayfs renumbers a file it copies up, NFS may report cached attributes, and FAT derives the
/// Windows file index from the directory position; ReFS needs the 128-bit file id, used where the SDK has it.
struct file_key {
  std::uint64_t device{};
  std::uint64_t number{};
  std::uint64_t number_high{};
  std::uintmax_t size{};
  std::filesystem::file_time_type modified{};

  bool operator==(file_key const &) const = default;
  /// The same file, whatever it holds now; never true for a file that could not be read.
  bool same_file(file_key const &other) const noexcept {
    return (number != 0 || number_high != 0) && device == other.device && number == other.number &&
           number_high == other.number_high;
  }

  static file_key of(std::filesystem::path const &file) noexcept {
    file_key key;
    std::error_code ec;
    if (auto const size{std::filesystem::file_size(file, ec)}; !ec)
      key.size = size;
    if (auto const modified{std::filesystem::last_write_time(file, ec)}; !ec)
      key.modified = modified;
#if defined(_WIN32)
    HANDLE const h{::CreateFileW(file.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr)};
    if (h != INVALID_HANDLE_VALUE) {
      bool known{false};
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0602
      // ReFS numbers files with 128 bits; the 64-bit index below need not be unique there
      if (FILE_ID_INFO id{}; ::GetFileInformationByHandleEx(h, FileIdInfo, &id, sizeof id)) {
        key.device = id.VolumeSerialNumber;
        std::memcpy(&key.number, id.FileId.Identifier, sizeof key.number);
        std::memcpy(&key.number_high, id.FileId.Identifier + sizeof key.number, sizeof key.number_high);
        known = true;
      }
#endif
      if (BY_HANDLE_FILE_INFORMATION info{}; !known && ::GetFileInformationByHandle(h, &info)) {
        key.device = info.dwVolumeSerialNumber;
        key.number = (std::uint64_t{info.nFileIndexHigh} << 32) | info.nFileIndexLow;
      }
      ::CloseHandle(h);
    }
#else
    if (struct ::stat st{}; ::stat(file.c_str(), &st) == 0) {
      key.device = static_cast<std::uint64_t>(st.st_dev);
      key.number = static_cast<std::uint64_t>(st.st_ino);
    }
#endif
    return key;
  }
};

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
