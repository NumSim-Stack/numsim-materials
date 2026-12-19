#ifndef NUMSIM_MATERIALS_SCOPED_TEMP_DIRECTORY_H
#define NUMSIM_MATERIALS_SCOPED_TEMP_DIRECTORY_H

#ifndef _WIN32
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

namespace numsim::materials::test {

/// Owns the fixture directory even when an assertion or an exception exits the test early.
class scoped_temp_directory {
public:
  explicit scoped_temp_directory(std::string name) {
    auto pattern = (std::filesystem::temp_directory_path() / (name + "_XXXXXX")).string();
    auto const directory = ::mkdtemp(pattern.data());
    if (!directory)
      throw std::system_error(errno, std::generic_category(), "creating " + pattern);
    try {
      m_path = directory;
    } catch (...) {
      std::error_code ignored;
      std::filesystem::remove(directory, ignored);
      throw;
    }
  }

  scoped_temp_directory(const scoped_temp_directory&) = delete;
  scoped_temp_directory& operator=(const scoped_temp_directory&) = delete;

  ~scoped_temp_directory() {
    std::error_code ignored;
    std::filesystem::remove_all(m_path, ignored);
  }

  const std::filesystem::path& path() const noexcept { return m_path; }

private:
  std::filesystem::path m_path;
};

} // namespace numsim::materials::test
#endif // !_WIN32
#endif
