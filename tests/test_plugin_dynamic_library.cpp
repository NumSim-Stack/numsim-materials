// The platform layer of the plugin loader: mapping a shared library, and telling files apart.
#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "numsim-materials/plugin/dynamic_library.h"

namespace {

namespace fs = std::filesystem;
using numsim::materials::plugin::detail::dynamic_library;
using numsim::materials::plugin::detail::file_key;

/// A fresh file of its own name in the test directory.
fs::path fresh(std::string const &name, std::string const &content = "content") {
  auto const file{fs::path{NUMSIM_TEST_TEMP_DIR} / (std::string{"dynamic_library" NUMSIM_TEST_VARIANT "_"} + name)};
  std::error_code ec;
  fs::remove(file, ec);
  std::ofstream{file, std::ios::binary} << content;
  return file;
}

TEST(PluginDynamicLibrary, ALibraryIsMappedAndItsSymbolsFound) {
  auto const library{dynamic_library::open(NUMSIM_TEST_PLUGIN_NOT_A_PLUGIN)};
  auto *const unrelated{reinterpret_cast<int (*)()>(library.symbol("numsim_test_unrelated"))};
  ASSERT_NE(unrelated, nullptr);
  EXPECT_EQ(unrelated(), 7);
  EXPECT_EQ(library.symbol("numsim_test_no_such_symbol"), nullptr);
}

TEST(PluginDynamicLibrary, AFileThatIsNoLibraryIsRefusedWithTheSystemsReason) {
  auto const file{fresh("text.so", "this is not a shared library\n")};
  try {
    dynamic_library::open(file);
    FAIL() << "a text file was mapped";
  } catch (std::runtime_error const &e) {
    EXPECT_GT(std::string{e.what()}.size(), 10u) << e.what();
  }
}

TEST(PluginDynamicLibrary, AFileIsTheSameFileWithTheSameKey) {
  auto const file{fresh("same")};
  auto const key{file_key::of(file)};
  EXPECT_TRUE(key.same_file(file_key::of(file)));
  EXPECT_EQ(key, file_key::of(file));
  EXPECT_EQ(key.size, 7u);
}

TEST(PluginDynamicLibrary, AHardLinkIsTheSameFile) {
  auto const file{fresh("linked")};
  auto const link{fs::path{file}.concat(".link")};
  std::error_code ec;
  fs::remove(link, ec);
  fs::create_hard_link(file, link, ec);
  if (ec)
    GTEST_SKIP() << "no hard links here: " << ec.message();
  EXPECT_EQ(file_key::of(link), file_key::of(file));
}

// Each of the next three changes one part of the key: which file it is, its size, its time.
TEST(PluginDynamicLibrary, AnotherFileOfTheSameSizeAndTimeIsAnotherFile) {
  auto const file{fresh("replaced")};
  auto const before{file_key::of(file)};
  auto const aside{fs::path{file}.concat(".old")};
  fs::rename(file, aside);
  std::ofstream{file, std::ios::binary} << "content";
  fs::last_write_time(file, before.modified);
  auto const after{file_key::of(file)};
  EXPECT_EQ(after.size, before.size);
  EXPECT_EQ(after.modified, before.modified);
  EXPECT_FALSE(after.same_file(before));
  EXPECT_NE(after, before);
}

TEST(PluginDynamicLibrary, AFileThatOnlyGrewHasAnotherKey) {
  auto const file{fresh("grown")};
  auto const before{file_key::of(file)};
  std::ofstream{file, std::ios::binary | std::ios::app} << '!';
  fs::last_write_time(file, before.modified);
  auto const after{file_key::of(file)};
  EXPECT_TRUE(after.same_file(before));
  EXPECT_EQ(after.modified, before.modified);
  EXPECT_NE(after, before);
}

TEST(PluginDynamicLibrary, AFileThatOnlyGotAnotherTimeHasAnotherKey) {
  auto const file{fresh("touched")};
  auto const before{file_key::of(file)};
  fs::last_write_time(file, before.modified + std::chrono::seconds{10});
  auto const after{file_key::of(file)};
  EXPECT_TRUE(after.same_file(before));
  EXPECT_EQ(after.size, before.size);
  EXPECT_NE(after, before);
}

TEST(PluginDynamicLibrary, AFileThatCannotBeReadIsNoFileAtAll) {
  auto const missing{fs::path{NUMSIM_TEST_TEMP_DIR} / "dynamic_library_there_is_no_such_file"};
  EXPECT_FALSE(file_key::of(missing).same_file(file_key::of(missing)));
}

} // namespace
