#ifndef NUMSIM_MATERIALS_PLUGIN_STAMP_CHECK_H
#define NUMSIM_MATERIALS_PLUGIN_STAMP_CHECK_H

#include <cstdint>
#include <cstring>
#include <string>

#include "numsim-materials/plugin/plugin_abi.h"

namespace numsim::materials::plugin::detail {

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
  // The registrar's vector is filled by code of the plugin and freed by the host: that needs one heap.
  if (std::strstr(ours.build, "crt-static") || std::strstr(text_of(theirs->build), "crt-static"))
    throw mismatch("a binary linked to the static C runtime (/MT) cannot exchange standard-library objects with "
                   "another binary; build the program and the plugin with the dynamic runtime (/MD)");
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

} // namespace numsim::materials::plugin::detail

#endif // NUMSIM_MATERIALS_PLUGIN_STAMP_CHECK_H
