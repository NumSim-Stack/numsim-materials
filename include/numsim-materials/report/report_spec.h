#ifndef NUMSIM_MATERIALS_REPORT_REPORT_SPEC_H
#define NUMSIM_MATERIALS_REPORT_REPORT_SPEC_H

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

/// Report documents: "include" files are merged first (arrays appended, named entries replaced
/// by name, local keys win), then every string "$name" is replaced by parameters.name. "plugins" names
/// files relative to the document that lists them, made absolute; parameters are not substituted there.
namespace numsim::materials::report {

namespace detail {

/// Appends `value` to the array `target`; an object with a "name" replaces an entry of the same name.
inline void merge_array(nlohmann::json &target, nlohmann::json const &value) {
  for (auto const &entry : value) {
    auto const it{entry.is_object() && entry.contains("name")
                      ? std::find_if(target.begin(), target.end(),
                                     [&](auto const &e) { return e.is_object() && e.contains("name") && e.at("name") == entry.at("name"); })
                      : target.end()};
    if (it == target.end())
      target.push_back(entry);
    else
      *it = entry;
  }
}

inline void merge_into(nlohmann::json &base, nlohmann::json const &local) {
  for (auto const &[key, value] : local.items()) {
    if (base.contains(key) && base[key].is_array() && value.is_array())
      merge_array(base[key], value);
    else if (base.contains(key) && base[key].is_object() && value.is_object())
      merge_into(base[key], value);
    else
      base[key] = value;
  }
}

/// "$name", name an ASCII identifier; anything else ("$\sigma_{11}$") is text.
inline bool is_parameter_reference(std::string const &s) {
  auto const letter = [](char ch) { return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch == '_'; };
  return s.size() > 1 && s.front() == '$' && letter(s[1]) &&
         std::all_of(s.begin() + 2, s.end(), [&](char ch) { return letter(ch) || (ch >= '0' && ch <= '9'); });
}

/// Replaces "$name" strings; `usage[name]` collects the paths where each parameter went.
inline void substitute(nlohmann::json &j, nlohmann::json const &parameters, std::string const &where,
                       nlohmann::json &usage) {
  if (j.is_string()) {
    auto const s = j.get<std::string>();
    if (is_parameter_reference(s)) {
      auto const key{s.substr(1)};
      if (!parameters.contains(key))
        throw std::invalid_argument(where + ": unknown parameter '" + s + "'");
      j = parameters[key];
      usage[key].push_back(where);
    }
  } else if (j.is_array()) {
    for (std::size_t i{0}; i < j.size(); ++i)
      substitute(j[i], parameters, where + "[" + std::to_string(i) + "]", usage);
  } else if (j.is_object()) {
    for (auto &[key, value] : j.items())
      substitute(value, parameters, where + "." + key, usage);
  }
}

/// Paths of the document are UTF-8 text, also on Windows.
inline std::filesystem::path utf8_path(std::string const &text) { return std::u8string{text.begin(), text.end()}; }

inline std::string utf8_text(std::filesystem::path const &path) {
  auto const text{path.generic_u8string()};
  return {text.begin(), text.end()};
}

inline nlohmann::json absolute_plugins(nlohmann::json const &list, std::filesystem::path const &dir,
                                       std::string const &source) {
  auto const no_name{[](nlohmann::json const &p) { return !p.is_string() || p.get_ref<std::string const &>().empty(); }};
  if (!list.is_array() || std::any_of(list.begin(), list.end(), no_name))
    throw std::invalid_argument(source + ": plugins: expected a list of file names, got " + list.dump());
  auto out = nlohmann::json::array();
  for (auto const &p : list) {
    auto const &name{p.get_ref<std::string const &>()};
    if (name.front() == '$')
      throw std::invalid_argument(source + ": plugins: '" + name + "': parameters are not substituted in plugin paths");
    // not normalised: the system resolves "..", as for an include, also through a symbolic link
    out.push_back(utf8_text(std::filesystem::absolute(dir / utf8_path(name))));
  }
  return out;
}

/// The JSON document in `file`; a syntax error names the file.
inline nlohmann::json parse_file(std::filesystem::path const &file) {
  std::ifstream in{file};
  if (!in)
    throw std::invalid_argument("cannot open " + utf8_text(file));
  try {
    return nlohmann::json::parse(in);
  } catch (nlohmann::json::parse_error const &e) {
    throw std::invalid_argument(utf8_text(file) + ": " + e.what());
  }
}

/// The files being included (a cycle) and those already merged (a diamond merges a file once).
struct include_state {
  std::vector<std::filesystem::path> open, merged;
};

/// `spec` with its includes merged; `where` names it in messages. Include paths are relative to `dir`.
inline nlohmann::json load_included(nlohmann::json const &spec, std::filesystem::path const &dir, std::string const &where,
                                    include_state &state) {
  if (!spec.is_object())
    throw std::invalid_argument(where + ": a report document is a JSON object");
  auto const files = spec.value("include", nlohmann::json::array());
  if (!files.is_array() || !std::all_of(files.begin(), files.end(), [](auto const &f) { return f.is_string(); }))
    throw std::invalid_argument(where + ": \"include\" is an array of file names");
  auto merged = nlohmann::json::object();
  for (auto const &file : files) {
    std::filesystem::path const name{utf8_path(file.get<std::string>())};
    if (name.has_root_path())
      throw std::invalid_argument(where + ": include '" + utf8_text(name) + "' is absolute; includes are relative to the including file");
    auto const path{dir / name};
    if (!std::filesystem::is_regular_file(path))
      throw std::invalid_argument(where + ": cannot open include " + utf8_text(path));
    auto const canonical{std::filesystem::canonical(path)};
    if (state.open.size() >= 64)
      throw std::invalid_argument("include nesting exceeds 64 levels at " + utf8_text(path));
    if (std::ranges::contains(state.open, canonical)) {
      std::string chain;
      for (auto const &f : state.open)
        chain += utf8_text(f.filename()) + " -> ";
      throw std::invalid_argument("include cycle: " + chain + utf8_text(canonical.filename()) + " (" + utf8_text(path) + ")");
    }
    if (std::ranges::contains(state.merged, canonical))
      continue;
    state.open.push_back(canonical);
    merge_into(merged, load_included(parse_file(path), path.parent_path(), utf8_text(path), state));
    state.open.pop_back();
    state.merged.push_back(canonical);
  }
  auto local = spec;
  local.erase("include");
  if (local.contains("plugins"))
    local["plugins"] = absolute_plugins(local["plugins"], dir, where);
  merge_into(merged, local);
  return merged;
}

} // namespace detail

/// The report document with includes merged, parameters substituted and "parameter_usage" added. An include is
/// a file relative to the including one, holding an object; a file included twice is merged once.
inline nlohmann::json resolve_report(nlohmann::json const &spec, std::filesystem::path const &dir) {
  detail::include_state state;
  auto out = detail::load_included(spec, dir, "report", state);
  auto const parameters = out.value("parameters", nlohmann::json::object());
  auto usage = nlohmann::json::object();
  for (auto const &[key, value] : parameters.items())
    usage[key] = nlohmann::json::array();
  for (auto &[key, value] : out.items())
    if (key != "parameters")
      detail::substitute(value, parameters, key, usage);
  out["parameter_usage"] = usage;
  return out;
}

} // namespace numsim::materials::report

#endif // NUMSIM_MATERIALS_REPORT_REPORT_SPEC_H
