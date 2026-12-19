#ifndef NUMSIM_MATERIALS_REGISTER_TYPE_H
#define NUMSIM_MATERIALS_REGISTER_TYPE_H

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace numsim::materials {

template<typename Material, typename Factory>
void register_type_checked(Factory& factory, std::string const& key) {
  if (!factory.template register_type<Material>(key))
    throw std::logic_error("material registration: '" + key + "' already names another type");
}

template<typename Material, typename Factory>
bool register_type_static(std::string const& key) noexcept {
  try {
    register_type_checked<Material>(Factory::instance(), key);
    return true;
  } catch (std::exception const& error) {
    std::fprintf(stderr, "material registration failed for '%s': %s\n", key.c_str(), error.what());
  } catch (...) {
    std::fprintf(stderr, "material registration failed for '%s'\n", key.c_str());
  }
  std::abort();
}
}
#endif
