#ifndef NUMSIM_MATERIALS_TESTS_NEO_HOOKE_MODEL_H
#define NUMSIM_MATERIALS_TESTS_NEO_HOOKE_MODEL_H

#include "matlaw_NeoHooke.h"
#include "numsim-materials/driver/external_state_source.h"
#include "numsim-materials/umat/umat_interface.h"
#include "../test_support.h"

namespace numsim::materials::test {

using neo_hooke_policy = material_policy_default;
using neo_hooke_registry = umat::umat_registry<neo_hooke_policy>;

inline void build_generated_neo_hooke(material_context<neo_hooke_policy>& ctx, std::span<const double>) {
  add<external_deformation_gradient_source<neo_hooke_policy>>(ctx, "F");
  add<generated::matlaw_NeoHooke<neo_hooke_policy>>(ctx, "law", {{"deformation_gradient_source", "F"}});
  ctx.finalize();
}

inline neo_hooke_registry::config generated_neo_hooke_config() {
  neo_hooke_registry::config cfg;
  cfg.deformation_gradient_source = "F";
  cfg.stress_source = "law";
  return cfg;
}

}  // namespace numsim::materials::test
#endif
