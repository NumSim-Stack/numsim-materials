#include "numsim-materials/umat/calculix_interface.h"
#include "generated/neo_hooke_model.h"

namespace nm = numsim::materials;

namespace {
const bool registered = [] {
  nm::test::neo_hooke_registry::instance().register_model(
      "GENERATEDNEOHOOKE", nm::test::build_generated_neo_hooke, nm::test::generated_neo_hooke_config());
  return true;
}();
}

NUMSIM_MATERIALS_DEFINE_CALCULIX_BEHAVIOUR(
    nm::material_policy_default, NCG_UMAT, "GENERATEDNEOHOOKE")
