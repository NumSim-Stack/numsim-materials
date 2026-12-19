#ifndef UNKNOWN_SPEC_H
#define UNKNOWN_SPEC_H

#include "numsim-materials/core/tensor_space.h"
#include <string>
#include <utility>
#include <vector>

namespace numsim::materials {

/// Runtime description of the unknown set of a coupled local system.
///
/// Lives in core/ rather than solvers/ so that the JSON layer can read it
/// without depending on the solver or on tmech. A bounded switch in
/// vector_newton turns each spec into the corresponding compile-time kind in
/// solvers/unknown_layout.h; the set is deliberately small and closed so that
/// switch stays exhaustive.
///
/// Symmetry has to be declared here because it cannot be recovered from the
/// C++ type: tmech's tensor<T,Dim,2> is symmetry-agnostic storage, and
/// property_traits carries no shape metadata.
/// A graph system accepts a scalar, a symmetric rank-two tensor, or a rank-four tensor symmetric
/// within each index pair (36 Mandel components in 3D). vector_newton accepts the first two.
enum class unknown_kind { scalar, sym_tensor, sym_tensor4 };

struct unknown_spec {
  std::string name;
  unknown_kind kind{unknown_kind::scalar};
};

/// Identifies a Jacobian block by the names of its row and column unknowns.
/// Used to declare structurally-zero blocks, which are then never wired.
using block_ref = std::pair<std::string, std::string>;

/// How a residual system (solvers/system.h) updates its unknowns.
enum class system_method { newton, newton_fd, picard };

/// Optional controls for a material declaring a single residual system.
/// The engine binds these once at graph finalization. Ordinary systems use
/// the infinity norm and a full step.
template<class T>
struct system_iteration_control {
  virtual ~system_iteration_control() = default;
  virtual T residual_norm() const = 0;
  virtual T picard_relaxation() const { return T{1}; }
};

/// An unknown of a residual system: it starts from `seed` (a tensor from zero) or, with `history`, from its
/// value at the end of the last step, kept per point.
struct system_unknown {
  std::string name;
  tensor_descriptor tensor{};
  double seed{0};
  bool history{false};

  system_unknown() = default;
  system_unknown(std::string id, tensor_descriptor space, double initial = 0, bool use_history = false)
      : name(std::move(id)), tensor(space), seed(initial), history(use_history) { tensor.validate(); }
  system_unknown(std::string id, unknown_kind kind = unknown_kind::scalar, double initial = 0, bool use_history = false)
      : system_unknown(std::move(id), legacy(kind), initial, use_history) {}
  tensor_descriptor descriptor() const noexcept { return tensor; }
  static tensor_descriptor legacy(unknown_kind kind) {
    switch (kind) {
    case unknown_kind::scalar: return {};
    case unknown_kind::sym_tensor: return {2, tensor_symmetry::minor};
    case unknown_kind::sym_tensor4: return {4, tensor_symmetry::minor};
    }
    throw std::invalid_argument("invalid unknown kind");
  }
};

/// One equation of a residual system: the residual "material::property" and the unknown it is solved for.
struct system_equation {
  std::string residual;
  std::string unknown;
};

} // namespace numsim::materials

#endif // UNKNOWN_SPEC_H
