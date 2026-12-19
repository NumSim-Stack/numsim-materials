#ifndef NUMSIM_MATERIALS_INITIAL_GUESS_CACHE_H
#define NUMSIM_MATERIALS_INITIAL_GUESS_CACHE_H

namespace numsim::materials {

/// Optional numerical scratch that must not follow the host to another
/// material point. It is neither constitutive history nor a STATEV entry.
class initial_guess_cache {
public:
  virtual ~initial_guess_cache() = default;
  virtual void discard_initial_guess() noexcept = 0;
};

} // namespace numsim::materials
#endif
