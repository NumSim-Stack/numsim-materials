#ifndef NUMSIM_TEST_ODR_LAW_H
#define NUMSIM_TEST_ODR_LAW_H

#include "numsim-materials/core/material_base.h"

// One class template, three programs: the plugin built with NUMSIM_TEST_ODR=1, the one with 2 and a host with 3
// each define demo::law under this very name, requiring a different parameter.
#if NUMSIM_TEST_ODR == 2
#define NUMSIM_TEST_ODR_PARAMETER "alpha"
#else
#define NUMSIM_TEST_ODR_PARAMETER "value"
#endif

namespace demo {

template <typename Traits>
class law final : public numsim::materials::material_base<law<Traits>, Traits> {
public:
  using base = numsim::materials::material_base<law<Traits>, Traits>;
  using value_type = typename base::value_type;
  using input_parameter_controller = typename base::input_parameter_controller;

  template <typename... Args>
  explicit law(Args &&...args)
      : base(std::forward<Args>(args)...), m_value(base::template add_output<value_type>("value")),
        m_parameter(base::template get_parameter<value_type>(NUMSIM_TEST_ODR_PARAMETER)) {
    publish();
    base::add_callback(&law::publish, m_value).reads();
  }

  static input_parameter_controller parameters() {
    input_parameter_controller para{base::parameters()};
    para.template insert<value_type>(NUMSIM_TEST_ODR_PARAMETER).template add<numsim::materials::is_required>();
    return para;
  }

  void publish() { m_value = m_parameter; }

private:
  value_type &m_value;
  const value_type &m_parameter;
};

} // namespace demo

#endif
