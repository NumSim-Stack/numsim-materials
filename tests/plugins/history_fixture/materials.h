#pragma once

#include "diagnostics/point.h"
#include "neo_hooke.h"
#include "relaxation/point.h"
#include "retry/point.h"

namespace history_fixture {

template <typename Traits>
using diagnostics = matlaw_generated_13d8086f51b6d2aa::material<Traits>;

template <typename Traits>
using relaxation = matlaw_generated_de9f434e9f46e0df::material<Traits>;

template <typename Traits>
using retry = matlaw_generated_c22f91df0b5c246b::material<Traits>;

} // namespace history_fixture
