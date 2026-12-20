# Finite-strain UMAT test material

`neo_hooke.matlaw` is the compressible Neo-Hooke example from NumSim Codegen.
`matlaw_NeoHooke.h` is its generated `numsim_material` header. Keep the
header with the source so the Materials tests can build without building
Codegen.

To regenerate with `numsim_matlaw` 0.1.0, using the full Piola output from
NumSim Codegen PR 221:

```sh
numsim_matlaw tests/generated/neo_hooke.matlaw --out build/material-test-fixture
cp build/material-test-fixture/include/numsim_matlaw/matlaw_NeoHooke.h tests/generated/
```
