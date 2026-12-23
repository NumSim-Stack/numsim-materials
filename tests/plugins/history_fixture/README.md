# Generated history report fixtures

The headers and manifests in `relaxation/` and `retry/` come from
[numsim-codegen](https://github.com/NumSim-Stack/numsim-codegen) revision
`303f46bd0ba9bd8b03f7e3695063b628a78e1193`, using its `tests/matlaw` fixtures. The report tests build these
outputs as material plugins, so they can run without Codegen.

To regenerate, run this from `tests/plugins/history_fixture` with paths to the
Codegen checkout and its built executable.

```sh
for law in relaxation retry; do
  "$matlaw" --stateful "$codegen/tests/matlaw/$law.matlaw" \
    --tangent stress:strain --out "$law"
done
"$matlaw" --stateful diagnostics.matlaw --out diagnostics
```

Set `matlaw` to the path to `numsim_matlaw` and `codegen` to the checkout.
If the generated namespaces change, update the aliases in `materials.h`
using each `manifest.json`.

The finite-strain fixture `neo_hooke.h` comes from Codegen revision
`5fb0afd06b7238c3dafa87a84e40ac2a4f33c972`. Regenerate it with
`"$matlaw" neo_hooke.matlaw --out "$output_dir"`, then copy
`$output_dir/include/numsim_matlaw/matlaw_NeoHooke.h` to `neo_hooke.h`.
