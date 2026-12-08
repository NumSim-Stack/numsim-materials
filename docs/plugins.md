# Material plugins

A material compiled into its own shared library, for example one produced by a code generator, can be loaded
by a running program. It then registers in the program's `material_factory`, so `create_from_json()`, the
drivers and the UMAT layer create it by name like a built-in material. Nothing in them changes.

## Writing a plugin

```cpp
#include "my_material.h"
#include "numsim-materials/plugin/plugin.h"

namespace nm = numsim::materials;

NUMSIM_MATERIALS_PLUGIN(nm::material_policy_default, reg) {
  reg.add<my_material<nm::material_policy_default>>("my_material");
}
```

`NUMSIM_MATERIALS_PLUGIN(Traits, registrar)` exports the two C entry points the loader looks for and opens
the function body in which the materials are offered. Use it once per library, in the global namespace.
The traits policy must be the one the loading program uses; names must not clash with registered ones.

With CMake, `numsim_materials_add_plugin` builds the library (a `MODULE` target, hidden symbols):

```cmake
find_package(numsim-materials REQUIRED)

# hand-written source
numsim_materials_add_plugin(my_plugin SOURCES my_plugin.cpp)

# or generate the source from a header: name=class template over the traits policy
numsim_materials_add_plugin(my_plugin HEADER my_material.h MATERIALS my_material=ns::my_material)
```

## Loading a plugin

```cpp
#include "numsim-materials/plugin/plugin_loader.h"

auto plugin = numsim::materials::plugin::load_plugin("path/to/libmy_plugin.so");  // default traits policy
// plugin.materials() == {"my_material"}; the JSON entry {"type": "my_material", ...} works now
```

`load_plugin<Traits>(path)` uses the process-wide factory of `Traits`; `load_plugin<Traits>(factory, path)` a
given one. Link the program with `numsim-materials::numsim-materials` (it adds `dl` where needed). Loading
the same file again returns the first record and registers nothing.

Failures throw `numsim::materials::plugin::error`; `kind()` tells which step failed:

| `error_kind`          | Cause |
|-----------------------|-------|
| `file_not_found`      | no such file |
| `load_failed`         | the operating system refused it (not a library, missing dependency); its message is included |
| `not_a_plugin`        | it loads, but has no plugin entry points |
| `abi_mismatch`        | built with another plugin ABI version, compiler, standard library, sanitizer, read-check setting, traits policy or class layout; both builds are named |
| `name_conflict`       | a material name is registered already (built in or by another plugin) or twice by the plugin; nothing of the plugin is registered |
| `registration_failed` | the plugin's registration code threw |

## How it works, and what it requires

The host never relies on the plugin and itself sharing symbols. It first reads a small plain-data stamp from
the plugin and compares it with its own, then runs the plugin's registration function against a `registrar`
the host owns, and registers the collected names in its own factory. So the factory, the type ids and every
other header-only singleton exist once per binary, hidden visibility and `RTLD_LOCAL` are fine, and Windows,
which has no symbol interposition, works the same way.

Requirements:

- Build the plugin with the same compiler, major version, standard library (dynamically linked, on Windows
  the same CRT, `/MD`), sanitizer and `NUMSIM_MATERIALS_DEBUG_CHECKS` as the program. The stamp checks this;
  it cannot check every flag, so use one toolchain configuration for both.
- Exceptions cross the boundary under that condition. The registration entry point itself never throws: it
  returns the failure to the loader.
- Do not rely on a `static` object of a header being shared between program and plugin; they each have their
  own copy. Pass everything through the materials' parameters and properties.

## Lifetime

A plugin is never unloaded before the process ends. Materials, and the factory entries, hold code and
vtables of the library; unloading it while any exists would crash. `loaded_plugin` is a record, not an
owner: destroying it unloads nothing. A file that fails a check stays mapped too, which is harmless.
`load_plugin` is not meant to be called from a static initialiser, and calls are serialised by a mutex.
