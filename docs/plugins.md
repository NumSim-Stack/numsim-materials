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

With CMake, `numsim_materials_add_plugin` builds the library (a `MODULE` target, default symbol visibility; see
below why):

```cmake
find_package(numsim-materials REQUIRED)

# hand-written source
numsim_materials_add_plugin(my_plugin SOURCES my_plugin.cpp)

# or generate the source from a header: name=class template over the traits policy
numsim_materials_add_plugin(my_plugin HEADER my_material.h MATERIALS my_material=ns::my_material)
```

`name` must be an identifier and the template a (qualified) C++ name; anything else is a configure error.
The file is `$<TARGET_FILE:my_plugin>`: `libmy_plugin.so` on Linux and macOS (CMake names `MODULE` libraries `.so` on macOS too), `my_plugin.dll` on Windows.

## Loading a plugin

```cpp
#include "numsim-materials/plugin/plugin_loader.h"

auto plugin = numsim::materials::plugin::load_plugin("path/to/libmy_plugin.so");  // default traits policy
// plugin.materials() == {"my_material"}; the JSON entry {"type": "my_material", ...} works now
```

`load_plugin<Traits>(path)` registers in the process-wide factory of `Traits`. Link the program with
`numsim-materials::numsim-materials` (it adds `dl` where needed). Loading a file that is loaded already, also
through another path or a hard link, returns the first record and registers nothing. A copy of the file is
another file: its names conflict.

Failures throw `numsim::materials::plugin::error`; `kind()` tells which step failed:

| `error_kind`          | Cause |
|-----------------------|-------|
| `file_not_found`      | no such file |
| `load_failed`         | the operating system refused it (not a library, missing dependency); its message is included |
| `not_a_plugin`        | it loads, but has no plugin entry points |
| `abi_mismatch`        | built with another plugin ABI version, library versions, compiler, standard library, sanitizer, read-check setting, traits policy or layout of the types that cross; the message names the difference |
| `name_conflict`       | a material name is registered already (built in or by another plugin) or twice by the plugin; nothing of the plugin is registered |
| `registration_failed` | the plugin's registration code threw, or adding its materials failed (out of memory) |

## How it works, and what it requires

The host never relies on the plugin and itself sharing symbols for the factory. It first reads a small
plain-data stamp from the plugin and compares it with its own, then runs a probe (below), then runs the plugin's
registration function against a `registrar` the host owns, and registers the collected names in its own factory.
So the factory and every other header-only singleton exist once per binary, and Windows, which has no symbol
interposition, works the same way.

**The stamp** holds the plugin ABI version (checked first) and a plugin *interface* version, which is bumped by
hand whenever `material_interface`, `material_base`, the property classes or anything else the two share changes
in a way the layout table cannot see (a new virtual function, another meaning of a member); it tells two commits
of one library version apart and still works without CMake, where the three library versions read "unknown".
Then: the compiler (GCC and Clang by major version; MSVC by toolset generation, `v14x` for Visual Studio 2015 to
2022, which share one binary interface), the standard library and its ABI-changing settings
(`_GLIBCXX_USE_CXX11_ABI`, `_GLIBCXX_DEBUG`, libc++'s ABI version, MSVC's `/MD` or `/MT`, `_DEBUG` and
`_ITERATOR_DEBUG_LEVEL`), the sanitizer, `NUMSIM_MATERIALS_DEBUG_CHECKS`, the versions of numsim-materials,
numsim-core and tmech, the traits policy, and a table with the size and alignment of the types that cross:
tmech tensors of rank 1 to 4, the properties, the material interface, the handlers and the factory. tmech
aligns and pads its tensors by the SIMD width a translation unit is built for, so a plugin built with `-mavx2`
for a host without is refused. Switches the stamp cannot see (`-ffast-math`, `-march` without a SIMD effect on
these types) are not checked: build host and plugin with one toolchain configuration.

**The probe** is what decides whether the two share type information. The plugin hands the host a property,
a history property and a material it made, a function that throws `cutback_error` and one that throws
`fatal_error`, a `std::any` holding a scalar, a string and a tensor, and a `std::type_index`; the host checks the
`dynamic_cast`s the engine relies on, catches the exceptions by their class, reads the `std::any`s and compares
the type index, and hands the plugin its own property and material to cast. Any failure refuses the plugin with
`abi_mismatch` naming the check. Type information that is compared by address (libc++ with a symbol the plugin
keeps private, a compiler that assumes unique vtables) fails here, where the stamp cannot see it.

Requirements:

- The standard library is shared dynamically (on Windows the same dynamic CRT, `/MD`). Exceptions then cross
  the boundary. The registration entry point itself never throws: it returns the failure to the loader.
- Plugins are built with **default symbol visibility**, which is what `numsim_materials_add_plugin` sets, and
  the host must not hide the library's types either. The types that cross (properties, materials, exceptions,
  what a `std::any` holds) need one type-information object per program, and a hidden symbol is a private copy
  that some standard libraries compare by address. Everything the plugin defines is therefore exported, not only
  its three entry points (`numsim_materials_plugin_stamp`, `_probe`, `_register`); a plugin's own code can still
  be hidden by annotating it. On libc++ under ELF the host executable has to export its symbols as well
  (`-rdynamic`, CMake `ENABLE_EXPORTS`), or the probe refuses the plugin.
- Clang compares the vtable address to cast to a final class, and the properties are final. The
  `numsim-materials::numsim-materials` target adds `-fno-assume-unique-vtables` (and defines
  `NUMSIM_MATERIALS_NO_UNIQUE_VTABLES`) for Clang when the *consuming* project's compiler accepts it: the
  decision is taken when the project is configured, for a build tree and for an installed package alike. Do the
  same when building without CMake. The stamp records it, and the probe refuses a host and a plugin that still
  disagree.
- A `static` object of a header is not shared between program and plugin by every loader: with the plugin's
  default visibility GCC's unique symbols merge them, hidden or on other platforms each has its own. A built-in
  material that reads such a singleton inside a plugin, for example `mean_field::kernel_registry`, does not
  reliably see what the host added to it. Pass everything through the materials' parameters and properties.
- With read checks on (`NUMSIM_MATERIALS_DEBUG_CHECKS=1`), the scope that reports undeclared reads is a
  `thread_local` of the library header; the plugin has its own, so an undeclared read inside a plugin material
  is not reported. Check the material in the host build before packaging it as a plugin.

## Lifetime

A plugin is never unloaded before the process ends. Materials, and the factory entries, hold code and
vtables of the library; unloading it while any exists would crash. `loaded_plugin` is a record, not an
owner: destroying it unloads nothing.

A file that fails a check stays mapped as well: rebuilding it and loading it again in the same process gives
the old image. Each binary that instantiates the loader (the executable, or a shared library) keeps its own
list of loaded plugins.

## What runs before the stamp is checked

The system runs the static initialisers of a library when it maps it, before the loader can read the stamp
or run the probe.
A plugin whose static initialiser throws ends the program, and one that registers itself in a factory
singleton (the old `NUMSIM_REGISTER_MATERIAL`) does so in its own copy of the factory or, if its symbols are
visible, in the host's, even when its stamp is refused. Use `NUMSIM_MATERIALS_PLUGIN` and no static
initialisers; load only plugins you trust, as with any shared library.

## Threads

The factory is an unsynchronised map. Load every plugin before the factory is used from several threads:
`load_plugin` while another thread creates materials is a data race. `load_plugin` serialises concurrent
calls to itself, and is not for use from a static initialiser.

## A failed commit

The factory cannot undo an insertion. If adding the plugin's materials fails half way (out of memory),
`registration_failed` is thrown and the names added before it stay registered; the plugin stays mapped, so
they remain valid. A name conflict is detected before anything is added.
