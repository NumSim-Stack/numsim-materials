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

`NUMSIM_MATERIALS_PLUGIN(Traits, registrar)` exports the three C entry points the loader looks for (stamp,
probe, registration) and opens the function body in which the materials are offered. Use it once per library,
in the global namespace. The traits policy must be the one the loading program uses; names must not clash with
registered ones. Give the classes of a plugin names that are unique in the process, for example inside a
namespace of your own: see [Names of a plugin's classes](#names-of-a-plugins-classes).

With CMake, `numsim_materials_add_plugin` builds the library (a `MODULE` target with the options described under
[Requirements](#requirements)):

```cmake
find_package(numsim-materials REQUIRED)   # or add_subdirectory / FetchContent

numsim_materials_add_plugin(my_plugin SOURCES my_plugin.cpp)
```

`LINK`, `DEFINITIONS`, `OPTIONS` and `LINK_OPTIONS` pass targets, definitions, compile and link options on to the
library. Whether the plugin is linked by GNU gold, which needs an extra flag (see [Requirements](#requirements)),
is read from `-fuse-ld=` and `--ld-path=` in `CMAKE_CXX_FLAGS`, `CMAKE_MODULE_LINKER_FLAGS`, their `_<CONFIG>`
variants for `CMAKE_BUILD_TYPE`, and `LINK_OPTIONS`, plain or `SHELL:`. A linker chosen any other way is not seen:
the per-configuration flags of a multi-config generator, `target_link_options` after the call, options inherited
from linked targets, `CMAKE_LINKER_TYPE`, generator expressions. To link with gold that way, pass `-fuse-ld=gold`
in `LINK_OPTIONS` as well.

The file is `$<TARGET_FILE:my_plugin>`: `libmy_plugin.so` on Linux and macOS (CMake names `MODULE` libraries
`.so` on macOS too), `my_plugin.dll` on Windows.

### Generating the source

`numsim_materials_add_plugin` can write the translation unit itself, from a header and the class templates it
declares:

```cmake
numsim_materials_add_plugin(my_plugin HEADER my_material.h MATERIALS my_material=ns::my_material)
```

Each `name=Template` registers `Template<Traits>` under `name`; `TRAITS <type>` sets the policy (default
`numsim::materials::material_policy_default`). `HEADER` is a file of the calling project or a name on the include
path. `name` must be an identifier and the template a (qualified) C++ name; anything else is a configure error.

## Loading a plugin

```cpp
#include "numsim-materials/plugin/plugin_loader.h"

auto plugin = numsim::materials::plugin::load_plugin("path/to/libmy_plugin.so");  // default traits policy
// plugin.materials() == {"my_material"}; the JSON entry {"type": "my_material", ...} works now
```

`load_plugin<Traits>(path)` registers in the process-wide factory of `Traits`. Link the program with
`numsim-materials::numsim-materials` (it adds `dl` where needed). Loading a file that is loaded already, also
through another path or a hard link, returns the first record and registers nothing. A copy of the file is
another file: its names conflict, and the message says whether the name is built in or which plugin holds it.

A file that changed on disk after the program mapped it (a plugin rebuilt in place, whether it was loaded or
refused) is refused with `load_error` and the reason: a mapped library is never unloaded and the system would hand
out the old image for that path. The loader recognises a file by its device and file number (on Windows the volume
serial number and file index), its size and its modification time; a change of any of them is a change. Windows
does not let a build overwrite or remove a loaded DLL at all, but it can rename it aside and write a new file in
its place, which the check catches. Load the new build from another path, or restart the program. The key can
mislead on some file systems: overlayfs gives a file a new number when it first copies it up (an unchanged plugin
is refused), NFS may report cached attributes, and FAT derives the Windows file index from the directory position;
on Windows the 128-bit file id is used where the file system has one (ReFS).

A host that loads plugins also has to:

- export its symbols on ELF (`-rdynamic`; `numsim_materials_enable_plugins(my_host)` sets CMake's
  `ENABLE_EXPORTS`) if its standard library is libc++, which compares type information by address;
- be built like its plugins: the same compiler, standard library, sanitizer and `NUMSIM_MATERIALS_DEBUG_CHECKS`
  (the stamp compares these), and the same build type (the stamp cannot see it: Debug and Release can disagree
  on assertion macros of the standard library that change no stamped setting);
- on Windows, put the DLLs a plugin depends on next to the plugin: the loader searches the plugin's own directory
  and the default directories (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`), not the
  current directory and not `PATH` entries added at run time.

Failures throw a class derived from `numsim::materials::plugin::error`, which tells the step that failed:

| Class                   | Cause |
|-------------------------|-------|
| `file_not_found_error`  | no such file |
| `load_error`            | the operating system refused it (not a library, missing dependency; its message is included), or the file changed after it was mapped |
| `not_a_plugin_error`    | it loads, but has no plugin entry points |
| `abi_mismatch_error`    | the stamp or the probe differs: another plugin ABI version, library versions, compiler, standard library, sanitizer, read-check setting, traits policy, layout of the types that cross, type information or C++ runtime; the message names the difference |
| `name_conflict_error`   | a material name is registered already (built in, or by another plugin, which the message names) or twice by the plugin; nothing of the plugin is registered |
| `registration_error`    | the plugin's registration code threw, or adding its materials failed (out of memory) |

### In a material report

A report document (`docs/materials/<material>/report.json`) lists plugins under `"plugins"`, relative to the file
that names them (parameters are not substituted there); `material_report` registers the built-in materials, then
loads the plugins, then builds the model. So the standard includes run the load cases and the tangent check on a
plugin's material without rebuilding the tool, and a plugin that offers a built-in name is refused. For a plugin
that registers a copy of `neo_hooke` as `my_material`:

```json
{
  "title": "my_material",
  "include": ["../standard_finite_strain.json"],
  "plugins": ["../../../build/libmy_plugin.so"],
  "parameters": {"K": 166666.67, "G": 76923.08},
  "model": {"materials": [
    {"type": "external_deformation_gradient_source", "name": "F"},
    {"type": "deformation_gradient_kinematics", "name": "kinematics", "deformation_gradient_source": "F"},
    {"type": "my_material", "name": "law", "deformation_gradient_source": "F", "kinematics_source": "kinematics",
     "K": "$K", "G": "$G"}]},
  "point": {"deformation_gradient_source": "F", "stress_source": "law"}
}
```

`resolved.json` and the HTML page of `make_report.py` list each plugin once, by its canonical path, with the
materials it registered; a plugin that fails to load is an input error (exit code 2), with the loader's message.
`report::load_plugins<Traits>(doc)` (`report/report_plugins.h`) does the same in another program.

## How a plugin is checked

The host never relies on the plugin and itself sharing symbols for the factory. It first reads a small
plain-data stamp from the plugin and compares it with its own, then runs the plugin's probe, then runs the
plugin's registration function against a `registrar` the host owns, and registers the collected names in its
own factory. So the factory and every other header-only singleton exist once per binary, and Windows, which has
no symbol interposition, works the same way.

### The stamp

The stamp (`plugin/plugin_abi.h`, checked by `plugin/stamp_check.h`) holds the plugin ABI version (checked first)
and a plugin *interface* version, which is bumped by hand whenever `material_interface`, `material_base`, the
property classes or anything else the two share changes in a way the layout table cannot see (a new virtual
function, another meaning of a member); it tells two commits of one library version apart and still works
without CMake, where the numsim-materials and numsim-core versions read "unknown".

Then: the compiler (GCC and Clang by major version; MSVC by toolset generation, `v14x` for `_MSC_VER` 1900 to 1999,
Visual Studio 2015 and later, which share one binary interface), the standard library and its ABI-changing settings
(`_GLIBCXX_USE_CXX11_ABI`, `_GLIBCXX_DEBUG`, libc++'s ABI version, MSVC's `/MD` or `/MT`, `_DEBUG` and
`_ITERATOR_DEBUG_LEVEL`), the sanitizer, whether Clang assumed unique vtables, `NUMSIM_MATERIALS_DEBUG_CHECKS`, the
versions of numsim-materials, numsim-core and tmech (tmech's is read from the headers the stamp is compiled
against; numsim-core's is the version its package or source tree declares, else a numeric tag, else "unknown"), the
traits policy, and a table with the size and alignment of the types that cross: tmech tensors of rank 1 to 4, the
properties, the material interface, the handlers, the factory, the probe's data and the registrar.

tmech aligns and pads its tensors by the SIMD width a translation unit is built for, so a plugin built with
`-mavx2` for a host without is refused. A binary linked to the static C runtime on Windows (`/MT`) is refused
whatever the other side is: objects the plugin makes and the host frees (the registrar's entries, the probe's
objects) need one heap. Switches the stamp cannot see (`-ffast-math`, `-march` without a SIMD effect on these
types) are not checked: build host and plugin with one toolchain configuration.

### The probe

The probe (`plugin/plugin_probe.h`) decides whether the two share one C++ runtime and their type information. The
plugin hands the host the address of `std::cout` as it sees it, a property, a history property and a material it
made, a function that throws `cutback_error` and one that throws `fatal_error`, a `std::any` holding a scalar, a
string and a tensor, and a `std::type_index`. The host compares the address with its own `std::cout` first: a
plugin with a standard library of its own (`-static-libstdc++`, a MinGW build linked statically) sees another
object, and nothing else it hands over can be trusted. Then it checks the `dynamic_cast`s the engine relies on,
catches the exceptions by their class, reads the `std::any`s, compares the type index, and hands the plugin its
own property and material to cast. Any failure refuses the plugin with `abi_mismatch` naming the check.

Type information that is compared by address (libc++ with a symbol the plugin keeps private, a compiler that
assumes unique vtables) fails here, where the stamp cannot see it. Where type information is compared by name
(libstdc++, MSVC) a plugin that passed the stamp does not fail these checks in practice; the unit tests tamper
with the probe to show that each check can refuse.

## Requirements

- The standard library is shared dynamically (on Windows the same dynamic CRT, `/MD`). Exceptions then cross
  the boundary. The entry points themselves never throw: they return the failure to the loader.
- Plugins are built with **default symbol visibility**, which is what `numsim_materials_add_plugin` sets, and
  the host must not hide the library's types either. The types that cross (properties, materials, exceptions,
  what a `std::any` holds) need one type-information object per program, and a hidden symbol is a private copy
  that some standard libraries compare by address. Everything the plugin defines is therefore exported, not only
  its three entry points (`numsim_materials_plugin_stamp`, `_probe`, `_register`); a plugin's own code can still
  be hidden by annotating it. On libc++ under ELF the host executable has to export its symbols as well
  (`-rdynamic`, CMake `ENABLE_EXPORTS`), or the probe refuses the plugin.
- Clang compares the vtable address to cast to a final class, and the properties are final. The
  `numsim-materials::numsim-materials` target adds `-fno-assume-unique-vtables` (and defines
  `NUMSIM_MATERIALS_NO_UNIQUE_VTABLES`) for every Clang consumer whose compiler accepts it: the decision is
  taken when the consuming project is configured, for a build tree and for an installed package alike. A program
  that never loads plugins can opt out with `-DNUMSIM_MATERIALS_ASSUME_UNIQUE_VTABLES=ON`; its stamp then differs
  from every plugin's, which is refused. Do the same when building without CMake. The stamp records it, and
  the probe refuses a host and a plugin that still disagree.
- A `static` object of a header (a function-local static of an inline function, a template's static member) exists
  once per binary unless the loader merges it. `numsim_materials_add_plugin` builds with `-fno-gnu-unique` on GCC,
  so two plugins never merge theirs, and links on ELF with a dynamic list (`cmake/numsim-materials-plugin.dynlist`)
  that binds every symbol of the plugin to its own definition except type information (`_ZTI*`, `_ZTS*`), so a
  plugin never merges them with an exporting host's either; the type information stays shared, as libc++ needs it.
  GNU ld (bfd) does this with the list alone; GNU gold accepts the list but binds the other symbols locally only
  with `-Bsymbolic`, which `numsim_materials_add_plugin` adds when the compiler links with gold. lld and mold
  document the GNU semantics of the list; they are untested. A built-in material that reads such a singleton inside
  a plugin, for example `mean_field::kernel_registry`, does not see what the host added to it. Pass everything
  through the materials' parameters and properties.
- With read checks on (`NUMSIM_MATERIALS_DEBUG_CHECKS=1`), the scope that reports undeclared reads is a
  `thread_local` of the library header; the plugin has its own, so an undeclared read inside a plugin material
  is not reported. Check the material in the host build before packaging it as a plugin.

### Names of a plugin's classes

Two binaries of one process that define a class or a function under one name (`ns::law<Traits>` in two plugins, or
in the host and a plugin) are one entity to the linker wherever symbols are merged, and the ODR makes that
undefined. On ELF the build options above keep each plugin's code its own, with GCC and Clang, libstdc++ and
libc++, linked by GNU ld or gold. They do not on Mach-O: an executable exports its symbols there, and the dynamic
loader coalesces the weak definitions (inline functions, template instances, vtables) of an exporting host and a
plugin whatever the two-level namespace says. Nor do they for a plugin built by other means. Give the classes of
each plugin names that are unique in the process, which on macOS is a must; `numsim_materials_add_plugin` does not
rename them. With Clang only, a plugin's own classes can also be put in a namespace marked
`__attribute__((visibility("hidden")))`, for classes the host never names (with GCC it breaks guard variables).

## Lifetime

A plugin is never unloaded before the process ends. Materials, and the factory entries, hold code and
vtables of the library; unloading it while any exists would crash. `loaded_plugin` is a record, not an
owner: destroying it unloads nothing.

A file that fails a check stays mapped as well: rebuilding it in place and loading it again in the same process
would give the old image, so the loader refuses it (see above). The list of loaded plugins is a static of an
inline function: whether an executable and a shared library that both instantiate the loader share it depends on
the platform's loader. Load every plugin from one binary.

## What runs before the stamp is checked

The system runs the static initialisers of a library when it maps it, before the loader can read the stamp
or run the probe. A plugin whose static initialiser throws ends the program, and one that registers itself in a
factory singleton (the old `NUMSIM_REGISTER_MATERIAL`) does so in its own copy of the factory (on macOS, with an
exporting host, in the host's), even when its stamp is refused. The library's headers have initialisers of their
own (numsim-core registers the printing visitor of its `std::any` values in one), which run for every plugin,
harmlessly. Use `NUMSIM_MATERIALS_PLUGIN` and no static initialisers of your own; load only plugins you trust, as
with any shared library.

## Threads

The factory is an unsynchronised map. Load every plugin before the factory is used from several threads:
`load_plugin` while another thread creates materials is a data race. `load_plugin` serialises concurrent
calls to itself (its lock is not recursive: calling it from the registration code of a plugin, which runs under
the lock, deadlocks) and is not for use from a static initialiser.

## A failed commit

The factory cannot undo an insertion. If adding the plugin's materials fails half way (out of memory),
`registration_failed` is thrown and the names added before it stay registered; the plugin stays mapped, so
they remain valid. A name conflict is detected before anything is added.
