# Material plugins

A plugin is a material compiled into a shared library of its own, for a running program to load. Before a program
uses one it compares the plugin's stamp, plain data that describes how the plugin was built, with its own,
then runs the plugin's probe, which shows whether the two share one C++ runtime and their type information.

## How a plugin is checked

### The stamp

The stamp (`plugin/plugin_abi.h`, checked by `plugin/stamp_check.h`) holds the plugin ABI version (checked first)
and a plugin *interface* version, which is bumped by hand whenever `material_interface`, `material_base`, the
property classes or anything else the two share changes in a way the layout table cannot see (a new virtual
function, another meaning of a member); it tells two commits of one library version apart and still works
without CMake, where the numsim-materials and numsim-core versions read "unknown".

Then: the compiler (GCC and Clang by major version; MSVC by toolset generation, `v14x` for `_MSC_VER` 1900 to 1999,
Visual Studio 2015 and later, which share one binary interface), the standard library and its ABI-changing settings
(`_GLIBCXX_USE_CXX11_ABI`, `_GLIBCXX_DEBUG`, libc++'s ABI version, MSVC's `/MD` or `/MT`, `_DEBUG` and
`_ITERATOR_DEBUG_LEVEL`), the sanitizer, `NUMSIM_MATERIALS_DEBUG_CHECKS`, the versions of numsim-materials,
numsim-core and tmech (tmech's is read from the headers the stamp is compiled against; numsim-core's is the version
its package or source tree declares, else a numeric tag, else "unknown"), the traits policy, and a table with the
size and alignment of the types that cross: tmech tensors of rank 1 to 4, the properties, the material interface,
the handlers, the factory, the probe's data and the registrar.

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
