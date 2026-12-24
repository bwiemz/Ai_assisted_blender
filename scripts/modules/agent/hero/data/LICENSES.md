# Licences of the hero base data

`hero_base.blend` holds two meshes, made by `tools/agent/hero/build_base.py` on 2026-12-06. Both
come from sources released under CC0 1.0 Universal
(<https://creativecommons.org/publicdomain/zero/1.0/>). Each object records its source in
`agent_provenance`.

## HeroBase.Body: MPFB2 2.0.18

- **Source:** MPFB2's bundled base mesh and modelling targets, from the add-on's source at tag
  `v2.0.18`: <https://github.com/makehumancommunity/mpfb2/tree/v2.0.18/src/mpfb/data>.
- **Licence:** CC0 1.0. MPFB2's `LICENSE.md` (tag `v2.0.18`), part C:

  > The assets are defined as any data contributing to the output from MPFB. This includes:
  > The base mesh and proxies; Targets and modifiers; […] These assets have been released under
  > CC0 1.0 Universal.

  and part D:

  > As the assets have been released under CC0, there is no limitation on what you can do with
  > this combined output. […] the MakeHuman team makes no claim whatsoever over output such as:
  > Exports to files (FBX, OBJ, DAE, MHX2...); Graphical data generated via scripting or plugins;
  > […] Saved model files.

  MakeHuman's licence page (<https://static.makehumancommunity.org/about/license.html>): "All core
  assets are shared under Creative Commons, CC0".
- **Not used:** MPFB2's code (GPL-3.0-or-later) ran only to build the file; none of it is here.
  No MakeHuman community asset pack is used: about 30 of them are CC-BY.

## HeroBase.Head: Human Base Meshes v1.4.1

- **Source:** Blender Studio's Human Base Meshes asset bundle, the `Head - Stylized` asset
  (`GEO-head_stylized`, by Julien Kaspar), from
  <https://projects.blender.org/studio/asset-bundles/src/commit/3caf5ff0c64ab59a3b99a1a2292a9381d3a3a3d0/human_base_meshes/human_base_meshes_bundle.blend>
  (49,423,697 bytes, sha256 `5fb27e381f878720099b2eeacaa7092b26d375f42dd97c269b537b2da92e3fc9`),
  the bundle that <https://www.blender.org/download/demo-files/> lists as "Human Base Meshes v1.4.1 … CC0".
- **Licence:** CC0 1.0. The bundle's README: "All provided assets are public domain under the CC0
  license." The asset's own metadata: author "Julien Kaspar", licence "CC0".
- **Not used:** the bundle also holds a text block about "The Rain Rig" (CC-BY 4.0). No Rain Rig
  data is in the bundle, and nothing of Rain is used here.
