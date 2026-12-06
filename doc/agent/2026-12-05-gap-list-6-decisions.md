# Gap list 6: decisions made while building it

The plan is [2026-12-05-gap-list-6-plan.md](2026-12-05-gap-list-6-plan.md); the spec is
[2026-12-05-gap-list-6-spec.md](2026-12-05-gap-list-6-spec.md). Where the plan left a choice open, or turned out
wrong, the builder decided and recorded the decision with what it costs if wrong. This document starts with
Brandon's answers at the plan's licence stops (Tasks 134 and 148). The rulings, the discovery steps and the
deferred minors are added as the phases close.

## Licence stops

### Task 134: the critic's models (answered 2026-12-05)

Brandon confirmed facebook/dinov2-base, google/siglip2-base-patch16-224, THUDM/ImageReward (Decision 2, option b:
the aesthetic slot), yejunliang23/Reward3D and the bert-base-uncased tokenizer. yuvalkirstain/PickScore_v1 stays
unconfirmed and is never fetched. The weights were fetched and sha256-verified (5.1 GB under
`~/BlenderAgent/models`); `tools/agent/critic/licences.json` pins each revision.

### Task 148: the hero base's assets (answered 2026-12-06)

Brandon confirmed all three downloads, on the condition that each source still states its terms, needs no login,
and has about the listed size. Each was checked again on 2026-12-06, before downloading:

| Source | What was checked | Licence |
|---|---|---|
| MPFB2 2.0.18, the add-on's source at tag `v2.0.18` of `github.com/makehumancommunity/mpfb2` (the GitHub release has no zip; the extension site refuses scripted clients) | `src/mpfb/blender_manifest.toml`: version 2.0.18, `blender_version_min = "4.2.0"`, no maximum. `LICENSE.md` at the tag: source GPL-3.0-or-later; assets CC0 1.0; "the MakeHuman team makes no claim whatsoever over output such as: Exports to files … Saved model files". | Code GPL-3.0-or-later. It runs only in a scratch Blender whose user resources are a scratch folder; none of its code enters this repo. |
| MakeHuman system assets, `makehuman_system_assets_cc0.zip` from `files.makehumancommunity.org` | The pack's page lists every asset in it as CC0, 267 MB; the file is 280,737,770 bytes. `static.makehumancommunity.org/about/license.html`: "All core assets are shared under Creative Commons, CC0". | CC0 1.0. No community pack is used (about 30 are CC-BY). |
| Human Base Meshes v1.4.1, `human_base_meshes/human_base_meshes_bundle.blend` from Blender's own repository `projects.blender.org/studio/asset-bundles` (blender.org's download pages refuse scripted clients) | The blender.org listing: v1.4.1, 49 MB, CC0, Blender 4.2 LTS or newer. The repository's LFS object is 49,423,697 bytes, sha256 `5fb27e381f878720099b2eeacaa7092b26d375f42dd97c269b537b2da92e3fc9`, the same at the 2025-09-29 and 2026-01-20 commits and at `main`. Inside, the README says "Version 1.4 … All provided assets are public domain under the CC0 license", and the `Head - Stylized` asset's metadata gives author Julien Kaspar, licence CC0. A stray text block, "License", says "The Rain Rig is released under the Creative Commons Attribution 4.0 license"; the bundle holds no Rain Rig data, and nothing of Rain is used. | CC0 1.0. Only the stylized head is used. |

The downloads are kept under `~/BlenderAgent/asset_sources/`, outside the repository. The system-assets pack
turned out unused: MPFB2's default body is its bundled base mesh at the default macros, and the build targets are
bundled too (both CC0 under MPFB2's `LICENSE.md`, part C). What enters the repository is
`scripts/modules/agent/hero/data/hero_base.blend`, made by `tools/agent/hero/build_base.py`: MPFB2's default body
cut below the head, with 20 build targets as shape keys, and the Human Base Meshes stylized head, its neck opened. Each object
records its source, version, licence and URL (`agent_provenance`), and `hero/data/LICENSES.md` quotes the terms.
