# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Measure what each kind of toon asset pays for in Unreal Editor 5.9: the shader instructions of
``M_AgentToon`` with only the static switches on that such an asset's export turns on (``VARIANTS``),
and of the same shading on a Substrate Unlit BSDF (``M_AgentToonUnlit``, which only this script makes).
Run it inside the editor with a renderer (materials only compile with one)::

    python3 -c "import sys; sys.path.insert(0, 'tools/agent/unreal'); import ue; from pathlib import Path; \\
        run = ue.run_script(ue.make_project(Path('~/BlenderAgent/ue/AgentCheck').expanduser()), \\
        Path('tools/agent/unreal/toon_variants.py').resolve(), render=True); \\
        lines = run.log.read_text(encoding='utf-8', errors='replace').splitlines(); \\
        print(*[r for r in ue.results(lines) if r.get('step') in ('variant', 'variants')], sep='\\n')"

or from the editor's Output Log (``py "<this file>"``). It builds every master first
(``build_toon_master.py`` beside it), then one instance a variant and a master in
``/Game/BlenderAgent/Variants``, and reports each through an ``AGENT_UE {json}`` log line
(``ue.results``): ``step`` "variant", ``master``, ``variant``, ``flags`` (the switches on),
``pixel_instructions``, ``vertex_instructions``, ``samplers`` and ``texture_samples``, or ``error``;
last, ``step`` "variants" and ``ok``: every one measured.

The two masters differ in more than their cost. The Toon BSDF writes the surface's normals to the
scene's buffers, which ``M_AgentPostOutline``'s normal edges, ambient occlusion and Lumen read; an
unlit surface has none there. The colour is the same: it is all emissive in both.
"""

# pyright: basic

import json
from pathlib import Path

import unreal

HERE = Path(__file__).resolve().parent
FOLDER = "/Game/BlenderAgent/Variants"
UNLIT = "M_AgentToonUnlit"
LIBRARY = unreal.MaterialEditingLibrary

#: Each kind of asset and the switches an export of one turns on (``agent.toon.feature_flags``;
#: ``FaceSDF`` with a face SDF, ``AlphaFromBaseColor`` with a cut-out).
VARIANTS = {
    "plain (building, prop, eyes)": (),
    "polished building or prop": ("UsePolish",),
    "prop with an ILM": ("UseILM",),
    "foliage": ("AlphaFromBaseColor",),
    "clothes, skin": ("UseILM", "UseRamp", "UseRim"),
    "hair": ("UseILM", "UseRamp", "UseRim", "UseHighlight"),
    "face": ("FaceSDF", "UseILM", "UseRamp", "UseHairShadow"),
    "everything": ("FaceSDF", "UseILM", "UseRamp", "UseRim", "UseHighlight", "UseHairShadow", "UsePolish"),
}


def report(**values):
    """One ``AGENT_UE {json}`` line for ``ue.results``."""
    unreal.log("AGENT_UE " + json.dumps(values, sort_keys=True))


def masters():
    """``build_toon_master.py`` run, every master built by it; its globals."""
    path = HERE / "build_toon_master.py"
    namespace = {"__file__": str(path), "__name__": "__agent_import__"}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)  # noqa: S102 (this folder's own script)
    return namespace


def instance(name, parent, on, switches):
    """Material instance ``name`` of ``parent`` with the ``switches`` in ``on`` on and the others off,
    Masked where one cuts by an alpha, as an export's instance is."""
    path = f"{FOLDER}/{name}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        made = unreal.load_asset(path)
    else:
        made = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, FOLDER, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    LIBRARY.set_material_instance_parent(made, parent)
    for switch in switches:
        LIBRARY.set_material_instance_static_switch_parameter_value(made, switch, switch in on)
    cut = any(switch.startswith("AlphaFrom") for switch in on)
    overrides = made.get_editor_property("base_property_overrides")
    overrides.set_editor_property("override_blend_mode", cut)
    overrides.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED if cut else unreal.BlendMode.BLEND_OPAQUE)
    made.set_editor_property("base_property_overrides", overrides)
    LIBRARY.update_material_instance(made)
    return made


def measure(material):
    """``get_statistics``' counts for ``material``, or the ``error`` it raised (a failed compile)."""
    try:
        stats = LIBRARY.get_statistics(material)
    except Exception as ex:  # noqa: BLE001 (unreal raises a bare Exception for a script error)
        return {"error": f"{type(ex).__name__}: {ex}"}
    counts = {key: int(stats.get_editor_property(name)) for key, name in (
        ("pixel_instructions", "num_pixel_shader_instructions"),
        ("vertex_instructions", "num_vertex_shader_instructions"),
        ("samplers", "num_samplers"), ("texture_samples", "num_pixel_texture_samples"))}
    return counts if counts["pixel_instructions"] > 0 else {**counts, "error": "no pixel shader was compiled"}


def main():
    """Every variant of both masters measured and reported; the ``variants`` step last."""
    built = masters()
    lit = unreal.load_asset(f"{built['FOLDER']}/{built['TOON']}")
    unlit = built["build_toon"](built["default_textures"](), built["toon_profile"](), asset=UNLIT, unlit=True)
    built["compile_and_save"](unlit)
    switches = [*built["FEATURES"], "FaceSDF", "AlphaFromAttribute", "AlphaFromBaseColor"]
    ok = True
    for parent in (lit, unlit):
        for number, (variant, on) in enumerate(VARIANTS.items()):
            found = measure(instance(f"MI_{parent.get_name()}_{number}", parent, on, switches))
            ok = ok and "error" not in found
            report(step="variant", master=parent.get_name(), variant=variant, flags=list(on), **found)
    report(step="variants", ok=ok)


try:
    main()
except Exception as ex:  # reported; raised again, the runner quits with exit code 1
    unreal.log_error(f"toon_variants failed: {type(ex).__name__}: {ex}")
    report(step="variants", ok=False, error=f"{type(ex).__name__}: {ex}")
    raise
