# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What M_AgentToon's graph compiles for each set of static switches (``build_toon_master.py``), read from
the nodes and links it makes in a stand-in ``unreal``: no Unreal here, and none of its HLSL compiled.
Standard library only::

    python3 tools/agent/unreal/test_toon_master.py
"""

from __future__ import annotations

import ast
import re
import sys
import types
import unittest
from pathlib import Path
from typing import Any, override
from unittest import mock

HERE = Path(__file__).resolve().parent


class Node:
    """One material expression: its class, its properties and what feeds each of its inputs."""

    def __init__(self, kind: str) -> None:
        self.kind: str = kind
        self.values: dict[str, Any] = {}
        self.links: dict[str, Node] = {}

    def set_editor_property(self, name: str, value: object) -> None:
        self.values[name] = value

    def get_name(self) -> str:
        return self.kind


class Names:
    """Any attribute as its own name: Unreal's enums, and its expression classes."""

    def __getattr__(self, name: str) -> str:
        return name


class Library:
    """The material library's calls the builder makes; what feeds the material is ``outputs``."""

    def __init__(self) -> None:
        self.outputs: dict[str, Node] = {}

    def create_material_expression(self, _material: object, kind: str, _x: int, _y: int) -> Node:
        return Node(kind)

    def connect_material_expressions(self, source: Node, _out: str, target: Node, pin: str) -> bool:
        target.links[pin] = source
        return True

    def connect_material_property(self, source: Node, _out: str, prop: str) -> bool:
        self.outputs[prop] = source
        return True

    def set_material_usage(self, _material: object, _usage: object) -> None:
        pass

    def get_material_expression_input_names(self, _node: Node) -> list[str]:
        return []

    def get_material_expression_input_types(self, _node: Node) -> list[int]:
        return []


def color(*rgba: float) -> tuple[float, ...]:
    """Stands in for ``unreal.LinearColor``."""
    return rgba


def silent(_text: str) -> None:
    """Stands in for ``unreal.log``."""


def new_material(_name: str) -> Node:
    """Stands in for the builder's ``empty_material``."""
    return Node("Material")


def builder() -> tuple[types.SimpleNamespace, Library]:
    """``build_toon_master.py``'s globals over a stand-in ``unreal``, its ``main`` not run."""
    library = Library()

    class Unreal(types.ModuleType):
        @override
        def __getattr__(self, name: str) -> object:
            if name == "CustomInput":
                return lambda: Node("CustomInput")
            if name.startswith("MaterialExpression"):
                return name
            return Names()

    fake: Any = Unreal("unreal")
    fake.MaterialEditingLibrary = library
    fake.LinearColor = color
    fake.log = silent
    path = HERE / "build_toon_master.py"
    source = path.read_text(encoding="utf-8")
    namespace: dict[str, Any] = {"__name__": "build_toon_master", "__file__": str(path)}
    with mock.patch.dict(sys.modules, {"unreal": fake}):
        exec(compile(source[:source.index("\ntry:\n    main()")], str(path), "exec"), namespace)  # noqa: S102 (this checkout's)
    namespace["empty_material"] = new_material
    return types.SimpleNamespace(**namespace), library


def compiled(outputs: dict[str, Node], switches: dict[str, bool]) -> list[Node]:
    """The nodes Unreal compiles with the static switches so set: of a switch, the side taken alone."""
    found: list[Node] = []
    waiting = list(outputs.values())
    while waiting:
        node = waiting.pop()
        if any(node is other for other in found):
            continue
        found.append(node)
        if node.kind == "MaterialExpressionStaticSwitchParameter":
            on = switches.get(node.values["parameter_name"], node.values["default_value"])
            waiting.append(node.links[str(on)])
        else:
            waiting += node.links.values()
    return found


class ToonMasterTest(unittest.TestCase):
    master: types.SimpleNamespace = types.SimpleNamespace()
    library: Library = Library()

    @override
    def setUp(self) -> None:
        self.master, self.library = builder()

    def graph(self, **options: Any) -> dict[str, Node]:
        """The toon master's outputs, built anew."""
        self.library.outputs = {}
        _ = self.master.build_toon(dict.fromkeys(self.master.TEXTURES), None, **options)
        return self.library.outputs

    def switches(self, *on: str) -> dict[str, bool]:
        names = (*self.master.FEATURES, "FaceSDF", "AlphaFromAttribute", "AlphaFromBaseColor", "DrawOverHair")
        return {name: name in on for name in names}

    def shade(self, nodes: list[Node]) -> Node:
        return next(n for n in nodes if "agent.toon.shade" in n.values.get("description", ""))

    def test_every_part_is_on_by_default(self) -> None:
        """An instance that sets no feature switch (an export from before them) compiles them all."""
        shade = self.shade(compiled(self.graph(), {}))
        for name in self.master.FEATURES:
            with self.subTest(feature=name):
                switch = shade.links[name]
                self.assertIs(switch.values["default_value"], True)
                self.assertEqual({side: node.values["r"] for side, node in switch.links.items()}, {"True": 1.0, "False": 0.0})

    def test_a_plain_prop_reads_one_uv_channel(self) -> None:
        """With every switch off no other UV channel is read, so none is interpolated; the highlight's
        switch, or the face's or the alpha's, brings them back."""
        outputs = self.graph()

        def channels(*on: str) -> set[int]:
            return {n.values["coordinate_index"] for n in compiled(outputs, self.switches(*on))
                    if n.kind == "MaterialExpressionTextureCoordinate"}

        self.assertEqual(channels(), {0})
        self.assertEqual(channels("UseILM", "UseRamp", "UseRim", "UseHairShadow", "UsePolish"), {0})
        for name in ("UseHighlight", "FaceSDF", "AlphaFromAttribute"):
            with self.subTest(switch=name):
                self.assertEqual(channels(name), {0, 1, 2, 3})

    def test_reserved_parameters_are_declared_and_not_compiled(self) -> None:
        """What the contract holds and the master does not use yet is in the graph, behind a switch no
        contract sets."""
        outputs = self.graph()
        texts = [n.values.get("description", "") for n in compiled(outputs, dict.fromkeys(self.master.FLAGS, True))]
        self.assertNotIn("AgentToon reserved", texts)
        self.assertNotIn(self.master.RESERVED, self.master.FLAGS)
        on = compiled(outputs, {self.master.RESERVED: True})
        self.assertIn("AgentToon reserved", [n.values.get("description", "") for n in on])

    def test_shading_code_and_inputs_agree(self) -> None:
        """Every input of the shading node is read by its code, and each optional texture only inside
        its own switch's branch."""
        code = self.master._SHADE
        shade = self.shade(compiled(self.graph(), {}))
        for name in shade.links:
            self.assertRegex(code, rf"\b{name}\b")
        for feature, texture in (("UseILM", "IlmTex"), ("UsePolish", "PolishTex"), ("UseHairShadow", "HairShadowTex"),
                                 ("UseHighlight", "HighlightTex"), ("FaceMask", "SdfTex")):
            with self.subTest(texture=texture):
                blocks = re.findall(rf"if \({feature} > 0\.5\)\s*\{{(.*?)\}}", code, re.DOTALL)
                self.assertEqual(sum(block.count(f"Texture2DSample({texture},") for block in blocks), 1)
                self.assertEqual(code.count(f"Texture2DSample({texture},"), 1)

    def test_unlit_master_shades_alike(self) -> None:
        """The master toon_variants.py measures has the same shading on an unlit BSDF, and no Toon BSDF."""
        lit = compiled(self.graph(), {})
        unlit = compiled(self.graph(asset="M_AgentToonUnlit", unlit=True), {})
        kinds = {n.kind for n in unlit}
        self.assertIn("MaterialExpressionSubstrateUnlitBSDF", kinds)
        self.assertNotIn("MaterialExpressionSubstrateToonBSDF", kinds)
        self.assertEqual(self.shade(unlit).values["code"], self.shade(lit).values["code"])
        self.assertEqual(set(self.library.outputs), {"MP_FRONT_MATERIAL", "MP_OPACITY_MASK"})

    def test_variants_name_the_master_s_switches(self) -> None:
        """toon_variants.py turns on switches the master has, and one variant turns on every feature."""
        tree = ast.parse((HERE / "toon_variants.py").read_text(encoding="utf-8"))
        found = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "VARIANTS")
        for variant, on in found.items():
            with self.subTest(variant=variant):
                self.assertLessEqual(set(on), set(self.master.FLAGS))
        self.assertEqual(set(found["everything"]), {*self.master.FEATURES, "FaceSDF"})


if __name__ == "__main__":
    _ = unittest.main()
