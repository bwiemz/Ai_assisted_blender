# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave operators and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false

"""
What of Blender the toolkit names is there in this one: operators with the settings and choices given to them, types,
nodes and their sockets, modifiers and constraints, wherever they stand in the code, run by another test or not.
Blender renames and drops these from version to version; here each one that is gone is told with its places.
"""

import ast
import re
import unittest
from collections.abc import Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import bpy

SOURCE = Path(__file__).resolve().parents[3]
FOLDERS = ("scripts/modules/agent", "scripts/modules/agent_labels", "scripts/modules/agent_generator",
           "scripts/addons_core/agent_bridge")
#: Files that run elsewhere: in Unreal's Python, or in another Blender.
ELSEWHERE = ("export/_unreal.py", "export/_sync_ue.py")
NODE = re.compile(r"(Shader|Geometry|Function|Compositor|Texture)Node[A-Z]\w*")
#: What makes a thing of a type that is an argument: the collection's name, the class with the types, the argument.
MAKERS = {"modifiers": ("Modifier", 1), "constraints": ("Constraint", 0)}
#: The trees there are nodes of.
TREES = ("ShaderNodeTree", "GeometryNodeTree", "CompositorNodeTree", "TextureNodeTree")
#: What the toolkit gives a node group a socket of its own with, the name first.
SOCKET_MAKERS = ("new_socket", "Input", "Output")


def chain(node: ast.AST) -> tuple[str, ...]:
    """``bpy.ops.mesh.delete`` as its names; () for anything else."""
    names: list[str] = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    return (*reversed([*names, node.id]),) if isinstance(node, ast.Name) else ()


def choices(prop: Any) -> set[str]:
    """What an enum can be; nothing where that depends on the scene."""
    return {item.identifier for item in prop.enum_items_static}


def given(node: ast.AST) -> set[str]:
    """The texts a value is, or can be: ``'A'``, ``{'A', 'B'}``, ``'A' if x else 'B'``."""
    if isinstance(node, ast.IfExp):
        return given(node.body) | given(node.orelse)
    if isinstance(node, ast.Set):
        return {text for each in node.elts for text in given(each)}
    return {node.value} if isinstance(node, ast.Constant) and isinstance(node.value, str) else set()


def operator(names: tuple[str, ...], call: ast.Call | None) -> Iterator[str]:
    """What is wrong with the use of an operator."""
    title = ".".join(names)
    try:
        rna = getattr(getattr(bpy.ops, names[2]), names[3]).get_rna_type()
    except KeyError:
        yield f"no operator {title}"
        return
    for setting in call.keywords if call else ():
        if setting.arg is None:
            continue
        prop = rna.properties.get(setting.arg)
        if prop is None:
            yield f"{title} has no {setting.arg}"
        elif prop.type == 'ENUM' and choices(prop):
            for text in sorted(given(setting.value) - choices(prop)):
                yield f"{title}: {setting.arg} cannot be {text!r}"


def maker(call: ast.Call) -> Iterator[str]:
    """What is wrong with ``obj.modifiers.new(name, 'TYPE')`` and the like."""
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "new"
            and isinstance(call.func.value, ast.Attribute) and call.func.value.attr in MAKERS):
        return
    kind, place = MAKERS[call.func.value.attr]
    named = [each.value for each in call.keywords if each.arg == "type"] + call.args[place:place + 1]
    known = choices(getattr(bpy.types, kind).bl_rna.properties["type"])
    for text in sorted({text for each in named for text in given(each)} - known):
        yield f"no {kind.lower()} {text!r}"


def sockets() -> set[str]:
    """The name and identifier of every socket a new node of any kind has; the one of a picture's layers, with its mist, which
    it has once a view layer is to render that."""
    names: set[str] = set()
    layer = bpy.context.view_layer
    before, layer.use_pass_mist = layer.use_pass_mist, True
    for kind in TREES:
        tree: Any = bpy.data.node_groups.new("Sockets", kind)
        for name in filter(NODE.fullmatch, dir(bpy.types)):
            try:
                node = tree.nodes.new(name)
            except RuntimeError:  # not of this tree
                continue
            names.update(text for each in (*node.inputs, *node.outputs) for text in (each.name, each.identifier))
        bpy.data.node_groups.remove(tree)
    layer.use_pass_mist = before
    return names


def own_sockets(tree: ast.AST) -> set[str]:
    """The names a file gives sockets of its own node groups."""
    return {text for node in ast.walk(tree) if isinstance(node, ast.Call) and node.args
            and (node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")) in SOCKET_MAKERS
            for text in given(node.args[0])}


def socket(node: ast.Subscript, known: Collection[str]) -> Iterator[str]:
    """What is wrong with ``node.inputs["Name"]`` and the like."""
    if isinstance(node.value, ast.Attribute) and node.value.attr in {"inputs", "outputs"}:
        for text in sorted(given(node.slice) - set(known)):
            yield f"no node has a socket {text!r}"


def faults(tree: ast.AST, known: Collection[str]) -> Iterator[tuple[int, str]]:
    """The line and what is wrong of each thing a file names that this Blender does not have; ``known``: the sockets."""
    calls = {id(node.func): node for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for fault in maker(node):
                yield node.lineno, fault
        elif isinstance(node, ast.Subscript):
            for fault in socket(node, known):
                yield node.lineno, fault
        elif isinstance(node, ast.Attribute):
            names = chain(node)
            if len(names) == 4 and names[:2] == ("bpy", "ops") and names[2] != "agent_bridge":
                for fault in operator(names, calls.get(id(node))):
                    yield node.lineno, fault
            elif len(names) == 3 and names[:2] == ("bpy", "types") and not hasattr(bpy.types, names[2]):
                yield node.lineno, f"no bpy.types.{names[2]}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and NODE.fullmatch(node.value) \
                and not hasattr(bpy.types, node.value):
            yield node.lineno, f"no node {node.value}"


def found(folders: Sequence[str]) -> Mapping[str, list[str]]:
    """What is not there: what is wrong, and the places with it."""
    files = {path: ast.parse(path.read_text(encoding="utf-8")) for name in folders
             for path in sorted((SOURCE / name).rglob("*.py")) if not path.as_posix().endswith(ELSEWHERE)}
    known = sockets().union(*map(own_sockets, files.values()))
    gone: dict[str, list[str]] = {}
    for path, tree in files.items():
        for line, fault in faults(tree, known):
            gone.setdefault(fault, []).append(f"{path.relative_to(SOURCE).as_posix()}:{line}")
    return gone


class BlenderApiTest(unittest.TestCase):
    def test_all_that_is_named_is_there(self) -> None:
        for fault, places in found(FOLDERS).items():
            with self.subTest(fault):
                self.fail(f"{fault}: {', '.join(places)}")

    def test_what_is_gone_is_found(self) -> None:
        code = '''
bpy.ops.mesh.primitive_cube_add(size=2.0, sizes=3)
bpy.ops.mesh.no_such_operator()
bpy.ops.mesh.select_all(action='SELECT' if x else 'EVERYTHING')
bpy.ops.mesh.select_all(**settings)
poll = bpy.ops.object.gone.poll()
isinstance(x, bpy.types.Mesh | bpy.types.NoSuchType)
tree.nodes.new("ShaderNodeBsdfPrincipled"), tree.nodes.new("ShaderNodeGone")
obj.modifiers.new("Bevel", 'BEVEL'), obj.modifiers.new("Gone", 'GONE'), obj.modifiers.new(name="x", type='LOST')
obj.constraints.new('COPY_LOCATION'), obj.constraints.new(type='GONE')
group.new_socket("Mine", in_out='INPUT')
node.inputs["Base Color"], node.inputs["Mine"], node.outputs["Gone" if x else "Color"], node.inputs[name], words["Gone"]
'''
        tree = ast.parse(code)
        self.assertEqual(sorted(faults(tree, sockets() | own_sockets(tree))), [
            (2, "bpy.ops.mesh.primitive_cube_add has no sizes"),
            (3, "no operator bpy.ops.mesh.no_such_operator"),
            (4, "bpy.ops.mesh.select_all: action cannot be 'EVERYTHING'"),
            (6, "no operator bpy.ops.object.gone"),
            (7, "no bpy.types.NoSuchType"),
            (8, "no node ShaderNodeGone"),
            (9, "no modifier 'GONE'"), (9, "no modifier 'LOST'"),
            (10, "no constraint 'GONE'"),
            (12, "no node has a socket 'Gone'")])


if __name__ == "__main__":
    unittest.main()
