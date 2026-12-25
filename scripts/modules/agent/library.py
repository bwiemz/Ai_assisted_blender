# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
A local asset library: a folder of assets an agent adds, finds and reuses. Each asset is a
``.blend`` holding one collection marked as a Blender asset (in a Blender asset catalog), a TOON
thumbnail and an entry in ``index.json`` with what a search needs: kind, tags, description,
triangles, bounds, materials, the images it uses, a geometry hash (no asset twice) and a shape
signature (``similar``). Point a Blender asset library at the folder and the Asset Browser shows
the same assets in the same catalogs.

Layout of ``root``: ``index.json``, ``blender_assets.cats.txt``, ``assets/<name>.blend``,
``thumbs/<name>.png``, and ``.lock``, which an adding or removing ``Library`` holds so that
another (in this Blender or another process) waits for it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from collections import Counter
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from agent_labels import locks

from ._numbers import finite, number, real, shown, whole
from ._result import returns
from .reference import silhouette
from .snapshot import SKIP_ATTRIBUTE, multiview

__all__ = ("CATALOGS", "INDEX", "LIBRARY_FORMAT", "Library")

#: ``index.json``'s "format".
LIBRARY_FORMAT = "AGENT_LIBRARY"
#: The index file in a library's root.
INDEX = "index.json"
#: Blender's asset catalog file in a library's root.
CATALOGS = "blender_assets.cats.txt"

_HEADER = (
    "# This is an Asset Catalog Definition file for Blender.\n"
    "#\n"
    "# Empty lines and lines starting with `#` will be ignored.\n"
    "# The first non-ignored line should be the version indicator.\n"
    '# Other lines are of the format "UUID:catalog/path/for/assets:simple catalog name"\n'
    "\n"
    "VERSION 1\n"
    "\n"
)
_LOCK = ".lock"  # held while adding or removing
_GEOMETRY = frozenset({'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'})  # objects with a mesh to measure
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]*")  # an asset name is also its file name
_LONGEST = 200  # characters in a new asset's name: its files' temporary names add about 20
_WINDOWS = 259  # characters in a whole path there
_NO_CATALOG = "00000000-0000-0000-0000-000000000000"  # Blender's catalog_id for none
_LINKED: dict[str, tuple[int, int]] = {}  # an asset file linked this session: its (mtime_ns, size) then
_THUMB = 256  # thumbnail pixels
_SHAPE_VIEWS = ("front", "right", "top")
_SHAPE_SIZE = 128  # silhouette pixels for the shape signature
_SHAPE_LENGTH = 3 + 3 * len(_SHAPE_VIEWS)  # bounds ratios, then 3 moments a view
_ENTRY = ("name", "kind", "tags", "description", "catalog", "catalog_id", "collection", "file", "thumbnail",
          "triangles", "bounds", "materials", "images", "hash", "shape")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


def _words(text: str) -> list[str]:
    """Lower-case words of ``text``, CamelCase and snake_case split."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _text(value: object, arg: str, *, empty: bool = True) -> str:
    """``value`` as text (not blank unless ``empty``), else an error naming ``arg``."""
    if not isinstance(value, str):
        raise TypeError(f"{arg} must be text, not {shown(value)}")
    if not empty and not value.strip():
        raise ValueError(f"{arg} must not be empty")
    return value


def _tags(value: object) -> list[str]:
    if isinstance(value, str | bytes | Mapping) or not isinstance(value, Iterable):
        raise TypeError(f"tags must be a list of words, not {shown(value)}")
    tags: list[str] = []
    for tag in value:
        if not isinstance(tag, str) or not tag.strip() or ":" in tag:
            raise ValueError(f"tags must be non-empty words (no ':'), not {shown(tag)}")
        if tag.strip() not in tags:
            tags.append(tag.strip())
    return tags


def _catalog(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"catalog must be a path such as 'props/street', not {shown(value)}")
    parts = value.split("/")
    if not value or any(not part.strip() or part != part.strip() or part in (".", "..") for part in parts) \
            or re.search(r"[:\\\x00-\x1f\x7f]", value):
        raise ValueError(f"catalog must be a path such as 'props/street' (no empty, '.' or '..' parts, ':', '\\' "
                         f"or control characters), not {value!r}")
    return value


def _objects(value: object) -> tuple[list[bpy.types.Object], bpy.types.Collection | None]:
    """The objects ``value`` gives (a collection, an object, or a list of objects or names), and
    the collection when it is one."""
    if isinstance(value, bpy.types.Collection):
        return list(value.all_objects), value
    if isinstance(value, bpy.types.Object):
        return [value], None
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise TypeError(f"objects_or_collection must be a collection, an object or a list of objects (or their names), "
                        f"not {shown(value)}")
    found: dict[str, bpy.types.Object] = {}
    for item in value:
        if isinstance(item, str):
            obj = bpy.data.objects.get(item)
            if obj is None:
                raise ValueError(f"objects_or_collection names {item!r}, which is no object")
        elif isinstance(item, bpy.types.Object):
            obj = item
        else:
            raise TypeError(f"objects_or_collection must hold objects or their names, not {shown(item)}")
        _ = found.setdefault(obj.name_full, obj)  # a linked object may share a name with one of the file's own
    return list(found.values()), None


def _geometry(objects: Sequence[bpy.types.Object]) -> tuple[list[tuple[Floats, Ints, Ints]], int]:
    """Each geometry object's evaluated vertices in world space, its edges (vertex pairs) and its
    faces' sizes, and the total of triangles; an outline shell (points flagged with
    ``snapshot.SKIP_ATTRIBUTE``) left out of all of them, as ``style`` counts triangles. The
    objects must be in the view layer (``_staged``), or they are read unevaluated."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    pieces: list[tuple[Floats, Ints, Ints]] = []
    count = 0
    for obj in objects:
        if obj.type not in _GEOMETRY:
            continue
        source = obj.evaluated_get(depsgraph)
        mesh = source.to_mesh()
        if mesh is None:
            source.to_mesh_clear()
            continue
        try:
            mesh.calc_loop_triangles()
            co = np.zeros(len(mesh.vertices) * 3)
            mesh.vertices.foreach_get("co", co)
            tris = np.zeros(len(mesh.loop_triangles) * 3, dtype=np.int64)
            mesh.loop_triangles.foreach_get("vertices", tris)
            edges = np.zeros(len(mesh.edges) * 2, dtype=np.int64)
            mesh.edges.foreach_get("vertices", edges)
            corners = np.zeros(len(mesh.loops), dtype=np.int64)
            mesh.loops.foreach_get("vertex_index", corners)
            sizes = np.zeros(len(mesh.polygons), dtype=np.int64)
            mesh.polygons.foreach_get("loop_total", sizes)
            skipped = np.zeros(len(mesh.vertices), dtype=np.bool_)
            flag = next((a for a in mesh.attributes if a.name == SKIP_ATTRIBUTE), None)
            if flag is not None and flag.domain == 'POINT' and flag.data_type == 'BOOLEAN':
                cast(bpy.types.BoolAttribute, flag).data.foreach_get("value", skipped)
            world = np.array(source.matrix_world, dtype=np.float64)
        finally:
            source.to_mesh_clear()
        points, triangles, links = co.reshape(-1, 3), tris.reshape(-1, 3), edges.reshape(-1, 2)
        if skipped.any():
            kept = ~skipped
            renumbered = np.cumsum(kept) - 1
            triangles = triangles[kept[triangles].all(axis=1)]
            links = renumbered[links[kept[links].all(axis=1)]]
            if len(sizes):
                starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
                sizes = sizes[np.add.reduceat(skipped[corners].astype(np.int64), starts) == 0]
            points = points[kept]
        count += len(triangles)
        if len(points):
            pieces.append((points @ world[:3, :3].T + world[:3, 3], links, sizes))
    return pieces, count


def _sorted_rows(rows: Ints) -> bytes:
    """``rows`` in lexicographic order, as bytes: the same whatever order they come in."""
    if not len(rows):
        return b""
    return np.ascontiguousarray(rows[np.lexsort(rows.T[::-1])]).tobytes()


def _fingerprint(pieces: Sequence[tuple[Floats, Ints, Ints]], low: Floats) -> str:
    """A hash of the geometry where it stands relative to its bounds (so a moved copy matches, to
    0.1 mm): each mesh's vertex positions, its edges (as pairs of positions) and how many faces
    of each size it has, every one as a set. Nothing depends on the order of meshes, vertices,
    edges or faces, which the same build need not repeat."""
    digests: list[str] = []
    for co, edges, sizes in pieces:
        at = np.round((co - low) * 1e4).astype(np.int64)
        ends = at[edges]  # (E, 2, 3)
        differ = ends[:, 0] - ends[:, 1]
        first = differ[np.arange(len(differ)), np.argmax(differ != 0, axis=1)] if len(differ) else differ[:, 0]
        ordered = np.where((first > 0)[:, None, None], ends[:, ::-1], ends).reshape(-1, 6)
        counts = np.bincount(sizes) if len(sizes) else np.zeros(0, dtype=np.int64)
        digests.append(hashlib.sha256(_sorted_rows(at) + b"|" + _sorted_rows(ordered) + b"|" +
                                      counts.astype(np.int64).tobytes()).hexdigest())
    return hashlib.sha256("".join(sorted(digests)).encode("ascii")).hexdigest()


def _moments(mask: npt.NDArray[np.bool_]) -> list[float]:
    """A silhouette's shape, whatever its size or place: its first two Hu moment invariants, as
    spread (log10 of the first over a disc's, halved: 0 for a disc) and elongation (the second's
    root over the first: 0 round, 1 a line), and the share of its box it fills. (The higher
    invariants are near zero for the symmetric shapes most props have: their logs are noise.)"""
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        return [0.0, 0.0, 0.0]
    y, x = rows.astype(np.float64), columns.astype(np.float64)
    area = float(len(x))
    dx, dy = x - x.mean(), y - y.mean()

    def eta(p: int, q: int) -> float:
        return float((dx ** p * dy ** q).sum()) / area ** (1 + (p + q) / 2)

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    first = max(n20 + n02, 1e-12)
    second = (n20 - n02) ** 2 + 4.0 * n11 ** 2
    box = float((x.max() - x.min() + 1.0) * (y.max() - y.min() + 1.0))
    return [0.5 * math.log10(first * 2.0 * math.pi), math.sqrt(second) / first, area / box]


def _shape(objects: Sequence[bpy.types.Object], size: Floats) -> list[float]:
    """A shape signature: the bounds' extents over the largest (sorted), then each view's
    silhouette moments (``_moments``)."""
    largest = max(float(size.max()), 1e-9)
    ratios = sorted((float(s) / largest for s in size), reverse=True)
    meshes = [obj for obj in objects if obj.type == 'MESH']
    moments = [m for view in _SHAPE_VIEWS
               for m in _moments(silhouette(meshes, view, origin="BOTTOM", size=_SHAPE_SIZE))]
    return [*ratios, *moments]


def _images(objects: Sequence[bpy.types.Object]) -> list[str]:
    """The images the objects' materials and geometry-node modifiers use (file paths, or names
    of packed or made ones); an error naming one whose pixels are not saved anywhere."""
    found: set[str] = set()
    seen: set[int] = set()  # trees by pointer: every material's own tree has the same name

    def take(image: object) -> None:
        if not isinstance(image, bpy.types.Image):
            return
        if image.is_dirty and image.packed_file is None:
            raise ValueError(f"objects_or_collection uses the image {image.name!r}, whose pixels are only in "
                             f"memory (painted, baked or made, not saved): save or pack it first, or the asset "
                             f"would hold it blank")
        found.add(bpy.path.abspath(image.filepath) if image.filepath and not image.packed_file else image.name)

    def walk(tree: bpy.types.NodeTree | None) -> None:
        if tree is None or tree.as_pointer() in seen:
            return
        seen.add(tree.as_pointer())
        for node in tree.nodes:
            take(getattr(node, "image", None))
            for socket in node.inputs:
                if socket.type == 'IMAGE':  # geometry nodes take their images on sockets
                    take(getattr(socket, "default_value", None))
            group = getattr(node, "node_tree", None)
            if isinstance(group, bpy.types.NodeTree):
                walk(group)

    for material in _materials(objects):
        walk(material.node_tree)
    for obj in objects:
        for modifier in obj.modifiers:
            if isinstance(modifier, bpy.types.NodesModifier):
                walk(modifier.node_group)
                # The group's inputs, an image among them (Blender 5.3 keeps them here, not as ID
                # properties).
                inputs = getattr(cast(Any, modifier).properties, "inputs", None)  # None without a group
                for each in inputs.bl_rna.properties if inputs is not None else ():
                    if each.type == 'POINTER' and each.identifier != "rna_type":
                        take(getattr(getattr(inputs, each.identifier), "value", None))
    return sorted(found)


def _materials(objects: Sequence[bpy.types.Object]) -> list[bpy.types.Material]:
    found: dict[str, bpy.types.Material] = {}
    for obj in objects:
        for slot in obj.material_slots:
            if slot.material is not None:
                found.setdefault(slot.material.name, slot.material)
    return [found[name] for name in sorted(found)]


def _mode() -> int:
    """The permissions a new file gets here (``0o666`` less the umask): ``mkstemp`` makes its
    files private, which a shared library folder must not be."""
    mask = os.umask(0)
    _ = os.umask(mask)
    return 0o666 & ~mask


def _replace(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` whole or not at all (a temporary file renamed over it)."""
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            _ = stream.write(data)
        os.chmod(temporary, _mode())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _folders(folders: Sequence[Path]) -> list[Path]:
    """Make ``folders`` and any parents missing: the folders made, outermost first."""
    made: list[Path] = []
    for folder in folders:
        missing: list[Path] = []
        while not folder.exists():
            missing.append(folder)
            folder = folder.parent
        for each in reversed(missing):
            each.mkdir()
            made.append(each)
    return made


@contextmanager
def _locked(root: Path) -> Generator[None]:
    """The library's lock for the duration: another ``Library`` adding or removing, in this
    process or another, waits for it (a lock on ``root/.lock``)."""
    with open(root / _LOCK, "ab") as stream:
        _ = locks.lock(stream.fileno(), wait=True)
        try:
            yield
        finally:
            locks.unlock(stream.fileno())


@contextmanager
def _staged(objects: Sequence[bpy.types.Object]) -> Generator[None]:
    """The objects in the view layer for the duration, so they evaluate (modifiers, where they
    stand) and draw although their own collections are not in it, are excluded, or they are
    disabled in viewports or hidden: a temporary collection in the scene holds them. Afterwards
    all is as it was."""
    holder = bpy.data.collections.new("agent_library_staging")
    bpy.context.scene.collection.children.link(holder)
    disabled = [obj for obj in objects if obj.hide_viewport]
    hidden: list[bpy.types.Object] = []
    try:
        for obj in objects:
            holder.objects.link(obj)
        for obj in disabled:
            obj.hide_viewport = False
        hidden = [obj for obj in objects if obj.hide_get()]
        for obj in hidden:
            obj.hide_set(False)
        yield
    finally:
        for obj in hidden:
            obj.hide_set(True)
        for obj in disabled:
            obj.hide_viewport = True
        bpy.data.collections.remove(holder)


def _no_constant(text: str) -> float:
    raise ValueError(f"{text} is not a number JSON allows")


def _point(value: object) -> bool:
    return isinstance(value, list) and len(cast(list[object], value)) == 3 and \
        all(real(v) and finite(v) for v in cast(list[object], value))


def _flaw(item: object) -> str | None:
    """What is wrong with an index entry (the key at fault), or None. Its files must be where its
    name puts them: an index never sends a path outside the library."""
    if not isinstance(item, dict):
        return "kind of value"
    entry = cast(dict[str, object], item)
    name = entry.get("name")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        return "name"
    checks: list[tuple[str, bool]] = [
        ("file", entry.get("file") == f"assets/{name}.blend"),
        ("thumbnail", entry.get("thumbnail") == f"thumbs/{name}.png"),
        *((key, isinstance(entry.get(key), str)) for key in ("kind", "description", "collection")),
        *((key, entry.get(key) is None or isinstance(entry.get(key), str)) for key in ("catalog", "catalog_id")),
        *((key, isinstance(entry.get(key), list) and all(isinstance(v, str) for v in cast(list[object], entry[key])))
          for key in ("tags", "materials", "images")),
        ("triangles", isinstance(entry.get("triangles"), int) and not isinstance(entry.get("triangles"), bool)
         and cast(int, entry.get("triangles")) >= 0),
        ("bounds", isinstance(entry.get("bounds"), dict)
         and all(_point(cast(dict[str, object], entry["bounds"]).get(k)) for k in ("min", "max", "size"))),
        ("hash", isinstance(entry.get("hash"), str) and bool(_DIGEST.fullmatch(cast(str, entry.get("hash"))))),
        ("shape", isinstance(entry.get("shape"), list) and len(cast(list[object], entry["shape"])) == _SHAPE_LENGTH
         and all(real(v) and finite(v) for v in cast(list[object], entry["shape"]))),
    ]
    return next((key for key, ok in checks if not ok), None)


class Library:
    """
    A local asset library in the folder ``root`` (made on the first ``add``).

    :param root: The library's folder (``//`` is the saved .blend file's folder).
    :raises TypeError: For a root that is not text.
    :raises ValueError: For an empty root, a file in its place, an index this module did not
        write, or a root starting ``//`` while the .blend file is not saved.
    """

    def __init__(self, root: str) -> None:
        if not isinstance(cast(object, root), str):
            raise TypeError(f"root must be a folder's path, not {shown(root)}")
        if not root.strip():
            raise ValueError("root must name a folder, not ''")
        if root.startswith("//") and not bpy.data.filepath:
            raise ValueError(f"root {root!r} is relative to the .blend file, which is not saved: save it first or "
                             f"give a full path")
        self.root: Path = Path(bpy.path.abspath(root)).expanduser()
        if self.root.exists() and not self.root.is_dir():
            raise ValueError(f"root {root!r} is a file, not a folder")
        _ = self._index()

    # -- Files --------------------------------------------------------------------------------

    @property
    def longest(self) -> int:
        """The most characters a new asset's name can have: fewer on Windows, where a whole path is limited."""
        if os.name != "nt":
            return _LONGEST
        return max(0, min(_LONGEST, _WINDOWS - len(str(self.root / "assets" / "..blend.12345678.blend@"))))

    def _index(self) -> dict[str, Any]:
        """The index, every entry checked (an error naming the index file for a damaged one)."""
        path = self.root / INDEX
        if not path.is_file():
            return {"format": LIBRARY_FORMAT, "entries": []}
        try:
            index: object = json.loads(path.read_text(encoding="utf-8"), parse_constant=_no_constant)
        except (OSError, ValueError) as error:
            raise ValueError(f"root {str(self.root)!r} has an {INDEX} that cannot be read: {error}") from None
        if not isinstance(index, dict) or cast(dict[str, Any], index).get("format") != LIBRARY_FORMAT:
            raise ValueError(f"root {str(self.root)!r} has an {INDEX} this module did not write")
        entries = cast(dict[str, Any], index).get("entries")
        listed = cast(list[object], entries) if isinstance(entries, list) else None
        if listed is None:
            raise ValueError(f"root {str(self.root)!r} has a damaged {INDEX}: its entries are not a list")
        for i, item in enumerate(listed):
            flaw = _flaw(item)
            if flaw is not None:
                raise ValueError(f"root {str(self.root)!r} has a damaged {INDEX}: entry {i} has a bad {flaw!r} "
                                 f"(fix the entry, or remove it and its files)")
        return cast(dict[str, Any], index)

    def _write_index(self, index: dict[str, Any]) -> None:
        _replace(self.root / INDEX, json.dumps(index, indent=2, allow_nan=False).encode("utf-8"))

    def _catalogs(self) -> tuple[list[str], dict[str, str]]:
        """The catalog file's lines and its {path: UUID}."""
        path = self.root / CATALOGS
        lines: list[str] = path.read_text(encoding="utf-8").splitlines() if path.is_file() else [*_HEADER.splitlines()]
        found: dict[str, str] = {}
        for line in lines:
            if line and not line.startswith("#") and not line.startswith("VERSION") and line.count(":") >= 2:
                identifier, catalog, _simple = line.split(":", 2)
                _ = found.setdefault(catalog, identifier)  # a path listed twice: its first catalog
        return lines, found

    def _catalog_lines(self, catalog: str) -> tuple[str, list[str] | None]:
        """``catalog``'s UUID, and the catalog file's new lines if it (or a parent) is new."""
        lines, found = self._catalogs()
        added: list[str] = []
        parts = catalog.split("/")
        for n in range(1, len(parts) + 1):
            path = "/".join(parts[:n])
            if path not in found:
                found[path] = str(uuid.uuid4())
                added.append(f"{found[path]}:{path}:{path.replace('/', '-')}")
        return found[catalog], ([*lines, *added] if added else None)

    @property
    def entries(self) -> list[dict[str, Any]]:
        """Every entry in the index (copies), in the order added."""
        return [dict(entry) for entry in self._index()["entries"]]

    @staticmethod
    def _taken(index: dict[str, Any], label: str, fingerprint: str | None) -> None:
        """An error if the index holds ``label`` (any case) or the geometry ``fingerprint``."""
        if any(e["name"].lower() == label.lower() for e in index["entries"]):
            raise ValueError(f"name {label!r} is taken in the library: remove it first or choose another")
        twin = None if fingerprint is None else next((e for e in index["entries"] if e["hash"] == fingerprint), None)
        if twin is not None:
            raise ValueError(f"this geometry is already in the library as {twin['name']!r}")

    def _entry(self, name: object, arg: str = "name") -> dict[str, Any]:
        if not isinstance(name, str):
            raise TypeError(f"{arg} must be an asset's name, not {shown(name)}")
        entry = next((e for e in self._index()["entries"] if e["name"] == name), None)
        if entry is None:
            raise ValueError(f"the library has no asset {name!r}")
        return cast(dict[str, Any], entry)

    # -- Adding -------------------------------------------------------------------------------

    @returns(*_ENTRY, nested={"bounds": ("min", "max", "size")})
    def add(self, objects_or_collection: object, *, name: str, kind: str, tags: Sequence[str] = (),
            description: str = "", catalog: str | None = None, duplicate: bool = False) -> dict[str, Any]:
        """
        Add an asset: write its objects (a collection, or objects made into a collection named
        ``name``) to ``assets/<name>.blend`` as a Blender asset (kind, tags and description as
        its tags and description, in ``catalog``), draw a TOON thumbnail and index it. The
        file's own collection and objects are left as they were (not marked as assets).

        :param objects_or_collection: A collection, an object, or a list of objects (or names).
            Geometry gives its facts (evaluated, world space, outline shells left out), wherever
            the objects are: a collection in no scene, excluded or hidden counts the same.
        :param name: The asset's name and file name: letters, digits, space, ``_``, ``-``, ``.``,
            not ending in a space or ``.``, at most 200 characters; new in the library.
        :param kind: What it is (``prop``, ``building``, ``foliage``...), for ``search``.
        :param tags: Words for ``search``.
        :param description: A sentence for ``search``.
        :param catalog: A catalog path such as ``props/street`` (made with its parents if new);
            with none the asset is in no catalog, whatever catalog a collection given had.
        :param duplicate: Add geometry the library already holds (a recoloured variant): the
            geometry hash is not checked.
        :return: The entry: "name", "kind", "tags", "description", "catalog", "catalog_id",
            "collection" (the collection's name in the asset file), "file", "thumbnail" (paths
            from ``root``), "triangles", "bounds" ({"min", "max", "size"}, world metres),
            "materials", "images" (paths or names), "hash" (the geometry's) and "shape" (its
            signature for ``similar``).
        :raises TypeError: For arguments of the wrong kind.
        :raises ValueError: For a bad or taken name, empty kind, bad tags or catalog, no mesh, a
            vertex that is no finite number, an image whose pixels are not saved, a file already
            where the asset's would go, or geometry already in the library (naming that asset;
            unless ``duplicate``).
            On any failure the library's folder is left as it was.
        """
        label = _text(name, "name", empty=False)
        if not _NAME.fullmatch(label):
            raise ValueError(f"name must be letters, digits, space, '_', '-' or '.', starting with a letter or digit "
                             f"(it is also a file name), not {label!r}")
        if label[-1] in " .":
            raise ValueError(f"name must not end in a space or '.' (it is also a file name), not {label!r}")
        if len(label) > self.longest:
            raise ValueError(f"name must be at most {self.longest} characters (it is also a file name"
                             f"{'' if self.longest == _LONGEST else f', and Windows allows only {_WINDOWS} for all of its path'}"
                             f"), not {len(label)}")
        if not isinstance(cast(object, duplicate), bool):
            raise TypeError(f"duplicate must be True or False, not {shown(duplicate)}")
        what = _text(kind, "kind", empty=False).strip()
        words = _tags(tags)
        about = _text(description, "description")
        where = _catalog(catalog)
        self._taken(self._index(), label, None)
        objects, group = _objects(objects_or_collection)
        # What it is, and its thumbnail: nothing is written to the library yet.
        with _staged(objects):
            pieces, count = _geometry(objects)
            if not pieces:
                raise ValueError(f"objects_or_collection holds no mesh: {shown(objects_or_collection)}")
            points = np.concatenate([co for co, _edges, _sizes in pieces])
            if not np.isfinite(points).all():
                raise ValueError(f"objects_or_collection has vertices that are not finite numbers (NaN or infinite): "
                                 f"{shown(objects_or_collection)}")
            low, high = points.min(axis=0), points.max(axis=0)
            fingerprint = _fingerprint(pieces, low)
            self._taken(self._index(), label, None if duplicate else fingerprint)
            entry: dict[str, Any] = {
                "name": label, "kind": what, "tags": words, "description": about, "catalog": where,
                "catalog_id": None, "collection": "", "file": f"assets/{label}.blend",
                "thumbnail": f"thumbs/{label}.png", "triangles": count,
                "bounds": {"min": low.tolist(), "max": high.tolist(), "size": (high - low).tolist()},
                "materials": [m.name for m in _materials(objects)], "images": _images(objects),
                "hash": fingerprint, "shape": _shape(objects, high - low),
            }
            with tempfile.TemporaryDirectory(prefix="agent_library_") as folder:
                drawn = Path(folder) / "thumbnail.png"
                _ = multiview(objects, views=("three_quarter",), modes=("TOON",), size=_THUMB, wire=False,
                              filepath=str(drawn))
                picture = drawn.read_bytes()
        # Into the library, holding its lock: the index and catalogs as they are now.
        lock_made = not (self.root / _LOCK).exists()
        made = _folders([self.root / "assets", self.root / "thumbs"])
        try:
            with _locked(self.root):
                return self._commit(entry, objects, group, picture, duplicate)
        except BaseException:
            if lock_made:
                (self.root / _LOCK).unlink(missing_ok=True)
            for folder in reversed(made):
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
            raise

    def _commit(self, entry: dict[str, Any], objects: Sequence[bpy.types.Object], group: bpy.types.Collection | None,
                picture: bytes, duplicate: bool) -> dict[str, Any]:
        """Write the asset's file, thumbnail, catalogs and index entry, under the lock; on any
        failure every file as it was."""
        label = cast(str, entry["name"])
        index = self._index()
        self._taken(index, label, None if duplicate else cast(str, entry["hash"]))
        blend, thumb = self.root / entry["file"], self.root / entry["thumbnail"]
        for path in (blend, thumb):
            if path.exists():
                raise ValueError(f"name {label!r}: {path.relative_to(self.root)} is in the library folder but not in "
                                 f"its index: remove that file or choose another name")
        catalog_file = self.root / CATALOGS
        kept = catalog_file.read_bytes() if catalog_file.is_file() else None
        where = cast("str | None", entry["catalog"])
        identifier, catalog_lines = self._catalog_lines(where) if where is not None else ("", None)
        entry = {**entry, "catalog_id": identifier or None}
        written: list[Path] = []
        try:
            entry["collection"] = self._write_asset(blend, objects, group, label, entry)
            written.append(blend)
            _replace(thumb, picture)
            written.append(thumb)
            if catalog_lines is not None:
                _replace(catalog_file, ("\n".join(catalog_lines) + "\n").encode("utf-8"))
            index["entries"].append(entry)
            self._write_index(index)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            if catalog_lines is not None:
                if kept is None:
                    catalog_file.unlink(missing_ok=True)
                else:
                    _replace(catalog_file, kept)
            raise
        return dict(entry)

    def _write_asset(self, path: Path, objects: Sequence[bpy.types.Object], group: bpy.types.Collection | None,
                     label: str, entry: dict[str, Any]) -> str:
        """Write the asset's collection (``group``, or a new one holding ``objects``) to ``path``,
        marked as an asset; the file's data as it was afterwards. The collection's name."""
        made = group is None
        # The made collection takes ``label`` itself: a collection of the file's own named so steps
        # aside meanwhile.
        aside = next((c for c in bpy.data.collections if c.library is None and c.name == label), None) if made else None
        before = None if group is None or group.asset_data is None else (
            group.asset_data.catalog_id, group.asset_data.description, [t.name for t in group.asset_data.tags])
        fake_user = group is not None and group.use_fake_user  # asset_mark sets one and asset_clear takes it away
        collection = group
        try:
            if aside is not None:
                aside.name = f"{label}.aside"
            if collection is None:
                collection = bpy.data.collections.new(label)
                for obj in objects:
                    collection.objects.link(obj)
            if collection.asset_data is None:
                collection.asset_mark()
            data = cast(bpy.types.AssetMetaData, collection.asset_data)
            data.catalog_id = entry["catalog_id"] or _NO_CATALOG
            data.description = entry["description"]
            while data.tags:
                data.tags.remove(data.tags[0])
            for tag in [entry["kind"], *entry["tags"]]:
                _ = data.tags.new(tag, skip_if_exists=True)
            fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".blend")
            os.close(fd)
            try:
                bpy.data.libraries.write(temporary, {collection}, fake_user=True, path_remap='ABSOLUTE')
                os.chmod(temporary, _mode())
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
            return collection.name
        finally:
            if group is None:
                if collection is not None:
                    bpy.data.collections.remove(collection)
                if aside is not None:
                    aside.name = label
            elif before is None:
                group.asset_clear()
                group.use_fake_user = fake_user
            else:
                data = cast(bpy.types.AssetMetaData, group.asset_data)
                data.catalog_id, data.description = before[0], before[1]
                while data.tags:
                    data.tags.remove(data.tags[0])
                for tag in before[2]:
                    _ = data.tags.new(tag)

    # -- Finding ------------------------------------------------------------------------------

    def search(self, query: str = "", *, kind: str | None = None, tags: Sequence[str] = (),
               max_triangles: int | None = None, size: tuple[float, float] | None = None,
               limit: int = 20) -> list[dict[str, Any]]:
        """
        Find assets: ranked by how well ``query`` matches their name, tags and description
        (TF-IDF, cosine similarity; CamelCase names are split into words), kept if they pass
        the filters. With no query every asset passing the filters is given, by name.

        :param query: Words to look for.
        :param kind: Only this kind (any case).
        :param tags: Only assets with all these tags (any case).
        :param max_triangles: Only assets of at most this many triangles.
        :param size: Only assets whose largest extent lies in (lowest, highest) metres.
        :param limit: At most this many, 1 to 1000.
        :return: Entries as ``add`` gives them, each with "score" (0 to 1; 0 without a query),
            best first. Assets matching none of the query's words are left out.
        :raises TypeError: For arguments of the wrong kind.
        :raises ValueError: For bad values, a query of no words among them (only punctuation,
            such as "*": give "" for every asset).
        """
        text = _text(query, "query")
        wanted = None if kind is None else _text(kind, "kind", empty=False).strip().lower()
        needed = {tag.lower() for tag in _tags(tags)}
        most = None if max_triangles is None else whole(max_triangles, "max_triangles", low=0)
        span: tuple[float, float] | None = None
        if size is not None:
            if isinstance(size, str | bytes) or not isinstance(cast(object, size), Sequence) or len(size) != 2:
                raise ValueError(f"size must be 2 numbers (lowest, highest metres), not {shown(size)}")
            span = (number(size[0], "size", low=0.0), number(size[1], "size", low=0.0))
            if span[0] > span[1]:
                raise ValueError(f"size must rise (lowest, highest), not {shown(size)}")
        count = whole(limit, "limit", low=1, high=1000)
        entries = self.entries
        documents = [Counter(_words(" ".join([e["name"], *e["tags"], e["description"]]))) for e in entries]
        terms = Counter(_words(text))
        if text.strip() and not terms:
            raise ValueError(f"query {text!r} has no words to look for: give '' for every asset")
        scores = [0.0] * len(entries)
        if terms:
            frequency = Counter(word for document in documents for word in document)
            total = len(documents)

            def weigh(counts: Counter[str]) -> dict[str, float]:
                size_of = sum(counts.values()) or 1
                return {w: c / size_of * (math.log((1 + total) / (1 + frequency[w])) + 1.0) for w, c in counts.items()}

            asked = weigh(terms)
            asked_norm = math.sqrt(sum(v * v for v in asked.values())) or 1.0
            for i, document in enumerate(documents):
                weights = weigh(document)
                norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
                scores[i] = sum(asked[w] * weights.get(w, 0.0) for w in asked) / (asked_norm * norm)
        found: list[dict[str, Any]] = []
        for entry, score in zip(entries, scores, strict=True):
            if terms and score <= 0.0:
                continue
            if wanted is not None and entry["kind"].lower() != wanted:
                continue
            if not needed <= {tag.lower() for tag in entry["tags"]}:
                continue
            if most is not None and entry["triangles"] > most:
                continue
            if span is not None and not span[0] <= max(entry["bounds"]["size"]) <= span[1]:
                continue
            found.append({**entry, "score": score})
        found.sort(key=lambda e: (-e["score"], e["name"]))
        return found[:count]

    def similar(self, entry_or_objects: object, *, k: int = 5) -> list[dict[str, Any]]:
        """
        Assets shaped like an asset of the library (by name) or like objects: the nearest by
        their bounds' proportions and their front, side and top silhouettes' first two Hu
        moment invariants (spread, elongation) and fill of their box (so size does not count,
        nor turning in a view).

        :param entry_or_objects: An asset's name, or objects as ``add`` takes them.
        :param k: How many, 1 to 1000.
        :return: Entries as ``add`` gives them, each with "distance" (0 is the same shape), the
            nearest first; an asset is never given as like itself.
        :raises TypeError: For arguments of the wrong kind.
        :raises ValueError: For an unknown asset, objects without a mesh, or a bad ``k``.
        """
        count = whole(k, "k", low=1, high=1000)
        skip = ""
        if isinstance(entry_or_objects, str) and entry_or_objects in {e["name"] for e in self._index()["entries"]}:
            signature = np.array(self._entry(entry_or_objects)["shape"], dtype=np.float64)
            skip = entry_or_objects
        elif isinstance(entry_or_objects, str):
            raise ValueError(f"the library has no asset {entry_or_objects!r} (give objects to compare instead)")
        else:
            objects, _group = _objects(entry_or_objects)
            with _staged(objects):
                pieces, _count = _geometry(objects)
                if not pieces:
                    raise ValueError(f"entry_or_objects holds no mesh: {shown(entry_or_objects)}")
                points = np.concatenate([co for co, _edges, _sizes in pieces])
                if not np.isfinite(points).all():
                    raise ValueError(f"entry_or_objects has vertices that are not finite numbers: "
                                     f"{shown(entry_or_objects)}")
                signature = np.array(_shape(objects, points.max(axis=0) - points.min(axis=0)), dtype=np.float64)
        found = [{**entry, "distance": float(np.linalg.norm(np.array(entry["shape"], dtype=np.float64) - signature))}
                 for entry in self.entries if entry["name"] != skip]
        found.sort(key=lambda e: (e["distance"], e["name"]))
        return found[:count]

    # -- Using --------------------------------------------------------------------------------

    def load(self, name: str, *, link: bool = True) -> bpy.types.Collection:
        """
        Load an asset's collection into the file: linked (read-only, kept in step with the
        library; loaded once however often asked) or appended (a local copy each time, the
        file's own: not an asset, no fake user). It is not put in a scene: instance it, or link
        it to a collection.

        :param name: The asset's name.
        :param link: Link rather than append.
        :return: The collection.
        :raises TypeError: For a ``link`` that is not a bool.
        :raises ValueError: For an unknown asset or a missing file.
        """
        if not isinstance(cast(object, link), bool):
            raise TypeError(f"link must be True or False, not {shown(link)}")
        entry = self._entry(name)
        path = self.root / "assets" / f"{entry['name']}.blend"
        if not path.is_file():
            raise ValueError(f"asset {name!r}'s file {str(path)!r} is missing")
        key = str(path.resolve())
        status = path.stat()
        stamp = (status.st_mtime_ns, status.st_size)
        if link:
            # A library linked before (this session or saved in the file) whose file has changed
            # since (the asset removed and added again) is read again first.
            held = next((lib for lib in bpy.data.libraries
                         if Path(bpy.path.abspath(lib.filepath)).resolve() == path.resolve()), None)
            if held is not None and _LINKED.get(key) != stamp:
                held.reload()
                _LINKED[key] = stamp
            for collection in bpy.data.collections:
                library = collection.library
                if library is not None and collection.name == entry["collection"] and \
                        Path(bpy.path.abspath(library.filepath)).resolve() == path.resolve():
                    return collection
        libraries: Any = bpy.data.libraries  # The type stubs give `load` no context-manager type.
        with libraries.load(str(path), link=bool(link)) as (_source, target):
            target.collections = [entry["collection"]]
        loaded = cast("list[bpy.types.Collection | None]", target.collections)[0]  # Names in, collections out.
        if loaded is None:
            raise ValueError(f"asset {name!r}'s file holds no collection {entry['collection']!r}")
        if link:
            _LINKED[key] = stamp
        else:
            loaded.asset_clear()
            loaded.use_fake_user = False
        return loaded

    def remove(self, name: str) -> None:
        """
        Remove an asset: its entry, file and thumbnail (its catalogs stay: other assets may use
        them).

        :param name: The asset's name.
        :raises ValueError: For an unknown asset.
        """
        label = self._entry(name)["name"]
        with _locked(self.root):
            index = self._index()
            if not any(e["name"] == label for e in index["entries"]):
                raise ValueError(f"the library has no asset {label!r}")
            index["entries"] = [e for e in index["entries"] if e["name"] != label]
            self._write_index(index)
            for gone in (self.root / "assets" / f"{label}.blend", self.root / "thumbs" / f"{label}.png"):
                gone.unlink(missing_ok=True)
