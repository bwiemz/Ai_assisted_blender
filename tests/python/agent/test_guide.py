# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave operators and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The pages a newcomer reads (``doc/agent/guide.md``, ``.github/README.md``) are true: the buttons, panels and settings they name
are in Blender or in the add-on, their links and pictures lead somewhere, and their scripts run.
"""

import ast
import re
import unittest
from collections.abc import Iterator
from pathlib import Path

import bpy

SOURCE = Path(__file__).resolve().parents[3]
GUIDE = SOURCE / "doc" / "agent" / "guide.md"
PAGES = (GUIDE, SOURCE / ".github" / "README.md", SOURCE / "tools" / "agent" / "download.md")
#: Where the toolkit's words on the screen are written.
WORDS = (*(SOURCE / "scripts" / "addons_core" / "agent_bridge").glob("*.py"), SOURCE / "scripts/modules/agent/_things.py",
         SOURCE / "scripts/modules/agent/_checks.py", SOURCE / "scripts/modules/agent/_moods.py",
         SOURCE / "scripts/modules/agent/_doings.py", *(SOURCE / "scripts" / "startup").rglob("*.py"))


def texts(path: Path) -> Iterator[str]:
    """The texts in a Python file, and what a choice such as MANSARD is shown as."""
    if path.is_file():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield node.value
                yield node.value.replace("_", " ").title()


def anchors(page: Path) -> set[str]:
    """The addresses of a page's headings, as GitHub makes them."""
    return {re.sub(r"[^\w\- ]", "", heading.lower()).strip().replace(" ", "-")
            for heading in re.findall(r"^#+ (.+)$", page.read_text(encoding="utf-8"), re.MULTILINE)}


class GuideTest(unittest.TestCase):
    def test_what_it_names_is_on_the_screen(self) -> None:
        shown = {text for path in WORDS for text in texts(path)}
        #: Blender's own, not in its scripts; and what the toolkit puts together from two words.
        shown |= {"General", "Rendered", "3D cursor", "Make ...", "Clothes Settings", "Scripting", "Fix All"}
        shown |= {f"{verb} {thing}" for verb in ("Make", "Change") for thing in ("Building", "Character", "Clothes")}
        for name in re.findall(r"(?<![*\w])\*([^*\n]+(?:\n[^*\n]+)?)\*(?!\*)", GUIDE.read_text(encoding="utf-8")):
            for part in " ".join(name.split()).split(" > "):
                with self.subTest(part):
                    self.assertIn(part, shown)

    def test_links_and_pictures(self) -> None:
        for page in PAGES:
            for link in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
                address, _, anchor = link.partition("#")
                if "://" in address:
                    own = re.fullmatch(r"https://github\.com/bwiemz/Ai_assisted_blender/blob/main/(.+)", address)
                    if own is None:
                        continue
                    target = SOURCE / own.group(1)
                else:
                    target = (page.parent / address) if address else page
                with self.subTest(link, page=page.name):
                    self.assertTrue(target.exists())
                    if anchor:
                        self.assertIn(anchor, anchors(target))

    def test_scripts_run(self) -> None:
        scripts = re.findall(r"^```python\n(.+?)^```$", GUIDE.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)
        self.assertTrue(scripts)
        for script in scripts:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            exec(compile(script, GUIDE.name, "exec"), {"print": str})  # noqa: S102 (ours; and it need not print)
        self.assertIn("Building", bpy.data.objects)


if __name__ == "__main__":
    unittest.main()
