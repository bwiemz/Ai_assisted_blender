# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The BlenderAgent install is branded, portable and has Cycles GPU kernels."""

import unittest
from pathlib import Path

import bpy


class InstallTest(unittest.TestCase):
    def test_version_variant(self) -> None:
        self.assertTrue(bpy.app.version_string.endswith(" Agent"), bpy.app.version_string)

    def test_portable_config(self) -> None:
        user = Path(bpy.utils.resource_path('USER')).resolve()
        portable = (Path(bpy.app.binary_path).parent / "portable").resolve()
        self.assertEqual(user, portable)
        self.assertNotIn(".config/blender", str(user))

    def test_cycles_gpu_kernels_present(self) -> None:
        lib = Path(bpy.utils.resource_path('LOCAL')) / "scripts" / "addons_core" / "cycles" / "lib"
        self.assertTrue((lib / "kernel_sm_120.cubin.zst").exists(), lib)
        self.assertTrue((lib / "kernel_optix.ptx.zst").exists(), lib)
