# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""The BlenderAgent install is branded, portable, and its Cycles GPU kernels, if any, are whole."""

import unittest
from pathlib import Path

import bpy


class InstallTest(unittest.TestCase):
    def test_version_variant(self) -> None:
        self.assertTrue(bpy.app.version_string.endswith(" Agent"), bpy.app.version_string)

    def test_portable_config(self) -> None:
        user = Path(bpy.utils.resource_path('USER')).resolve()
        # Beside the folder named after the version: next to the program, but inside the app on macOS.
        portable = (Path(bpy.utils.resource_path('LOCAL')).parent / "portable").resolve()
        self.assertEqual(user, portable)
        self.assertNotIn(".config/blender", str(user))

    def test_cycles_gpu_kernels_are_whole(self) -> None:
        lib = Path(bpy.utils.resource_path('LOCAL')) / "scripts" / "addons_core" / "cycles" / "lib"
        if not any(lib.glob("kernel_*.zst")):
            self.skipTest("installed without Cycles GPU kernels (install.sh said so): Cycles renders on the CPU")
        # CUDA's for some GPU, and OptiX's.
        self.assertTrue(any(lib.glob("kernel_sm_*.cubin.zst")) or any(lib.glob("kernel_compute_*.ptx.zst")), lib)
        self.assertTrue((lib / "kernel_optix.ptx.zst").exists(), lib)
