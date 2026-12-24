# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Image data-blocks for baked data (shared by ``face_sdf`` and ``texture``)."""

from __future__ import annotations

import bpy

__all__ = ("data_image", "keep")


def data_image(name: str, width: int, height: int) -> bpy.types.Image:
    """
    A blank float, Non-Color image ``name`` of ``width`` x ``height``: a new one, or the existing
    image of that name reset to a generated one of that size (no longer tied to a file, its
    packed pixels and alpha mode dropped).
    """
    image = bpy.data.images.get(name)
    if image is None:
        image = bpy.data.images.new(name, width, height, alpha=False, float_buffer=True, is_data=True)
    else:
        if image.packed_file is not None:  # Packed, the old pixels would come back with the file.
            image.unpack(method='REMOVE')
        image.alpha_mode = 'STRAIGHT'  # As a new image's.
        image.source = 'GENERATED'
        image.generated_type = 'BLANK'
        image.use_generated_float = True
        image.generated_width = width
        image.generated_height = height
        image.filepath_raw = ""  # no longer the file an earlier bake saved
    settings = image.colorspace_settings
    assert settings is not None
    # A runtime enum (OpenColorIO's spaces): the stub lists only its static "NONE".
    settings.name = 'Non-Color'  # pyright: ignore[reportAttributeAccessIssue]
    return image


def keep(image: bpy.types.Image) -> bpy.types.Image:
    """
    Pack ``image``'s pixels, as they are now, into the blend file: a generated image's pixels are
    not saved with it, and it would come back blank. Call it again after writing to the pixels.

    A float image packs as OpenEXR, which holds colour premultiplied by alpha: its alpha mode is
    set to say so, or it would read back darkened where it is see-through. Returns ``image``.
    """
    image.pack()
    if image.is_float:
        image.alpha_mode = 'PREMUL'
    return image
