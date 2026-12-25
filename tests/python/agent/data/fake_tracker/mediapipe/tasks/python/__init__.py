# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: basic

class BaseOptions:
    def __init__(self, model_asset_buffer):
        assert model_asset_buffer.startswith(b"model"), "the model file was not read"
