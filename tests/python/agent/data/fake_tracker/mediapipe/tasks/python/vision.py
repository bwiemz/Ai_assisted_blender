# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: basic

import types

import numpy as np

RunningMode = types.SimpleNamespace(VIDEO=1, IMAGE=2)
#: Metres a pixel is.
SCALE = 0.004


class PoseLandmarkerOptions:
    def __init__(self, base_options, running_mode):
        del base_options
        self.mode = running_mode


class PoseLandmarker:
    """Like the real one it finds one person, the one most of whom is in the picture."""

    def __init__(self, options):
        self.mode, self.last = options.mode, -1

    @classmethod
    def create_from_options(cls, options):
        return cls(options)

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        pass

    def detect_for_video(self, image, milliseconds):
        assert self.mode == RunningMode.VIDEO
        assert milliseconds > self.last, "frames must come in order"
        self.last = milliseconds
        return self._found(image.data)

    def detect(self, image):
        assert self.mode == RunningMode.IMAGE
        return self._found(image.data)

    def _found(self, data):
        nobody = types.SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        people = np.where(data[..., 2] == 0, data[..., 0], 0)
        counts = np.bincount(people.ravel(), minlength=2)[1:]
        counts[127:] = 0  # the grey that hides the others
        if counts.max() < 60:
            return nobody
        y, x = np.nonzero(people == 1 + counts.argmax())
        which = data[y, x, 1]
        height, width = data.shape[:2]
        spots = {k: (x[which == k].mean(), y[which == k].mean()) for k in range(1, 34) if (which == k).any()}
        middle = np.mean(list(spots.values()), axis=0)
        hips = np.mean([spots.get(k, middle) for k in (24, 25)], axis=0)
        image, world = [], []
        for k in range(1, 34):
            at = spots.get(k, middle)
            sure = {"visibility": 0.99 if k in spots else 0.1, "presence": 0.99}
            image.append(types.SimpleNamespace(x=at[0] / width, y=at[1] / height, z=0.0, **sure))
            world.append(types.SimpleNamespace(x=(at[0] - hips[0]) * SCALE, y=(at[1] - hips[1]) * SCALE, z=0.0, **sure))
        return types.SimpleNamespace(pose_landmarks=[image], pose_world_landmarks=[world])
