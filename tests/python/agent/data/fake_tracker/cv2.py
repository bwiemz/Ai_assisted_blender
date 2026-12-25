# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Stands in for OpenCV in ``agent_tracker``'s tests. A "video" is a NumPy file: ``points`` (F, people, 33, 2),
each person's points in pixels, not-a-number where nobody is; ``times`` in seconds; ``size``. A frame has
a small square for each point, whose colour says whose it is and which; ``mediapipe`` here reads them back.
"""

# pyright: basic

import numpy as np

CAP_PROP_POS_MSEC, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS, CAP_PROP_FRAME_COUNT = 0, 3, 4, 5, 7
COLOR_BGR2RGB, INTER_AREA, LINE_AA, FONT_HERSHEY_SIMPLEX, IMWRITE_JPEG_QUALITY = 4, 3, 16, 0, 1


class VideoCapture:
    def __init__(self, path):
        self.at = -1
        try:
            with np.load(path) as held:
                self.points, self.times, self.size = held["points"], held["times"], held["size"]
        except (OSError, ValueError):
            self.points = None

    def isOpened(self):
        return self.points is not None

    def get(self, what):
        count = len(self.times)
        return {CAP_PROP_POS_MSEC: 1000.0 * self.times[min(max(self.at, 0), count - 1)],
                CAP_PROP_FRAME_WIDTH: self.size[0], CAP_PROP_FRAME_HEIGHT: self.size[1],
                CAP_PROP_FPS: (count - 1) / (self.times[-1] - self.times[0]), CAP_PROP_FRAME_COUNT: count}[what]

    def grab(self):
        self.at += 1
        return self.at < len(self.times)

    def retrieve(self):
        frame = np.zeros((self.size[1], self.size[0], 3), np.uint8)
        assert self.points is not None
        for person, points in enumerate(self.points[self.at], 1):
            for k, (x, y) in enumerate(points, 1):
                if np.isfinite(x) and 2 <= x < self.size[0] - 2 and 2 <= y < self.size[1] - 2:
                    frame[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] = (0, k, person)
        return True, frame

    def release(self):
        pass


def cvtColor(frame, _how):
    return np.ascontiguousarray(frame[..., ::-1])


def resize(frame, size, interpolation):
    del interpolation
    rows = np.arange(size[1]) * len(frame) // size[1]
    columns = np.arange(size[0]) * frame.shape[1] // size[0]
    return frame[rows][:, columns]


def line(frame, a, b, colour, _thick, _kind):
    for share in np.linspace(0.0, 1.0, 50):
        x, y = (round(a[i] + share * (b[i] - a[i])) for i in range(2))
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            frame[y, x] = colour


def putText(*_what):
    pass


def imencode(_kind, picture, _options):
    return True, np.frombuffer(repr(picture.shape).encode(), np.uint8)
