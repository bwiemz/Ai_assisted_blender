# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Lip sync: words to phonemes (rules and an exception list, no network or model), viseme tracks
from a text-to-speech timing alignment or straight from a WAV file's vowels and lip closures,
the track keyed onto a head's shape keys (ARKit's or anime mouths) with the sound in the sequencer, and the inside of
the mouth (a bag behind the lips, teeth and a tongue).
"""

from __future__ import annotations

from .audio import track_from_audio
from .g2p import ARPABET, VISEME_OF, VISEMES, phonemes, track_from_alignment
from .keys import ANIME_VISEMES, ARKIT_VISEMES, key
from .mouth import mouth_interior

__all__ = (
    "ANIME_VISEMES",
    "ARKIT_VISEMES",
    "ARPABET",
    "VISEMES",
    "VISEME_OF",
    "key",
    "mouth_interior",
    "phonemes",
    "track_from_alignment",
    "track_from_audio",
)
