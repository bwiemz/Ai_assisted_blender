# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
A viseme track from speech audio, without a transcript: silence, vowels told apart by their
formants (linear prediction), hissing consonants by their zero crossings, and lip closures by
short dips in loudness.
"""

from __future__ import annotations

__all__ = ("track_from_audio",)

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_WINDOW = 0.025  # seconds a frame covers
_HOP = 0.010  # seconds between frames
_SILENT = -40.0  # dB under the loudest frame
_FLOOR = -70.0  # dB under full scale: a frame this quiet is silent however quiet the loudest is
_DIP = 15.0  # dB under the voiced frames' median: a dip
_CLOSURE = (0.020, 0.080)  # seconds: a dip this long between voiced runs is a lip closure
_SHORTEST = 0.040  # seconds: shorter runs join a neighbour (closures excepted)
_HISS = 3000.0  # zero crossings a second: above it, an unvoiced frame hisses (S, T, K...)
_VOICING = 0.4  # normalised autocorrelation at the pitch period: above it, voiced
_ORDER = 12  # linear prediction order, at about 10 kHz

#: Vowel formants (F1, F2 in Hz; Peterson and Barney's men's averages) and the viseme and
#: phoneme each stands for.
_VOWELS: tuple[tuple[str, str, float, float], ...] = (
    ("AA", "AA", 730.0, 1090.0), ("AA", "AE", 660.0, 1720.0), ("AA", "AH", 640.0, 1190.0),
    ("E", "EH", 530.0, 1840.0), ("E", "ER", 490.0, 1350.0),
    ("I", "IY", 270.0, 2290.0), ("I", "IH", 390.0, 1990.0),
    ("O", "AO", 570.0, 840.0),
    ("U", "UW", 300.0, 870.0), ("U", "UH", 440.0, 1020.0),
)
_SCALES = np.arange(0.80, 1.36, 0.01)  # speaker formant scales tried (men 1, women ~1.17, children ~1.3)


def _check_path(filepath: object) -> Path:
    if not isinstance(filepath, (str, Path)):
        raise TypeError(f"filepath must be a path to a WAV file, not {type(filepath).__name__}")
    path = Path(filepath)
    if not path.is_file():
        raise ValueError(f"filepath: no file {str(path)!r}")
    return path


def _read_wav(path: Path) -> tuple[np.ndarray, float]:
    """The file's samples (mono, -1..1) and rate. ``wave`` reads only PCM, so the RIFF chunks are
    read here: PCM of 8, 16, 24 or 32 bits and 32 or 64-bit float, any number of channels."""
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"filepath: {str(path)!r} is not a WAV file")
    fmt: tuple[int, int, int, int] | None = None  # format, channels, rate, bits
    samples: bytes | None = None
    at = 12
    while at + 8 <= len(data):
        name, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        body = data[at + 8:at + 8 + size]
        if name == b"fmt " and len(body) >= 16:
            kind, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", body)
            if kind == 0xFFFE and len(body) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the sub-format's tag
                kind = struct.unpack_from("<H", body, 24)[0]
            fmt = (kind, channels, rate, bits)
        elif name == b"data":
            samples = body
        at += 8 + size + (size & 1)
    if fmt is None or samples is None:
        raise ValueError(f"filepath: {str(path)!r} has no {'format' if fmt is None else 'data'} chunk")
    kind, channels, rate, bits = fmt
    width = bits // 8
    if channels < 1 or rate < 1 or width < 1:
        raise ValueError(f"filepath: {str(path)!r} has a broken format chunk")
    count = len(samples) // (width * channels) * width * channels
    raw = samples[:count]
    if kind == 3 and bits in (32, 64):
        values = np.frombuffer(raw, dtype="<f4" if bits == 32 else "<f8").astype(np.float64)
    elif kind == 1 and bits == 8:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif kind == 1 and bits in (16, 32):
        values = np.frombuffer(raw, dtype="<i2" if bits == 16 else "<i4").astype(np.float64) / 2.0 ** (bits - 1)
    elif kind == 1 and bits == 24:
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        whole = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(whole >= 1 << 23, whole - (1 << 24), whole).astype(np.float64) / 2.0 ** 23
    else:
        raise ValueError(f"filepath: {str(path)!r} is {bits}-bit format {kind}; PCM (8, 16, 24, 32-bit) "
                         "or float (32, 64-bit) is needed")
    return values.reshape(-1, channels).mean(axis=1), float(rate)


def _decimate(x: np.ndarray, factor: int) -> np.ndarray:
    """``x`` low-passed (a windowed sinc) and kept one sample in ``factor``."""
    if factor <= 1:
        return x
    taps = 16 * factor + 1
    n = np.arange(taps) - (taps - 1) / 2.0
    cutoff = 0.45 / factor
    h = 2.0 * cutoff * np.sinc(2.0 * cutoff * n) * np.hamming(taps)
    return np.convolve(x, h / h.sum(), mode="same")[::factor]


def _formants(frame: np.ndarray, rate: float) -> tuple[float, float] | None:
    """F1 and F2 of a voiced frame: the roots of its order-12 linear predictor (autocorrelation
    method, Levinson-Durbin), narrow ones only."""
    x = np.append(frame[0], frame[1:] - 0.97 * frame[:-1]) * np.hamming(len(frame))
    r = np.array([float(np.dot(x[:len(x) - k], x[k:])) for k in range(_ORDER + 1)])
    if r[0] <= 1e-12:
        return None
    a = np.zeros(_ORDER + 1)
    a[0] = 1.0
    error = r[0] * (1.0 + 1e-9)
    for i in range(1, _ORDER + 1):
        k = -float(np.dot(a[:i], r[i:0:-1])) / error
        a[1:i + 1] = a[1:i + 1] + k * a[i - 1::-1][:i]
        error *= 1.0 - k * k
        if error <= 0.0:
            return None
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0.0]
    frequency = np.angle(roots) * rate / (2.0 * math.pi)
    bandwidth = -np.log(np.abs(roots)) * rate / math.pi
    peaks = sorted(float(f) for f, b in zip(frequency, bandwidth, strict=True) if 90.0 < f < rate / 2.0 - 50.0 and b < 400.0)
    return (peaks[0], peaks[1]) if len(peaks) >= 2 else None


def _voiced(frame: np.ndarray, rate: float) -> bool:
    """Periodic at a pitch from 60 to 400 Hz: the frame and itself a period later correlate
    (normalised over the samples they share)."""
    x = frame - frame.mean()
    lo, hi = int(rate / 400.0), min(int(rate / 60.0), len(x) - 2)
    if hi <= lo or float(np.dot(x, x)) <= 1e-12:
        return False
    lags = np.arange(lo, hi + 1)
    full = np.correlate(x, x, mode="full")[len(x) - 1:][lags]
    squares = np.concatenate(([0.0], np.cumsum(x * x)))
    head = squares[len(x) - lags]  # x[:-lag]
    tail = squares[-1] - squares[lags]  # x[lag:]
    shared = np.sqrt(head * tail)
    return float(np.max(np.where(shared > 1e-12, full / np.maximum(shared, 1e-12), 0.0))) > _VOICING


def _distance(f1: float, f2: float) -> np.ndarray:
    """Each vowel's distance from (f1, f2), in log frequency."""
    table = np.array([(c1, c2) for _, _, c1, c2 in _VOWELS])
    return np.hypot(np.log(f1 / table[:, 0]), np.log(f2 / table[:, 1]))


@dataclass
class _Run:
    first: int  # frames
    last: int
    viseme: str
    phoneme: str


def track_from_audio(filepath: str | Path) -> list[dict[str, Any]]:
    """
    A viseme track from a WAV file of speech (PCM of 8 to 32 bits, or float; mono or stereo):
    ``[{"start", "end", "viseme", "phoneme"}]``, seconds, end to end, for ``key``. No transcript is
    needed, so only some visemes are told apart:

    * REST where it is 40 dB or more under its loudest, or 70 dB under full scale (digital
      silence and dither are REST throughout);
    * AA, E, I, O or U where it is voiced: the nearest vowel by its first two formants (an
      order-12 linear predictor on 25 ms frames every 10 ms, at about 10 kHz), after scaling for
      the speaker (the single scale, 0.8 to 1.35, that brings the voiced frames nearest the
      vowels: men, women and children differ mostly by such a scale);
    * KS where it hisses: unvoiced, with over 3000 zero crossings a second;
    * MBP for a dip in loudness (15 dB under the voiced median) of 20 to 80 ms between voiced
      stretches: the lips closing for m, b or p.

    Runs shorter than 40 ms (lip closures excepted) join a neighbour. ``phoneme`` names the
    vowel or consonant heard (``""`` for REST). A file shorter than one 25 ms frame gives ``[]``,
    as does one where no frame is silent, voiced or hissing.

    :raises TypeError: For a filepath that is not a string or path.
    :raises ValueError: For a missing file, or one that is not a WAV of those formats.
    """
    path = _check_path(filepath)
    samples, rate = _read_wav(path)
    size, hop = round(_WINDOW * rate), round(_HOP * rate)
    if len(samples) < size or size < 2:
        return []
    count = 1 + (len(samples) - size) // hop
    factor = max(1, round(rate / 10000.0))
    low, low_rate = _decimate(samples, factor), rate / factor
    low_size = max(_ORDER + 2, round(_WINDOW * low_rate))

    loud = np.empty(count)
    hiss = np.empty(count, dtype=bool)
    voiced = np.zeros(count, dtype=bool)
    formants: list[tuple[float, float] | None] = [None] * count
    for i in range(count):
        frame = samples[i * hop:i * hop + size]
        loud[i] = 10.0 * math.log10(float(np.mean(frame * frame)) + 1e-20)
        crossings = np.count_nonzero(np.signbit(frame[1:]) != np.signbit(frame[:-1]))
        hiss[i] = crossings / _WINDOW > _HISS
    silent = loud < _FLOOR
    loud -= loud.max()
    silent |= loud < _SILENT
    for i in np.flatnonzero(~silent).tolist():
        start = round(i * hop / factor)
        frame = low[start:start + low_size]
        if len(frame) >= low_size and _voiced(frame, low_rate):
            voiced[i] = True
            formants[i] = _formants(frame, low_rate)

    # The speaker's scale: the one that brings the voiced frames nearest the vowels.
    measured = [f for f in formants if f is not None]
    scale = 1.0
    if measured:
        costs = [sum(float(_distance(f1 / s, f2 / s).min()) for f1, f2 in measured) for s in _SCALES.tolist()]
        scale = float(_SCALES[int(np.argmin(costs))])

    labels: list[tuple[str, str] | None] = []
    for i in range(count):
        if silent[i]:
            labels.append(("REST", ""))
        elif voiced[i]:
            found = formants[i]
            if found is None:
                labels.append(None)
            else:
                nearest = _VOWELS[int(np.argmin(_distance(found[0] / scale, found[1] / scale)))]
                labels.append((nearest[0], nearest[1]))
        else:
            labels.append(("KS", "S") if hiss[i] else None)

    # Lip closures: short dips between voiced stretches.
    loud_voiced = loud[voiced]
    floor = float(np.median(loud_voiced)) - _DIP if loud_voiced.size else _SILENT
    dipped = silent | (loud < floor)
    reach = math.ceil(_WINDOW / _HOP)  # frames straddling a dip's edge hear too little voice to count

    def flanked(frames: range) -> bool:
        """A voiced frame lies in ``frames`` before any dipped one."""
        for k in frames:
            if dipped[k]:
                return False
            if voiced[k]:
                return True
        return False

    i = 0
    while i < count:
        if not dipped[i]:
            i += 1
            continue
        j = i
        while j + 1 < count and dipped[j + 1]:
            j += 1
        length = (j - i + 1) * _HOP
        if (_CLOSURE[0] <= length + 1e-9 <= _CLOSURE[1] and flanked(range(i - 1, max(-1, i - 1 - reach), -1))
                and flanked(range(j + 1, min(count, j + 1 + reach)))):
            for k in range(i, j + 1):
                labels[k] = ("MBP", "M")
        i = j + 1

    # Frames with no label of their own take the nearest one's (the one before, on a tie).
    known = [i for i, label in enumerate(labels) if label is not None]
    if not known:
        return []
    filled: list[tuple[str, str]] = []
    for i, label in enumerate(labels):
        if label is None:
            nearest = min(known, key=lambda k: (abs(k - i), k > i))
            label = labels[nearest]
            assert label is not None
        filled.append(label)

    runs: list[_Run] = []
    for i, (viseme, phoneme) in enumerate(filled):
        if runs and runs[-1].viseme == viseme:
            runs[-1].last = i
        else:
            runs.append(_Run(i, i, viseme, phoneme))
    shortest = round(_SHORTEST / _HOP)

    def joinable(k: int) -> bool:
        """A short run with a neighbour to join (not a closure: those are kept however short)."""
        return (runs[k].last - runs[k].first + 1 < shortest and runs[k].viseme != "MBP"
                and ((k > 0 and runs[k - 1].viseme != "MBP") or (k + 1 < len(runs) and runs[k + 1].viseme != "MBP")))

    while len(runs) > 1:
        short = [k for k in range(len(runs)) if joinable(k)]
        if not short:
            break
        k = min(short, key=lambda k: runs[k].last - runs[k].first)
        before = runs[k - 1] if k > 0 and runs[k - 1].viseme != "MBP" else None
        after = runs[k + 1] if k + 1 < len(runs) and runs[k + 1].viseme != "MBP" else None
        if before is not None and (after is None or before.last - before.first >= after.last - after.first):
            before.last = runs[k].last
        else:
            assert after is not None
            after.first = runs[k].first
        del runs[k]
        merged: list[_Run] = []
        for run in runs:
            if merged and merged[-1].viseme == run.viseme:
                merged[-1].last = run.last
            else:
                merged.append(run)
        runs = merged

    duration = len(samples) / rate
    out: list[dict[str, Any]] = []
    for k, run in enumerate(runs):
        start = 0.0 if k == 0 else out[-1]["end"]
        end = duration if k == len(runs) - 1 else (run.last + 1) * _HOP + (_WINDOW - _HOP) / 2.0
        out.append({"start": start, "end": max(end, start), "viseme": run.viseme, "phoneme": run.phoneme})
    return out
