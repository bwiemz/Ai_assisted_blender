# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The taste critic's trainer (Gate 4): a probe and a ranker over frozen encoder features, learned
from the label store's verdicts and pairs. The worker's ``taste`` model (``models.taste``) scores
with what it saves.

- **Features**, per asset: those of ``models.taste.panel_features`` (mean DINOv2 CLS of the CLAY
  panels, then mean SigLIP 2 image embedding of the TOON panels), from the asset's newest
  ``panels`` sheet: a ``panels.json`` listing (or a folder holding one, as
  ``agent_encoder_scores`` writes) recorded with ``agent_labels.add_sheet(..., kind="panels")``.
  Each sheet's features are cached in ``labels_dir()/taste/features/<sheet id>.npz`` until the
  listing, a panel it lists (by content, not time) or the encoder revisions change; a sheet whose
  listing or panels cannot be read is noted and left out.
- **The probe**: L2-regularised logistic regression of Accept (1) against Reject (0), each label
  a sample weighted by its weight (explicit 1.0, implicit less: ``agent_labels.IMPLICIT_WEIGHT``);
  Needs Polish is a target of 0.5 at half its weight. The penalty does not scale with the
  weights, so less weighted evidence moves the probe less. Its score is the cross-validated AUC
  (folds of assets, Accept against Reject); a fold with no other assets to train on is left out
  of it, and the notes say so (with a single asset there is no AUC).
- **The ranker**: a Bradley-Terry MLP (one hidden layer of ``HIDDEN`` units) fitted to the
  ``pairs`` table's winners, weighted by the pairs' weights. Its score is the cross-validated
  pair accuracy; with fewer pairs than folds there is no ranker.

Both are saved, with the feature scaling, scores and encoder revisions, to
``labels_dir()/taste/<date>.pt`` (UTC; a second run that day replaces the first).

    taste.py train [--min-labels 80] [--folds 5] [--seed 0]
    taste.py show [<file>]

Run with the critic venv. Computing features holds the GPU (``agent_labels.gpu``); training
runs on the CPU.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

HERE = Path(__file__).resolve().parent
MODULES = HERE.parents[2] / "scripts" / "modules"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if (MODULES / "agent_labels").is_dir() and str(MODULES) not in sys.path:  # in the source tree
    sys.path.append(str(MODULES))

# agent_labels: beside this file once installed, else scripts/modules.
from agent_labels import connect, gpu, labels_dir
from bible import panels_of  # beside this file
from models.taste import FORMAT, Taste, encoders, panel_features, read, revisions

__all__ = ("HIDDEN", "L2", "MIN_LABELS", "Taste", "main", "read", "sheet_features", "train")

#: Explicit labels needed before training.
MIN_LABELS = 80
#: The ranker's hidden units.
HIDDEN = 256
#: The probe's L2 penalty on its weights (features standardised).
L2 = 1e-2
_TARGETS = {"ACCEPT": 1.0, "REJECT": 0.0, "POLISH": 0.5}
_POLISH_WEIGHT = 0.5
_RANKER_EPOCHS = 300
_RANKER_RATE = 1e-3
_RANKER_DECAY = 1e-4
_GPU_WAIT = 540.0


def _count(value: object, name: str, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a whole number, not {type(value).__name__}")
    if value < low:
        raise ValueError(f"{name} must be at least {low}, not {value}")
    return value


def _digest(listing: Path, panels: Sequence[Mapping[str, str]]) -> str:
    """
    The sha256 of a sheet's listing and of each panel it lists, in order.

    :raises OSError: When the listing or a panel cannot be read.
    """
    found = hashlib.sha256(listing.read_bytes())
    for panel in panels:
        found.update(b"\0" + panel["path"].encode("utf-8") + b"\0")
        found.update(Path(panel["path"]).read_bytes())
    return found.hexdigest()


def _cached(path: Path, digest: str, pinned: Mapping[str, str]) -> npt.NDArray[np.float32] | None:
    """A sheet's cached features, when they were made from these panels by these encoders."""
    try:
        with np.load(path) as held:
            same = (str(held["digest"]) == digest
                    and json.loads(str(held["revisions"])) == dict(pinned))
            return np.asarray(held["features"], np.float32) if same else None
    except (OSError, KeyError, ValueError):
        return None


def sheet_features(conn: sqlite3.Connection) -> tuple[dict[str, npt.NDArray[np.float32]], list[str]]:
    """
    Each asset's features from its newest ``panels`` sheet (module notes), cached per sheet; the
    encoders load (holding the GPU) only when a sheet is not cached.

    :return: ``({asset_id: features}, notes)``: a note for each sheet that could not be read.
    """
    rows = conn.execute("SELECT id, asset_id, path FROM sheets s WHERE kind = 'panels' AND id = "
                        "(SELECT max(id) FROM sheets t WHERE t.asset_id = s.asset_id AND t.kind = 'panels')").fetchall()
    cache = labels_dir() / "taste" / "features"
    pinned = revisions()
    found: dict[str, npt.NDArray[np.float32]] = {}
    notes: list[str] = []
    todo: list[tuple[int, str, str, list[dict[str, str]]]] = []
    for sheet, asset, path in rows:
        listing = Path(path) / "panels.json" if Path(path).is_dir() else Path(path)
        try:
            panels = panels_of(listing)
            digest = _digest(listing, panels)
        except (OSError, ValueError) as error:
            notes.append(f"sheet {sheet} of {asset}: {error}")
            continue
        cached = _cached(cache / f"{sheet}.npz", digest, pinned)
        if cached is not None:
            found[asset] = cached
            continue
        todo.append((int(sheet), str(asset), digest, panels))
    if todo:
        cache.mkdir(parents=True, exist_ok=True)
        with gpu.lock("critic", timeout=_GPU_WAIT):
            held = encoders()
            for sheet, asset, digest, panels in todo:
                try:
                    vector = panel_features(panels, held)
                except ValueError as error:
                    notes.append(f"sheet {sheet} of {asset}: {error}")
                    continue
                np.savez(cache / f"{sheet}.npz", features=vector, digest=digest, revisions=json.dumps(pinned))
                found[asset] = vector
            del held
    return found, notes


def _labels(conn: sqlite3.Connection, have: Mapping[str, object]) -> list[tuple[str, float, float, bool]]:
    """The labels on assets with features: ``(asset, target, weight, explicit)``."""
    found: list[tuple[str, float, float, bool]] = []
    for asset, verdict, weight, source in conn.execute("SELECT asset_id, verdict, weight, source FROM labels ORDER BY id"):
        if asset in have and verdict in _TARGETS:
            scale = _POLISH_WEIGHT if verdict == "POLISH" else 1.0
            found.append((str(asset), _TARGETS[verdict], float(weight) * scale, source != "implicit"))
    return found


def _pairs(conn: sqlite3.Connection, have: Mapping[str, object]) -> list[tuple[str, str, float]]:
    """The decided pairs between assets with features: ``(winner, loser, weight)``."""
    found: list[tuple[str, str, float]] = []
    for a, b, winner, weight in conn.execute("SELECT a, b, winner, weight FROM pairs WHERE winner IS NOT NULL "
                                             "ORDER BY id"):
        if a in have and b in have and a != b:
            found.append((str(a), str(b), float(weight)) if winner == "A" else (str(b), str(a), float(weight)))
    return found


def _fit_probe(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64],
               w: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], float]:
    """Weighted logistic regression with an L2 penalty that does not scale with the weights."""
    import torch

    features, targets, weights = (torch.from_numpy(np.ascontiguousarray(a)) for a in (x, y, w))
    weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=500, tolerance_grad=1e-10,
                                  tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def closure() -> Any:
        optimiser.zero_grad()
        each = torch.nn.functional.binary_cross_entropy_with_logits(features @ weight + bias, targets,
                                                                    reduction="none")
        loss = (weights * each).sum() / len(y) + L2 * weight.pow(2).sum()
        loss.backward()
        return loss

    optimiser.step(closure)
    return weight.detach().numpy().copy(), float(bias.detach()[0])


def _fit_ranker(x: npt.NDArray[np.float64], wins: npt.NDArray[np.int64], losses: npt.NDArray[np.int64],
                w: npt.NDArray[np.float64], seed: int) -> dict[str, npt.NDArray[np.float64]]:
    """A Bradley-Terry MLP: P(winner beats loser) = sigmoid(s(winner) - s(loser))."""
    import torch

    with torch.random.fork_rng(devices=[]):
        _ = torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.ReLU(),
                                  torch.nn.Linear(HIDDEN, 1)).double()
    features = torch.from_numpy(np.ascontiguousarray(x))
    winners, losers = torch.from_numpy(wins), torch.from_numpy(losses)
    weights = torch.from_numpy(np.ascontiguousarray(w))
    optimiser = torch.optim.Adam(net.parameters(), lr=_RANKER_RATE, weight_decay=_RANKER_DECAY)
    for _epoch in range(_RANKER_EPOCHS):
        strength = net(features).squeeze(-1)
        loss = (weights * torch.nn.functional.softplus(strength[losers] - strength[winners])).sum() / weights.sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    first, second = cast(Any, net[0]), cast(Any, net[2])
    return {"w1": first.weight.detach().numpy().copy(), "b1": first.bias.detach().numpy().copy(),
            "w2": second.weight.detach().numpy()[0].copy(), "b2": second.bias.detach().numpy().copy()}


def _strength(ranker: Mapping[str, npt.NDArray[np.float64]], x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.maximum(x @ ranker["w1"].T + ranker["b1"], 0.0) @ ranker["w2"] + float(ranker["b2"][0])


def _auc(scores: npt.NDArray[np.float64], positive: npt.NDArray[np.bool_]) -> float | None:
    """The Mann-Whitney AUC (ties count half), or None without both classes."""
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    for value in np.unique(scores):  # average the ranks of ties
        tied = scores == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _folds(n: int, folds: int, seed: int) -> npt.NDArray[np.int64]:
    """Each of ``n`` items' fold, from a seeded permutation."""
    fold = np.empty(n, np.int64)
    fold[np.random.default_rng(seed).permutation(n)] = np.arange(n) % folds
    return fold


def _save(held: Mapping[str, Any]) -> Path:
    import torch

    folder = labels_dir() / "taste"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.datetime.now(datetime.UTC).date().isoformat()}.pt"
    staging = path.with_suffix(".pt.tmp")
    torch.save(dict(held), staging)
    os.replace(staging, path)
    return path


def train(*, min_labels: int = MIN_LABELS, folds: int = 5, seed: int = 0,
          features: Mapping[str, npt.ArrayLike] | None = None) -> dict[str, Any]:
    """
    Fit the probe and the ranker to the label store (module notes) and save them.

    :param min_labels: Explicit labels (triage or panel) on assets with features needed to train.
    :param folds: Cross-validation folds (of assets for the probe, of pairs for the ranker); fewer
        assets or pairs than folds use as many folds as there are.
    :param seed: Seeds the folds and the ranker's start.
    :param features: Each asset's feature vector; None computes them from the store's ``panels``
        sheets.
    :returns: ``trained``; when False, ``reason``, ``explicit`` (the count) and ``min_labels``;
        when True, ``path``, ``explicit``, ``labels``, ``assets``, ``pairs``, ``auc`` and
        ``pair_accuracy`` (None without both verdicts, or without a ranker), ``folds``, ``seed``
        and ``notes``.
    :raises TypeError: For counts that are not whole numbers.
    :raises ValueError: For ``min_labels`` below 0, ``folds`` below 2, or features of unequal length.
    """
    needed = _count(min_labels, "min_labels", 0)
    k = _count(folds, "folds", 2)
    seed = _count(seed, "seed", 0)
    conn = connect()
    try:
        notes: list[str] = []
        if features is None:
            explicit = conn.execute("SELECT count(*) FROM labels l WHERE source != 'implicit' AND EXISTS "
                                    "(SELECT 1 FROM sheets s WHERE s.asset_id = l.asset_id AND s.kind = 'panels')"
                                    ).fetchone()[0]
            if explicit < needed:
                return _refused(int(explicit), needed)
            vectors, notes = sheet_features(conn)
        else:
            vectors = {str(asset): np.asarray(vector, np.float64).ravel() for asset, vector in features.items()}
        labels = _labels(conn, vectors)
        pairs = _pairs(conn, vectors)
    finally:
        conn.close()
    explicit = sum(1 for label in labels if label[3])
    if explicit < needed:
        return _refused(explicit, needed)
    if not labels:
        return {"trained": False, "reason": "the store has no labels on assets with features", "explicit": 0,
                "min_labels": needed}
    widths = {np.asarray(vector).shape for vector in vectors.values()}
    if len(widths) != 1:
        raise ValueError(f"features must all have one length, not {sorted(widths)}")
    names = sorted({label[0] for label in labels} | {name for pair in pairs for name in pair[:2]})
    index = {name: row for row, name in enumerate(names)}
    raw = np.stack([np.asarray(vectors[name], np.float64) for name in names])
    mean = raw.mean(axis=0)
    std = np.maximum(raw.std(axis=0), 1e-6)
    x = (raw - mean) / std
    rows = np.array([index[label[0]] for label in labels], np.int64)
    y = np.array([label[1] for label in labels], np.float64)
    w = np.array([label[2] for label in labels], np.float64)

    # The probe, cross-validated over folds of assets (an asset's labels stay in one fold).
    asset_fold = _folds(len(names), min(k, len(names)), seed)
    held_out = np.full(len(labels), np.nan)
    for fold in range(min(k, len(names))):
        test = asset_fold[rows] == fold
        if test.all():  # no other asset's labels to fit to: this fold scores nothing
            continue
        weight, bias = _fit_probe(x[rows[~test]], y[~test], w[~test])
        held_out[test] = x[rows[test]] @ weight + bias
    unscored = int(np.isnan(held_out).sum())
    if unscored:
        notes.append(f"no cross-validation for {unscored} label(s): their fold has no other assets to train on")
    hard = (y != 0.5) & ~np.isnan(held_out)
    auc = _auc(held_out[hard], y[hard] == 1.0)
    weight, bias = _fit_probe(x[rows], y, w)

    # The ranker, cross-validated over folds of pairs.
    ranker: dict[str, npt.NDArray[np.float64]] | None = None
    accuracy: float | None = None
    if len(pairs) >= k:
        wins = np.array([index[pair[0]] for pair in pairs], np.int64)
        losses = np.array([index[pair[1]] for pair in pairs], np.int64)
        pw = np.array([pair[2] for pair in pairs], np.float64)
        pair_fold = _folds(len(pairs), k, seed)
        right = 0.0
        for fold in range(k):
            test = pair_fold == fold
            fitted = _fit_ranker(x, wins[~test], losses[~test], pw[~test], seed)
            margin = _strength(fitted, x[wins[test]]) - _strength(fitted, x[losses[test]])
            right += float((margin > 0).sum() + 0.5 * (margin == 0).sum())
        accuracy = right / len(pairs)
        ranker = _fit_ranker(x, wins, losses, pw, seed)
    else:
        notes.append(f"no ranker: {len(pairs)} decided pairs, fewer than {k} folds")
    path = _save({"format": FORMAT, "mean": _tensor(mean), "std": _tensor(std), "weight": _tensor(weight),
                  "bias": bias, "ranker": None if ranker is None else {key: _tensor(value)
                                                                         for key, value in ranker.items()},
                  "auc": auc, "pair_accuracy": accuracy, "revisions": revisions(), "explicit": explicit,
                  "labels": len(labels), "pairs": len(pairs), "folds": k, "seed": seed})
    return {"trained": True, "path": str(path), "explicit": explicit, "labels": len(labels), "assets": len(names),
            "pairs": len(pairs), "auc": auc, "pair_accuracy": accuracy, "folds": k, "seed": seed, "notes": notes}


def _tensor(value: npt.NDArray[np.float64]) -> Any:
    import torch

    return torch.from_numpy(np.ascontiguousarray(value, np.float64))


def _refused(explicit: int, needed: int) -> dict[str, Any]:
    return {"trained": False, "explicit": explicit, "min_labels": needed,
            "reason": f"training needs min_labels={needed} explicit labels on assets with panels; the store has "
                      f"{explicit}"}


def main(argv: Sequence[str] | None = None) -> int:
    """The command line (module notes)."""
    parser = argparse.ArgumentParser(prog="taste.py", description="Train or show the taste critic.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="fit the probe and the ranker to the label store")
    _ = training.add_argument("--min-labels", type=int, default=MIN_LABELS)
    _ = training.add_argument("--folds", type=int, default=5)
    _ = training.add_argument("--seed", type=int, default=0)
    showing = commands.add_parser("show", help="a trained critic's scores (default: the newest)")
    _ = showing.add_argument("file", nargs="?", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            found = train(min_labels=cast(int, args.min_labels), folds=cast(int, args.folds),
                          seed=cast(int, args.seed))
        else:
            from models.taste import latest

            critic = read(cast(Path | None, args.file) or latest())
            found = {"path": str(critic.path), "auc": critic.auc, "pair_accuracy": critic.pair_accuracy,
                     "ranker": critic.ranker is not None, "revisions": critic.revisions}
    except (TypeError, ValueError, TimeoutError) as error:
        print(json.dumps({"error": str(error)}))
        return 1
    print(json.dumps(found, indent=2))
    return 0 if found.get("trained", True) else 1


if __name__ == "__main__":
    sys.exit(main())
