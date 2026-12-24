# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Download one critic model's pinned files into ``HF_HOME`` (``~/BlenderAgent/models``, outside the
install, so a reinstall keeps them), once Brandon has confirmed its licence, and check each
file's sha256.

    fetch.py <model-id> [--licences PATH]

``licences.json`` (``AGENT_CRITIC_LICENCES`` version 1) lists each model's ``id``, ``repo``,
``revision`` (a 40-character commit), ``files``, ``sha256`` (per file), ``licence``,
``source_url``, ``verified`` (the date the licence was read), ``confirmed`` (the date Brandon
confirmed it, else null) and ``notes``.

Exit codes: 0 when every file is in place with its sha256; 2, without downloading anything, for
an id the file lacks, an unconfirmed entry, or one without a pinned revision and a sha256 per
file; 1 when a download fails or a file's sha256 differs (that file is removed).

Run it with the critic venv (``~/BlenderAgent/install/critic/.venv/bin/python``), which has
``huggingface_hub``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

__all__ = ("FORMAT", "HOME_VARIABLE", "LICENCES", "MODELS_DIR", "find", "main", "models_dir", "read_licences",
           "refusal", "sha256")

HERE = Path(__file__).resolve().parent
FORMAT = "AGENT_CRITIC_LICENCES"
LICENCES = HERE / "licences.json"
HOME_VARIABLE = "HF_HOME"
MODELS_DIR = Path.home() / "BlenderAgent" / "models"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


def models_dir() -> Path:
    """Where the weights live: ``$HF_HOME``, else ``MODELS_DIR``."""
    return Path(os.environ.get(HOME_VARIABLE) or MODELS_DIR).expanduser()


def read_licences(path: Path) -> list[dict[str, Any]]:
    """
    The models a licences file lists.

    :raises OSError: When it cannot be read.
    :raises ValueError: When it is not JSON in the ``AGENT_CRITIC_LICENCES`` version 1 format.
    """
    held = cast(object, json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(held, dict):
        # ValueError: the caller's path is right; the file it names is not a licences file
        raise ValueError(f"{path} is not a licences file")  # noqa: TRY004
    record = cast(dict[str, object], held)
    found = record.get("models")
    if record.get("format") != FORMAT or record.get("version") != 1 or not isinstance(found, list):
        raise ValueError(f"{path} is not a {FORMAT} version 1 file")
    if not all(isinstance(entry, dict) for entry in cast(list[object], found)):
        raise ValueError(f"{path}: every model must be an object")
    return cast(list[dict[str, Any]], found)


def find(entries: Sequence[Mapping[str, Any]], model_id: str) -> Mapping[str, Any] | None:
    """The entry with ``model_id``, or None."""
    return next((entry for entry in entries if entry.get("id") == model_id), None)


def refusal(entry: Mapping[str, Any]) -> str | None:
    """Why ``entry`` may not be fetched, or None when it may."""
    name = entry.get("id")
    confirmed = entry.get("confirmed")
    if not isinstance(confirmed, str) or not confirmed:
        return (f"{name}: its licence is not confirmed (\"confirmed\" is {confirmed!r}); Brandon confirms each "
                f"model's licence first")
    if not isinstance(entry.get("repo"), str) or not entry.get("repo"):
        return f"{name}: no repo"
    revision = entry.get("revision")
    if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
        return f"{name}: no pinned revision (a 40-character commit), but {revision!r}"
    files = entry.get("files")
    digests = entry.get("sha256")
    if not isinstance(files, list) or not files or not all(isinstance(file, str) and file
                                                             for file in cast(list[object], files)):
        return f"{name}: no files listed"
    if not isinstance(digests, dict):
        return f"{name}: no sha256 per file"
    held = cast(dict[str, object], digests)
    missing = [file for file in cast(list[str], files) if not isinstance(held.get(file), str)
               or not _DIGEST.fullmatch(cast(str, held[file]))]
    if missing:
        return f"{name}: no sha256 for {', '.join(missing)}"
    return None


def sha256(path: Path) -> str:
    """A file's sha256, hex."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(entry: Mapping[str, Any], home: Path) -> list[Path]:
    """Each of ``entry``'s files at its pinned revision, downloaded into ``home`` (network)."""
    os.environ[HOME_VARIABLE] = str(home)
    hub = importlib.import_module("huggingface_hub")  # the critic venv's; it reads HF_HOME at import
    hf_hub_download = cast(Callable[..., str], hub.hf_hub_download)

    return [Path(hf_hub_download(repo_id=str(entry["repo"]), filename=file, revision=str(entry["revision"])))
            for file in cast(list[str], entry["files"])]


def _remove(path: Path) -> None:
    """A downloaded file and, when it is a cache link, the blob it points at."""
    target = path.resolve()
    path.unlink(missing_ok=True)
    if target != path:
        target.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Fetch one model (module notes); returns the exit code."""
    parser = argparse.ArgumentParser(description="Fetch a critic model whose licence Brandon confirmed.")
    _ = parser.add_argument("model_id")
    _ = parser.add_argument("--licences", type=Path, default=LICENCES)
    args = parser.parse_args(argv)
    model_id, licences = cast(str, args.model_id), cast(Path, args.licences)
    try:
        entries = read_licences(licences)
    except (OSError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    entry = find(entries, model_id)
    if entry is None:
        known = ", ".join(str(item.get("id")) for item in entries) or "none"
        print(f"refused: {licences} has no model {model_id!r}; it has: {known}", file=sys.stderr)
        return 2
    why = refusal(entry)
    if why is not None:
        print(f"refused: {why}", file=sys.stderr)
        return 2
    home = models_dir()
    try:
        paths = _download(entry, home)
    # huggingface_hub raises more than OSError (XetDownloadError, RevisionResolutionError, …): any
    # failure to download is this command's exit code 1, with the error, not a traceback.
    except Exception as error:  # noqa: BLE001
        print(f"{model_id}: download failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    digests = cast(dict[str, str], entry["sha256"])
    failed = False
    for file, path in zip(cast(list[str], entry["files"]), paths, strict=True):
        found = sha256(path)
        if found != digests[file]:
            _remove(path)
            print(f"{model_id}: {file} has sha256 {found}, not {digests[file]}; removed", file=sys.stderr)
            failed = True
        else:
            print(f"{model_id}: {file} ok ({path})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
