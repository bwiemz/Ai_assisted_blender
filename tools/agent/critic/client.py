# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The critic worker's client (stdlib only, so Blender's Python and the tools can use it).

Every call has a timeout and never raises for the worker: absent, killed, refusing or slow, the
result is ``{"available": False, "reason"}`` (hard gates still decide; learned scores only
advise). A request the worker understands but refuses (a bad image path, an unknown model) comes
back as ``{"available": True, "error"}``. ``health`` counts only BlenderAgent's own worker (its
``SERVICE``) as available: another program answering the port, or a worker that is closing, is
``{"available": False, "reason"}`` with ``"foreign": True`` or ``"closing": True``. The worker listens on 127.0.0.1 at
``BLENDER_AGENT_CRITIC_PORT`` (``DEFAULT_PORT``). Proxies are never used for it. A port in
``RESERVED_PORTS`` is refused with ValueError before anything is sent.
"""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, cast

__all__ = ("DEFAULT_PORT", "HEALTH_TIMEOUT", "PORT_VARIABLE", "SCORE_TIMEOUT", "SERVICE", "UNLOAD_TIMEOUT", "health",
           "port", "score", "shutdown", "unload")

DEFAULT_PORT = 9891
PORT_VARIABLE = "BLENDER_AGENT_CRITIC_PORT"
HEALTH_TIMEOUT = 2.0
SCORE_TIMEOUT = 600.0
UNLOAD_TIMEOUT = 30.0
#: Ports never spoken to: the Blender MCP bridges' (9876 stock, 9877 BlenderAgent) and Zen's (8558, 8559).
RESERVED_PORTS = frozenset({8558, 8559, 9876, 9877})
#: What the worker's ``/health`` says it is, so another service on the port is not taken for it.
SERVICE = "agent-critic"

# Straight to localhost: an http_proxy in the environment must not carry the request away.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def port() -> int:
    """
    The worker's port: ``BLENDER_AGENT_CRITIC_PORT``, else ``DEFAULT_PORT``.

    :raises ValueError: For a value that is not a port number, or a reserved one.
    """
    held = os.environ.get(PORT_VARIABLE)
    if not held:
        return DEFAULT_PORT
    if not held.isdigit() or not 0 < int(held) < 65536:
        raise ValueError(f"{PORT_VARIABLE} must be a port number, not {held!r}")
    if int(held) in RESERVED_PORTS:
        raise ValueError(f"{PORT_VARIABLE} is {held}, a port the critic never uses (reserved: "
                         f"{', '.join(map(str, sorted(RESERVED_PORTS)))})")
    return int(held)


def _timeout(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be seconds, not {type(value).__name__}")
    if not 0.0 < float(value) < float("inf"):
        raise ValueError(f"{name} must be a positive number of seconds, not {value!r}")
    return float(value)


def _where(at: int | None) -> int:
    return port() if at is None else at


def _call(method: str, path: str, body: Mapping[str, Any] | None, timeout: float, at: int | None) -> dict[str, Any]:
    where = _where(at)
    if where in RESERVED_PORTS:
        raise ValueError(f"port {where} is reserved (the Blender MCP bridges' or Zen's): the critic never uses it")
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(f"http://127.0.0.1:{where}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            found = json.loads(cast(bytes, response.read()).decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            said = str(json.loads(error.read().decode("utf-8")).get("error", error.reason))
        except (ValueError, OSError, AttributeError):
            said = str(error.reason)
        finally:
            error.close()
        if error.code < 500:
            return {"available": True, "error": said}
        return {"available": False, "reason": f"the critic worker failed ({error.code}): {said}"}
    except (OSError, http.client.HTTPException, ValueError) as error:  # refused, reset, timed out, garbled
        return {"available": False, "reason": f"no critic worker on port {where}: {type(error).__name__}: {error}"}
    if not isinstance(found, dict):
        return {"available": False, "reason": f"the critic worker on port {where} answered {found!r}"}
    return {"available": True, **cast(dict[str, Any], found)}


def health(*, port: int | None = None, timeout: float = HEALTH_TIMEOUT) -> dict[str, Any]:
    """
    The worker's state.

    :returns: ``{"available": True, "service", "mode", "loaded", "vram", "pid", "closing": False}``, or
        ``{"available": False, "reason"}``, with ``"foreign": True`` when something else answers the
        port and ``"closing": True`` when the worker there is on its way out.
    """
    found = _call("GET", "/health", None, _timeout(timeout, "timeout"), port)
    if not found["available"]:
        return found
    where = _where(port)
    if found.get("service") != SERVICE:
        said = found.get("error") or json.dumps({k: v for k, v in found.items() if k != "available"})[:200]
        return {"available": False, "foreign": True,
                "reason": f"port {where} answers, but not as BlenderAgent's critic worker: {said}"}
    if found.get("closing"):
        return {"available": False, "closing": True, "reason": f"the critic worker on port {where} is closing"}
    return found


def score(images: Sequence[Mapping[str, str]], models: Sequence[str], text: str | None = None, *,
          bible: str | None = None, port: int | None = None, timeout: float = SCORE_TIMEOUT) -> dict[str, Any]:
    """
    Scores of rendered panels by each model, per view.

    :param images: Each ``{"path", "view", "pass"}``: a PNG and the view and pass it shows.
    :param models: Model names the worker knows (``models.names()``).
    :param text: The asset's description, for the image-text models.
    :param bible: The style bible ``dino`` measures against (the worker's default when None).
    :returns: ``{"available": True, "scores": {model: {view: value}}, "worst": {model: view},
        "advisory": {model: bool}}``; ``{"available": True, "error"}`` for a request the worker
        refused; ``{"available": False, "reason"}`` without a worker.
    :raises TypeError: For ``images``, ``models``, ``text`` or ``bible`` of the wrong type.
    """
    held_images, held_models, held_text = cast(object, images), cast(object, models), cast(object, text)
    if isinstance(held_images, str | bytes) or not isinstance(held_images, Sequence):
        raise TypeError(f"images must be a list of {{'path', 'view', 'pass'}}, not {type(held_images).__name__}")
    if not all(isinstance(image, Mapping) for image in held_images):
        raise TypeError("images must be a list of {'path', 'view', 'pass'} mappings")
    if isinstance(held_models, str | bytes) or not isinstance(held_models, Sequence) or \
            not all(isinstance(name, str) for name in held_models):
        raise TypeError("models must be a list of model names")
    if held_text is not None and not isinstance(held_text, str):
        raise TypeError(f"text must be a string or None, not {type(held_text).__name__}")
    if not isinstance(cast(object, bible), str | None):
        raise TypeError(f"bible must be a bible's name or None, not {type(bible).__name__}")
    body: dict[str, Any] = {"images": [dict(image) for image in images], "models": list(models)}
    if text is not None:
        body["text"] = text
    if bible is not None:
        body["bible"] = bible
    return _call("POST", "/score", body, _timeout(timeout, "timeout"), port)


def unload(*, port: int | None = None, timeout: float = UNLOAD_TIMEOUT) -> dict[str, Any]:
    """
    Ask the worker to unload its models, freeing their VRAM (before an Unreal render).

    :returns: ``{"available": True, "loaded": []}``, or ``{"available": False, "reason"}``.
    """
    return _call("POST", "/unload", {}, _timeout(timeout, "timeout"), port)


def shutdown(*, port: int | None = None, timeout: float = HEALTH_TIMEOUT) -> dict[str, Any]:
    """
    Ask the worker to stop (``launch.stop`` uses it).

    :returns: ``{"available": True, "stopping": True}``, or ``{"available": False, "reason"}``.
    """
    return _call("POST", "/shutdown", {}, _timeout(timeout, "timeout"), port)
