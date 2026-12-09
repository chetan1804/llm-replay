"""Support for both ``httpx`` and its API-compatible fork ``httpx2``.

Recent OpenAI and Anthropic SDKs send through ``httpx2``; older ones, LiteLLM
and most other code use ``httpx``. The two share one API but not one set of
classes, so a transport must answer each request with objects from the same
library the request came from. :func:`flavor_of` finds that library.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

import httpx

#: Client libraries llm-replay knows how to intercept, by top-level module name.
FLAVOR_NAMES = ("httpx", "httpx2")


def flavor_of(obj: object) -> ModuleType:
    """The httpx-like module an object (request, response, transport) belongs to."""
    top = type(obj).__module__.partition(".")[0]
    if top in FLAVOR_NAMES and top in sys.modules:
        return sys.modules[top]
    return httpx


def installed_flavors() -> list[ModuleType]:
    """``httpx``, plus ``httpx2`` when it is installed."""
    flavors = [httpx]
    for name in FLAVOR_NAMES[1:]:
        try:
            flavors.append(importlib.import_module(name))
        except ImportError:
            continue
    return flavors
