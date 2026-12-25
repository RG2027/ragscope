"""Plugins: a class with `@register(kind, name)` in a file inside the matching folder."""

import importlib
import inspect
import pkgutil
from collections.abc import Callable
from typing import Any

from ragscope.types import RagscopeError

_FOLDERS = {
    "chunker": "chunkers",
    "retriever": "retrievers",
    "reranker": "rerankers",
    "metric": "metrics",
}
_plugins: dict[str, dict[str, type]] = {kind: {} for kind in _FOLDERS}


def register(kind: str, name: str) -> Callable[[type], type]:
    def decorator(cls: type) -> type:
        if name in _plugins[kind]:
            raise RagscopeError(f"The {kind} '{name}' is already registered")
        _plugins[kind][name] = cls
        return cls

    return decorator


def available(kind: str) -> list[str]:
    """Import every file in the plugin folder, then list the registered names."""
    package = importlib.import_module(f"ragscope.{_FOLDERS[kind]}")
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module.name}")
    return sorted(_plugins[kind])


def find(kind: str, name: str, **params: Any) -> type:
    """Check name and settings without creating the plugin, which could load a model."""
    names = available(kind)
    if name not in names:
        raise RagscopeError(f"Unknown {kind} '{name}'. Available: {', '.join(names)}")
    try:
        inspect.signature(_plugins[kind][name]).bind(**params)
    except TypeError as error:
        raise RagscopeError(f"Wrong settings for {kind} '{name}': {error}") from None
    return _plugins[kind][name]


def create(kind: str, name: str, **params: Any) -> Any:
    cls = find(kind, name, **params)
    try:
        return cls(**params)
    except (TypeError, ValueError) as error:
        raise RagscopeError(f"Wrong settings for {kind} '{name}': {error}") from error
