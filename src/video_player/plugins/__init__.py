"""Hot-pluggable detector plugin package (built-in plugins + runtime factory)."""

from __future__ import annotations

from .builtin import builtin_plugins

__all__ = ["builtin_plugins"]
