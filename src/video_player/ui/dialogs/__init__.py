"""MD3 dialogs for multi-video batch extraction, hot-plug plugin management, and help."""

from __future__ import annotations

from .batch_extract_dialog import BatchExtractDialog
from .help_dialog import HelpDialog
from .plugin_manager_dialog import PluginManagerDialog

__all__ = ["BatchExtractDialog", "HelpDialog", "PluginManagerDialog"]
