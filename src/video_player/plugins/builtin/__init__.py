"""Built-in detector plugins shipped with video_player_v2."""

from __future__ import annotations

from ...domain.plugin_api import DetectorPlugin
from .armor_v2_11col import ArmorV2ElevenColPlugin
from .shenzhen_0526 import Shenzhen0526Plugin
from .v8n_0726 import V8n0726Plugin
from .yolo_bbox import YoloBboxPlugin


def builtin_plugins() -> list[DetectorPlugin]:
    """Return built-in detector plugins sorted by routing priority."""
    return [
        ArmorV2ElevenColPlugin(),
        Shenzhen0526Plugin(),
        V8n0726Plugin(),
        YoloBboxPlugin(),
    ]


__all__ = [
    "ArmorV2ElevenColPlugin",
    "Shenzhen0526Plugin",
    "V8n0726Plugin",
    "YoloBboxPlugin",
    "builtin_plugins",
]
