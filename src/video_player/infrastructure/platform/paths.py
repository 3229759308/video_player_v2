"""Cross-platform settings, log, data directory, and drop-in plugin directory resolution."""

from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_config_dir, user_log_dir

APP_NAME = "video-player-v2"
APP_AUTHOR = "RoboMasterVision"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def app_config_path() -> Path:
    return Path(user_config_dir(APP_NAME, APP_AUTHOR)) / "settings.json"


def app_log_path() -> Path:
    return Path(user_log_dir(APP_NAME, APP_AUTHOR)) / "video_player.log"


def default_data_dir() -> Path | None:
    """Resolve the shared sibling data root (VIDEO_PLAYER_DATA_DIR -> /data -> ../data)."""
    env_data = os.environ.get("VIDEO_PLAYER_DATA_DIR", "").strip()
    if env_data:
        return Path(env_data).expanduser()
    sibling = repo_root().parent / "data"
    if sibling.is_dir():
        return sibling
    return None


def default_videos_dir() -> Path | None:
    """Resolve the default video library root under the shared data directory."""
    env_videos = os.environ.get("VIDEO_PLAYER_VIDEOS_DIR", "").strip()
    if env_videos:
        candidate = Path(env_videos).expanduser()
        if candidate.is_dir():
            return candidate
    data_dir = default_data_dir()
    if data_dir is not None:
        raw_videos = data_dir / "raw_videos"
        if raw_videos.is_dir():
            return raw_videos
        if data_dir.is_dir():
            return data_dir
    return None


def default_output_dirs(source_root: Path | None = None) -> tuple[Path, Path]:
    """Return default (single_frame_dir, batch_dir) aligned with shared data/workspace/inbox."""
    data_dir = default_data_dir()
    if data_dir is not None:
        inbox = data_dir / "workspace" / "inbox"
        return inbox / "manual", inbox / "batch"
    base = source_root.parent if source_root is not None else Path.cwd()
    return base / "picture", base / "autoextract picture"


def default_plugin_dirs() -> list[Path]:
    """Collect configured drop-in plugin directories (env var + repo plugins/ + user plugins/)."""
    dirs: list[Path] = []
    env_dirs = os.environ.get("VIDEO_PLAYER_PLUGIN_DIRS", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            cleaned = raw.strip()
            if cleaned:
                dirs.append(Path(cleaned).expanduser())
    local_plugins = repo_root() / "plugins"
    if local_plugins not in dirs:
        dirs.append(local_plugins)
    user_plugins = Path(user_config_dir(APP_NAME, APP_AUTHOR)) / "plugins"
    if user_plugins not in dirs:
        dirs.append(user_plugins)
    return dirs


def default_model_dirs() -> list[Path]:
    """Collect model discovery directories from VIDEO_PLAYER_MODEL_DIRS or shared data/models."""
    dirs: list[Path] = []
    env_dirs = os.environ.get("VIDEO_PLAYER_MODEL_DIRS", "").strip()
    if env_dirs:
        for raw in env_dirs.split(os.pathsep):
            cleaned = raw.strip()
            if cleaned:
                dirs.append(Path(cleaned).expanduser())
        return dirs
    data_dir = default_data_dir()
    if data_dir is not None:
        for sub in ("releases", "baselines", "teachers"):
            candidate = data_dir / "models" / sub
            if candidate.is_dir():
                dirs.append(candidate)
    return dirs
