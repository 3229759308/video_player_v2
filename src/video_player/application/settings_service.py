"""Persistent user settings (theme pack, light/dark mode, plugin dirs, model dirs, thresholds)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..infrastructure.platform.paths import app_config_path, default_model_dirs, default_plugin_dirs

logger = logging.getLogger(__name__)


@dataclass
class AppSettings:
    """Serializable application preferences persisted as JSON."""

    theme_pack: str = "blue_miku"  # blue_miku | green | golden_harvest
    dark_mode: bool = True
    last_video_dir: str = ""
    single_output_dir: str = ""
    batch_output_dir: str = ""
    plugin_dirs: list[str] = field(default_factory=list)
    model_dirs: list[str] = field(default_factory=list)
    last_model_path: str = ""
    active_plugin_id: str = "auto"
    backend_preference: str = "auto"  # auto | openvino | onnxruntime
    conf_thres: float = 0.25
    iou_thres: float = 0.45
    extract_interval: int = 10
    extract_format: str = "png"
    extract_jpeg_quality: int = 95
    show_overlay: bool = True


class SettingsService:
    """Loads and atomically persists AppSettings in the platform config directory."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = (path or app_config_path()).expanduser()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> AppSettings:
        settings = AppSettings(
            plugin_dirs=[str(p) for p in default_plugin_dirs()],
            model_dirs=[str(p) for p in default_model_dirs()],
        )
        if not self._path.is_file():
            return settings
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("读取配置文件失败，已回退默认设置: %s", exc)
            return settings
        if not isinstance(raw, dict):
            return settings

        defaults = asdict(settings)
        for key, default_val in defaults.items():
            if key not in raw:
                continue
            val = raw[key]
            if isinstance(default_val, bool):
                setattr(settings, key, bool(val))
            elif isinstance(default_val, int):
                setattr(settings, key, int(val))
            elif isinstance(default_val, float):
                setattr(settings, key, float(val))
            elif isinstance(default_val, list) and isinstance(val, list):
                setattr(settings, key, [str(item) for item in val if str(item).strip()])
            elif isinstance(default_val, str) and isinstance(val, str):
                setattr(settings, key, val)

        # Ensure env/repo default plugin & model dirs remain present (preserving default priority)
        for env_dir in default_plugin_dirs():
            text = str(env_dir)
            if text not in settings.plugin_dirs:
                settings.plugin_dirs.append(text)
        missing_model_dirs = [
            str(env_dir)
            for env_dir in default_model_dirs()
            if str(env_dir) not in settings.model_dirs
        ]
        if missing_model_dirs:
            settings.model_dirs = [*missing_model_dirs, *settings.model_dirs]
        return settings

    def save(self, settings: AppSettings) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(asdict(settings), ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self._path.name}.", suffix=".tmp", dir=self._path.parent
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            tmp_path.replace(self._path)
        finally:
            tmp_path.unlink(missing_ok=True)
