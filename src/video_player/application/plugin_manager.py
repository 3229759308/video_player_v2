"""Hot-pluggable detector plugin manager (3 discovery channels + live reload + fault isolation)."""

from __future__ import annotations

import importlib.machinery
import importlib.metadata
import importlib.util
import logging
import sys
import traceback
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..domain.plugin_api import (
    DetectorPlugin,
    LoadedModelSession,
    ModelProbe,
    PluginLoadRecord,
    PluginManifest,
    PluginRuntimeOptions,
)
from ..infrastructure.platform.paths import default_plugin_dirs
from ..infrastructure.runtime.probe import probe_model
from ..plugins.builtin import builtin_plugins

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "video_player.plugins"


class _NoCacheSourceFileLoader(importlib.machinery.SourceFileLoader):
    """SourceFileLoader that compiles fresh source on every hot-reload without .pyc caching."""

    def get_code(self, fullname: str) -> Any:
        source_path = self.get_filename(fullname)
        source_bytes = self.get_data(source_path)
        return self.source_to_code(source_bytes, source_path)


def _validate_plugin(obj: Any) -> DetectorPlugin:
    manifest = getattr(obj, "manifest", None)
    if not isinstance(manifest, PluginManifest):
        raise TypeError("插件对象必须包含 PluginManifest 类型的 manifest 属性")
    if not manifest.plugin_id.strip():
        raise ValueError("插件 manifest.plugin_id 不能为空")
    if not callable(getattr(obj, "can_handle", None)):
        raise TypeError(f"插件 {manifest.plugin_id} 缺少 can_handle(model_path, probe) 方法")
    if not callable(getattr(obj, "load", None)):
        raise TypeError(f"插件 {manifest.plugin_id} 缺少 load(model_path, options) 方法")
    return obj


def _normalize_registered(returned: Any) -> list[DetectorPlugin]:
    if returned is None:
        raise ValueError("register() 返回值为 None，需返回 DetectorPlugin 或其列表")
    if isinstance(returned, Iterable) and not isinstance(returned, str | bytes | dict):
        items = list(returned)
        if not items:
            raise ValueError("register() 返回了空列表")
        return [_validate_plugin(item) for item in items]
    return [_validate_plugin(returned)]


class PluginManager:
    """Manages built-in, drop-in directory, and Python entry_point detector plugins."""

    def __init__(
        self,
        plugin_dirs: Sequence[Path] | None = None,
        *,
        include_builtins: bool = True,
        include_entry_points: bool = True,
    ) -> None:
        self._plugin_dirs: list[Path] = (
            [p.expanduser() for p in plugin_dirs]
            if plugin_dirs is not None
            else default_plugin_dirs()
        )
        self._include_builtins = include_builtins
        self._include_entry_points = include_entry_points
        self._plugins: dict[str, DetectorPlugin] = {}
        self._records: list[PluginLoadRecord] = []
        self._reload_epoch = 0
        self.reload_plugins()

    @property
    def plugin_dirs(self) -> tuple[Path, ...]:
        return tuple(self._plugin_dirs)

    @property
    def reload_epoch(self) -> int:
        return self._reload_epoch

    def set_plugin_dirs(self, plugin_dirs: Sequence[Path]) -> list[PluginLoadRecord]:
        self._plugin_dirs = [p.expanduser() for p in plugin_dirs]
        return self.reload_plugins()

    def reload_plugins(
        self,
        plugin_dirs: Sequence[Path] | None = None,
    ) -> list[PluginLoadRecord]:
        """Re-scan all 3 discovery channels with unique module namespaces for true hot-reload."""
        if plugin_dirs is not None:
            self._plugin_dirs = [p.expanduser() for p in plugin_dirs]

        self._reload_epoch += 1
        plugins: dict[str, DetectorPlugin] = {}
        records: list[PluginLoadRecord] = []

        if self._include_builtins:
            for plugin in builtin_plugins():
                validated = _validate_plugin(plugin)
                m = validated.manifest
                plugins[m.plugin_id] = validated
                records.append(
                    PluginLoadRecord(
                        plugin_id=m.plugin_id,
                        display_name=m.display_name,
                        source="builtin",
                        loaded=True,
                        version=m.version,
                        extensions=m.supported_extensions,
                        description=m.description,
                    )
                )

        if self._include_entry_points:
            self._load_entry_points(plugins, records)

        self._load_dropin_directories(plugins, records)

        self._plugins = plugins
        self._records = records
        return list(records)

    def _load_entry_points(
        self,
        plugins: dict[str, DetectorPlugin],
        records: list[PluginLoadRecord],
    ) -> None:
        try:
            eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
        except Exception as exc:
            logger.warning("扫描 entry_points(%s) 失败: %s", ENTRY_POINT_GROUP, exc)
            return

        for ep in eps:
            source = f"entry_point:{ep.name}"
            try:
                factory = ep.load()
                produced = factory() if callable(factory) else factory
                for plugin in _normalize_registered(produced):
                    m = plugin.manifest
                    plugins[m.plugin_id] = plugin
                    records.append(
                        PluginLoadRecord(
                            plugin_id=m.plugin_id,
                            display_name=m.display_name,
                            source=source,
                            loaded=True,
                            version=m.version,
                            extensions=m.supported_extensions,
                            description=m.description,
                        )
                    )
            except Exception as exc:
                logger.warning("加载 entry_point 插件 %s 失败: %s", ep.name, exc)
                records.append(
                    PluginLoadRecord(
                        plugin_id=f"entry_point.{ep.name}",
                        display_name=ep.name,
                        source=source,
                        loaded=False,
                        error=f"{exc}\n{traceback.format_exc(limit=4)}",
                    )
                )

    def _discover_dropin_files(self) -> list[Path]:
        files: list[Path] = []
        seen: set[Path] = set()
        for raw_dir in self._plugin_dirs:
            directory = raw_dir.expanduser()
            if not directory.is_dir():
                continue
            candidates: list[Path] = []
            for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
                if entry.name.startswith("_") or entry.name.startswith("."):
                    continue
                if entry.is_file() and entry.suffix.lower() == ".py":
                    candidates.append(entry)
                elif entry.is_dir() and (entry / "plugin.py").is_file():
                    candidates.append(entry / "plugin.py")
            for candidate in candidates:
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    files.append(resolved)
        return files

    def _load_dropin_directories(
        self,
        plugins: dict[str, DetectorPlugin],
        records: list[PluginLoadRecord],
    ) -> None:
        for idx, file_path in enumerate(self._discover_dropin_files()):
            source = f"directory:{file_path}"
            module_name = f"video_player_ext_plugin_{self._reload_epoch}_{idx}_{file_path.stem}"
            try:
                loader = _NoCacheSourceFileLoader(module_name, str(file_path))
                spec = importlib.util.spec_from_file_location(
                    module_name,
                    file_path,
                    loader=loader,
                )
                if spec is None or spec.loader is None:
                    raise ImportError(f"无法为插件文件创建模块规范：{file_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                try:
                    spec.loader.exec_module(module)
                except Exception:
                    sys.modules.pop(module_name, None)
                    raise

                register_fn = getattr(module, "register", None) or getattr(
                    module, "create_plugin", None
                )
                if not callable(register_fn):
                    raise AttributeError(
                        "外挂插件必须暴露 register() -> DetectorPlugin | list[DetectorPlugin] 函数"
                    )

                for plugin in _normalize_registered(register_fn()):
                    m = plugin.manifest
                    plugins[m.plugin_id] = plugin
                    records.append(
                        PluginLoadRecord(
                            plugin_id=m.plugin_id,
                            display_name=m.display_name,
                            source=source,
                            loaded=True,
                            version=m.version,
                            extensions=m.supported_extensions,
                            description=m.description,
                        )
                    )
            except Exception as exc:
                logger.warning("隔离失败的外挂插件 %s: %s", file_path, exc)
                records.append(
                    PluginLoadRecord(
                        plugin_id=f"failed.{file_path.stem}",
                        display_name=file_path.name,
                        source=source,
                        loaded=False,
                        error=f"{exc}\n{traceback.format_exc(limit=5)}",
                    )
                )

    def list_plugins(self) -> list[DetectorPlugin]:
        return sorted(
            self._plugins.values(),
            key=lambda p: (p.manifest.priority, p.manifest.plugin_id),
        )

    def list_records(self) -> list[PluginLoadRecord]:
        return list(self._records)

    def supported_extensions(self) -> frozenset[str]:
        exts: set[str] = {".onnx", ".xml"}
        for plugin in self._plugins.values():
            for ext in plugin.manifest.supported_extensions:
                if ext:
                    exts.add(ext.lower())
        return frozenset(exts)

    def get_plugin(self, plugin_id: str) -> DetectorPlugin:
        plugin = self._plugins.get(plugin_id)
        if plugin is None:
            available = ", ".join(p.manifest.plugin_id for p in self.list_plugins())
            raise KeyError(f"未找到插件 '{plugin_id}'（当前可用：{available}）")
        return plugin

    def resolve_plugin(
        self,
        model_path: Path,
        *,
        explicit_plugin_id: str = "auto",
    ) -> tuple[DetectorPlugin, ModelProbe | None]:
        resolved = model_path.expanduser().resolve(strict=True)
        if explicit_plugin_id and explicit_plugin_id != "auto":
            return self.get_plugin(explicit_plugin_id), None

        try:
            probe = probe_model(resolved)
        except Exception as exc:
            logger.debug("探测模型结构失败 (%s): %s", resolved.name, exc)
            probe = ModelProbe(extension=resolved.suffix.lower())

        for plugin in self.list_plugins():
            try:
                if plugin.can_handle(resolved, probe):
                    return plugin, probe
            except Exception as exc:
                logger.warning(
                    "插件 %s 的 can_handle() 执行异常（已跳过）: %s",
                    plugin.manifest.plugin_id,
                    exc,
                )

        shapes = probe.output_shapes if probe is not None else ()
        raise ValueError(
            f"没有已加载插件能够处理模型 {resolved.name} "
            f"(后缀={resolved.suffix.lower()}, 输出形状={shapes})。"
            "请在插件栏手动指定插件或放入新的热插拔插件后按 Ctrl+R 重载。"
        )

    def open_session(
        self,
        model_path: Path,
        *,
        explicit_plugin_id: str = "auto",
        options: PluginRuntimeOptions | None = None,
    ) -> tuple[DetectorPlugin, LoadedModelSession]:
        resolved = model_path.expanduser().resolve(strict=True)
        plugin, _ = self.resolve_plugin(resolved, explicit_plugin_id=explicit_plugin_id)
        session = plugin.load(resolved, options or PluginRuntimeOptions())
        return plugin, session
