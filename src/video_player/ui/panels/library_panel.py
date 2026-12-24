"""Recording & video library tree panel with folder grouping (W/S and Shift+W/Shift+S)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLineEdit, QTreeWidget, QTreeWidgetItem, QWidget

from ...application.library_service import group_clips_by_folder
from ...domain.models import MediaClipInfo, MediaKind
from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Card


class LibraryPanel(Md3Card):
    """Displays discovered RAW/CSV recordings and standard videos grouped by folder."""

    clip_selected = Signal(object)  # MediaClipInfo

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(theme, title="录像与视频库", subtitle="0 项", parent=parent)
        self._clips: list[MediaClipInfo] = []
        self._groups: list[tuple[Path, list[MediaClipInfo]]] = []
        self._clip_items: dict[Path, QTreeWidgetItem] = {}
        self._suppress_signal = False

        self.filter_edit = QLineEdit(self)
        self.filter_edit.setPlaceholderText("筛选录像或目录名...")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.body_layout.addWidget(self.filter_edit)

        self.tree = QTreeWidget(self)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setAnimated(True)
        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        self.body_layout.addWidget(self.tree, 1)

    @property
    def clips(self) -> list[MediaClipInfo]:
        return list(self._clips)

    def set_clips(self, clips: Sequence[MediaClipInfo]) -> None:
        self._clips = list(clips)
        self._groups = group_clips_by_folder(self._clips)
        self._rebuild_tree()
        self.set_subtitle(f"{len(self._clips)} 项 · {len(self._groups)} 组")

    def _rebuild_tree(self) -> None:
        self._suppress_signal = True
        try:
            self.tree.clear()
            self._clip_items.clear()
            for folder, folder_clips in self._groups:
                folder_label = (
                    "根目录" if folder == Path() or str(folder) == "." else folder.as_posix()
                )
                group_item = QTreeWidgetItem(self.tree, [f"{folder_label} ({len(folder_clips)})"])
                group_item.setFlags(group_item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                for clip in folder_clips:
                    tag = "RAW" if clip.kind == MediaKind.RAW_CSV else "VID"
                    child = QTreeWidgetItem(group_item, [f"[{tag}] {clip.display_name}"])
                    child.setData(0, Qt.ItemDataRole.UserRole, clip)
                    child.setToolTip(0, str(clip.path))
                    self._clip_items[clip.path] = child
                group_item.setExpanded(True)
        finally:
            self._suppress_signal = False
        self._apply_filter(self.filter_edit.text())

    def _apply_filter(self, keyword: str) -> None:
        needle = keyword.strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(i)
            if group is None:
                continue
            any_visible = False
            for j in range(group.childCount()):
                child = group.child(j)
                if child is None:
                    continue
                clip: MediaClipInfo | None = child.data(0, Qt.ItemDataRole.UserRole)
                haystack = (
                    f"{clip.relative_path.as_posix()} {clip.display_name}".lower()
                    if clip is not None
                    else child.text(0).lower()
                )
                visible = not needle or needle in haystack
                child.setHidden(not visible)
                if visible:
                    any_visible = True
            group.setHidden(not any_visible)

    def select_clip(self, clip: MediaClipInfo, *, emit: bool = False) -> None:
        item = self._clip_items.get(clip.path)
        if item is None:
            return
        self._suppress_signal = not emit
        try:
            self.tree.setCurrentItem(item)
            self.tree.scrollToItem(item)
        finally:
            self._suppress_signal = False

    def step_clip(self, current: MediaClipInfo | None, delta: int) -> MediaClipInfo | None:
        if not self._clips:
            return None
        if current is None:
            return self._clips[0]
        try:
            idx = next(i for i, c in enumerate(self._clips) if c.path == current.path)
        except StopIteration:
            return self._clips[0]
        nxt = idx + delta
        if 0 <= nxt < len(self._clips):
            return self._clips[nxt]
        return None

    def step_folder(self, current: MediaClipInfo | None, delta: int) -> MediaClipInfo | None:
        if not self._groups:
            return None
        if current is None:
            return self._groups[0][1][0]
        cur_folder = current.relative_path.parent
        try:
            idx = next(i for i, (folder, _) in enumerate(self._groups) if folder == cur_folder)
        except StopIteration:
            return self._groups[0][1][0]
        nxt = idx + delta
        if 0 <= nxt < len(self._groups):
            return self._groups[nxt][1][0]
        return None

    def _on_current_item_changed(
        self,
        current: QTreeWidgetItem | None,
        previous: QTreeWidgetItem | None,
    ) -> None:
        del previous
        if self._suppress_signal or current is None:
            return
        clip = current.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(clip, MediaClipInfo):
            self.clip_selected.emit(clip)
