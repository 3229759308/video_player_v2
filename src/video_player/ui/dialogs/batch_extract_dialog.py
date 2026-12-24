"""Multi-video parallel batch extraction dialog (GUI replacement for legacy frame_extractor)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ...application.extraction_service import BatchExtractionSummary, check_batch_collisions
from ...application.library_service import discover_clips
from ...domain.models import ExtractionPolicy
from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Button, Md3Card
from ..workers.extraction_worker import BatchExtractionWorker


class BatchExtractDialog(QDialog):
    """Parallel batch frame extractor for mixed Bayer RAW/CSV recordings and standard videos."""

    def __init__(
        self,
        theme: ThemeManager,
        *,
        initial_input: Path | None = None,
        initial_output: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme = theme
        self._worker: BatchExtractionWorker | None = None

        self.setWindowTitle("多视频并行批量抽帧")
        self.resize(620, 480)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        cfg_card = Md3Card(theme, title="抽帧参数配置", parent=self)
        form = QFormLayout()
        form.setSpacing(8)

        # Input dir
        in_row = QHBoxLayout()
        self.input_edit = QLineEdit(str(initial_input) if initial_input else "", self)
        in_btn = Md3Button("选择目录", theme, variant="outlined", compact=True, parent=self)
        in_btn.clicked.connect(self._browse_input)
        in_row.addWidget(self.input_edit, 1)
        in_row.addWidget(in_btn)
        form.addRow("输入目录", in_row)

        # Output dir
        out_row = QHBoxLayout()
        self.output_edit = QLineEdit(str(initial_output) if initial_output else "", self)
        out_btn = Md3Button("选择目录", theme, variant="outlined", compact=True, parent=self)
        out_btn.clicked.connect(self._browse_output)
        out_row.addWidget(self.output_edit, 1)
        out_row.addWidget(out_btn)
        form.addRow("输出目录", out_row)

        # Step + Format + Quality + Workers
        opts_row = QHBoxLayout()
        self.step_spin = QSpinBox(self)
        self.step_spin.setRange(1, 10000)
        self.step_spin.setValue(10)
        opts_row.addWidget(self.step_spin)

        self.format_combo = QComboBox(self)
        self.format_combo.addItem("PNG (无损)", "png")
        self.format_combo.addItem("JPG (压缩)", "jpg")
        opts_row.addWidget(self.format_combo)

        self.quality_spin = QSpinBox(self)
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(95)
        self.quality_spin.setPrefix("JPG质量 ")
        opts_row.addWidget(self.quality_spin)

        self.workers_spin = QSpinBox(self)
        self.workers_spin.setRange(1, 16)
        self.workers_spin.setValue(4)
        self.workers_spin.setPrefix("线程 ")
        opts_row.addWidget(self.workers_spin)
        form.addRow("间隔与格式", opts_row)

        flags_row = QHBoxLayout()
        self.hierarchy_check = QCheckBox("保持源目录子文件夹结构", self)
        self.hierarchy_check.setChecked(True)
        self.overwrite_check = QCheckBox("覆盖已存在文件", self)
        flags_row.addWidget(self.hierarchy_check)
        flags_row.addWidget(self.overwrite_check)
        flags_row.addStretch(1)
        form.addRow("导出选项", flags_row)

        cfg_card.body_layout.addLayout(form)
        root.addWidget(cfg_card)

        # Progress + log
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        self.log_box = QPlainTextEdit(self)
        self.log_box.setReadOnly(True)
        root.addWidget(self.log_box, 1)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.start_btn = Md3Button("开始批量抽帧", theme, variant="filled", parent=self)
        self.start_btn.clicked.connect(self._on_start_or_cancel)
        btn_row.addWidget(self.start_btn)

        self.close_btn = Md3Button("关闭", theme, variant="outlined", parent=self)
        self.close_btn.clicked.connect(self.close)
        btn_row.addWidget(self.close_btn)
        root.addLayout(btn_row)

    def _browse_input(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择录像/视频输入目录", self.input_edit.text()
        )
        if chosen:
            self.input_edit.setText(chosen)

    def _browse_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择批量抽帧输出目录", self.output_edit.text()
        )
        if chosen:
            self.output_edit.setText(chosen)

    def _on_start_or_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.log_box.appendPlainText("正在取消任务，已写完的帧将保留...")
            return

        in_text = self.input_edit.text().strip()
        out_text = self.output_edit.text().strip()
        if not in_text or not out_text:
            QMessageBox.warning(self, "缺少路径", "请先选择输入目录和输出目录。")
            return

        try:
            source_root, clips = discover_clips(Path(in_text))
        except Exception as exc:
            QMessageBox.critical(self, "扫描失败", str(exc))
            return
        if not clips:
            QMessageBox.information(
                self, "未找到视频", "所选目录下没有 RAW/CSV 录像或常见视频文件。"
            )
            return

        policy = ExtractionPolicy(
            interval=self.step_spin.value(),
            image_format=str(self.format_combo.currentData() or "png"),
            jpeg_quality=self.quality_spin.value(),
            overwrite=self.overwrite_check.isChecked(),
            preserve_hierarchy=self.hierarchy_check.isChecked(),
        )
        collisions = check_batch_collisions(
            clips,
            source_root=source_root,
            output_root=Path(out_text),
            policy=policy,
        )
        if collisions:
            QMessageBox.critical(self, "输出路径冲突预检未通过", "\n".join(collisions[:10]))
            return

        self.log_box.clear()
        self.log_box.appendPlainText(f"共发现 {len(clips)} 个录像/视频，开始并行抽帧...")
        self.progress_bar.setRange(0, len(clips))
        self.progress_bar.setValue(0)
        self.start_btn.setText("取消抽帧")
        self.start_btn.set_variant("danger")

        worker = BatchExtractionWorker(
            clips,
            source_root=source_root,
            output_root=Path(out_text),
            policy=policy,
            workers=self.workers_spin.value(),
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.finished_summary.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        worker.start()

    def _on_progress(self, done: int, total: int, name: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)
        self.log_box.appendPlainText(f"[{done}/{total}] 已完成：{name}")

    def _on_finished(self, summary: object) -> None:
        self.start_btn.setText("开始批量抽帧")
        self.start_btn.set_variant("filled")
        if isinstance(summary, BatchExtractionSummary):
            status = "已取消" if summary.cancelled else "已完成"
            self.log_box.appendPlainText(
                f"{status}：处理 {summary.processed_clips}/{summary.total_clips} 个视频，"
                f"写入 {summary.written_frames} 帧，跳过 {summary.skipped_frames} 帧。"
            )
            for err in summary.errors:
                self.log_box.appendPlainText(f"[错误] {err}")

    def _on_failed(self, msg: str) -> None:
        self.start_btn.setText("开始批量抽帧")
        self.start_btn.set_variant("filled")
        self.log_box.appendPlainText(f"[失败] {msg}")

    def closeEvent(self, event: object) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(5000)
        super().closeEvent(event)  # type: ignore[arg-type]
