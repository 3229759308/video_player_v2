"""MD3 shortcut and hot-plug plugin workflow help dialog (F1)."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHBoxLayout, QTextEdit, QVBoxLayout, QWidget

from ..theme.theme_manager import ThemeManager
from ..widgets.md3_widgets import Md3Button

_HELP_HTML = """
<h3>快捷键总览</h3>
<ul>
  <li><b>Ctrl+O</b>：打开录像/视频根目录（同时支持 Bayer RAW/CSV 与 MP4/AVI/MKV/MOV/WEBM）</li>
  <li><b>Space</b>：按真实时间戳播放 / 暂停</li>
  <li><b>A / D</b>：暂停并上一帧 / 下一帧</li>
  <li><b>W / S</b>：跨目录切换上一条 / 下一条录像</li>
  <li><b>Shift+W / Shift+S</b>：切换到上一组 / 下一组文件夹并跳到该组首条</li>
  <li><b>J</b>：暂停并保存当前原始帧 PNG（不受曝光滑块与识别框影响；已存在非空文件自动跳过）</li>
  <li><b>K</b>：开始 / 停止当前录像的间隔批量抽帧</li>
  <li><b>F</b>：开始 / 停止 / 断点续跑 / 重新运行整段模型识别</li>
  <li><b>E</b>：切换显示 / 隐藏识别叠加框</li>
  <li><b>[ / ]</b>：快速切换上/下一个模型进行 A/B 对比（已缓存结果秒切）</li>
  <li><b>Ctrl+R</b>：热重载所有外挂插件（无需重启软件）</li>
  <li><b>鼠标滚轮 / 左键或右键拖动 / 双击画布</b>：以鼠标为中心缩放 100%–1000%、平移、重置缩放</li>
</ul>
<h3>热插拔模型插件工作流</h3>
<p>
  直接将新的 <code>.py</code> 插件放入 <code>plugins/</code> 目录并按 <b>Ctrl+R</b> 即可生效；
  或将 <code>.onnx</code> / <code>.xml</code> 模型直接拖入画布窗口加载。
  单个插件异常会被隔离并在「插件管理」中显示完整报错堆栈，不影响其他内置或自定义插件。
</p>
"""


class HelpDialog(QDialog):
    """Displays keyboard shortcuts and hot-plug workflow guide."""

    def __init__(self, theme: ThemeManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("快捷键与热插拔使用指南")
        self.resize(560, 440)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        viewer = QTextEdit(self)
        viewer.setReadOnly(True)
        viewer.setHtml(_HELP_HTML)
        root.addWidget(viewer, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        ok_btn = Md3Button("知道了", theme, variant="filled", parent=self)
        ok_btn.clicked.connect(self.accept)
        footer.addWidget(ok_btn)
        root.addLayout(footer)
