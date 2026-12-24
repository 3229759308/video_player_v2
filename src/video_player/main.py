"""GUI entrypoint (`video-player`) with Creeper-Qt MD3 styling, CJK font setup, and smoke test."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from .infrastructure.platform.logging_setup import configure_logging
from .ui.theme.color_scheme import THEME_PACKS

logger = logging.getLogger(__name__)


def _sanitize_qt_plugin_env() -> None:
    """Prevent opencv-python bundled Qt plugins from colliding with PySide6 on Linux."""
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
    if "cv2" in plugin_path:
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-player",
        description="RoboMaster Video Player v2 · Creeper-Qt MD3 热插拔模型验证工作台",
    )
    parser.add_argument("--videos", type=Path, default=None, help="启动时打开的录像或视频目录")
    parser.add_argument("--output", type=Path, default=None, help="单帧抽帧默认输出目录")
    parser.add_argument("--model", type=Path, default=None, help="启动时预选的模型权重文件")
    parser.add_argument("--plugin", type=str, default=None, help="显式指定插件 ID（默认 auto）")
    parser.add_argument(
        "--theme",
        choices=tuple(THEME_PACKS.keys()),
        default=None,
        help="初始 Creeper-Qt Material Design 3 主题配色包",
    )
    parser.add_argument(
        "--light",
        action="store_true",
        help="以浅色模式启动（默认跟随配置或深色模式）",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="无头自检：启动真实 Qt 事件循环并验证主窗口初始化后立即退出",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _sanitize_qt_plugin_env()
    configure_logging()

    parser = build_parser()
    args = parser.parse_args(argv)

    def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: object) -> None:
        logger.critical(
            "未捕获异常:\n%s",
            "".join(traceback.format_exception(exc_type, exc, tb)),  # type: ignore[arg-type]
        )
        sys.__excepthook__(exc_type, exc, tb)  # type: ignore[arg-type]

    sys.excepthook = _excepthook

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow

    app = QApplication(list(sys.argv[:1]))
    app.setApplicationName("video-player-v2")
    font = QFont()
    font.setFamilies(["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "Sans Serif"])
    font.setPointSize(10)
    app.setFont(font)

    dark_mode: bool | None = False if args.light else None
    window = MainWindow(
        initial_videos=args.videos,
        initial_output=args.output,
        initial_model=args.model,
        initial_plugin=args.plugin,
        theme_pack=args.theme,
        dark_mode=dark_mode,
    )

    if args.smoke_test:
        window.show()

        def _finish_smoke() -> None:
            sys.stdout.write("VIDEO_PLAYER_SMOKE_OK\n")
            sys.stdout.flush()
            window.close()
            app.quit()

        QTimer.singleShot(80, _finish_smoke)
        return int(app.exec())

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
