"""AST-based architecture boundary tests enforcing strict Clean Architecture layering."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "video_player"


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.add(node.module.split(".")[0])
            if node.level > 0 and node.module:
                for part in node.module.split("."):
                    found.add(part)
    return found


def test_domain_has_zero_framework_or_outer_layer_dependencies() -> None:
    forbidden = {
        "PySide6",
        "PyQt6",
        "cv2",
        "openvino",
        "onnxruntime",
        "application",
        "infrastructure",
        "plugins",
        "ui",
    }
    domain_dir = SRC_ROOT / "domain"
    py_files = list(domain_dir.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        imports = _collect_imports(py_file)
        violated = imports & forbidden
        assert not violated, f"{py_file} illegally imports {violated}"


def test_application_has_zero_qt_or_ui_dependencies() -> None:
    forbidden = {"PySide6", "PyQt6", "ui"}
    app_dir = SRC_ROOT / "application"
    py_files = list(app_dir.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        imports = _collect_imports(py_file)
        violated = imports & forbidden
        assert not violated, f"{py_file} illegally imports {violated}"
