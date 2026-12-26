"""Tests for release-manifest model catalog discovery, ordering, and OpenVINO .bin signatures."""

from __future__ import annotations

import json
import os
from pathlib import Path

from video_player.application.library_service import discover_model_catalog, discover_models
from video_player.domain.plugin_api import ModelSignature


def test_release_manifest_catalog_ordering_and_metadata(tmp_path: Path) -> None:
    releases_dir = tmp_path / "releases"
    baselines_dir = tmp_path / "baselines"
    releases_dir.mkdir()
    baselines_dir.mkdir()

    # Create b0 (high_speed) and b1 (primary_accuracy, recommended_default) + unlisted drop-in
    for name in (
        "armor_b0.onnx",
        "armor_b0.xml",
        "armor_b0.bin",
        "armor_b1.onnx",
        "armor_b1.xml",
        "armor_b1.bin",
        "zz_unlisted_release.onnx",
        "zz_unlisted_release.xml",
    ):
        (releases_dir / name).write_bytes(b"stub")

    manifest = {
        "schema_version": "1.0",
        "release_id": "v2.0-phase3-qat",
        "models": [
            {
                "release_name": "armor_b0",
                "tier": "high_speed",
                "recommended_default": False,
                "backbone": "hgnetv2_b0",
                "files": {
                    "xml": {"filename": "armor_b0.xml"},
                    "onnx": {"filename": "armor_b0.onnx"},
                },
                "openvino_benchmark": {"mean_ms": 3.92, "fps": 255.4},
                "validation_metrics": {
                    "0.70": {"f1": 0.9798, "corner_mean_orig_px": 0.95, "corner_p95_orig_px": 2.21}
                },
            },
            {
                "release_name": "armor_b1",
                "tier": "primary_accuracy",
                "recommended_default": True,
                "backbone": "hgnetv2_b1",
                "files": {
                    "xml": {"filename": "armor_b1.xml"},
                    "onnx": {"filename": "armor_b1.onnx"},
                },
                "openvino_benchmark": {"mean_ms": 5.69, "fps": 175.7},
                "validation_metrics": {
                    "0.70": {"f1": 0.9823, "corner_mean_orig_px": 0.87, "corner_p95_orig_px": 2.01}
                },
            },
        ],
    }
    (releases_dir / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )

    (baselines_dir / "base.onnx").write_bytes(b"stub")
    (baselines_dir / "base.xml").write_bytes(b"stub")
    external = tmp_path / "external_custom.onnx"
    external.write_bytes(b"stub")

    catalog = discover_model_catalog(
        [releases_dir, baselines_dir],
        extra_models=[baselines_dir / "base.onnx", external],
    )
    names = [entry.path.name for entry in catalog]
    assert names == [
        "armor_b1.xml",
        "armor_b1.onnx",
        "armor_b0.xml",
        "armor_b0.onnx",
        "zz_unlisted_release.xml",
        "zz_unlisted_release.onnx",
        "base.xml",
        "base.onnx",
        "external_custom.onnx",
    ]
    assert discover_models([releases_dir, baselines_dir], extra_models=[external]) == [
        entry.path for entry in catalog
    ]

    primary = catalog[0]
    assert primary.is_release is True
    assert primary.recommended is True
    assert primary.display_name.startswith("★ [Release·主力精度] armor_b1.xml")
    assert "v2.0-phase3-qat" in primary.tooltip
    assert "5.69 ms" in primary.tooltip
    assert "98.23%" in primary.tooltip

    unlisted = catalog[4]
    assert unlisted.is_release is True
    assert unlisted.display_name == "[Release] zz_unlisted_release.xml"

    # When NVIDIA CUDA GPU is available, .onnx must take precedence over .xml
    cuda_catalog = discover_model_catalog([releases_dir, baselines_dir], prefer_cuda=True)
    assert [e.path.name for e in cuda_catalog[:4]] == [
        "armor_b1.onnx",
        "armor_b1.xml",
        "armor_b0.onnx",
        "armor_b0.xml",
    ]
    assert cuda_catalog[0].recommended is True
    assert cuda_catalog[0].display_name.startswith("★ [Release·主力精度] armor_b1.onnx")
    assert "NVIDIA CUDA" in cuda_catalog[0].tooltip


def test_malformed_release_manifest_falls_back_gracefully(tmp_path: Path) -> None:
    releases_dir = tmp_path / "releases"
    releases_dir.mkdir()
    (releases_dir / "release_manifest.json").write_text("{broken json", encoding="utf-8")
    (releases_dir / "new_model.xml").write_bytes(b"xml")
    (releases_dir / "new_model.onnx").write_bytes(b"onnx")

    catalog = discover_model_catalog([releases_dir])
    assert [e.path.name for e in catalog] == ["new_model.xml", "new_model.onnx"]
    assert all(e.is_release for e in catalog)


def test_openvino_model_signature_tracks_companion_bin(tmp_path: Path) -> None:
    xml_path = tmp_path / "model.xml"
    bin_path = tmp_path / "model.bin"
    xml_path.write_text("<net/>", encoding="utf-8")
    bin_path.write_bytes(b"weights-v1")

    sig1 = ModelSignature.from_path(xml_path)
    bin_path.write_bytes(b"weights-v2-updated")
    st = bin_path.stat()
    os.utime(bin_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    sig2 = ModelSignature.from_path(xml_path)

    assert sig2 != sig1
    assert sig2.companion_size_bytes != sig1.companion_size_bytes
