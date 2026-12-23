"""Tests for configuration presets and settings persistence."""
from __future__ import annotations

import json
from pathlib import Path

from config import AppConfig


def test_presets_apply_expected_resource_levels():
    config = AppConfig()
    config.apply_preset("laptop")
    assert config.worker_count == 1
    assert config.ocr_quality == "fast"
    assert config.enable_full_page_fallback is False

    config.apply_preset("balanced")
    assert config.worker_count == 2
    assert config.enable_advanced_preprocessing is True
    assert config.enable_full_page_fallback is True

    config.apply_preset("desktop")
    assert config.worker_count >= 2
    assert config.ocr_quality == "thorough"
    assert config.pdf_dpi == 300

    config.apply_preset("custom")
    assert config.preset == "custom"
    assert config.worker_count >= 2


def test_save_and_load_roundtrip(tmp_path):
    target = tmp_path / "settings.json"
    config = AppConfig()
    config.apply_preset("balanced")
    config.source_directories = [str(tmp_path / "a"), str(tmp_path / "b")]
    config.target_keywords = ["YMF", "YMF-5"]
    config.worker_count = 3
    config.save(target)

    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["worker_count"] == 3
    loaded = AppConfig.load(target)
    assert loaded.worker_count == 3
    assert loaded.source_directories == config.source_directories
    assert loaded.target_keywords == ["YMF", "YMF-5"]
    assert loaded.title_block_regions[0].name == "lower_right"
    assert loaded.db_path.name == "waco_drawings.db"


def test_load_missing_or_invalid_settings_uses_defaults(tmp_path):
    assert AppConfig.load(tmp_path / "missing.json").preset == "laptop"
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    assert AppConfig.load(bad).preset == "laptop"


def test_keywords_fallback_and_cleanup():
    config = AppConfig(target_model="ymf", target_keywords=["", "YMF", " ymf ", "YMF-5"])
    assert config.keywords() == ["YMF", "YMF-5"]
    config.target_keywords = []
    assert config.keywords() == ["YMF"]
