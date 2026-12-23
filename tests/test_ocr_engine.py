"""Tests for Tesseract discovery, OCR modes and field extraction."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import ocr_engine
from config import AppConfig
from ocr_engine import (
    INSTALL_HINT, PSM_MODES, OCREngine, find_tesseract, validate_tesseract,
)

HAS_TESSERACT = bool(find_tesseract())
requires_tesseract = pytest.mark.skipif(not HAS_TESSERACT, reason="Tesseract OCR not installed")


def _font(size: int):
    for candidate in (
        "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _text_image(lines: list[str], size=(1400, 500)) -> np.ndarray:
    image = Image.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    font = _font(54)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=0, font=font)
        y += 90
    return np.array(image)


def _engine() -> OCREngine:
    engine = OCREngine(AppConfig())
    ok, _message = engine.check()
    assert ok
    return engine


def test_psm_modes_cover_required_values():
    values = set(PSM_MODES.values())
    for required in (6, 7, 8, 11, 13):
        assert required in values


def test_find_tesseract_and_validate():
    if not HAS_TESSERACT:
        ok, message = validate_tesseract()
        assert not ok and INSTALL_HINT in message
        return
    assert find_tesseract()
    ok, message = validate_tesseract()
    assert ok
    assert "tesseract" in message.lower()


def test_missing_tesseract_message(monkeypatch):
    monkeypatch.setattr(ocr_engine, "find_tesseract", lambda _path="": "")
    ok, message = validate_tesseract("")
    assert not ok
    assert INSTALL_HINT in message


@requires_tesseract
def test_recognize_title_block_mode():
    engine = _engine()
    image = _text_image(["MODELS YMF-5", "DRAWING NO. 19479"])
    result = engine.recognize(image, mode="title_block", region_name="title_block:test")
    assert result.success
    upper = result.raw_text.upper()
    assert "YMF" in upper or "YM" in upper
    assert result.words
    assert result.confidence > 0
    assert "left" in result.words[0] and "conf" in result.words[0]
    assert result.duration_seconds >= 0
    assert result.page_number == 1


@requires_tesseract
def test_recognize_sparse_and_line_modes():
    engine = _engine()
    image = _text_image(["STANDARD PART", "YMF-5"])
    sparse = engine.recognize(image, mode="sparse")
    assert sparse.success and "YMF" in sparse.raw_text.upper()
    line_image = _text_image(["MODELS YMF-5"])
    line = engine.recognize(line_image, mode="line")
    assert line.success and "YMF" in line.raw_text.upper()
    word = engine.recognize(line_image, mode="word")
    assert word.success


@requires_tesseract
def test_recognize_timeout_is_reported(monkeypatch):
    engine = _engine()

    def fake_image_to_data(*args, **kwargs):
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(ocr_engine.pytesseract, "image_to_data", fake_image_to_data)
    image = np.full((100, 200), 255, dtype=np.uint8)
    result = engine.recognize(image, mode="standard", timeout=1)
    assert not result.success
    assert result.error and "timeout" in result.error.lower()


def test_recognize_empty_image_fails():
    engine = OCREngine(AppConfig())
    result = engine.recognize(np.array([], dtype=np.uint8), mode="standard")
    assert not result.success
    assert result.error


def test_recognize_pdf_native_text():
    engine = OCREngine(AppConfig())
    result = engine.recognize_pdf_text("MODELS YMF-5\nDRAWING NO. 19479", page_number=2)
    assert result.success
    assert result.source == "pdf_native"
    assert result.confidence == 100.0
    assert result.page_number == 2
    empty = engine.recognize_pdf_text("   ")
    assert not empty.success


def test_extract_fields_from_ocr_text():
    engine = OCREngine(AppConfig())
    text = (
        "WACO AIRCRAFT CO\n"
        "MODELS: YMF-5\n"
        "DRAWING NO. 19479\n"
        "PART NO. 41284-1\n"
        "NAME AILERON BRACKET\n"
        "MATERIAL 4130 STEEL\n"
        "FINISH CAD PLATE\n"
        "DATE 5-1-40\n"
        "REV B\n"
        "ASSY NO. A-100\n"
        "SEE DWG 19749\n"
    )
    fields = engine.extract_fields(text)
    assert fields["drawing_number"] == "19479"
    assert fields["part_number"].startswith("41284-1")
    assert fields["aircraft_models"] == "YMF-5"
    assert fields["material"].upper().startswith("4130")
    assert "CAD" in fields["finish"].upper()
    assert fields["drawing_date"] == "5-1-40"
    assert fields["revision"] == "B"
    assert fields["assembly_references"] == "A-100"
    assert "19749" in fields["related_drawings"]
    assert "AILERON" in fields["part_description"].upper()


def test_extract_fields_missing_does_not_fabricate():
    engine = OCREngine(AppConfig())
    fields = engine.extract_fields("")
    assert all(value == "" for value in fields.values())
    sparse = engine.extract_fields("SOME DIMENSION LINES ONLY")
    assert sparse["drawing_number"] == ""
    assert sparse["aircraft_models"] == ""
