"""Tests for document reading, preprocessing and title block detection."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from config import AppConfig
from image_processor import (
    DocumentError, DocumentReader, ImageProcessor, TitleBlockDetector,
    apply_adaptive_threshold, apply_clahe, apply_otsu, box_iou, deskew_image,
    enhance_contrast, estimate_orientation, invert_image, is_dark_background,
    prepare_ocr_image, preprocess_for_ocr, resize_controlled, rotate_image,
    to_grayscale, trim_dark_border,
)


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


def _drawing_image(width: int = 1200, height: int = 900) -> Image.Image:
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    font = _font(40)
    draw.rectangle([700, 560, width - 20, height - 20], outline=0, width=5)
    draw.line([700, 660, width - 20, 660], fill=0, width=4)
    draw.line([700, 760, width - 20, 760], fill=0, width=4)
    draw.text((720, 575), "WACO AIRCRAFT CO", fill=0, font=font)
    draw.text((720, 680), "MODELS", fill=0, font=font)
    draw.text((950, 680), "YMF-5", fill=0, font=font)
    draw.text((720, 780), "DRAWING NO.", fill=0, font=_font(28))
    draw.text((980, 780), "19479", fill=0, font=_font(28))
    return image


def test_single_page_tiff_reading(tmp_path):
    path = tmp_path / "19479.TIF"
    _drawing_image().save(path, compression="tiff_deflate")
    with DocumentReader(path) as reader:
        assert reader.page_count == 1
        assert reader.native_text(1) == ""
        image = reader.render_page(1)
        assert image.ndim == 2
        assert image.shape == (900, 1200)
        pages = list(reader.iter_pages())
        assert len(pages) == 1 and pages[0].image is not None


def test_multipage_tiff_and_color_image(tmp_path):
    path = tmp_path / "multi.tif"
    first = _drawing_image(1200, 900).resize((600, 450))
    second = Image.new("RGB", (300, 200), (200, 30, 30))
    first.save(path, save_all=True, append_images=[second])
    with DocumentReader(path) as reader:
        assert reader.page_count == 2
        page1 = reader.render_page(1)
        page2 = reader.render_page(2)
        assert page1.shape[:2] == (450, 600)
        assert page2.shape[:2] == (200, 300)
        rotated = reader.render_page(2, rotation=90)
        assert rotated.shape[:2] == (300, 200)


def test_pdf_native_text_and_rendering(tmp_path):
    path = tmp_path / "drawing.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=350)
    page.insert_text((50, 100), "WACO AIRCRAFT\nMODELS YMF-5\nDRAWING NO. 19479", fontsize=16)
    page2 = doc.new_page(width=500, height=350)
    page2.insert_text((50, 100), "PAGE TWO UMF", fontsize=16)
    doc.save(path)
    doc.close()

    with DocumentReader(path, pdf_dpi=100) as reader:
        assert reader.page_count == 2
        text = reader.native_text(1)
        assert "YMF-5" in text and "19479" in text
        image = reader.render_page(1)
        assert image.ndim == 2 and image.shape[0] > 100 and image.shape[1] > 100
        pages = list(reader.iter_pages())
        assert pages[0].image is None and pages[0].native_text
        pages_rendered = list(reader.iter_pages(render_pdf_with_text=True))
        assert pages_rendered[0].image is not None


def test_corrupted_and_unsupported_files_raise(tmp_path):
    bad = tmp_path / "broken.TIF"
    bad.write_bytes(b"not an image")
    with pytest.raises(DocumentError):
        DocumentReader(bad)
    other = tmp_path / "file.txt"
    other.write_text("hello")
    with pytest.raises(DocumentError):
        DocumentReader(other)
    with pytest.raises(DocumentError):
        DocumentReader(tmp_path / "missing.tif")


def test_max_pages_limits_pages(tmp_path):
    path = tmp_path / "multi.tif"
    frames = [Image.new("L", (100, 100), 255) for _ in range(3)]
    frames[0].save(path, save_all=True, append_images=frames[1:])
    with DocumentReader(path, max_pages=2) as reader:
        assert reader.page_count == 2


def test_inversion_and_dark_background_detection():
    dark = np.full((200, 200), 20, dtype=np.uint8)
    cv2.putText(dark, "YMF", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 4)
    assert is_dark_background(to_grayscale(dark))
    inverted = invert_image(dark)
    assert not is_dark_background(inverted)
    processed = preprocess_for_ocr(dark, "minimal", auto_invert=True)
    assert float(processed.mean()) > 127


def test_rotation_corrections():
    image = np.zeros((100, 200), dtype=np.uint8)
    image[10:20, 30:40] = 255
    rotated = rotate_image(image, 90)
    assert rotated.shape == (200, 100)
    assert bool(rotated[30:40, 80:90].all())
    assert np.array_equal(rotate_image(rotate_image(image, 90), 270), image)
    assert np.array_equal(rotate_image(image, 180), cv2.rotate(image, cv2.ROTATE_180))
    rotated_vertical = rotate_image(_drawing_array(), 90)
    assert estimate_orientation(rotated_vertical) == 90


def _drawing_array() -> np.ndarray:
    return np.array(_drawing_image(1200, 900))


def test_resizing_helpers_only_downscale_main_image():
    large = np.full((4000, 2000), 255, dtype=np.uint8)
    resized = resize_controlled(large, 1000)
    assert max(resized.shape) == 1000
    small = np.full((500, 300), 255, dtype=np.uint8)
    assert resize_controlled(small, 1000).shape == small.shape
    upscaled = prepare_ocr_image(small, max_dimension=4000, min_height=1000)
    assert upscaled.shape[0] == 1000


def test_threshold_and_enhancement_operations():
    gray = _drawing_array()
    for result in (enhance_contrast(gray), apply_clahe(gray), apply_otsu(gray),
                   apply_adaptive_threshold(gray), trim_dark_border(gray)):
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8
        assert result.size > 0
    binary = apply_otsu(gray)
    assert set(np.unique(binary)).issubset({0, 255})
    dark_border = np.full((200, 200), 5, dtype=np.uint8)
    dark_border[40:160, 40:160] = 220
    trimmed = trim_dark_border(dark_border)
    assert trimmed.shape[0] < 200 and trimmed.shape[1] < 200


def test_deskew_straight_image_unchanged():
    gray = _drawing_array()
    corrected, angle = deskew_image(gray)
    assert abs(angle) < 0.5
    assert corrected.shape == gray.shape


def test_title_block_detection_finds_lower_right_table():
    cfg = AppConfig()
    detector = TitleBlockDetector(cfg)
    gray = _drawing_array()
    candidates = detector.find_title_blocks(gray)
    assert candidates
    expected = (700, 560, 480, 320)
    assert any(box_iou(candidate.bbox, expected) > 0.2 for candidate in candidates)
    assert any(candidate.method == "table" for candidate in candidates)


def test_image_processor_crop_and_debug_image(tmp_path):
    processor = ImageProcessor(AppConfig())
    gray = _drawing_array()
    crop = processor.crop(gray, (700, 560, 480, 320))
    assert crop.shape[:2] == (320, 480)
    original_hash = gray.tobytes()
    debug_path = processor.save_debug_image(gray, (700, 560, 480, 320),
                                            tmp_path / "debug.jpg", "title_block")
    assert debug_path.is_file() and debug_path.stat().st_size > 0
    assert gray.tobytes() == original_hash
    processed = processor.preprocess(crop, "standard")
    assert processed.shape[:2] == crop.shape[:2]
