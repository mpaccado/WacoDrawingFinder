"""Integration tests for the three-pass processing pipeline and resume support."""
from __future__ import annotations

import threading
from pathlib import Path

import openpyxl
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from classifier import (
    CONFIRMED_YMF, OTHER_MODELS, PROCESSING_ERROR, UNIDENTIFIED_DRAWINGS,
)
from config import AppConfig
from database import DrawingDatabase
from exporter import Exporter
from ocr_engine import find_tesseract
from processor import (
    DrawingProcessor, ProcessingOrchestrator, process_drawing_task, task_for_row,
)
from scanner import DrawingFile, FileScanner

pytestmark = pytest.mark.skipif(not find_tesseract(), reason="Tesseract OCR not installed")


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


def _make_titleblock_tiff(path: Path, models: str, drawing_no: str,
                          inverted: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    background, ink = (20, 255) if inverted else (255, 0)
    image = Image.new("L", (1600, 1100), background)
    draw = ImageDraw.Draw(image)
    font = _font(42)
    small = _font(28)
    draw.rectangle([900, 700, 1580, 1080], outline=ink, width=6)
    draw.line([900, 800, 1580, 800], fill=ink, width=4)
    draw.line([900, 900, 1580, 900], fill=ink, width=4)
    draw.text((920, 720), "WACO AIRCRAFT CO", fill=ink, font=font)
    draw.text((920, 825), "MODELS", fill=ink, font=font)
    draw.text((1300, 825), models, fill=ink, font=font)
    draw.text((920, 925), "DRAWING NO.", fill=ink, font=small)
    draw.text((1220, 925), drawing_no, fill=ink, font=small)
    image.save(path, compression="tiff_deflate")


def _make_text_pdf(path: Path, text: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    page.insert_textbox(pymupdf.Rect(40, 40, 560, 360), text, fontsize=20)
    doc.save(path)
    doc.close()


def _config(src: Path, out: Path) -> AppConfig:
    cfg = AppConfig()
    cfg.source_directories = [str(src)]
    cfg.destination_directory = str(out)
    cfg.apply_preset("balanced")
    cfg.worker_count = 1
    cfg.ocr_quality = "fast"
    cfg.ocr_timeout = 60
    cfg.enable_advanced_preprocessing = True
    cfg.enable_full_page_fallback = True
    cfg.enable_debug_images = True
    cfg.skip_processed = True
    cfg.reprocess_failed = True
    return cfg


def _build_archive(tmp_path: Path):
    src = tmp_path / "archive"
    out = tmp_path / "output"
    _make_titleblock_tiff(src / "19479.TIF", "YMF-5", "19479")
    _make_titleblock_tiff(src / "nested" / "41284.tif", "YMF", "41284")
    _make_titleblock_tiff(src / "20343-1B.tif", "UMF", "20343")
    _make_titleblock_tiff(src / "19749.TIF", "YMF-5", "19749", inverted=True)
    _make_text_pdf(src / "22000.pdf", "WACO AIRCRAFT CO\nMODELS: YMF-5\nDRAWING NO. 22000")
    blank = Image.new("L", (1200, 850), 255)
    blank.save(src / "blank.TIF", compression="tiff_deflate")
    (src / "broken.TIF").write_bytes(b"this is not a valid tiff file")
    return src, out


def test_end_to_end_processing_resume_and_export(tmp_path):
    src, out = _build_archive(tmp_path)
    cfg = _config(src, out)
    original_bytes = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}

    files = FileScanner(excluded_directories=[out]).scan([src])
    assert len(files) == 7
    db = DrawingDatabase(cfg.db_path)
    try:
        orchestrator = ProcessingOrchestrator(cfg, db, use_processes=False)
        tasks, stats = orchestrator.prepare_tasks(files)
        assert stats["queued"] == 7 and stats["skipped"] == 0
        summary = orchestrator.run(tasks=tasks, skipped=stats["skipped"])
        assert summary["status"] == "completed"
        assert summary["processed"] == 7
        assert summary["errors"] == 1
        assert summary["counts"][CONFIRMED_YMF] == 4
        assert summary["counts"][OTHER_MODELS] == 1
        assert summary["counts"][UNIDENTIFIED_DRAWINGS] == 1
        assert summary["counts"][PROCESSING_ERROR] == 1

        rows = {row["filename"]: row for row in db.query_drawings(limit=None)}
        assert rows["19479.TIF"]["classification"] == CONFIRMED_YMF
        assert rows["19479.TIF"]["classification_score"] >= 90
        assert "YMF" in rows["19479.TIF"]["aircraft_models"]
        assert rows["41284.tif"]["classification"] == CONFIRMED_YMF
        assert rows["20343-1B.tif"]["classification"] == OTHER_MODELS
        assert rows["19749.TIF"]["classification"] == CONFIRMED_YMF  # white-on-dark drawing
        assert rows["22000.pdf"]["classification"] == CONFIRMED_YMF
        assert rows["22000.pdf"]["drawing_number"] == "22000"
        assert rows["blank.TIF"]["classification"] == UNIDENTIFIED_DRAWINGS
        assert rows["broken.TIF"]["processing_status"] == "failed"
        assert rows["broken.TIF"]["classification"] == PROCESSING_ERROR
        assert "Cannot open TIFF" in rows["broken.TIF"]["error_message"]

        pdf_id = rows["22000.pdf"]["id"]
        pdf_ocr = db.get_ocr_results(pdf_id)
        assert any(item["ocr_source"] == "pdf_native" and "YMF-5" in item["raw_text"]
                   for item in pdf_ocr)
        assert any(p["title_block_found"] for p in db.get_pages(rows["19479.TIF"]["id"]))
        assert db.get_model_matches(rows["19479.TIF"]["id"])
        assert list(cfg.debug_images_dir.glob("*.jpg"))

        # Original drawings are untouched.
        for path, content in original_bytes.items():
            assert path.read_bytes() == content

        # Export copies only relevant drawings and builds the Excel workbook.
        exported = Exporter(db, cfg).export_all()
        assert exported["copied_count"] == 4
        workbook = openpyxl.load_workbook(exported["excel"])
        assert len(workbook.sheetnames) == 9
        assert workbook["Confirmed YMF"].max_row == 5
        assert Path(exported["summary"]).is_file()

        # Second run skips completed files (with failed-file retry disabled).
        cfg.reprocess_failed = False
        orchestrator2 = ProcessingOrchestrator(cfg, db, use_processes=False)
        tasks2, stats2 = orchestrator2.prepare_tasks(files)
        assert stats2["queued"] == 0 and stats2["skipped"] == 7

        # Failed drawings are retried when requested.
        cfg.reprocess_failed = True
        tasks3, stats3 = orchestrator2.prepare_tasks(files)
        assert stats3["queued"] == 1
        assert tasks3[0]["file"]["path"].endswith("broken.TIF")

        # Interrupted processing is returned to pending and resumed.
        confirmed_id = rows["19479.TIF"]["id"]
        db.set_status(confirmed_id, "processing")
        reset = db.reset_interrupted()
        assert reset["drawings"] == 1
        assert db.get_drawing(confirmed_id)["processing_status"] == "pending"
        tasks4, stats4 = orchestrator2.prepare_tasks(files)
        assert any(t["file"]["path"].endswith("19479.TIF") for t in tasks4)

        # Manual classification overrides survive reprocessing.
        db.update_manual_classification(confirmed_id, OTHER_MODELS, "Verified by archivist")
        row = db.get_drawing(confirmed_id)
        task = task_for_row(row, cfg)
        orchestrator2.run(tasks=[task])
        row = db.get_drawing(confirmed_id)
        assert row["classification"] == OTHER_MODELS
        assert row["manual_override"] == 1
        assert row["manual_notes"] == "Verified by archivist"
    finally:
        db.close()


def test_stop_event_cancels_before_processing(tmp_path):
    src, out = _build_archive(tmp_path)
    cfg = _config(src, out)
    db = DrawingDatabase(cfg.db_path)
    try:
        files = FileScanner(excluded_directories=[out]).scan([src])
        orchestrator = ProcessingOrchestrator(cfg, db, use_processes=False)
        tasks, _stats = orchestrator.prepare_tasks(files)
        stop_event = threading.Event()
        stop_event.set()
        summary = orchestrator.run(tasks=tasks[:2], stop_event=stop_event)
        assert summary["status"] == "cancelled"
        assert summary["processed"] == 0
        assert db.count_drawings() == 0
    finally:
        db.close()


def test_process_drawing_task_is_picklable_and_works(tmp_path):
    src = tmp_path / "archive"
    path = src / "19479.TIF"
    _make_titleblock_tiff(path, "YMF-5", "19479")
    cfg = _config(src, tmp_path / "output")
    file = DrawingFile.from_path(path, src)
    result = process_drawing_task({"file": file.to_dict(), "config": cfg})
    assert result["status"] == "completed"
    assert result["classification"]["category"] == CONFIRMED_YMF
    assert result["fields"]["aircraft_models"]
    assert result["ocr_results"]
    assert result["pages"][0]["title_block_found"]


def test_processing_error_on_corrupted_file(tmp_path):
    src = tmp_path / "archive"
    src.mkdir()
    broken = src / "bad.TIF"
    broken.write_bytes(b"garbage")
    cfg = _config(src, tmp_path / "output")
    processor = DrawingProcessor(cfg)
    result = processor.process(DrawingFile.from_path(broken, src))
    assert result["status"] == "failed"
    assert result["classification"]["category"] == PROCESSING_ERROR
    assert "Cannot open" in result["error_message"]
