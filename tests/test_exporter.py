"""Tests for copying drawings and generating Excel/summary reports."""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest

from classifier import (
    CONFIRMED_YMF, OTHER_MODELS, POSSIBLE_YMF, PROCESSING_ERROR,
    SHARED_PARTS, UNIDENTIFIED_DRAWINGS,
)
from config import AppConfig
from database import DrawingDatabase
from exporter import CATEGORY_FOLDERS, EXCEL_COLUMNS, Exporter

EXPECTED_SHEETS = [
    "Dashboard", "Master Drawing Index", "Confirmed YMF", "Possible YMF",
    "Shared and Standard Parts", "Other Aircraft Models",
    "Unidentified Drawings", "Processing Errors", "Processing Statistics",
]


def _make_drawing(directory: Path, name: str = "", content: bytes = b"drawing") -> Path:
    path = directory / name if name else directory
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _add_row(db: DrawingDatabase, source: Path, category: str = CONFIRMED_YMF,
             score: int = 95, raw_text: str = "MODELS YMF-5", notes: str = "",
             relative_path: str | None = None) -> int:
    record = {
        "path": str(source), "filename": source.name,
        "relative_path": relative_path or source.name,
        "source_directory": str(source.parent), "extension": source.suffix.lower(),
        "size_bytes": source.stat().st_size if source.exists() else 0,
        "modified_timestamp": source.stat().st_mtime if source.exists() else 0.0,
    }
    drawing_id = db.register_drawing(record)
    result = {
        "filename": source.name, "page_count": 1, "status": "completed",
        "processing_time_seconds": 0.5, "ocr_version": "5.5.0",
        "processing_version": "1.0.0", "error_message": "",
        "fields": {
            "drawing_number": source.stem, "part_number": "P-1",
            "part_description": "AILERON BRACKET", "aircraft_models": "YMF-5",
            "material": "4130", "finish": "CAD", "drawing_date": "5-1-40",
            "revision": "A",
        },
        "classification": {
            "category": category, "score": score,
            "reason": "Exact keyword 'YMF' in MODELS field " + "x" * 900,
            "matched_models": ["YMF"], "needs_manual_review": category == POSSIBLE_YMF,
        },
        "pages": [{"page_number": 1, "image_width": 100, "image_height": 80,
                   "rotation": 0, "title_block_found": True,
                   "ocr_confidence": 88.0, "processing_status": "completed"}],
        "ocr_results": [{"page_number": 1, "region_name": "title_block:lower_right",
                         "region_coordinates": [0, 0, 10, 10],
                         "preprocessing_method": "minimal", "ocr_mode": "title_block",
                         "raw_text": raw_text, "confidence": 88.0,
                         "processing_time_seconds": 0.2, "ocr_source": "ocr"}],
        "model_matches": [{"model_name": "YMF", "matched_text": "YMF",
                           "match_type": "exact_keyword",
                           "match_location": "MODELS field", "match_score": 85.0,
                           "evidence": "Exact keyword 'YMF'", "page_number": 1}],
    }
    db.save_processing_result(drawing_id, result)
    if notes:
        db.update_notes(drawing_id, notes)
    return drawing_id


@pytest.fixture()
def setup(tmp_path):
    source_root = tmp_path / "archive"
    config = AppConfig()
    config.destination_directory = str(tmp_path / "output")
    config.copy_confirmed = True
    config.copy_possible = True
    db = DrawingDatabase(config.db_path)
    yield db, config, source_root, tmp_path
    db.close()


def test_output_structure_created(setup):
    db, config, _source_root, _tmp = setup
    exporter = Exporter(db, config)
    root = exporter.ensure_structure()
    assert root == Path(config.destination_directory) / "Waco Aircraft Archive"
    for folder in list(CATEGORY_FOLDERS.values()) + ["07 - OCR Debug Images"]:
        assert (root / folder).is_dir()


def test_copies_only_selected_categories_and_preserves_relative_paths(setup):
    db, config, source_root, _tmp = setup
    confirmed = _make_drawing(source_root / "sub" / "19479.TIF", "", b"confirmed")
    possible = _make_drawing(source_root / "19749.TIF", "", b"possible")
    other = _make_drawing(source_root / "20343-1B.tif", "", b"other")
    _add_row(db, confirmed, CONFIRMED_YMF, 96, relative_path="sub/19479.TIF")
    _add_row(db, possible, POSSIBLE_YMF, 72)
    _add_row(db, other, OTHER_MODELS, 0)

    copied = Exporter(db, config).copy_drawings()
    assert len(copied) == 2
    root = config.archive_root
    assert (root / "01 - Confirmed YMF Drawings" / "sub" / "19479.TIF").is_file()
    assert (root / "02 - Possible YMF Drawings" / "19749.TIF").is_file()
    assert not list((root / "04 - Other Aircraft Models").rglob("*.*"))


def test_filename_collisions_get_deterministic_suffix(setup):
    db, config, _source_root, tmp = setup
    first = _make_drawing(tmp / "src1" / "19479.TIF", "", b"first-content")
    second = _make_drawing(tmp / "src2" / "19479.TIF", "", b"second-content")
    _add_row(db, first, CONFIRMED_YMF, 95, relative_path="19479.TIF")
    _add_row(db, second, CONFIRMED_YMF, 95, relative_path="19479.TIF")

    copied = Exporter(db, config).copy_drawings()
    folder = config.archive_root / CATEGORY_FOLDERS[CONFIRMED_YMF]
    first_copy = folder / "19479.TIF"
    second_copy = folder / "19479__2.TIF"
    assert set(Path(p).name for p in copied.values()) == {"19479.TIF", "19479__2.TIF"}
    assert first_copy.read_bytes() == b"first-content"
    assert second_copy.read_bytes() == b"second-content"


def test_identical_copies_do_not_duplicate_and_different_content_is_never_overwritten(setup):
    db, config, _source_root, tmp = setup
    source_a = _make_drawing(tmp / "src1" / "a.TIF", "", b"same")
    source_b = _make_drawing(tmp / "src2" / "a.TIF", "", b"same")
    _add_row(db, source_a, CONFIRMED_YMF, 95, relative_path="a.TIF")
    _add_row(db, source_b, CONFIRMED_YMF, 95, relative_path="a.TIF")
    copied = Exporter(db, config).copy_drawings()
    folder = config.archive_root / CATEGORY_FOLDERS[CONFIRMED_YMF]
    assert len(list(folder.glob("a*.TIF"))) == 1
    assert len(set(copied.values())) == 1

    # Pre-existing destination with different content must never be overwritten.
    _make_drawing(tmp / "src3", "b.TIF", b"new-content")
    (folder / "b.TIF").write_bytes(b"existing-content")
    row = {"id": 999, "absolute_path": str(tmp / "src3" / "b.TIF"),
           "relative_path": "b.TIF", "classification": CONFIRMED_YMF,
           "processing_status": "completed"}
    destination = Exporter(db, config).copy_drawing(row)
    assert destination is not None and destination.name == "b__2.TIF"
    assert (folder / "b.TIF").read_bytes() == b"existing-content"
    assert destination.read_bytes() == b"new-content"


def test_sources_remain_unchanged_after_copy(setup):
    db, config, source_root, _tmp = setup
    source = _make_drawing(source_root, "19479.TIF", b"originalbytes")
    before = source.read_bytes()
    _add_row(db, source, CONFIRMED_YMF, 95)
    Exporter(db, config).copy_drawings()
    assert source.read_bytes() == before


def test_copy_selected_ignores_default_flags(setup):
    db, config, source_root, _tmp = setup
    source = _make_drawing(source_root, "other.tif", b"other")
    drawing_id = _add_row(db, source, OTHER_MODELS, 0)
    copied = Exporter(db, config).copy_selected([drawing_id])
    assert drawing_id in copied
    assert Path(copied[drawing_id]).is_file()
    assert "04 - Other Aircraft Models" in copied[drawing_id]


def test_excel_workbook_structure_and_formatting(setup):
    db, config, source_root, _tmp = setup
    confirmed = _make_drawing(source_root, "19479.TIF", b"one")
    possible = _make_drawing(source_root, "19749.TIF", b"two")
    other = _make_drawing(source_root, "20343-1B.tif", b"three")
    failed = _make_drawing(source_root, "broken.TIF", b"broken")
    c_id = _add_row(db, confirmed, CONFIRMED_YMF, 96)
    _add_row(db, possible, POSSIBLE_YMF, 72)
    _add_row(db, other, OTHER_MODELS, 0)
    f_id = db.register_drawing({
        "path": str(failed), "filename": failed.name, "relative_path": failed.name,
        "source_directory": str(failed.parent), "extension": ".tif",
        "size_bytes": 6, "modified_timestamp": 1.0,
    })
    db.mark_failed(f_id, "Corrupted file", 0.1, {"category": PROCESSING_ERROR, "score": 0,
                                                 "reason": "Processing error: Corrupted file"})
    exporter = Exporter(db, config)
    copied = exporter.copy_drawings()
    excel_path = exporter.generate_excel(copied_map=copied)

    workbook = openpyxl.load_workbook(excel_path)
    assert workbook.sheetnames == EXPECTED_SHEETS

    master = workbook["Master Drawing Index"]
    headers = [cell.value for cell in master[1]]
    assert headers == [title for title, _key, _width in EXCEL_COLUMNS]
    assert master["A1"].font.bold
    assert master.freeze_panes == "A2"
    assert master.auto_filter.ref
    assert master.max_row == 5  # header + 4 drawings

    score_column = headers.index("Score") + 1
    score_ranges = [str(rng.sqref) for rng in master.conditional_formatting]
    assert any(str(score_column) in rng or "G" in rng for rng in score_ranges)

    confirmed_sheet = workbook["Confirmed YMF"]
    assert confirmed_sheet.max_row == 2
    assert confirmed_sheet.cell(row=2, column=1).value == "19479.TIF"
    assert workbook["Possible YMF"].max_row == 2
    assert workbook["Other Aircraft Models"].max_row == 2
    assert workbook["Processing Errors"].max_row == 2
    assert workbook["Unidentified Drawings"].max_row == 1

    # Hyperlinks to original and copied drawings.
    original_col = headers.index("Original Drawing") + 1
    copied_col = headers.index("Copied Drawing") + 1
    row_for_confirmed = next(
        r for r in range(2, master.max_row + 1)
        if master.cell(row=r, column=1).value == "19479.TIF"
    )
    assert master.cell(row=row_for_confirmed, column=original_col).hyperlink is not None
    assert master.cell(row=row_for_confirmed, column=copied_col).hyperlink is not None

    dashboard = workbook["Dashboard"]
    values = [str(cell.value) for row in dashboard.iter_rows() for cell in row if cell.value is not None]
    assert any("Drawing Archive Dashboard" in value for value in values)
    assert any("Confirmed YMF" in value for value in values)
    stats_sheet = workbook["Processing Statistics"]
    stat_values = [str(cell.value) for row in stats_sheet.iter_rows() for cell in row if cell.value is not None]
    assert any("Total drawings" in value for value in stat_values)


def test_excel_prevents_formula_injection_and_long_text(setup):
    db, config, source_root, _tmp = setup
    source = _make_drawing(source_root, "19479.TIF", b"one")
    drawing_id = _add_row(
        db, source, CONFIRMED_YMF, 95,
        raw_text="=CMD|' /C calc'!A0 " + "LONGRAW" * 200,
        notes="+SUM(1,2)",
    )
    exporter = Exporter(db, config)
    excel_path = exporter.generate_excel()
    workbook = openpyxl.load_workbook(excel_path)
    master = workbook["Master Drawing Index"]
    headers = [cell.value for cell in master[1]]
    preview_col = headers.index("OCR Text Preview") + 1
    notes_col = headers.index("Notes") + 1
    reason_col = headers.index("Classification Reason") + 1
    preview_cell = master.cell(row=2, column=preview_col)
    notes_cell = master.cell(row=2, column=notes_col)
    reason_cell = master.cell(row=2, column=reason_col)
    assert isinstance(preview_cell.value, str) and preview_cell.value.startswith("'=")
    assert preview_cell.data_type == "s"
    assert len(preview_cell.value) <= 405
    assert notes_cell.value.startswith("'+")
    assert notes_cell.data_type == "s"
    assert len(reason_cell.value) <= 805
    # Full raw OCR text remains available in SQLite.
    assert "LONGRAW" * 10 in db.get_raw_text(drawing_id)


def test_summary_and_export_all(setup):
    db, config, source_root, _tmp = setup
    source = _make_drawing(source_root, "19479.TIF", b"one")
    _add_row(db, source, CONFIRMED_YMF, 96)
    exporter = Exporter(db, config)
    result = exporter.export_all()
    assert result["copied_count"] == 1
    assert Path(result["excel"]).is_file()
    summary = Path(result["summary"]).read_text(encoding="utf-8")
    assert "WACO DRAWING FINDER - PROCESSING SUMMARY" in summary
    assert "Confirmed YMF" in summary
    assert "Total drawings in database : 1" in summary


def test_filtered_excel_export(setup):
    db, config, source_root, tmp = setup
    _add_row(db, _make_drawing(source_root, "a.tif", b"a"), CONFIRMED_YMF, 96)
    _add_row(db, _make_drawing(source_root, "b.tif", b"b"), OTHER_MODELS, 0)
    target = tmp / "filtered.xlsx"
    path = Exporter(db, config).generate_excel(path=target, filters={"classification": CONFIRMED_YMF})
    workbook = openpyxl.load_workbook(path)
    master = workbook["Master Drawing Index"]
    assert master.max_row == 2
    assert master.cell(row=2, column=1).value == "a.tif"
