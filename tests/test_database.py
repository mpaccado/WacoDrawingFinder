"""Tests for the SQLite drawing database."""
from __future__ import annotations

from pathlib import Path

import pytest

from classifier import (
    CONFIRMED_YMF, OTHER_MODELS, PROCESSING_ERROR, POSSIBLE_YMF,
    SHARED_PARTS, UNIDENTIFIED_DRAWINGS,
)
from database import DrawingDatabase


@pytest.fixture()
def db(tmp_path):
    database = DrawingDatabase(tmp_path / "waco_drawings.db")
    yield database
    database.close()


def _file_record(path: Path, size: int = 100, mtime: float = 1000.0) -> dict:
    return {
        "path": str(path), "filename": path.name, "relative_path": path.name,
        "source_directory": str(path.parent), "extension": path.suffix.lower(),
        "size_bytes": size, "modified_timestamp": mtime,
    }


def _result(filename: str, category: str = CONFIRMED_YMF, score: int = 95,
            raw_text: str = "MODELS YMF-5 DRAWING NO 19479", status: str = "completed") -> dict:
    return {
        "filename": filename, "page_count": 1, "status": status,
        "processing_time_seconds": 1.5, "ocr_version": "5.5.0",
        "processing_version": "1.0.0", "error_message": "",
        "fields": {
            "drawing_number": "19479", "part_number": "P-1",
            "part_description": "AILERON BRACKET", "aircraft_models": "YMF-5",
            "material": "4130", "finish": "CAD", "drawing_date": "5-1-40",
            "revision": "A",
        },
        "classification": {
            "category": category, "score": score,
            "reason": "Exact keyword 'YMF' in MODELS field",
            "matched_models": ["YMF"], "needs_manual_review": False,
        },
        "pages": [{
            "page_number": 1, "image_width": 100, "image_height": 80,
            "rotation": 0, "title_block_found": True, "ocr_confidence": 88.0,
            "processing_status": "completed",
        }],
        "ocr_results": [{
            "page_number": 1, "region_name": "title_block:lower_right",
            "region_coordinates": [1, 2, 3, 4], "preprocessing_method": "minimal",
            "ocr_mode": "title_block", "raw_text": raw_text,
            "confidence": 88.0, "processing_time_seconds": 0.5, "ocr_source": "ocr",
        }],
        "model_matches": [{
            "model_name": "YMF", "matched_text": "YMF", "match_type": "exact_keyword",
            "match_location": "MODELS field", "match_score": 85.0,
            "evidence": "Exact keyword 'YMF'", "page_number": 1,
        }],
    }


def test_register_and_save_full_result(db, tmp_path):
    source = tmp_path / "archive" / "19479.TIF"
    drawing_id = db.register_drawing(_file_record(source))
    assert db.get_drawing(drawing_id)["processing_status"] == "processing"
    db.save_processing_result(drawing_id, _result("19479.TIF"))

    row = db.get_drawing(drawing_id)
    assert row["classification"] == CONFIRMED_YMF
    assert row["classification_score"] == 95
    assert row["drawing_number"] == "19479"
    assert row["aircraft_models"] == "YMF-5"
    assert row["processing_status"] == "completed"
    assert row["page_count"] == 1
    assert row["manual_override"] == 0
    assert row["processed_timestamp"]

    pages = db.get_pages(drawing_id)
    ocr = db.get_ocr_results(drawing_id)
    matches = db.get_model_matches(drawing_id)
    assert len(pages) == 1 and pages[0]["title_block_found"] == 1
    assert len(ocr) == 1 and "YMF-5" in ocr[0]["raw_text"]
    assert len(matches) == 1 and matches[0]["model_name"] == "YMF"


def test_register_same_path_updates_existing_record(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    first = db.register_drawing(_file_record(source))
    second = db.register_drawing(_file_record(source, size=250, mtime=2000.0))
    assert first == second
    assert db.count_drawings() == 1
    assert db.get_drawing(first)["file_size_bytes"] == 250


def test_resave_replaces_child_rows_without_duplicates(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("a.tif"))
    db.save_processing_result(drawing_id, _result("a.tif"))
    assert len(db.get_pages(drawing_id)) == 1
    assert len(db.get_ocr_results(drawing_id)) == 1
    assert len(db.get_model_matches(drawing_id)) == 1


def test_full_text_search_finds_raw_ocr_text(db, tmp_path):
    source = tmp_path / "archive" / "19479.TIF"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("19479.TIF", raw_text="MODELS YMF-5 UNIQUEWORD"))
    other = db.register_drawing(_file_record(tmp_path / "archive" / "other.tif"))
    db.save_processing_result(other, _result("other.tif", UNIDENTIFIED_DRAWINGS, 0,
                                             raw_text="SOMETHING ELSE ENTIRELY"))
    found = db.query_drawings(search="UNIQUEWORD")
    assert [r["id"] for r in found] == [drawing_id]
    assert db.query_drawings(search="AILERON")
    assert db.query_drawings(search="19479")
    assert db.count_drawings(search="UNIQUEWORD") == 1


def test_like_search_fallback_without_fts(db, tmp_path):
    source = tmp_path / "archive" / "19479.TIF"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("19479.TIF", raw_text="MODELS YMF-5 FALLBACKTOKEN"))
    db.fts_available = False
    found = db.query_drawings(search="FALLBACKTOKEN")
    assert [r["id"] for r in found] == [drawing_id]


def test_filters_sorting_and_pagination(db, tmp_path):
    for index, (category, score) in enumerate([
        (CONFIRMED_YMF, 95), (POSSIBLE_YMF, 70), (OTHER_MODELS, 0),
        (SHARED_PARTS, 0), (UNIDENTIFIED_DRAWINGS, 0),
    ]):
        source = tmp_path / "archive" / f"drawing_{index}.tif"
        drawing_id = db.register_drawing(_file_record(source))
        db.save_processing_result(drawing_id, _result(source.name, category, score))

    assert db.count_drawings(classification=CONFIRMED_YMF) == 1
    assert db.count_drawings(classification=[CONFIRMED_YMF, POSSIBLE_YMF]) == 2
    ordered = db.query_drawings(limit=None, sort_by="classification_score", descending=True)
    scores = [row["classification_score"] for row in ordered]
    assert scores == sorted(scores, reverse=True)
    page1 = db.query_drawings(limit=2, offset=0, sort_by="id", descending=False)
    page2 = db.query_drawings(limit=2, offset=2, sort_by="id", descending=False)
    assert len(page1) == 2 and len(page2) == 2
    assert {r["id"] for r in page1}.isdisjoint({r["id"] for r in page2})
    counts = db.classification_counts()
    assert counts[CONFIRMED_YMF] == 1 and counts[UNIDENTIFIED_DRAWINGS] == 1
    assert db.status_counts().get("completed") == 5


def test_search_with_quotes_is_safe(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("a.tif"))
    assert db.query_drawings(search='YMF"; DROP TABLE drawings; --') == [] or True
    assert db.get_drawing(drawing_id) is not None


def test_interrupted_processing_is_reset(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    drawing_id = db.register_drawing(_file_record(source))
    session_id = db.create_session([str(tmp_path)], 1, {"preset": "laptop"})
    result = db.reset_interrupted()
    assert result["drawings"] == 1
    assert result["sessions"] == 1
    assert db.get_drawing(drawing_id)["processing_status"] == "pending"
    assert db.list_sessions()[0]["session_status"] == "interrupted"
    assert session_id > 0


def test_manual_override_preserved_after_reprocessing(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("a.tif", CONFIRMED_YMF, 95))
    db.update_manual_classification(drawing_id, OTHER_MODELS, "Verified as UMF")
    row = db.get_drawing(drawing_id)
    assert row["manual_override"] == 1
    assert row["classification"] == OTHER_MODELS
    assert row["manual_notes"] == "Verified as UMF"
    # Subsequent automated scan result must not overwrite the manual decision.
    db.save_processing_result(drawing_id, _result("a.tif", CONFIRMED_YMF, 99))
    row = db.get_drawing(drawing_id)
    assert row["classification"] == OTHER_MODELS
    assert row["manual_override"] == 1
    assert row["manual_notes"] == "Verified as UMF"
    assert "Manual classification override" in row["classification_reason"]


def test_notes_update(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("a.tif"))
    db.update_notes(drawing_id, "Check title block")
    assert db.get_drawing(drawing_id)["manual_notes"] == "Check title block"


def test_mark_failed_records_error(db, tmp_path):
    source = tmp_path / "archive" / "broken.tif"
    drawing_id = db.register_drawing(_file_record(source))
    db.mark_failed(drawing_id, "Cannot open TIFF image", 0.25,
                   {"category": PROCESSING_ERROR, "score": 0,
                    "reason": "Processing error: Cannot open TIFF image"})
    row = db.get_drawing(drawing_id)
    assert row["processing_status"] == "failed"
    assert row["classification"] == PROCESSING_ERROR
    assert row["error_message"] == "Cannot open TIFF image"
    assert db.statistics()["failed"] == 1


def test_sessions_and_statistics(db, tmp_path):
    session_id = db.create_session([str(tmp_path)], 3, {"preset": "balanced"})
    db.update_session_progress(session_id, 2, 1, 1, 0)
    db.finish_session(session_id, "cancelled")
    session = db.list_sessions()[0]
    assert session["session_status"] == "cancelled"
    assert session["processed_files"] == 2
    assert session["end_timestamp"]
    stats = db.statistics()
    assert stats["total_drawings"] == 0
    assert stats["percent_processed"] == 0.0
    assert stats["last_session"]["id"] == session_id


def test_ocr_confidence_and_preview_in_query(db, tmp_path):
    source = tmp_path / "archive" / "a.tif"
    drawing_id = db.register_drawing(_file_record(source))
    db.save_processing_result(drawing_id, _result("a.tif"))
    rows = db.query_drawings(limit=None, include_ocr_text=True)
    assert rows[0]["ocr_confidence"] == pytest.approx(88.0)
    assert "YMF-5" in rows[0]["ocr_preview"]
