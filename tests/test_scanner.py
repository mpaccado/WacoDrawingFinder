"""Tests for source discovery and duplicate detection."""
from __future__ import annotations

from pathlib import Path

from scanner import FileScanner, sha256_file


def _make_file(path: Path, data: bytes = b"drawing-bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_discovers_tiff_and_pdf_case_insensitively(tmp_path):
    src = tmp_path / "archive"
    _make_file(src / "19479.TIF")
    _make_file(src / "20343-1B.tif")
    _make_file(src / "drawing.PdF")
    _make_file(src / "notes.txt")
    _make_file(src / "21226 FR. 1.TIF")

    files = FileScanner().scan([src])
    names = {f.filename for f in files}
    assert names == {"19479.TIF", "20343-1B.tif", "drawing.PdF", "21226 FR. 1.TIF"}
    assert all(f.extension in (".tif", ".tiff", ".pdf") for f in files)
    assert all(f.size_bytes > 0 and f.modified_timestamp > 0 for f in files)


def test_recursive_scanning_and_relative_paths(tmp_path):
    src = tmp_path / "archive"
    _make_file(src / "41284.TIF")
    _make_file(src / "sub" / "deeper" / "19749.TIF")

    files = FileScanner().scan([src], include_subdirectories=True)
    assert len(files) == 2
    relative = {f.relative_path for f in files}
    assert relative == {"41284.TIF", "sub/deeper/19749.TIF"}


def test_non_recursive_option(tmp_path):
    src = tmp_path / "archive"
    _make_file(src / "top.tif")
    _make_file(src / "nested" / "inner.tif")

    files = FileScanner().scan([src], include_subdirectories=False)
    assert [f.filename for f in files] == ["top.tif"]


def test_overlapping_source_directories_are_deduplicated(tmp_path):
    root = tmp_path / "archive"
    _make_file(root / "a.tif")
    _make_file(root / "sub" / "b.tif")

    files = FileScanner().scan([root, root / "sub", root])
    paths = [f.path for f in files]
    assert len(paths) == 2
    assert len(set(paths)) == 2


def test_output_directory_is_excluded(tmp_path):
    src = tmp_path / "archive"
    output = tmp_path / "output"
    _make_file(src / "keep.tif")
    _make_file(src / "output" / "generated.tif")
    _make_file(output / "copied.tif")

    files = FileScanner(excluded_directories=[output, src / "output"]).scan([src])
    assert [f.filename for f in files] == ["keep.tif"]


def test_invalid_source_directory_is_skipped(tmp_path):
    valid = tmp_path / "valid"
    _make_file(valid / "one.tif")
    files = FileScanner().scan([tmp_path / "missing", valid])
    assert [f.filename for f in files] == ["one.tif"]


def test_sha256_and_duplicate_detection(tmp_path):
    src = tmp_path / "archive"
    original_data = b"same-content"
    first = _make_file(src / "19479.TIF", original_data)
    second = _make_file(src / "sub" / "copy.tif", original_data)
    other = _make_file(src / "19749.TIF", b"different-content")
    similar_name = _make_file(src / "20343-1B.tif", b"another-drawing")

    scanner = FileScanner()
    files = scanner.scan([src])
    assert sha256_file(first) == sha256_file(second)
    duplicates = scanner.detect_duplicates(files)
    assert len(duplicates) == 1
    group = next(iter(duplicates.values()))
    assert {f.path for f in group} == {str(first), str(second)}
    all_paths = {f.path for f in files}
    assert str(other) in all_paths and str(similar_name) in all_paths


def test_scan_preserves_original_files(tmp_path):
    src = tmp_path / "archive"
    drawing = _make_file(src / "21226 FR. 1.TIF", b"original")
    before_stat = drawing.stat()
    before_hash = sha256_file(drawing)

    FileScanner().scan([src])

    after_stat = drawing.stat()
    assert drawing.read_bytes() == b"original"
    assert sha256_file(drawing) == before_hash
    assert after_stat.st_mtime == before_stat.st_mtime


def test_count_files(tmp_path):
    src = tmp_path / "archive"
    _make_file(src / "a.tif")
    _make_file(src / "b.PDF")
    _make_file(src / "skip.jpg")
    assert FileScanner().count_files([src]) == 2
