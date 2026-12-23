"""SQLite persistence for Waco Drawing Finder.

Uses a single connection guarded by a re-entrant lock.  Background worker
processes never touch the database directly; the orchestrating thread writes
all results, which keeps SQLite access thread-safe.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from classifier import (
    CONFIRMED_YMF, OTHER_MODELS, POSSIBLE_YMF, PROCESSING_ERROR, SHARED_PARTS,
    UNIDENTIFIED_DRAWINGS,
)

LOGGER = logging.getLogger("waco.database")
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS drawings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    absolute_path TEXT NOT NULL UNIQUE,
    relative_path TEXT DEFAULT '',
    source_directory TEXT DEFAULT '',
    file_extension TEXT DEFAULT '',
    file_size_bytes INTEGER DEFAULT 0,
    modified_timestamp REAL DEFAULT 0,
    sha256 TEXT DEFAULT '',
    page_count INTEGER DEFAULT 1,
    drawing_number TEXT DEFAULT '',
    part_number TEXT DEFAULT '',
    part_description TEXT DEFAULT '',
    aircraft_models TEXT DEFAULT '',
    material TEXT DEFAULT '',
    finish TEXT DEFAULT '',
    drawing_date TEXT DEFAULT '',
    revision TEXT DEFAULT '',
    classification TEXT DEFAULT 'Unidentified Drawings',
    classification_score INTEGER DEFAULT 0,
    classification_reason TEXT DEFAULT '',
    processing_status TEXT DEFAULT 'pending',
    processing_time_seconds REAL DEFAULT 0,
    processed_timestamp TEXT DEFAULT '',
    ocr_version TEXT DEFAULT '',
    processing_version TEXT DEFAULT '',
    manual_override INTEGER DEFAULT 0,
    manual_notes TEXT DEFAULT '',
    error_message TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS drawing_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drawing_id INTEGER NOT NULL REFERENCES drawings(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    image_width INTEGER DEFAULT 0,
    image_height INTEGER DEFAULT 0,
    rotation INTEGER DEFAULT 0,
    title_block_found INTEGER DEFAULT 0,
    ocr_confidence REAL DEFAULT 0,
    processing_status TEXT DEFAULT 'completed',
    UNIQUE(drawing_id, page_number)
);
CREATE TABLE IF NOT EXISTS ocr_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drawing_page_id INTEGER NOT NULL REFERENCES drawing_pages(id) ON DELETE CASCADE,
    region_name TEXT DEFAULT '',
    region_coordinates TEXT DEFAULT '',
    preprocessing_method TEXT DEFAULT '',
    ocr_mode TEXT DEFAULT '',
    raw_text TEXT DEFAULT '',
    confidence REAL DEFAULT 0,
    processing_time_seconds REAL DEFAULT 0,
    ocr_source TEXT DEFAULT 'ocr'
);
CREATE TABLE IF NOT EXISTS model_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drawing_id INTEGER NOT NULL REFERENCES drawings(id) ON DELETE CASCADE,
    drawing_page_id INTEGER REFERENCES drawing_pages(id) ON DELETE CASCADE,
    model_name TEXT DEFAULT '',
    matched_text TEXT DEFAULT '',
    match_type TEXT DEFAULT '',
    match_location TEXT DEFAULT '',
    match_score REAL DEFAULT 0,
    evidence TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS processing_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    start_timestamp TEXT DEFAULT '',
    end_timestamp TEXT DEFAULT '',
    source_directories TEXT DEFAULT '',
    total_files INTEGER DEFAULT 0,
    processed_files INTEGER DEFAULT 0,
    confirmed_matches INTEGER DEFAULT 0,
    possible_matches INTEGER DEFAULT 0,
    error_count INTEGER DEFAULT 0,
    session_status TEXT DEFAULT 'running',
    configuration_snapshot TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_drawings_classification ON drawings(classification);
CREATE INDEX IF NOT EXISTS idx_drawings_status ON drawings(processing_status);
CREATE INDEX IF NOT EXISTS idx_drawings_sha256 ON drawings(sha256);
CREATE INDEX IF NOT EXISTS idx_drawings_filename ON drawings(filename);
CREATE INDEX IF NOT EXISTS idx_drawings_number ON drawings(drawing_number);
CREATE INDEX IF NOT EXISTS idx_pages_drawing ON drawing_pages(drawing_id);
CREATE INDEX IF NOT EXISTS idx_ocr_page ON ocr_results(drawing_page_id);
CREATE INDEX IF NOT EXISTS idx_matches_drawing ON model_matches(drawing_id);
CREATE INDEX IF NOT EXISTS idx_matches_model ON model_matches(model_name);
"""

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS drawings_fts USING fts5(
    filename, drawing_number, part_number, part_description, aircraft_models,
    classification_reason, raw_text
);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class DrawingDatabase:
    """Permanent SQLite database for drawing records, evidence and sessions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=30.0
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        try:
            self.conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self.fts_available = True
        self.initialize()

    # ------------------------------------------------------------------
    # Schema / migration
    # ------------------------------------------------------------------
    def initialize(self) -> None:
        with self._lock:
            self.conn.executescript(_SCHEMA)
            try:
                self.conn.executescript(_FTS_SCHEMA)
                self.fts_available = True
            except sqlite3.OperationalError as exc:
                self.fts_available = False
                LOGGER.warning("SQLite FTS5 unavailable (%s); using LIKE search", exc)
            row = self.conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
            if row is None:
                self.conn.execute("INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
            else:
                current = int(row["version"])
                if current < SCHEMA_VERSION:
                    self._migrate(current)
            self.conn.commit()

    def _migrate(self, from_version: int) -> None:
        LOGGER.info("Migrating database schema from version %d to %d",
                    from_version, SCHEMA_VERSION)
        self.conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION,))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _index_fts(self, drawing_id: int | None, filename: str = "",
                   drawing_number: str = "", part_number: str = "",
                   part_description: str = "", aircraft_models: str = "",
                   reason: str = "", raw_text: str = "") -> int | None:
        if not self.fts_available:
            return None
        if drawing_id is None:
            cursor = self.conn.execute("SELECT last_insert_rowid()")
            drawing_id = int(cursor.fetchone()[0])
        self.conn.execute("DELETE FROM drawings_fts WHERE rowid = ?", (drawing_id,))
        self.conn.execute(
            "INSERT INTO drawings_fts(rowid, filename, drawing_number, part_number, "
            "part_description, aircraft_models, classification_reason, raw_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (drawing_id, filename or "", drawing_number or "", part_number or "",
             part_description or "", aircraft_models or "", reason or "",
             (raw_text or "")[:2_000_000]),
        )
        return drawing_id

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------
    def create_session(self, source_directories: Iterable[str], total_files: int,
                       configuration_snapshot: dict[str, Any] | str | None = None) -> int:
        if not isinstance(configuration_snapshot, str):
            configuration_snapshot = json.dumps(configuration_snapshot or {}, default=str)
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO processing_sessions(start_timestamp, source_directories, "
                "total_files, session_status, configuration_snapshot) "
                "VALUES (?, ?, ?, 'running', ?)",
                (now_iso(), json.dumps(list(source_directories)), int(total_files),
                 configuration_snapshot),
            )
            self.conn.commit()
            return int(cursor.lastrowid)

    def update_session_progress(self, session_id: int, processed_files: int,
                                confirmed_matches: int, possible_matches: int,
                                error_count: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE processing_sessions SET processed_files=?, confirmed_matches=?, "
                "possible_matches=?, error_count=? WHERE id=?",
                (int(processed_files), int(confirmed_matches), int(possible_matches),
                 int(error_count), int(session_id)),
            )
            self.conn.commit()

    def finish_session(self, session_id: int, status: str,
                       processed_files: int | None = None,
                       confirmed_matches: int | None = None,
                       possible_matches: int | None = None,
                       error_count: int | None = None) -> None:
        with self._lock:
            row = self._row(self.conn.execute(
                "SELECT * FROM processing_sessions WHERE id=?", (int(session_id),)
            ).fetchone()) or {}
            self.conn.execute(
                "UPDATE processing_sessions SET end_timestamp=?, session_status=?, "
                "processed_files=?, confirmed_matches=?, possible_matches=?, error_count=? "
                "WHERE id=?",
                (now_iso(), status,
                 int(processed_files if processed_files is not None else row.get("processed_files", 0)),
                 int(confirmed_matches if confirmed_matches is not None else row.get("confirmed_matches", 0)),
                 int(possible_matches if possible_matches is not None else row.get("possible_matches", 0)),
                 int(error_count if error_count is not None else row.get("error_count", 0)),
                 int(session_id)),
            )
            self.conn.commit()

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM processing_sessions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Drawing registration / lookup
    # ------------------------------------------------------------------
    def register_drawing(self, file_record: dict[str, Any]) -> int:
        """Insert or refresh a drawing's source metadata, marking it processing."""
        abs_path = str(Path(file_record.get("absolute_path") or file_record["path"]))
        filename = file_record.get("filename") or Path(abs_path).name
        with self._lock:
            existing = self.conn.execute(
                "SELECT id, manual_override FROM drawings WHERE absolute_path=?",
                (abs_path,),
            ).fetchone()
            if existing is not None:
                drawing_id = int(existing["id"])
                self.conn.execute(
                    "UPDATE drawings SET filename=?, relative_path=?, source_directory=?, "
                    "file_extension=?, file_size_bytes=?, modified_timestamp=?, "
                    "processing_status='processing', error_message='' WHERE id=?",
                    (filename, file_record.get("relative_path", ""),
                     file_record.get("source_directory", ""),
                     file_record.get("extension", file_record.get("file_extension", "")),
                     int(file_record.get("size_bytes", file_record.get("file_size_bytes", 0)) or 0),
                     float(file_record.get("modified_timestamp", 0) or 0),
                     drawing_id),
                )
                current = self.conn.execute(
                    "SELECT filename, drawing_number, part_number, part_description, "
                    "aircraft_models, classification_reason FROM drawings WHERE id=?",
                    (drawing_id,),
                ).fetchone()
                self._index_fts(drawing_id, current["filename"] if current else filename,
                                current["drawing_number"] if current else "",
                                current["part_number"] if current else "",
                                current["part_description"] if current else "",
                                current["aircraft_models"] if current else "",
                                current["classification_reason"] if current else "", "")
                self.conn.commit()
                return drawing_id

            cursor = self.conn.execute(
                "INSERT INTO drawings(filename, absolute_path, relative_path, source_directory, "
                "file_extension, file_size_bytes, modified_timestamp, processing_status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'processing')",
                (filename, abs_path, file_record.get("relative_path", ""),
                 file_record.get("source_directory", ""),
                 file_record.get("extension", file_record.get("file_extension", "")),
                 int(file_record.get("size_bytes", file_record.get("file_size_bytes", 0)) or 0),
                 float(file_record.get("modified_timestamp", 0) or 0)),
            )
            drawing_id = int(cursor.lastrowid)
            self._index_fts(drawing_id, filename=filename)
            self.conn.commit()
            return drawing_id

    def set_status(self, drawing_id: int, status: str) -> None:
        with self._lock:
            self.conn.execute("UPDATE drawings SET processing_status=? WHERE id=?",
                              (status, int(drawing_id)))
            self.conn.commit()

    def get_drawing(self, drawing_id: int) -> dict[str, Any] | None:
        with self._lock:
            return self._row(self.conn.execute(
                "SELECT * FROM drawings WHERE id=?", (int(drawing_id),)
            ).fetchone())

    def get_drawing_by_path(self, absolute_path: str | Path) -> dict[str, Any] | None:
        with self._lock:
            return self._row(self.conn.execute(
                "SELECT * FROM drawings WHERE absolute_path=?",
                (str(Path(absolute_path)),),
            ).fetchone())

    def reset_interrupted(self) -> dict[str, int]:
        """Return interrupted 'processing' records to 'pending' on startup."""
        with self._lock:
            drawings = self.conn.execute(
                "UPDATE drawings SET processing_status='pending' WHERE processing_status='processing'"
            )
            sessions = self.conn.execute(
                "UPDATE processing_sessions SET session_status='interrupted', "
                "end_timestamp=? WHERE session_status='running'", (now_iso(),)
            )
            self.conn.commit()
            return {"drawings": int(drawings.rowcount), "sessions": int(sessions.rowcount)}

    # ------------------------------------------------------------------
    # Manual review
    # ------------------------------------------------------------------
    def update_manual_classification(self, drawing_id: int, classification: str,
                                     notes: str | None = None) -> None:
        with self._lock:
            if notes is None:
                self.conn.execute(
                    "UPDATE drawings SET classification=?, manual_override=1 WHERE id=?",
                    (classification, int(drawing_id)),
                )
            else:
                self.conn.execute(
                    "UPDATE drawings SET classification=?, manual_override=1, manual_notes=? "
                    "WHERE id=?",
                    (classification, notes, int(drawing_id)),
                )
            self.conn.execute(
                "UPDATE drawings SET classification_reason = CASE WHEN manual_override=1 THEN "
                "classification_reason || ' | Manual classification override: ' || ? "
                "ELSE classification_reason END WHERE id = ? "
                "AND classification_reason NOT LIKE '%Manual classification override%'",
                (classification, int(drawing_id)),
            )
            self.conn.commit()

    def update_notes(self, drawing_id: int, notes: str) -> None:
        with self._lock:
            self.conn.execute("UPDATE drawings SET manual_notes=? WHERE id=?",
                              (notes, int(drawing_id)))
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.commit()
            except sqlite3.Error:
                pass
            self.conn.close()

    def __enter__(self) -> "DrawingDatabase":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Saving results
    # ------------------------------------------------------------------
    def save_processing_result(self, drawing_id: int, result: dict[str, Any]) -> None:
        """Persist a completed processing result transactionally."""
        fields = result.get("fields", {}) or {}
        classification = result.get("classification", {}) or {}
        pages = result.get("pages", []) or []
        ocr_results = result.get("ocr_results", []) or []
        model_matches = result.get("model_matches", []) or []
        with self._lock:
            try:
                existing = self.conn.execute(
                    "SELECT manual_override, classification, classification_score, "
                    "classification_reason FROM drawings WHERE id=?", (int(drawing_id),)
                ).fetchone()
                if existing is None:
                    raise ValueError(f"Unknown drawing id {drawing_id}")
                category = classification.get("category", UNIDENTIFIED_DRAWINGS)
                score = int(classification.get("score", 0) or 0)
                reason = classification.get("reason", "") or ""
                if int(existing["manual_override"] or 0):
                    category = existing["classification"]
                    score = int(existing["classification_score"] or 0)
                    reason = existing["classification_reason"] or reason
                aircraft_models = fields.get("aircraft_models", "") or ""
                if not aircraft_models:
                    aircraft_models = ", ".join(classification.get("matched_models", []) or [])
                page_count = int(result.get("page_count") or len(pages) or 1)
                self.conn.execute(
                    "UPDATE drawings SET page_count=?, drawing_number=?, part_number=?, "
                    "part_description=?, aircraft_models=?, material=?, finish=?, "
                    "drawing_date=?, revision=?, classification=?, classification_score=?, "
                    "classification_reason=?, processing_status=?, processing_time_seconds=?, "
                    "processed_timestamp=?, ocr_version=?, processing_version=?, "
                    "error_message=? WHERE id=?",
                    (page_count, fields.get("drawing_number", "") or "",
                     fields.get("part_number", "") or "",
                     fields.get("part_description", "") or "",
                     aircraft_models, fields.get("material", "") or "",
                     fields.get("finish", "") or "",
                     fields.get("drawing_date", "") or "",
                     fields.get("revision", "") or "",
                     category, score, reason,
                     result.get("status", "completed"),
                     float(result.get("processing_time_seconds", 0.0) or 0.0),
                     now_iso(), result.get("ocr_version", "") or "",
                     result.get("processing_version", "") or "",
                     result.get("error_message", "") or "", int(drawing_id)),
                )
                # Replace children to avoid duplicate page/evidence rows.
                self.conn.execute("DELETE FROM model_matches WHERE drawing_id=?", (int(drawing_id),))
                self.conn.execute("DELETE FROM drawing_pages WHERE drawing_id=?", (int(drawing_id),))
                page_ids: dict[int, int] = {}
                for page in pages:
                    page_number = int(page.get("page_number", 1))
                    cursor = self.conn.execute(
                        "INSERT INTO drawing_pages(drawing_id, page_number, image_width, "
                        "image_height, rotation, title_block_found, ocr_confidence, "
                        "processing_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (int(drawing_id), page_number,
                         int(page.get("image_width", 0) or 0),
                         int(page.get("image_height", 0) or 0),
                         int(page.get("rotation", 0) or 0),
                         1 if page.get("title_block_found") else 0,
                         float(page.get("ocr_confidence", 0.0) or 0.0),
                         page.get("processing_status", "completed") or "completed"),
                    )
                    page_ids[page_number] = int(cursor.lastrowid)
                raw_chunks: list[str] = []
                for item in ocr_results:
                    page_number = int(item.get("page_number", 1))
                    page_id = page_ids.get(page_number)
                    if page_id is None:
                        if not page_ids:
                            cursor = self.conn.execute(
                                "INSERT INTO drawing_pages(drawing_id, page_number, "
                                "processing_status) VALUES (?, ?, 'completed')",
                                (int(drawing_id), page_number),
                            )
                            page_id = int(cursor.lastrowid)
                            page_ids[page_number] = page_id
                        else:
                            page_id = page_ids[min(page_ids, key=lambda k: abs(k - page_number))]
                    coords = item.get("region_coordinates")
                    if coords is None:
                        coords_text = ""
                    elif isinstance(coords, str):
                        coords_text = coords
                    else:
                        coords_text = json.dumps(list(coords))
                    raw_text = item.get("raw_text", "") or ""
                    raw_chunks.append(raw_text)
                    self.conn.execute(
                        "INSERT INTO ocr_results(drawing_page_id, region_name, "
                        "region_coordinates, preprocessing_method, ocr_mode, raw_text, "
                        "confidence, processing_time_seconds, ocr_source) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (page_id, item.get("region_name", "") or "", coords_text,
                         item.get("preprocessing_method", "") or "",
                         item.get("ocr_mode", "") or "", raw_text,
                         float(item.get("confidence", 0.0) or 0.0),
                         float(item.get("processing_time_seconds", 0.0) or 0.0),
                         item.get("ocr_source", "ocr") or "ocr"),
                    )
                for match in model_matches:
                    page_id = page_ids.get(int(match.get("page_number", 1) or 1))
                    self.conn.execute(
                        "INSERT INTO model_matches(drawing_id, drawing_page_id, "
                        "model_name, matched_text, match_type, match_location, "
                        "match_score, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (int(drawing_id), page_id, match.get("model_name", "") or "",
                         match.get("matched_text", "") or "",
                         match.get("match_type", "") or "",
                         match.get("match_location", "") or "",
                         float(match.get("match_score", 0.0) or 0.0),
                         match.get("evidence", "") or ""),
                    )
                self._index_fts(
                    int(drawing_id), result.get("filename", "") or "",
                    fields.get("drawing_number", "") or "",
                    fields.get("part_number", "") or "",
                    fields.get("part_description", "") or "",
                    aircraft_models, reason, "\n".join(raw_chunks),
                )
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

    def mark_failed(self, drawing_id: int, error_message: str,
                    processing_time_seconds: float = 0.0,
                    classification: dict[str, Any] | None = None) -> None:
        """Record a processing failure without discarding manual overrides."""
        classification = classification or {}
        with self._lock:
            row = self.conn.execute(
                "SELECT manual_override, classification, classification_score, "
                "classification_reason, filename FROM drawings WHERE id=?",
                (int(drawing_id),),
            ).fetchone()
            if row is None:
                return
            if int(row["manual_override"] or 0):
                category = row["classification"]
                score = int(row["classification_score"] or 0)
                reason = row["classification_reason"] or ""
            else:
                category = classification.get("category", PROCESSING_ERROR)
                score = int(classification.get("score", 0) or 0)
                reason = classification.get("reason", error_message) or error_message
            self.conn.execute(
                "UPDATE drawings SET processing_status='failed', error_message=?, "
                "classification=?, classification_score=?, classification_reason=?, "
                "processing_time_seconds=?, processed_timestamp=? WHERE id=?",
                (error_message or "", category, score, reason,
                 float(processing_time_seconds or 0.0), now_iso(), int(drawing_id)),
            )
            self._index_fts(int(drawing_id), row["filename"] or "", reason=reason)
            self.conn.commit()

    # ------------------------------------------------------------------
    # Child records
    # ------------------------------------------------------------------
    def get_pages(self, drawing_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM drawing_pages WHERE drawing_id=? ORDER BY page_number",
                (int(drawing_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_ocr_results(self, drawing_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT o.*, p.page_number, p.rotation FROM ocr_results o "
                "JOIN drawing_pages p ON o.drawing_page_id = p.id "
                "WHERE p.drawing_id=? ORDER BY p.page_number, o.id",
                (int(drawing_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_model_matches(self, drawing_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM model_matches WHERE drawing_id=? ORDER BY match_score DESC",
                (int(drawing_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_raw_text(self, drawing_id: int) -> str:
        return "\n".join(
            r.get("raw_text", "") for r in self.get_ocr_results(drawing_id)
            if r.get("raw_text")
        )

    # ------------------------------------------------------------------
    # Search and reporting
    # ------------------------------------------------------------------
    def _build_filters(self, search: str | None, classification: Any,
                       status: str | None, min_score: int | None
                       ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if classification:
            if isinstance(classification, (list, tuple, set)):
                values = [c for c in classification if c]
                if values:
                    clauses.append("d.classification IN (" + ",".join("?" for _ in values) + ")")
                    params.extend(values)
            elif str(classification).lower() not in ("all", "any"):
                clauses.append("d.classification = ?")
                params.append(str(classification))
        if status and str(status).lower() != "all":
            clauses.append("d.processing_status = ?")
            params.append(str(status))
        if min_score is not None:
            clauses.append("d.classification_score >= ?")
            params.append(int(min_score))
        tokens = [re.sub(r"[^A-Za-z0-9]", "", t) for t in (search or "").split()]
        tokens = [t for t in tokens if t]
        if tokens:
            if self.fts_available:
                fts_query = " AND ".join(t + "*" for t in tokens)
                clauses.append(
                    "d.id IN (SELECT rowid FROM drawings_fts WHERE drawings_fts MATCH ?)"
                )
                params.append(fts_query)
            else:
                for token in tokens:
                    like = f"%{token}%"
                    clauses.append(
                        "(d.filename LIKE ? OR d.drawing_number LIKE ? OR "
                        "d.part_description LIKE ? OR d.aircraft_models LIKE ? OR "
                        "d.classification_reason LIKE ? OR EXISTS (SELECT 1 FROM ocr_results o "
                        "JOIN drawing_pages p ON o.drawing_page_id=p.id "
                        "WHERE p.drawing_id=d.id AND o.raw_text LIKE ?))"
                    )
                    params.extend([like] * 6)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, params

    def query_drawings(self, search: str | None = None, classification: Any = None,
                       status: str | None = None, min_score: int | None = None,
                       sort_by: str = "classification_score", descending: bool = True,
                       limit: int | None = 100, offset: int = 0,
                       include_ocr_text: bool = False) -> list[dict[str, Any]]:
        """Search and filter drawing records with pagination."""
        where, params = self._build_filters(search, classification, status, min_score)
        order_columns = {
            "classification_score": "d.classification_score",
            "filename": "d.filename",
            "processed_timestamp": "d.processed_timestamp",
            "id": "d.id",
            "confidence": "d.classification_score",
            "drawing_number": "d.drawing_number",
            "classification": "d.classification",
        }
        order = order_columns.get(sort_by, "d.classification_score")
        direction = "DESC" if descending else "ASC"
        extra = ""
        if include_ocr_text:
            extra = (
                ", (SELECT AVG(o.confidence) FROM ocr_results o "
                "JOIN drawing_pages p ON o.drawing_page_id=p.id "
                "WHERE p.drawing_id=d.id AND o.ocr_source='ocr' AND o.confidence > 0) AS ocr_confidence, "
                "(SELECT o.raw_text FROM ocr_results o "
                "JOIN drawing_pages p ON o.drawing_page_id=p.id "
                "WHERE p.drawing_id=d.id AND o.raw_text != '' "
                "ORDER BY LENGTH(o.raw_text) DESC, o.id ASC LIMIT 1) AS ocr_preview"
            )
        sql = f"SELECT d.*{extra} FROM drawings d{where} ORDER BY {order} {direction}, d.id ASC"
        query_params = list(params)
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            query_params.extend([int(limit), int(offset)])
        with self._lock:
            rows = self.conn.execute(sql, query_params).fetchall()
            return [dict(r) for r in rows]

    def count_drawings(self, search: str | None = None, classification: Any = None,
                       status: str | None = None, min_score: int | None = None) -> int:
        where, params = self._build_filters(search, classification, status, min_score)
        with self._lock:
            row = self.conn.execute(f"SELECT COUNT(*) AS n FROM drawings d{where}", params).fetchone()
            return int(row["n"]) if row else 0

    def classification_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in (
            CONFIRMED_YMF, POSSIBLE_YMF, SHARED_PARTS, OTHER_MODELS,
            UNIDENTIFIED_DRAWINGS, PROCESSING_ERROR,
        )}
        with self._lock:
            rows = self.conn.execute(
                "SELECT classification, COUNT(*) AS n FROM drawings GROUP BY classification"
            ).fetchall()
            for row in rows:
                counts[row["classification"] or UNIDENTIFIED_DRAWINGS] = int(row["n"])
        return counts

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            rows = self.conn.execute(
                "SELECT processing_status, COUNT(*) AS n FROM drawings GROUP BY processing_status"
            ).fetchall()
            for row in rows:
                counts[row["processing_status"] or "pending"] = int(row["n"])
        return counts

    def statistics(self) -> dict[str, Any]:
        counts = self.classification_counts()
        statuses = self.status_counts()
        total = sum(statuses.values())
        completed = statuses.get("completed", 0)
        with self._lock:
            row = self.conn.execute(
                "SELECT AVG(processing_time_seconds) AS avg_time, "
                "SUM(processing_time_seconds) AS total_time FROM drawings "
                "WHERE processing_status='completed'"
            ).fetchone()
            sessions = self.list_sessions(limit=1)
        return {
            "total_drawings": total,
            "completed": completed,
            "pending": statuses.get("pending", 0),
            "processing": statuses.get("processing", 0),
            "failed": statuses.get("failed", 0),
            "percent_processed": round((completed / total * 100.0), 2) if total else 0.0,
            "classification_counts": counts,
            "average_processing_time": float(row["avg_time"] or 0.0) if row else 0.0,
            "total_processing_time": float(row["total_time"] or 0.0) if row else 0.0,
            "last_session": sessions[0] if sessions else None,
            "database_path": str(self.db_path),
            "fts_available": self.fts_available,
        }
