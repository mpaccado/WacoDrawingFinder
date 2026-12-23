"""Output folder organisation, safe drawing copies, Excel reports and summary."""
from __future__ import annotations

import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from classifier import (
    ALL_CLASSIFICATIONS, CONFIRMED_YMF, OTHER_MODELS, POSSIBLE_YMF,
    PROCESSING_ERROR, SHARED_PARTS, UNIDENTIFIED_DRAWINGS,
)
from config import AppConfig
from database import DrawingDatabase
from scanner import sha256_file

LOGGER = logging.getLogger("waco.exporter")

CATEGORY_FOLDERS = {
    CONFIRMED_YMF: "01 - Confirmed YMF Drawings",
    POSSIBLE_YMF: "02 - Possible YMF Drawings",
    SHARED_PARTS: "03 - Shared and Standard Parts",
    OTHER_MODELS: "04 - Other Aircraft Models",
    UNIDENTIFIED_DRAWINGS: "05 - Unidentified Drawings",
    PROCESSING_ERROR: "06 - Processing Errors",
}
DEBUG_FOLDER = "07 - OCR Debug Images"

ILLEGAL_EXCEL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

EXCEL_COLUMNS: list[tuple[str, str, int]] = [
    ("Filename", "filename", 34),
    ("Drawing Number", "drawing_number", 16),
    ("Part Number", "part_number", 16),
    ("Description", "part_description", 32),
    ("Aircraft Models", "aircraft_models", 18),
    ("Classification", "classification", 24),
    ("Score", "classification_score", 9),
    ("Classification Reason", "classification_reason", 60),
    ("Material", "material", 16),
    ("Finish", "finish", 16),
    ("Drawing Date", "drawing_date", 14),
    ("Revision", "revision", 10),
    ("Pages", "page_count", 8),
    ("OCR Confidence", "ocr_confidence", 12),
    ("Processing Date", "processed_timestamp", 20),
    ("Original Source Path", "absolute_path", 45),
    ("Original Drawing", "original_link", 15),
    ("Copied Drawing", "copied_link", 15),
    ("Manual Review", "manual_review", 16),
    ("Notes", "manual_notes", 28),
    ("OCR Text Preview", "ocr_preview", 50),
]

SHEET_CATEGORIES = [
    ("Confirmed YMF", [CONFIRMED_YMF]),
    ("Possible YMF", [POSSIBLE_YMF]),
    ("Shared and Standard Parts", [SHARED_PARTS]),
    ("Other Aircraft Models", [OTHER_MODELS]),
    ("Unidentified Drawings", [UNIDENTIFIED_DRAWINGS]),
    ("Processing Errors", [PROCESSING_ERROR]),
]


def sanitize_excel_value(value: Any, max_length: int | None = None) -> Any:
    """Protect Excel from formula injection and illegal control characters."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        return value
    text = ILLEGAL_EXCEL_CHARS.sub("", str(value))
    if max_length and len(text) > max_length:
        text = text[: max_length - 3].rstrip() + "..."
    if text[:1] in FORMULA_PREFIXES:
        text = "'" + text
    return text


def _same_content(a: Path, b: Path) -> bool:
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        return sha256_file(a) == sha256_file(b)
    except OSError:
        return False


class Exporter:
    """Build the 'Waco Aircraft Archive' output structure and reports."""

    def __init__(self, database: DrawingDatabase, config: AppConfig) -> None:
        self.db = database
        self.config = config

    @property
    def archive_root(self) -> Path:
        return self.config.archive_root

    # ------------------------------------------------------------------
    # Folder structure
    # ------------------------------------------------------------------
    def ensure_structure(self) -> Path:
        self.archive_root.mkdir(parents=True, exist_ok=True)
        for folder in list(CATEGORY_FOLDERS.values()) + [DEBUG_FOLDER]:
            (self.archive_root / folder).mkdir(parents=True, exist_ok=True)
        self.config.debug_images_dir.mkdir(parents=True, exist_ok=True)
        return self.archive_root

    # ------------------------------------------------------------------
    # Copying drawings
    # ------------------------------------------------------------------
    def _copy_selected_categories(self) -> dict[str, bool]:
        cfg = self.config
        return {
            CONFIRMED_YMF: bool(cfg.copy_confirmed),
            POSSIBLE_YMF: bool(cfg.copy_possible),
            SHARED_PARTS: bool(cfg.copy_shared),
            OTHER_MODELS: bool(cfg.copy_other),
            UNIDENTIFIED_DRAWINGS: bool(cfg.copy_unidentified),
            PROCESSING_ERROR: bool(cfg.copy_errors),
        }

    def copy_drawing(self, row: dict[str, Any]) -> Path | None:
        """Copy one drawing into its category folder without overwriting."""
        source = Path(row.get("absolute_path", ""))
        if not source.is_file():
            LOGGER.warning("Source drawing missing, cannot copy: %s", source)
            return None
        category = row.get("classification") or UNIDENTIFIED_DRAWINGS
        if row.get("processing_status") == "failed":
            category = PROCESSING_ERROR
        if category not in CATEGORY_FOLDERS:
            category = UNIDENTIFIED_DRAWINGS
        target_dir = self.archive_root / CATEGORY_FOLDERS[category]
        relative = row.get("relative_path") or source.name
        parts = [
            part for part in Path(relative).parts
            if part not in ("..", ".", "") and not Path(part).is_absolute()
        ]
        if not parts:
            parts = [source.name]
        destination = target_dir.joinpath(*parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if destination.exists():
                if _same_content(source, destination):
                    return destination
                stem, suffix = destination.stem, destination.suffix
                counter = 2
                while True:
                    candidate = destination.with_name(f"{stem}__{counter}{suffix}")
                    if not candidate.exists():
                        destination = candidate
                        break
                    if _same_content(source, candidate):
                        return candidate
                    counter += 1
                    if counter > 10000:
                        raise OSError(f"Could not find unique name for {source}")
            shutil.copy2(source, destination)
            return destination
        except OSError as exc:
            LOGGER.error("Failed to copy %s: %s", source, exc)
            return None

    def copy_drawings(self, rows: list[dict[str, Any]] | None = None,
                      progress_callback: Callable[[int, int], None] | None = None
                      ) -> dict[int, str]:
        """Copy drawings in configured categories. Returns id -> copied path."""
        self.ensure_structure()
        if rows is None:
            rows = self.db.query_drawings(limit=None, sort_by="classification_score")
        selected = self._copy_selected_categories()
        copied: dict[int, str] = {}
        candidates = []
        for row in rows:
            category = row.get("classification") or UNIDENTIFIED_DRAWINGS
            if row.get("processing_status") == "failed":
                category = PROCESSING_ERROR
            if selected.get(category, False):
                candidates.append(row)
        total = len(candidates)
        for index, row in enumerate(candidates, start=1):
            destination = self.copy_drawing(row)
            if destination is not None:
                copied[int(row["id"])] = str(destination)
            if progress_callback:
                progress_callback(index, total)
        LOGGER.info("Copied %d of %d selected drawings", len(copied), total)
        return copied

    def copy_selected(self, drawing_ids: list[int]) -> dict[int, str]:
        """Copy specific drawings regardless of default copy settings."""
        self.ensure_structure()
        copied: dict[int, str] = {}
        for drawing_id in drawing_ids:
            row = self.db.get_drawing(int(drawing_id))
            if not row:
                continue
            destination = self.copy_drawing(row)
            if destination is not None:
                copied[int(drawing_id)] = str(destination)
        return copied

    # ------------------------------------------------------------------
    # Plain-text summary
    # ------------------------------------------------------------------
    def generate_summary(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.archive_root / "Processing Summary.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        stats = self.db.statistics()
        counts = stats["classification_counts"]
        lines = [
            "WACO DRAWING FINDER - PROCESSING SUMMARY",
            "=" * 60,
            f"Generated: {datetime.now().isoformat(timespec='seconds')}",
            f"Application version: {self.config.app_version}",
            "",
            "DRAWING COUNTS",
            "-" * 60,
            f"Total drawings in database : {stats['total_drawings']}",
            f"Completed                  : {stats['completed']}",
            f"Pending                    : {stats['pending']}",
            f"Processing                 : {stats['processing']}",
            f"Failed                     : {stats['failed']}",
            f"Percent processed          : {stats['percent_processed']:.2f}%",
            "",
            "CLASSIFICATION BREAKDOWN",
            "-" * 60,
        ]
        total = max(1, stats["total_drawings"])
        for category in ALL_CLASSIFICATIONS:
            count = counts.get(category, 0)
            lines.append(f"{category:<28}: {count:>7}  ({count / total * 100:.2f}%)")
        lines += [
            "",
            "PERFORMANCE",
            "-" * 60,
            f"Average processing time (s): {stats['average_processing_time']:.2f}",
            f"Total processing time (s)  : {stats['total_processing_time']:.2f}",
            "",
            "OUTPUT",
            "-" * 60,
            f"Output folder       : {self.archive_root}",
            f"Database            : {self.config.db_path}",
            f"Excel index         : {self.archive_root / 'Waco Master Drawing Index.xlsx'}",
            "",
            "Copy settings: confirmed=%s, possible=%s, shared=%s, other=%s, "
            "unidentified=%s, errors=%s" % (
                self.config.copy_confirmed, self.config.copy_possible,
                self.config.copy_shared, self.config.copy_other,
                self.config.copy_unidentified, self.config.copy_errors,
            ),
        ]
        session = stats.get("last_session")
        if session:
            lines += [
                "",
                "LAST PROCESSING SESSION",
                "-" * 60,
                f"Session ID      : {session.get('id')}",
                f"Status          : {session.get('session_status')}",
                f"Started         : {session.get('start_timestamp')}",
                f"Ended           : {session.get('end_timestamp')}",
                f"Total files     : {session.get('total_files')}",
                f"Processed files : {session.get('processed_files')}",
            ]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target

    # ------------------------------------------------------------------
    # Excel workbook
    # ------------------------------------------------------------------
    def _row_values(self, row: dict[str, Any], copied_map: dict[int, str]) -> dict[str, Any]:
        category = row.get("classification") or UNIDENTIFIED_DRAWINGS
        copied = copied_map.get(int(row["id"])) if copied_map else None
        if row.get("manual_override"):
            review = "Manual override"
        elif row.get("processing_status") == "failed":
            review = "Failed - see error"
        elif category in (POSSIBLE_YMF, UNIDENTIFIED_DRAWINGS):
            review = "Review recommended"
        else:
            review = "Automated"
        confidence = row.get("ocr_confidence")
        return {
            "filename": sanitize_excel_value(row.get("filename"), 200),
            "drawing_number": sanitize_excel_value(row.get("drawing_number"), 60),
            "part_number": sanitize_excel_value(row.get("part_number"), 60),
            "part_description": sanitize_excel_value(row.get("part_description"), 250),
            "aircraft_models": sanitize_excel_value(row.get("aircraft_models"), 120),
            "classification": sanitize_excel_value(category, 60),
            "classification_score": int(row.get("classification_score") or 0),
            "classification_reason": sanitize_excel_value(row.get("classification_reason"), 800),
            "material": sanitize_excel_value(row.get("material"), 60),
            "finish": sanitize_excel_value(row.get("finish"), 60),
            "drawing_date": sanitize_excel_value(row.get("drawing_date"), 40),
            "revision": sanitize_excel_value(row.get("revision"), 20),
            "page_count": int(row.get("page_count") or 0),
            "ocr_confidence": round(float(confidence), 1) if confidence is not None else "",
            "processed_timestamp": sanitize_excel_value(row.get("processed_timestamp"), 30),
            "absolute_path": sanitize_excel_value(row.get("absolute_path"), 400),
            "manual_review": review,
            "manual_notes": sanitize_excel_value(row.get("manual_notes"), 500),
            "ocr_preview": sanitize_excel_value(row.get("ocr_preview"), 400),
            "_copied": copied,
            "_original": row.get("absolute_path"),
            "_review": review,
        }

    def _write_table_sheet(self, ws, rows: list[dict[str, Any]],
                           copied_map: dict[int, str]):
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(bold=True, color="FFFFFF")
        thin = Side(style="thin", color="D9D9D9")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)
        alt_fill = PatternFill("solid", fgColor="F2F2F2")
        link_font = Font(color="0563C1", underline="single")
        for col_index, (title, _key, width) in enumerate(EXCEL_COLUMNS, start=1):
            cell = ws.cell(row=1, column=col_index, value=title)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border
            ws.column_dimensions[get_column_letter(col_index)].width = width
        ws.row_dimensions[1].height = 26
        score_col = next(
            i for i, (_t, key, _w) in enumerate(EXCEL_COLUMNS, start=1)
            if key == "classification_score"
        )
        wrap_keys = {"classification_reason", "part_description", "ocr_preview", "notes"}
        for row_index, row in enumerate(rows, start=2):
            values = self._row_values(row, copied_map)
            for col_index, (_title, key, _width) in enumerate(EXCEL_COLUMNS, start=1):
                if key == "original_link":
                    cell = ws.cell(row=row_index, column=col_index)
                    original = values.get("_original")
                    if original and Path(original).is_file():
                        cell.value = "Open drawing"
                        try:
                            cell.hyperlink = Path(original).resolve().as_uri()
                            cell.font = link_font
                        except ValueError:
                            pass
                elif key == "copied_link":
                    cell = ws.cell(row=row_index, column=col_index)
                    copied = values.get("_copied")
                    if copied and Path(copied).is_file():
                        cell.value = "Copied file"
                        try:
                            cell.hyperlink = Path(copied).resolve().as_uri()
                            cell.font = link_font
                        except ValueError:
                            pass
                else:
                    cell = ws.cell(row=row_index, column=col_index, value=values.get(key, ""))
                cell.border = border
                cell.alignment = Alignment(vertical="top", wrap_text=key in wrap_keys)
                if row_index % 2 == 1 and key not in ("original_link", "copied_link"):
                    cell.fill = alt_fill
        last_row = max(1, len(rows) + 1)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(EXCEL_COLUMNS))}{last_row}"
        if rows:
            letter = get_column_letter(score_col)
            score_range = f"{letter}2:{letter}{last_row}"
            ws.conditional_formatting.add(score_range, CellIsRule(
                operator="greaterThanOrEqual", formula=["90"],
                fill=PatternFill("solid", fgColor="C6EFCE"), font=Font(color="006100")))
            ws.conditional_formatting.add(score_range, CellIsRule(
                operator="between", formula=["60", "89"],
                fill=PatternFill("solid", fgColor="FFEB9C"), font=Font(color="9C6500")))
            ws.conditional_formatting.add(score_range, CellIsRule(
                operator="lessThan", formula=["60"],
                fill=PatternFill("solid", fgColor="FFC7CE"), font=Font(color="9C0006")))
        return ws

    def _write_dashboard(self, ws, rows: list[dict[str, Any]],
                         copied_map: dict[int, str]) -> None:
        stats = self.db.statistics()
        counts = stats["classification_counts"]
        total = stats["total_drawings"]
        ws.column_dimensions["A"].width = 36
        ws.column_dimensions["B"].width = 14
        ws.column_dimensions["C"].width = 16
        ws["A1"] = "Waco Drawing Finder - Drawing Archive Dashboard"
        ws.merge_cells("A1:C1")
        ws["A1"].font = Font(bold=True, size=16, color="FFFFFF")
        ws["A1"].fill = PatternFill("solid", fgColor="1F4E78")
        ws["A1"].alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 30
        ws["A2"] = f"Generated: {datetime.now().isoformat(timespec='seconds')}"
        section_font = Font(bold=True, size=12, color="1F4E78")
        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(bold=True, color="FFFFFF")
        alt_fill = PatternFill("solid", fgColor="F2F2F2")

        row = 4
        ws.cell(row=row, column=1, value="Archive Progress").font = section_font
        row += 1
        progress_items = [
            ("Total drawings discovered", stats["total_drawings"]),
            ("Completed", stats["completed"]),
            ("Pending", stats["pending"]),
            ("Processing", stats["processing"]),
            ("Failed", stats["failed"]),
            ("Percent of archive processed", f"{stats['percent_processed']:.2f}%"),
            ("Average processing time (s)", f"{stats['average_processing_time']:.2f}"),
            ("Drawings copied in this export", len(copied_map)),
        ]
        for label, value in progress_items:
            ws.cell(row=row, column=1, value=label).font = Font(bold=True)
            ws.cell(row=row, column=2, value=value)
            row += 1

        row += 1
        ws.cell(row=row, column=1, value="Classification Summary").font = section_font
        row += 1
        for col, title in enumerate(("Classification", "Count", "Share of Total"), start=1):
            cell = ws.cell(row=row, column=col, value=title)
            cell.font = header_font
            cell.fill = header_fill
        row += 1
        for category in ALL_CLASSIFICATIONS:
            count = counts.get(category, 0)
            ws.cell(row=row, column=1, value=category)
            ws.cell(row=row, column=2, value=count)
            ws.cell(row=row, column=3, value=(count / total if total else 0.0)).number_format = "0.00%"
            if row % 2 == 0:
                for col in range(1, 4):
                    ws.cell(row=row, column=col).fill = alt_fill
            row += 1
        ws.cell(row=row, column=1, value="Total").font = Font(bold=True)
        ws.cell(row=row, column=2, value=total).font = Font(bold=True)
        ws.cell(row=row, column=3, value=(1.0 if total else 0.0)).number_format = "0.00%"
        row += 2
        ws.cell(row=row, column=1, value="Workbook Sheets").font = section_font
        row += 1
        for description in (
            "Master Drawing Index: every drawing in the database",
            "Category sheets: one filtered sheet per classification",
            "Processing Statistics: run and performance details",
            "Click the 'Open drawing' or 'Copied file' links to open files",
        ):
            ws.cell(row=row, column=1, value=description)
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=3)
            row += 1

    def _write_statistics_sheet(self, ws) -> None:
        stats = self.db.statistics()
        counts = stats["classification_counts"]
        ws.column_dimensions["A"].width = 36
        ws.column_dimensions["B"].width = 70
        ws["A1"] = "Processing Statistics"
        ws["A1"].font = Font(bold=True, size=14, color="1F4E78")
        rows: list[tuple[str, Any]] = [
            ("Generated", datetime.now().isoformat(timespec="seconds")),
            ("Database path", stats["database_path"]),
            ("SQLite FTS5 search available", "Yes" if stats["fts_available"] else "No"),
            ("Total drawings", stats["total_drawings"]),
            ("Completed", stats["completed"]),
            ("Pending", stats["pending"]),
            ("Processing", stats["processing"]),
            ("Failed", stats["failed"]),
            ("Percent processed", f"{stats['percent_processed']:.2f}%"),
        ]
        for category in ALL_CLASSIFICATIONS:
            rows.append((category, counts.get(category, 0)))
        rows += [
            ("Average processing time (s)", round(stats["average_processing_time"], 3)),
            ("Total processing time (s)", round(stats["total_processing_time"], 3)),
            ("Processing version", self.config.processing_version),
            ("OCR version", self.config.ocr_version or ""),
        ]
        session = stats.get("last_session")
        if session:
            rows += [
                ("Last session ID", session.get("id")),
                ("Last session status", session.get("session_status")),
                ("Last session started", session.get("start_timestamp")),
                ("Last session ended", session.get("end_timestamp")),
                ("Last session total files", session.get("total_files")),
                ("Last session processed files", session.get("processed_files")),
                ("Last session confirmed matches", session.get("confirmed_matches")),
                ("Last session possible matches", session.get("possible_matches")),
                ("Last session error count", session.get("error_count")),
            ]
        for offset, (label, value) in enumerate(rows, start=3):
            ws.cell(row=offset, column=1, value=label).font = Font(bold=True)
            ws.cell(row=offset, column=2, value=sanitize_excel_value(value))
        session = stats.get("last_session")
        if session:
            start_row = 3 + len(rows) + 1
            ws.cell(row=start_row, column=1, value="Session configuration snapshot").font = Font(bold=True)
            snapshot = sanitize_excel_value(session.get("configuration_snapshot"), 30000)
            ws.cell(row=start_row, column=2, value=snapshot).alignment = Alignment(wrap_text=True, vertical="top")

    def generate_excel(self, copied_map: dict[int, str] | None = None,
                       path: str | Path | None = None,
                       filters: dict[str, Any] | None = None) -> Path:
        """Generate the multi-sheet Excel drawing index."""
        self.ensure_structure()
        filters = filters or {}
        rows = self.db.query_drawings(
            search=filters.get("search") or None,
            classification=filters.get("classification") or None,
            status=filters.get("status") or None,
            limit=None, include_ocr_text=True,
            sort_by="classification_score", descending=True,
        )
        copied_map = copied_map or {}
        workbook = Workbook()
        workbook.remove(workbook.active)
        workbook.properties.title = "Waco Master Drawing Index"
        workbook.properties.creator = self.config.app_name

        dashboard = workbook.create_sheet("Dashboard")
        self._write_dashboard(dashboard, rows, copied_map)
        master = workbook.create_sheet("Master Drawing Index")
        self._write_table_sheet(master, rows, copied_map)
        for sheet_name, categories in SHEET_CATEGORIES:
            sheet = workbook.create_sheet(sheet_name)
            subset = [
                r for r in rows
                if r.get("classification") in categories
                or (sheet_name == "Processing Errors" and r.get("processing_status") == "failed")
            ]
            self._write_table_sheet(sheet, subset, copied_map)
        self._write_statistics_sheet(workbook.create_sheet("Processing Statistics"))

        target = Path(path) if path else self.archive_root / "Waco Master Drawing Index.xlsx"
        target.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(str(target))
        LOGGER.info("Excel index written to %s", target)
        return target

    def export_all(self, rows: list[dict[str, Any]] | None = None,
                   progress_callback: Callable[[int, int], None] | None = None) -> dict[str, Any]:
        """Create folders, copy selected drawings, and generate Excel + summary."""
        self.ensure_structure()
        copied = self.copy_drawings(rows=rows, progress_callback=progress_callback)
        excel_path = self.generate_excel(copied_map=copied, filters=None if rows is None else {})
        summary_path = self.generate_summary()
        return {
            "archive_root": str(self.archive_root),
            "excel": str(excel_path),
            "summary": str(summary_path),
            "database": str(self.config.db_path),
            "copied_count": len(copied),
            "copied": copied,
        }
