"""Tkinter/ttk graphical interface for Waco Drawing Finder.

All long-running work (scanning, OCR processing, exporting) runs in background
threads.  Worker threads communicate with the UI exclusively through a queue
polled on the Tk main thread with ``after()``.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

from PIL import Image, ImageTk

from classifier import (
    ALL_CLASSIFICATIONS, CONFIRMED_YMF, OTHER_MODELS, POSSIBLE_YMF,
    PROCESSING_ERROR, SHARED_PARTS, UNIDENTIFIED_DRAWINGS,
)
from config import AppConfig
from database import DrawingDatabase
from exporter import Exporter
from image_processor import (
    DocumentReader, ImageProcessor, prepare_ocr_image, to_grayscale,
)
from ocr_engine import OCREngine, find_tesseract, validate_tesseract
from processor import ProcessingOrchestrator, DrawingProcessor, task_for_row
from scanner import FileScanner

LOGGER = logging.getLogger("waco.gui")

PRESET_LABELS = {
    "Laptop / Low resource": "laptop",
    "Balanced": "balanced",
    "High-performance desktop": "desktop",
    "Custom": "custom",
}
PRESET_REVERSE = {value: key for key, value in PRESET_LABELS.items()}
QUALITY_OPTIONS = ["fast", "balanced", "thorough"]


class QueueLogHandler(logging.Handler):
    """Logging handler that forwards records to the Tk event queue."""

    def __init__(self, message_queue: queue.Queue) -> None:
        super().__init__(level=logging.INFO)
        self.message_queue = message_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.message_queue.put(("log", self.format(record)))
        except Exception:
            pass


class WacoDrawingFinderApp:
    """Main application window and controller."""

    def __init__(self, root: tk.Tk, config: AppConfig) -> None:
        self.root = root
        self.config = config
        self.db: DrawingDatabase | None = None
        self.db_path: Path | None = None
        self.queue: queue.Queue = queue.Queue()
        self.scan_files: list = []
        self.current_rows: list[dict[str, Any]] = []
        self.page = 0
        self.page_size = 100
        self.total_filtered = 0
        self.processing_active = False
        self.scan_active = False
        self.export_active = False
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.processing_thread: threading.Thread | None = None
        self.preview_refs: list[Any] = []

        self.root.title(config.app_name)
        self.root.geometry("1200x800")
        self.root.minsize(1000, 680)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._setup_vars()
        self._setup_style()
        self._build_ui()
        self._load_ui_from_config()

        self._log_handler = QueueLogHandler(self.queue)
        self._log_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logging.getLogger("waco").addHandler(self._log_handler)
        self.root.after(150, self._poll_queue)
        self._verify_tesseract(silent=True)
        self._estimate_files_async()

    # ------------------------------------------------------------------
    # Variables and styling
    # ------------------------------------------------------------------
    def _setup_vars(self) -> None:
        self.var_destination = tk.StringVar()
        self.var_include_sub = tk.BooleanVar(value=True)
        self.var_tesseract = tk.StringVar()
        self.var_tesseract_status = tk.StringVar(value="Tesseract: not checked")
        self.var_target_model = tk.StringVar()
        self.var_exact = tk.BooleanVar(value=True)
        self.var_approx = tk.BooleanVar(value=True)
        self.var_shared = tk.BooleanVar(value=True)
        self.var_preset = tk.StringVar(value=PRESET_LABELS["Laptop / Low resource"])
        self.var_workers = tk.IntVar(value=1)
        self.var_quality = tk.StringVar(value="fast")
        self.var_dpi = tk.IntVar(value=150)
        self.var_timeout = tk.IntVar(value=90)
        self.var_advanced = tk.BooleanVar(value=False)
        self.var_titleblock = tk.BooleanVar(value=True)
        self.var_fullpage = tk.BooleanVar(value=False)
        self.var_debug = tk.BooleanVar(value=False)
        self.var_skip = tk.BooleanVar(value=True)
        self.var_reprocess_failed = tk.BooleanVar(value=True)
        self.var_reprocess_low = tk.BooleanVar(value=False)
        self.var_estimate = tk.StringVar(value="No source folders selected")
        self.var_status = tk.StringVar(value="Idle")
        self.progress_vars = {
            key: tk.StringVar(value="-")
            for key in (
                "total", "processed", "percent", "rate", "elapsed", "eta",
                "current", "confirmed", "possible", "shared", "other",
                "unidentified", "errors",
            )
        }
        self.var_search = tk.StringVar()
        self.var_filter_class = tk.StringVar(value="All")
        self.var_filter_status = tk.StringVar(value="All")
        self.var_db_page = tk.StringVar(value="Page 1")
        self.var_db_total = tk.StringVar(value="0 drawings")

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=24)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        style.configure("Header.TLabel", font=("Segoe UI", 12, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 9, "bold"))

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=6, pady=6)
        self.tab_processing = ttk.Frame(self.notebook)
        self.tab_database = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_processing, text="  Processing  ")
        self.notebook.add(self.tab_database, text="  Drawing Database  ")
        self._build_processing_tab()
        self._build_database_tab()
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _make_scrollable(self, parent: tk.Widget) -> ttk.Frame:
        canvas = tk.Canvas(parent, highlightthickness=0, width=455, background="#f3f3f3")
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)

        def _on_wheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _enter(_event):
            canvas.bind_all("<MouseWheel>", _on_wheel)

        def _leave(_event):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind("<Enter>", _enter)
        canvas.bind("<Leave>", _leave)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        return inner

    def _build_processing_tab(self) -> None:
        self.tab_processing.columnconfigure(1, weight=1)
        self.tab_processing.rowconfigure(0, weight=1)
        left_container = ttk.Frame(self.tab_processing)
        left_container.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left_container.rowconfigure(0, weight=1)
        left_container.columnconfigure(0, weight=1)
        self.config_frame = self._make_scrollable(left_container)

        right = ttk.Frame(self.tab_processing)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        self._build_progress_panel(right)
        self._build_log_panel(right)

        self._build_source_section()
        self._build_destination_section()
        self._build_model_section()
        self._build_config_section()
        self._build_controls_section()
        self._build_tesseract_section()

    def _build_source_section(self) -> None:
        frame = ttk.LabelFrame(self.config_frame, text="Source Directories", style="Section.TLabelframe")
        frame.pack(fill="x", padx=8, pady=(8, 4))
        self.source_listbox = tk.Listbox(frame, height=4, selectmode=tk.EXTENDED, exportselection=False)
        self.source_listbox.pack(fill="x", padx=6, pady=(6, 2))
        row = ttk.Frame(frame)
        row.pack(fill="x", padx=6, pady=2)
        ttk.Button(row, text="Add Folder...", command=self._add_source_folder).pack(side="left")
        ttk.Button(row, text="Remove Selected", command=self._remove_source_folder).pack(side="left", padx=6)
        ttk.Checkbutton(frame, text="Include subdirectories", variable=self.var_include_sub,
                        command=self._estimate_files_async).pack(anchor="w", padx=6, pady=2)
        ttk.Label(frame, textvariable=self.var_estimate, wraplength=420).pack(anchor="w", padx=6, pady=(0, 6))

    def _build_destination_section(self) -> None:
        frame = ttk.LabelFrame(self.config_frame, text="Destination Directory", style="Section.TLabelframe")
        frame.pack(fill="x", padx=8, pady=4)
        ttk.Entry(frame, textvariable=self.var_destination).pack(fill="x", padx=6, pady=(6, 4))
        row = ttk.Frame(frame)
        row.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Button(row, text="Browse...", command=self._browse_destination).pack(side="left")
        ttk.Button(row, text="Open Output Folder", command=self._open_output_folder).pack(side="left", padx=6)

    def _build_model_section(self) -> None:
        frame = ttk.LabelFrame(self.config_frame, text="Aircraft Model Search", style="Section.TLabelframe")
        frame.pack(fill="x", padx=8, pady=4)
        row = ttk.Frame(frame)
        row.pack(fill="x", padx=6, pady=(6, 2))
        ttk.Label(row, text="Target model:").pack(side="left")
        ttk.Entry(row, textvariable=self.var_target_model, width=14).pack(side="left", padx=6)
        ttk.Label(frame, text="Target keywords (one per line):").pack(anchor="w", padx=6, pady=(4, 0))
        self.keywords_text = tk.Text(frame, height=4, width=40, font=("Consolas", 9))
        self.keywords_text.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Checkbutton(frame, text="Exact keyword matching", variable=self.var_exact).pack(anchor="w", padx=6)
        ttk.Checkbutton(frame, text="Approximate matching (RapidFuzz)", variable=self.var_approx).pack(anchor="w", padx=6)
        ttk.Checkbutton(frame, text="Detect shared and standard parts", variable=self.var_shared).pack(anchor="w", padx=6, pady=(0, 6))

    def _build_config_section(self) -> None:
        frame = ttk.LabelFrame(self.config_frame, text="Processing Configuration", style="Section.TLabelframe")
        frame.pack(fill="x", padx=8, pady=4)
        row = ttk.Frame(frame)
        row.pack(fill="x", padx=6, pady=(6, 4))
        ttk.Label(row, text="Preset:").pack(side="left")
        combo = ttk.Combobox(row, textvariable=self.var_preset, values=list(PRESET_LABELS.keys()),
                             state="readonly", width=24)
        combo.pack(side="left", padx=6)
        combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        grid = ttk.Frame(frame)
        grid.pack(fill="x", padx=6, pady=2)
        ttk.Label(grid, text="Parallel workers:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Spinbox(grid, from_=1, to=16, textvariable=self.var_workers, width=7).grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(grid, text="OCR quality:").grid(row=0, column=2, sticky="w", pady=2)
        ttk.Combobox(grid, textvariable=self.var_quality, values=QUALITY_OPTIONS,
                     state="readonly", width=10).grid(row=0, column=3, sticky="w", padx=6)
        ttk.Label(grid, text="PDF DPI:").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(grid, textvariable=self.var_dpi, values=["100", "150", "200", "300", "400"],
                     width=7).grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(grid, text="OCR timeout (s):").grid(row=1, column=2, sticky="w", pady=2)
        ttk.Spinbox(grid, from_=5, to=600, textvariable=self.var_timeout, width=7).grid(row=1, column=3, sticky="w", padx=6)

        checks = ttk.Frame(frame)
        checks.pack(fill="x", padx=6, pady=(2, 6))
        options = [
            ("Enable advanced preprocessing", self.var_advanced),
            ("Enable title block detection", self.var_titleblock),
            ("Enable full-page fallback", self.var_fullpage),
            ("Enable debug image generation", self.var_debug),
            ("Skip previously processed drawings", self.var_skip),
            ("Reprocess failed drawings", self.var_reprocess_failed),
            ("Reprocess low-confidence drawings", self.var_reprocess_low),
        ]
        for index, (label, variable) in enumerate(options):
            ttk.Checkbutton(checks, text=label, variable=variable).grid(
                row=index // 2, column=index % 2, sticky="w", padx=(0, 8), pady=1)

    def _build_tesseract_section(self) -> None:
        frame = ttk.LabelFrame(self.config_frame, text="Tesseract OCR", style="Section.TLabelframe")
        frame.pack(fill="x", padx=8, pady=4)
        ttk.Entry(frame, textvariable=self.var_tesseract, width=48).pack(fill="x", padx=6, pady=(6, 4))
        row = ttk.Frame(frame)
        row.pack(fill="x", padx=6, pady=(0, 2))
        ttk.Button(row, text="Browse for tesseract.exe...", command=self._browse_tesseract).pack(side="left")
        ttk.Button(row, text="Verify", command=lambda: self._verify_tesseract(silent=False)).pack(side="left", padx=6)
        ttk.Label(frame, textvariable=self.var_tesseract_status, wraplength=420,
                  foreground="#1f4e78").pack(anchor="w", padx=6, pady=(2, 6))

    def _build_controls_section(self) -> None:
        frame = ttk.LabelFrame(self.config_frame, text="Processing Controls", style="Section.TLabelframe")
        frame.pack(fill="x", padx=8, pady=(4, 12))
        grid = ttk.Frame(frame)
        grid.pack(fill="x", padx=6, pady=6)
        self.btn_scan = ttk.Button(grid, text="Scan Folders", command=self._start_scan)
        self.btn_start = ttk.Button(grid, text="Start Processing", command=self._start_processing)
        self.btn_pause = ttk.Button(grid, text="Pause", command=self._pause_processing, state="disabled")
        self.btn_resume = ttk.Button(grid, text="Resume", command=self._resume_processing, state="disabled")
        self.btn_stop = ttk.Button(grid, text="Stop", command=self._stop_processing, state="disabled")
        self.btn_export = ttk.Button(grid, text="Export Excel Report", command=self._export_report)
        buttons = [self.btn_scan, self.btn_start, self.btn_pause, self.btn_resume,
                   self.btn_stop, self.btn_export]
        for index, button in enumerate(buttons):
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=3, pady=3)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        ttk.Button(frame, text="Open Output Folder", command=self._open_output_folder).pack(
            fill="x", padx=9, pady=(0, 8))

    def _build_progress_panel(self, parent: tk.Widget) -> None:
        frame = ttk.LabelFrame(parent, text="Progress", style="Section.TLabelframe")
        frame.grid(row=0, column=0, sticky="ew", padx=4, pady=(4, 4))
        frame.columnconfigure(1, weight=1)
        frame.columnconfigure(3, weight=1)
        ttk.Label(frame, textvariable=self.var_status, font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(4, 2))
        self.progress_bar = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress_bar.grid(row=1, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 4))
        labels = [
            ("total", "Total files discovered"), ("processed", "Total files processed"),
            ("percent", "Percent complete"), ("rate", "Speed (files/sec)"),
            ("elapsed", "Elapsed time"), ("eta", "Estimated remaining"),
            ("current", "Current file"), ("confirmed", "Confirmed YMF"),
            ("possible", "Possible YMF"), ("shared", "Shared and standard"),
            ("other", "Other aircraft models"), ("unidentified", "Unidentified"),
            ("errors", "Processing errors"),
        ]
        for index, (key, label) in enumerate(labels):
            row, col = 2 + index // 2, (index % 2) * 2
            ttk.Label(frame, text=label + ":").grid(row=row, column=col, sticky="w", padx=(6, 3), pady=1)
            ttk.Label(frame, textvariable=self.progress_vars[key], anchor="w", width=34).grid(
                row=row, column=col + 1, sticky="w", padx=(0, 6), pady=1)

    def _build_log_panel(self, parent: tk.Widget) -> None:
        frame = ttk.LabelFrame(parent, text="Application Log", style="Section.TLabelframe")
        frame.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.log_text = scrolledtext.ScrolledText(frame, height=12, state="disabled",
                                                  wrap="word", font=("Consolas", 9))
        self.log_text.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

    def _build_database_tab(self) -> None:
        self.tab_database.columnconfigure(0, weight=1)
        self.tab_database.rowconfigure(1, weight=1)

        top = ttk.Frame(self.tab_database)
        top.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        ttk.Label(top, text="Search:").pack(side="left")
        search_entry = ttk.Entry(top, textvariable=self.var_search, width=34)
        search_entry.pack(side="left", padx=4)
        search_entry.bind("<Return>", lambda _e: self._search_database(reset=True))
        ttk.Label(top, text="Classification:").pack(side="left", padx=(8, 2))
        ttk.Combobox(top, textvariable=self.var_filter_class,
                     values=["All"] + ALL_CLASSIFICATIONS, state="readonly",
                     width=24).pack(side="left")
        ttk.Label(top, text="Status:").pack(side="left", padx=(8, 2))
        ttk.Combobox(top, textvariable=self.var_filter_status,
                     values=["All", "pending", "processing", "completed", "failed"],
                     state="readonly", width=11).pack(side="left")
        ttk.Button(top, text="Search", command=lambda: self._search_database(reset=True)).pack(side="left", padx=(8, 2))
        ttk.Button(top, text="Clear", command=self._clear_search).pack(side="left", padx=2)
        ttk.Button(top, text="Export Filtered...", command=self._export_filtered).pack(side="left", padx=2)

        table_frame = ttk.Frame(self.tab_database)
        table_frame.grid(row=1, column=0, sticky="nsew", padx=8)
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        columns = ("filename", "drawing_number", "description", "aircraft_models",
                   "classification", "score", "status")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="extended")
        headings = {
            "filename": ("Filename", 220), "drawing_number": ("Drawing No.", 110),
            "description": ("Description", 190), "aircraft_models": ("Aircraft Model", 130),
            "classification": ("Classification", 180), "score": ("Confidence", 80),
            "status": ("Processing Status", 100),
        }
        for column in columns:
            title, width = headings[column]
            self.tree.heading(column, text=title)
            self.tree.column(column, width=width, anchor="w", stretch=column in ("filename", "description"))
        yscroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=yscroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<Double-1>", lambda _e: self._view_ocr_text())

        pager = ttk.Frame(self.tab_database)
        pager.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        ttk.Button(pager, text="< Previous", command=self._prev_page).pack(side="left")
        ttk.Button(pager, text="Next >", command=self._next_page).pack(side="left", padx=4)
        ttk.Label(pager, textvariable=self.var_db_page).pack(side="left", padx=8)
        ttk.Label(pager, textvariable=self.var_db_total).pack(side="left", padx=8)

        actions = ttk.Frame(self.tab_database)
        actions.grid(row=3, column=0, sticky="ew", padx=8, pady=(0, 8))
        action_specs = [
            ("Open Original", self._open_original), ("View Preview", self._view_preview),
            ("View Title Block", self._view_title_block), ("View OCR Text", self._view_ocr_text),
            ("View Evidence", self._view_evidence), ("Change Classification", self._change_classification),
            ("Add Notes", self._add_notes), ("Reprocess Selected", self._reprocess_selected),
            ("Copy Selected", self._copy_selected),
        ]
        for index, (label, command) in enumerate(action_specs):
            ttk.Button(actions, text=label, command=command).grid(
                row=index // 5, column=index % 5, sticky="ew", padx=2, pady=2)
        for column in range(5):
            actions.columnconfigure(column, weight=1)

    # ------------------------------------------------------------------
    # Configuration synchronisation
    # ------------------------------------------------------------------
    def _load_ui_from_config(self) -> None:
        cfg = self.config
        self.source_listbox.delete(0, tk.END)
        for directory in cfg.source_directories:
            self.source_listbox.insert(tk.END, directory)
        self.var_destination.set(cfg.destination_directory)
        self.var_include_sub.set(cfg.include_subdirectories)
        self.var_tesseract.set(cfg.tesseract_path)
        self.var_target_model.set(cfg.target_model)
        self.var_exact.set(cfg.exact_matching)
        self.var_approx.set(cfg.approximate_matching)
        self.var_shared.set(cfg.shared_part_detection)
        self.var_preset.set(PRESET_REVERSE.get(cfg.preset, "Custom"))
        self.var_workers.set(cfg.worker_count)
        self.var_quality.set(cfg.ocr_quality)
        self.var_dpi.set(cfg.pdf_dpi)
        self.var_timeout.set(cfg.ocr_timeout)
        self.var_advanced.set(cfg.enable_advanced_preprocessing)
        self.var_titleblock.set(cfg.enable_title_block_detection)
        self.var_fullpage.set(cfg.enable_full_page_fallback)
        self.var_debug.set(cfg.enable_debug_images)
        self.var_skip.set(cfg.skip_processed)
        self.var_reprocess_failed.set(cfg.reprocess_failed)
        self.var_reprocess_low.set(cfg.reprocess_low_confidence)
        self.keywords_text.delete("1.0", tk.END)
        self.keywords_text.insert("1.0", "\n".join(cfg.keywords()))

    def _save_settings_safe(self) -> None:
        try:
            self.config.save()
        except OSError as exc:
            LOGGER.warning("Could not save settings: %s", exc)

    def _sync_config_from_ui(self) -> None:
        cfg = self.config
        cfg.source_directories = list(self.source_listbox.get(0, tk.END))
        destination = self.var_destination.get().strip()
        if destination:
            cfg.destination_directory = destination
        cfg.include_subdirectories = bool(self.var_include_sub.get())
        cfg.tesseract_path = self.var_tesseract.get().strip()
        cfg.target_model = (self.var_target_model.get().strip() or "YMF").upper()
        raw_keywords = self.keywords_text.get("1.0", tk.END)
        keywords = [line.strip() for line in raw_keywords.replace(",", "\n").splitlines()
                    if line.strip()]
        cfg.target_keywords = keywords or [cfg.target_model]
        cfg.exact_matching = bool(self.var_exact.get())
        cfg.approximate_matching = bool(self.var_approx.get())
        cfg.shared_part_detection = bool(self.var_shared.get())
        cfg.preset = PRESET_LABELS.get(self.var_preset.get(), "custom")
        cfg.ocr_quality = self.var_quality.get() or "fast"
        for attr, variable, low, high, default in (
            ("worker_count", self.var_workers, 1, 16, 1),
            ("pdf_dpi", self.var_dpi, 72, 600, 200),
            ("ocr_timeout", self.var_timeout, 5, 600, 60),
        ):
            try:
                value = int(variable.get())
            except (tk.TclError, ValueError):
                value = default
            setattr(cfg, attr, max(low, min(high, value)))
        cfg.enable_advanced_preprocessing = bool(self.var_advanced.get())
        cfg.enable_title_block_detection = bool(self.var_titleblock.get())
        cfg.enable_full_page_fallback = bool(self.var_fullpage.get())
        cfg.enable_debug_images = bool(self.var_debug.get())
        cfg.skip_processed = bool(self.var_skip.get())
        cfg.reprocess_failed = bool(self.var_reprocess_failed.get())
        cfg.reprocess_low_confidence = bool(self.var_reprocess_low.get())
        self._save_settings_safe()
        self._ensure_db()

    def _on_preset_selected(self, _event=None) -> None:
        name = PRESET_LABELS.get(self.var_preset.get(), "custom")
        if name == "custom":
            self.config.preset = "custom"
            self._save_settings_safe()
            return
        try:
            self.config.apply_preset(name)
        except ValueError as exc:
            messagebox.showerror("Preset", str(exc))
            return
        cfg = self.config
        self.var_workers.set(cfg.worker_count)
        self.var_quality.set(cfg.ocr_quality)
        self.var_dpi.set(cfg.pdf_dpi)
        self.var_timeout.set(cfg.ocr_timeout)
        self.var_advanced.set(cfg.enable_advanced_preprocessing)
        self.var_fullpage.set(cfg.enable_full_page_fallback)
        self.var_debug.set(cfg.enable_debug_images)
        self._save_settings_safe()
        LOGGER.info("Applied preset: %s (workers=%d, dpi=%d)", name, cfg.worker_count, cfg.pdf_dpi)

    # ------------------------------------------------------------------
    # Source / destination / Tesseract helpers
    # ------------------------------------------------------------------
    def _add_source_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select drawing source folder")
        if not folder:
            return
        folder = str(Path(folder).resolve())
        existing = list(self.source_listbox.get(0, tk.END))
        if folder not in existing:
            self.source_listbox.insert(tk.END, folder)
        self._sync_config_from_ui()
        self._estimate_files_async()

    def _remove_source_folder(self) -> None:
        selected = list(self.source_listbox.curselection())
        for index in reversed(selected):
            self.source_listbox.delete(index)
        self._sync_config_from_ui()
        self._estimate_files_async()

    def _browse_destination(self) -> None:
        initial = self.var_destination.get() or str(self.config.output_directory)
        folder = filedialog.askdirectory(title="Select output directory", initialdir=initial if Path(initial).exists() else None)
        if folder:
            self.var_destination.set(str(Path(folder).resolve()))
            self._sync_config_from_ui()

    def _open_path(self, path: Path) -> None:
        try:
            path.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Open folder", f"Could not open {path}:\n{exc}")

    def _open_output_folder(self) -> None:
        self._open_path(Path(self.var_destination.get().strip() or str(self.config.output_directory)))

    def _estimate_files_async(self) -> None:
        sources = list(self.source_listbox.get(0, tk.END))
        include_sub = bool(self.var_include_sub.get())
        if not sources:
            self.var_estimate.set("No source folders selected")
            return
        self.var_estimate.set("Counting drawing files...")

        def worker() -> None:
            try:
                scanner = FileScanner(excluded_directories=[
                    self.config.output_directory, self.config.archive_root,
                    Path(self.config.log_dir),
                ])
                count = scanner.count_files(sources, include_subdirectories=include_sub)
                self.queue.put(("estimate_done", count, None))
            except Exception as exc:
                self.queue.put(("estimate_done", None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _browse_tesseract(self) -> None:
        path = filedialog.askopenfilename(
            title="Select tesseract.exe",
            filetypes=[("Tesseract executable", "tesseract.exe"),
                       ("Executable", "*.exe"), ("All files", "*.*")],
        )
        if path:
            self.var_tesseract.set(path)
            self.config.tesseract_path = path
            self._verify_tesseract(silent=False)
            self._save_settings_safe()

    def _verify_tesseract(self, silent: bool = False) -> None:
        configured = self.var_tesseract.get().strip()
        ok, message = validate_tesseract(configured)
        if ok:
            self.var_tesseract_status.set("Tesseract ready: " + message)
            self.config.tesseract_path = configured or find_tesseract(configured)
            self.config.ocr_version = message.split(" (")[0]
            LOGGER.info("Tesseract ready: %s", message)
        else:
            self.var_tesseract_status.set("Tesseract NOT found - click 'Browse for tesseract.exe...'")
            LOGGER.error(message)
            if not silent:
                messagebox.showwarning("Tesseract OCR not found", message)

    # ------------------------------------------------------------------
    # Database / validation
    # ------------------------------------------------------------------
    def _ensure_db(self) -> DrawingDatabase:
        target = self.config.db_path
        if self.db is not None and self.db_path == target:
            return self.db
        if self.db is not None:
            try:
                self.db.close()
            except Exception:
                pass
        target.parent.mkdir(parents=True, exist_ok=True)
        self.db = DrawingDatabase(target)
        self.db_path = target
        LOGGER.info("Database ready: %s", target)
        return self.db

    def _validate_paths(self) -> bool:
        self._sync_config_from_ui()
        sources = [Path(p) for p in self.config.source_directories if Path(p).is_dir()]
        if not sources:
            messagebox.showerror("No source directories",
                                 "Add at least one valid source folder before scanning or processing.")
            return False
        self.config.source_directories = [str(p) for p in sources]
        try:
            self.config.ensure_directories()
        except OSError as exc:
            messagebox.showerror("Destination error",
                                 f"Cannot create output directories:\n{exc}")
            return False
        return True

    # ------------------------------------------------------------------
    # Processing controls
    # ------------------------------------------------------------------
    def _set_busy_state(self) -> None:
        active = self.processing_active
        self.btn_scan.configure(state="disabled" if active else "normal")
        self.btn_start.configure(state="disabled" if active else "normal")
        self.btn_export.configure(state="disabled" if active or self.export_active else "normal")
        if active:
            self.btn_pause.configure(state="disabled" if self.pause_event.is_set() else "normal")
            self.btn_resume.configure(state="normal" if self.pause_event.is_set() else "disabled")
            self.btn_stop.configure(state="normal")
        else:
            self.btn_pause.configure(state="disabled")
            self.btn_resume.configure(state="disabled")
            self.btn_stop.configure(state="disabled")

    def _start_scan(self) -> None:
        if self.processing_active or self.scan_active:
            return
        if not self._validate_paths():
            return
        self.scan_active = True
        self.btn_scan.configure(state="disabled")
        self.var_status.set("Scanning source folders...")
        self._ensure_db()
        sources = list(self.config.source_directories)
        include_sub = self.config.include_subdirectories
        excluded = [self.config.output_directory, self.config.archive_root, Path(self.config.log_dir)]

        def worker() -> None:
            try:
                scanner = FileScanner(excluded_directories=excluded)
                files = scanner.scan(sources, include_subdirectories=include_sub)
                duplicates = scanner.detect_duplicates(files)
                self.queue.put(("scan_done", files, duplicates, None))
            except Exception as exc:
                self.queue.put(("scan_done", None, None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _start_processing(self) -> None:
        if self.processing_active:
            return
        if not self._validate_paths():
            return
        self._launch_processing()

    def _launch_processing(self, tasks: list[dict] | None = None, skipped: int = 0) -> None:
        db = self._ensure_db()
        reset = db.reset_interrupted()
        if reset["drawings"]:
            LOGGER.info("Returned %d interrupted drawing(s) to pending status", reset["drawings"])
        self.pause_event.clear()
        self.stop_event.clear()
        self.processing_active = True
        self._set_busy_state()
        self.var_status.set("Processing started...")
        cfg = self.config
        use_processes = cfg.worker_count > 1

        def progress(info: dict) -> None:
            self.queue.put(("progress", info))

        def worker() -> None:
            try:
                orchestrator = ProcessingOrchestrator(
                    cfg, db, progress_callback=progress, use_processes=use_processes
                )
                if tasks is None:
                    files = orchestrator.scan()
                    queued, stats = orchestrator.prepare_tasks(files)
                    LOGGER.info("Discovered %d file(s); queued %d; skipped %d",
                                len(files), len(queued), stats["skipped"])
                    summary = orchestrator.run(
                        tasks=queued, pause_event=self.pause_event,
                        stop_event=self.stop_event, progress_callback=progress,
                        skipped=stats["skipped"],
                    )
                else:
                    summary = orchestrator.run(
                        tasks=tasks, pause_event=self.pause_event,
                        stop_event=self.stop_event, progress_callback=progress,
                        skipped=skipped,
                    )
                self.queue.put(("processing_done", summary, None))
            except Exception as exc:
                LOGGER.exception("Processing thread failed")
                self.queue.put(("processing_done", None, f"{exc}\n{traceback.format_exc()}"))

        self.processing_thread = threading.Thread(target=worker, daemon=True)
        self.processing_thread.start()

    def _pause_processing(self) -> None:
        if not self.processing_active or self.pause_event.is_set():
            return
        self.pause_event.set()
        self.var_status.set("Pausing - active drawings finishing...")
        LOGGER.info("Pause requested; no new drawings will be submitted")
        self._set_busy_state()

    def _resume_processing(self) -> None:
        if not self.processing_active or not self.pause_event.is_set():
            return
        self.pause_event.clear()
        self.var_status.set("Resuming...")
        LOGGER.info("Resume requested")
        self._set_busy_state()

    def _stop_processing(self) -> None:
        if not self.processing_active:
            return
        self.stop_event.set()
        self.pause_event.clear()
        self.var_status.set("Stopping - waiting for active OCR to finish...")
        LOGGER.info("Stop requested; pending jobs cancelled, active OCR finishing")

    def _export_report(self) -> None:
        if self.processing_active or self.export_active:
            return
        if not self._validate_paths():
            return
        self.export_active = True
        self._set_busy_state()
        self.var_status.set("Exporting reports and copying drawings...")
        db = self._ensure_db()
        cfg = self.config

        def worker() -> None:
            try:
                exporter = Exporter(db, cfg)

                def callback(done: int, total: int) -> None:
                    if total and (done % 25 == 0 or done == total):
                        self.queue.put(("log", f"Copying drawings: {done}/{total}"))

                result = exporter.export_all(progress_callback=callback)
                self.queue.put(("export_done", result, None))
            except Exception as exc:
                LOGGER.exception("Export failed")
                self.queue.put(("export_done", None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Queue polling (all widget updates happen on the Tk main thread)
    # ------------------------------------------------------------------
    @staticmethod
    def _format_duration(seconds: float) -> str:
        seconds = max(0.0, float(seconds or 0.0))
        minutes, sec = divmod(int(seconds), 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours}h {minutes:02d}m {sec:02d}s"
        if minutes:
            return f"{minutes}m {sec:02d}s"
        return f"{sec}s"

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert(tk.END, text + "\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > 2000:
            self.log_text.delete("1.0", "500.0")
        self.log_text.see(tk.END)
        self.log_text.configure(state="disabled")

    def _handle_progress(self, info: dict) -> None:
        status = info.get("status", "running")
        status_label = {
            "running": "Processing...", "paused": "Paused",
            "completed": "Processing complete", "cancelled": "Processing stopped",
        }.get(status, str(status).title())
        self.var_status.set(status_label)
        self.progress_vars["total"].set(str(info.get("total", 0)))
        self.progress_vars["processed"].set(str(info.get("processed", 0)))
        percent = float(info.get("percent", 0.0) or 0.0)
        self.progress_vars["percent"].set(f"{percent:.1f}%")
        self.progress_bar["value"] = max(0.0, min(100.0, percent))
        self.progress_vars["rate"].set(f"{float(info.get('rate', 0.0) or 0.0):.2f}")
        self.progress_vars["elapsed"].set(self._format_duration(float(info.get("elapsed", 0.0) or 0.0)))
        self.progress_vars["eta"].set(self._format_duration(float(info.get("eta", 0.0) or 0.0)))
        self.progress_vars["current"].set(str(info.get("current", "")))
        counts = info.get("counts", {}) or {}
        self.progress_vars["confirmed"].set(str(counts.get(CONFIRMED_YMF, 0)))
        self.progress_vars["possible"].set(str(counts.get(POSSIBLE_YMF, 0)))
        self.progress_vars["shared"].set(str(counts.get(SHARED_PARTS, 0)))
        self.progress_vars["other"].set(str(counts.get(OTHER_MODELS, 0)))
        self.progress_vars["unidentified"].set(str(counts.get(UNIDENTIFIED_DRAWINGS, 0)))
        self.progress_vars["errors"].set(
            f"{counts.get(PROCESSING_ERROR, 0)} (this run: {info.get('errors', 0)})")

    def _poll_queue(self) -> None:
        try:
            for _ in range(250):
                message = self.queue.get_nowait()
                kind = message[0]
                if kind == "log":
                    self._append_log(message[1])
                elif kind == "estimate_done":
                    _, count, error = message
                    if error:
                        self.var_estimate.set(f"File count failed: {error}")
                    elif count is not None:
                        self.var_estimate.set(f"Estimated source files: {count} drawing file(s)")
                elif kind == "scan_done":
                    _, files, duplicates, error = message
                    self.scan_active = False
                    self.btn_scan.configure(state="normal")
                    if error:
                        LOGGER.error("Scan failed: %s", error)
                        self.var_status.set("Scan failed")
                        messagebox.showerror("Scan failed", error)
                    else:
                        self.scan_files = files or []
                        duplicate_count = sum(len(group) for group in (duplicates or {}).values())
                        self.var_estimate.set(
                            f"Estimated source files: {len(self.scan_files)} drawing file(s)")
                        self.progress_vars["total"].set(str(len(self.scan_files)))
                        summary = f"Scan complete: {len(self.scan_files)} drawing file(s) discovered"
                        if duplicate_count:
                            summary += f"; {duplicate_count} byte-identical duplicate file(s) detected"
                        LOGGER.info(summary)
                        self.var_status.set("Scan complete")
                        messagebox.showinfo("Scan complete", summary)
                elif kind == "progress":
                    self._handle_progress(message[1])
                elif kind == "processing_done":
                    _, summary, error = message
                    self.processing_active = False
                    self._set_busy_state()
                    if error:
                        LOGGER.error("Processing failed: %s", error)
                        self.var_status.set("Processing failed")
                        messagebox.showerror("Processing failed", error)
                    else:
                        data = summary or {}
                        status_text = data.get("status", "completed")
                        self.var_status.set(
                            f"Processing {status_text}: {data.get('processed', 0)} processed, "
                            f"{data.get('errors', 0)} error(s)")
                        LOGGER.info(
                            "Processing %s: %d processed, %d skipped, %d errors, %.1fs",
                            status_text, data.get("processed", 0), data.get("skipped", 0),
                            data.get("errors", 0), data.get("elapsed_seconds", 0.0))
                        messagebox.showinfo(
                            "Processing finished",
                            f"Status: {status_text}\nProcessed: {data.get('processed', 0)}\n"
                            f"Skipped: {data.get('skipped', 0)}\nErrors: {data.get('errors', 0)}\n"
                            f"Elapsed: {self._format_duration(data.get('elapsed_seconds', 0.0))}")
                    self._search_database(reset=False)
                elif kind in ("export_done", "export_filtered_done"):
                    _, result, error = message
                    if kind == "export_done":
                        self.export_active = False
                        self._set_busy_state()
                    if error:
                        LOGGER.error("Export failed: %s", error)
                        self.var_status.set("Export failed")
                        messagebox.showerror("Export failed", error)
                    else:
                        self.var_status.set("Export complete")
                        LOGGER.info("Export complete: %s", result.get("excel"))
                        messagebox.showinfo(
                            "Export complete",
                            f"Excel index:\n{result.get('excel')}\n\n"
                            f"Copied drawings: {result.get('copied_count', 0)}\n"
                            f"Summary:\n{result.get('summary', '')}")
                elif kind == "show_image":
                    self._display_image_window(message[1], message[2])
                elif kind == "error":
                    messagebox.showerror(message[1], message[2])
        except queue.Empty:
            pass
        except Exception:
            LOGGER.exception("Error handling UI queue message")
        self.root.after(150, self._poll_queue)

    def _on_tab_changed(self, _event=None) -> None:
        try:
            if self.notebook.index(self.notebook.select()) == 1:
                self._search_database(reset=False)
        except Exception:
            pass

    def _on_close(self) -> None:
        if self.processing_active:
            if not messagebox.askyesno(
                "Exit",
                "Processing is still running. Stop processing and exit?\n"
                "Completed results are already saved and can be resumed next time.",
            ):
                return
            self.stop_event.set()
            self.pause_event.clear()
        try:
            self._sync_config_from_ui()
        except Exception:
            pass
        if self.db is not None:
            try:
                self.db.close()
            except Exception:
                pass
        self.root.destroy()

    # ------------------------------------------------------------------
    # Drawing database browser
    # ------------------------------------------------------------------
    def _search_database(self, reset: bool = False) -> None:
        db = self._ensure_db()
        if reset:
            self.page = 0
        search = self.var_search.get().strip()
        classification = self.var_filter_class.get()
        status = self.var_filter_status.get()
        filters = {
            "search": search or None,
            "classification": None if classification in ("", "All") else classification,
            "status": None if status in ("", "All") else status,
        }
        try:
            total = db.count_drawings(**filters)
            if self.page > 0 and self.page * self.page_size >= total:
                self.page = max(0, (total - 1) // self.page_size)
            rows = db.query_drawings(
                **filters, limit=self.page_size, offset=self.page * self.page_size,
                sort_by="classification_score", descending=True,
            )
        except Exception as exc:
            LOGGER.error("Database query failed: %s", exc)
            return
        self.current_rows = rows
        self.total_filtered = total
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, row in enumerate(rows):
            self.tree.insert("", tk.END, iid=str(index), values=(
                row.get("filename", ""), row.get("drawing_number", ""),
                (row.get("part_description", "") or "")[:70],
                row.get("aircraft_models", ""), row.get("classification", ""),
                row.get("classification_score", 0), row.get("processing_status", ""),
            ))
        pages = max(1, (total + self.page_size - 1) // self.page_size)
        self.var_db_page.set(f"Page {self.page + 1} of {pages}")
        self.var_db_total.set(f"{total} drawing(s)")

    def _clear_search(self) -> None:
        self.var_search.set("")
        self.var_filter_class.set("All")
        self.var_filter_status.set("All")
        self._search_database(reset=True)

    def _prev_page(self) -> None:
        if self.page > 0:
            self.page -= 1
            self._search_database(reset=False)

    def _next_page(self) -> None:
        if (self.page + 1) * self.page_size < self.total_filtered:
            self.page += 1
            self._search_database(reset=False)

    def _selected_rows(self) -> list[dict[str, Any]] | None:
        selected = self.tree.selection()
        rows: list[dict[str, Any]] = []
        for iid in selected:
            try:
                index = int(iid)
            except ValueError:
                continue
            if 0 <= index < len(self.current_rows):
                rows.append(self.current_rows[index])
        if not rows:
            messagebox.showinfo("No selection", "Select one or more drawings in the table first.")
            return None
        return rows

    @staticmethod
    def _to_pil_thumbnail(image, max_width: int = 950, max_height: int = 680) -> Image.Image:
        if isinstance(image, Image.Image):
            pil = image.copy()
        else:
            pil = Image.fromarray(to_grayscale(image))
        pil.thumbnail((max_width, max_height))
        return pil

    def _open_file_external(self, path: Path) -> None:
        if not path.is_file():
            messagebox.showwarning("File missing", f"File not found:\n{path}")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Open drawing", f"Could not open {path}:\n{exc}")

    def _open_original(self) -> None:
        rows = self._selected_rows()
        if rows:
            self._open_file_external(Path(rows[0]["absolute_path"]))

    def _view_preview(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        row = rows[0]
        path = row["absolute_path"]
        title = f"Preview - {row['filename']}"

        def worker() -> None:
            try:
                with DocumentReader(path, pdf_dpi=100, max_pages=1) as reader:
                    image = reader.render_page(1)
                self.queue.put(("show_image", title, self._to_pil_thumbnail(image)))
            except Exception as exc:
                self.queue.put(("error", "Preview failed", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _view_title_block(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        row = rows[0]
        db = self._ensure_db()
        drawing_id = int(row["id"])
        results = db.get_ocr_results(drawing_id)
        target = None
        for item in results:
            if item.get("region_coordinates"):
                target = item
                break
        if target is None:
            messagebox.showinfo("Title block",
                                "No title block crop coordinates were stored for this drawing.\n"
                                "Use View Preview to inspect the drawing.")
            return
        try:
            raw_coords = target["region_coordinates"]
            coords = json.loads(raw_coords) if isinstance(raw_coords, str) else list(raw_coords)
            x, y, w, h = (int(v) for v in coords)
        except Exception:
            messagebox.showinfo("Title block", "Stored title block coordinates are invalid.")
            return
        page_number = int(target.get("page_number", 1) or 1)
        rotation = int(target.get("rotation", 0) or 0)
        path = row["absolute_path"]
        title = f"Title Block - {row['filename']} ({target.get('region_name', '')})"

        def worker() -> None:
            try:
                with DocumentReader(path, pdf_dpi=150, max_pages=page_number) as reader:
                    image = reader.render_page(page_number, rotation=rotation)
                    crop = ImageProcessor.crop(image, (x, y, w, h))
                    crop = prepare_ocr_image(crop, max_dimension=4000, min_height=1200)
                    self.queue.put(("show_image", title, self._to_pil_thumbnail(crop)))
            except Exception as exc:
                self.queue.put(("error", "Title block preview failed", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _view_ocr_text(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        row = rows[0]
        db = self._ensure_db()
        results = db.get_ocr_results(int(row["id"]))
        lines = [
            f"Drawing: {row['filename']}",
            f"Classification: {row['classification']} (score {row['classification_score']})",
            f"Reason: {row['classification_reason']}",
            "",
        ]
        for item in results:
            lines.append(
                f"--- Page {item.get('page_number', '?')} | region={item.get('region_name', '')} "
                f"| mode={item.get('ocr_mode', '')} | preprocessing={item.get('preprocessing_method', '')} "
                f"| confidence={float(item.get('confidence', 0) or 0):.1f} "
                f"| source={item.get('ocr_source', '')} ---")
            lines.append(item.get("raw_text", "") or "(no text)")
            lines.append("")
        if not results:
            lines.append("No OCR results stored for this drawing.")
        self._show_text_window(f"OCR Text - {row['filename']}", "\n".join(lines))

    def _view_evidence(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        row = rows[0]
        db = self._ensure_db()
        matches = db.get_model_matches(int(row["id"]))
        lines = [
            f"Drawing: {row['filename']}",
            f"Classification: {row['classification']}",
            f"Score: {row['classification_score']}",
            f"Processing status: {row['processing_status']}",
            f"Manual override: {'Yes' if row.get('manual_override') else 'No'}",
            f"Manual notes: {row.get('manual_notes') or ''}",
            "",
            "Classification reason:",
            row.get("classification_reason", "") or "(none)",
            "",
            "Model matches:",
        ]
        for match in matches:
            lines.append(
                f"  - {match.get('model_name', '')} | text='{match.get('matched_text', '')}' "
                f"| type={match.get('match_type', '')} | location={match.get('match_location', '')} "
                f"| score={float(match.get('match_score', 0) or 0):.1f} | {match.get('evidence', '')}")
        if not matches:
            lines.append("  (none)")
        self._show_text_window(f"Classification Evidence - {row['filename']}", "\n".join(lines))

    def _change_classification(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        row = rows[0]
        db = self._ensure_db()
        drawing_id = int(row["id"])
        window = tk.Toplevel(self.root)
        window.title(f"Manual Review - {row['filename']}")
        window.geometry("480x380")
        window.transient(self.root)
        window.grab_set()
        frame = ttk.Frame(window)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        ttk.Label(frame, text=f"Automatic result: {row['classification']} (score {row['classification_score']})").pack(anchor="w")
        ttk.Label(frame, text="Classification:").pack(anchor="w", pady=(10, 0))
        class_var = tk.StringVar(value=row["classification"])
        ttk.Combobox(frame, textvariable=class_var, values=ALL_CLASSIFICATIONS,
                     state="readonly").pack(fill="x", pady=4)
        ttk.Label(frame, text="Manual notes:").pack(anchor="w", pady=(8, 0))
        notes = tk.Text(frame, height=8, width=50)
        notes.pack(fill="both", expand=True, pady=4)
        notes.insert("1.0", row.get("manual_notes") or "")

        def save() -> None:
            classification = class_var.get()
            note_text = notes.get("1.0", tk.END).strip()
            try:
                db.update_manual_classification(drawing_id, classification, note_text)
            except Exception as exc:
                messagebox.showerror("Save failed", str(exc), parent=window)
                return
            LOGGER.info("Manual classification saved: %s -> %s", row["filename"], classification)
            window.destroy()
            self._search_database(reset=False)

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=6)
        ttk.Button(buttons, text="Save", command=save).pack(side="right", padx=2)
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="right")

    def _add_notes(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        row = rows[0]
        notes = simpledialog.askstring(
            "Manual Notes", f"Notes for {row['filename']}:",
            initialvalue=row.get("manual_notes") or "", parent=self.root,
        )
        if notes is None:
            return
        db = self._ensure_db()
        db.update_notes(int(row["id"]), notes)
        LOGGER.info("Notes updated for %s", row["filename"])
        self._search_database(reset=False)

    def _reprocess_selected(self) -> None:
        if self.processing_active:
            messagebox.showinfo("Busy", "Stop the current processing run before reprocessing drawings.")
            return
        rows = self._selected_rows()
        if not rows:
            return
        self._sync_config_from_ui()
        try:
            self.config.ensure_directories()
        except OSError as exc:
            messagebox.showerror("Destination error", str(exc))
            return
        tasks: list[dict] = []
        for row in rows:
            try:
                tasks.append(task_for_row(row, self.config))
            except Exception as exc:
                LOGGER.warning("Skipping %s: %s", row.get("absolute_path"), exc)
        if not tasks:
            messagebox.showwarning("Reprocess", "None of the selected files are accessible.")
            return
        LOGGER.info("Reprocessing %d selected drawing(s)", len(tasks))
        self._launch_processing(tasks=tasks)

    def _copy_selected(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        self._sync_config_from_ui()
        db = self._ensure_db()
        ids = [int(row["id"]) for row in rows]
        archive_root = str(self.config.archive_root)

        def worker() -> None:
            try:
                copied = Exporter(db, self.config).copy_selected(ids)
                LOGGER.info("Copied %d selected drawing(s)", len(copied))
                self.queue.put(("info", "Copy complete",
                                f"Copied {len(copied)} of {len(ids)} drawing(s) to:\n{archive_root}"))
            except Exception as exc:
                self.queue.put(("error", "Copy failed", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _export_filtered(self) -> None:
        if self.processing_active or self.export_active:
            return
        self._sync_config_from_ui()
        try:
            self.config.ensure_directories()
        except OSError as exc:
            messagebox.showerror("Destination error", str(exc))
            return
        target = filedialog.asksaveasfilename(
            title="Save filtered Excel report", defaultextension=".xlsx",
            initialdir=str(self.config.archive_root),
            initialfile="Waco Master Drawing Index - Filtered.xlsx",
            filetypes=[("Excel workbook", "*.xlsx")],
        )
        if not target:
            return
        db = self._ensure_db()
        classification = self.var_filter_class.get()
        status = self.var_filter_status.get()
        filters = {
            "search": self.var_search.get().strip() or None,
            "classification": None if classification in ("", "All") else classification,
            "status": None if status in ("", "All") else status,
        }

        def worker() -> None:
            try:
                path = Exporter(db, self.config).generate_excel(path=target, filters=filters)
                LOGGER.info("Filtered Excel report written to %s", path)
                self.queue.put(("export_filtered_done", {
                    "excel": str(path), "copied_count": 0,
                    "summary": "Filtered export completed (drawings not copied).",
                }, None))
            except Exception as exc:
                self.queue.put(("export_filtered_done", None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _display_image_window(self, title: str, image: Image.Image) -> None:
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("980x720")
        photo = ImageTk.PhotoImage(image)
        self.preview_refs.append(photo)
        if len(self.preview_refs) > 8:
            self.preview_refs = self.preview_refs[-8:]

        def close() -> None:
            self.preview_refs = [ref for ref in self.preview_refs if ref is not photo]
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close)
        label = ttk.Label(window, image=photo)
        label.image = photo
        label.pack(fill="both", expand=True, padx=6, pady=6)
        ttk.Button(window, text="Close", command=close).pack(pady=6)

    def _show_text_window(self, title: str, content: str) -> None:
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("920x660")
        frame = ttk.Frame(window)
        frame.pack(fill="both", expand=True, padx=6, pady=6)
        text = scrolledtext.ScrolledText(frame, wrap="word", font=("Consolas", 10))
        text.pack(fill="both", expand=True)
        text.insert("1.0", content)
        text.configure(state="disabled")
        ttk.Button(frame, text="Close", command=window.destroy).pack(pady=4)


def run_gui(config: AppConfig) -> int:
    """Create the Tk root window and run the application main loop."""
    root = tk.Tk()
    WacoDrawingFinderApp(root, config)
    root.mainloop()
    return 0
