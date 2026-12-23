"""Configuration management for Waco Drawing Finder.

All tunable application settings live in :class:`AppConfig`.  Settings are
persisted to a JSON file next to the project so the project directory can be
copied to another computer without editing hardcoded paths.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

APP_NAME = "Waco Drawing Finder"
APP_VERSION = "1.0.0"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = APP_DIR / "output"
DEFAULT_LOG_DIR = APP_DIR / "logs"
SETTINGS_FILE = APP_DIR / "waco_settings.json"
ARCHIVE_FOLDER_NAME = "Waco Aircraft Archive"
SUPPORTED_EXTENSIONS = (".tif", ".tiff", ".pdf")

DEFAULT_TARGET_MODELS = ["YMF"]
DEFAULT_KEYWORDS = ["YMF", "YMF-5", "YMF5", "YMF 5", "WACO YMF", "WACO YMF-5"]
KNOWN_WACO_MODELS = [
    "UMF", "YKC", "CJC", "UPF-7", "YKS", "UKC", "ZKS", "YMF", "UPF", "UBF",
    "YQC", "YPF", "YMF-5", "UMF-5", "YKC-S", "YKS-6", "YKC-7", "ZKC", "SRE",
    "ARE", "DQC", "UIC", "YOC", "YOR", "YMF-3", "YMF-4", "YMF-6", "YMF-7",
    "UMF-3", "UPF-5", "UKC-S", "YKS-7",
]
TITLE_BLOCK_LABELS = [
    "MODEL", "MODELS", "NAME", "PART NO", "PART NUMBER", "DRAWING NO",
    "DWG NO", "DRAWING", "MATERIAL", "FINISH", "DATE", "REVISION", "REV",
    "ASSEMBLY", "ASSY", "USED ON", "SCALE", "SHEET", "TITLE", "WACO",
]


@dataclass
class TitleBlockRegion:
    """A percentage-based crop region used when searching for title blocks."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    weight: float = 1.0


DEFAULT_TITLE_BLOCK_REGIONS = [
    TitleBlockRegion("lower_right", 0.60, 0.60, 1.00, 1.00, 1.00),
    TitleBlockRegion("lower_left", 0.00, 0.60, 0.40, 1.00, 0.85),
    TitleBlockRegion("upper_right", 0.60, 0.00, 1.00, 0.40, 0.80),
    TitleBlockRegion("upper_left", 0.00, 0.00, 0.40, 0.40, 0.75),
    TitleBlockRegion("lower_band", 0.00, 0.72, 1.00, 1.00, 0.80),
    TitleBlockRegion("right_band", 0.70, 0.00, 1.00, 1.00, 0.80),
    TitleBlockRegion("full_page", 0.00, 0.00, 1.00, 1.00, 0.35),
]


def _region_copy(regions: list[TitleBlockRegion]) -> list[TitleBlockRegion]:
    return [TitleBlockRegion(r.name, r.x0, r.y0, r.x1, r.y1, r.weight) for r in regions]


@dataclass
class AppConfig:
    """All user-adjustable settings for the application."""

    app_name: str = APP_NAME
    app_version: str = APP_VERSION
    preset: str = "laptop"

    # Sources and destination
    source_directories: list[str] = field(default_factory=list)
    include_subdirectories: bool = True
    destination_directory: str = str(DEFAULT_OUTPUT_DIR)
    archive_folder_name: str = ARCHIVE_FOLDER_NAME

    # OCR / Tesseract
    tesseract_path: str = ""
    ocr_language: str = "eng"
    ocr_quality: str = "fast"  # fast | balanced | thorough
    ocr_timeout: int = 90
    pdf_dpi: int = 150
    max_image_dimension: int = 3200
    max_pages_per_document: int = 0  # 0 means process every page

    # Image preprocessing
    enable_title_block_detection: bool = True
    enable_advanced_preprocessing: bool = False
    enable_full_page_fallback: bool = False
    enable_debug_images: bool = False
    enhance_contrast: bool = True
    use_clahe: bool = True
    deskew: bool = True
    denoise: bool = True
    auto_invert: bool = True
    remove_border: bool = False
    title_block_regions: list[TitleBlockRegion] = field(
        default_factory=lambda: _region_copy(DEFAULT_TITLE_BLOCK_REGIONS)
    )

    # Performance
    worker_count: int = 1

    # Database
    db_filename: str = "waco_drawings.db"

    # Logging
    log_dir: str = str(DEFAULT_LOG_DIR)
    log_level: str = "INFO"
    log_max_bytes: int = 2_000_000
    log_backup_count: int = 5

    # Classification
    target_model: str = "YMF"
    target_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_KEYWORDS))
    known_models: list[str] = field(default_factory=lambda: list(KNOWN_WACO_MODELS))
    exact_matching: bool = True
    approximate_matching: bool = True
    fuzzy_threshold: int = 82
    shared_part_detection: bool = True
    confirmed_threshold: int = 90
    possible_threshold: int = 60

    # Processing behaviour
    skip_processed: bool = True
    reprocess_failed: bool = True
    reprocess_low_confidence: bool = False

    # Export behaviour
    copy_confirmed: bool = True
    copy_possible: bool = True
    copy_shared: bool = False
    copy_other: bool = False
    copy_unidentified: bool = False
    copy_errors: bool = False

    ocr_version: str = ""
    processing_version: str = "1.0.0"

    # ------------------------------------------------------------------
    # Derived paths
    # ------------------------------------------------------------------
    @property
    def output_directory(self) -> Path:
        return Path(self.destination_directory)

    @property
    def archive_root(self) -> Path:
        return self.output_directory / self.archive_folder_name

    @property
    def db_path(self) -> Path:
        return self.archive_root / self.db_filename

    @property
    def debug_images_dir(self) -> Path:
        return self.archive_root / "07 - OCR Debug Images"

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------
    def apply_preset(self, name: str) -> None:
        """Apply one of the built-in processing presets."""
        key = name.strip().lower()
        if key == "laptop":
            self.preset = "laptop"
            self.worker_count = 1
            self.pdf_dpi = 150
            self.max_image_dimension = 3200
            self.ocr_timeout = 90
            self.ocr_quality = "fast"
            self.enable_advanced_preprocessing = False
            self.enable_full_page_fallback = False
            self.enable_debug_images = False
        elif key == "balanced":
            self.preset = "balanced"
            self.worker_count = 2
            self.pdf_dpi = 200
            self.max_image_dimension = 4000
            self.ocr_timeout = 60
            self.ocr_quality = "balanced"
            self.enable_advanced_preprocessing = True
            self.enable_full_page_fallback = True
            self.enable_debug_images = False
        elif key == "desktop":
            self.preset = "desktop"
            self.worker_count = max(2, min(8, os.cpu_count() or 4))
            self.pdf_dpi = 300
            self.max_image_dimension = 6000
            self.ocr_timeout = 60
            self.ocr_quality = "thorough"
            self.enable_advanced_preprocessing = True
            self.enable_full_page_fallback = True
            self.enable_debug_images = False
        elif key == "custom":
            self.preset = "custom"
        else:
            raise ValueError(f"Unknown preset: {name}")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        valid = {f.name for f in fields(cls)}
        clean: dict[str, Any] = {}
        for key, value in (data or {}).items():
            if key not in valid:
                continue
            if key == "title_block_regions" and isinstance(value, list):
                regions: list[TitleBlockRegion] = []
                for item in value:
                    if isinstance(item, TitleBlockRegion):
                        regions.append(item)
                    elif isinstance(item, dict):
                        regions.append(TitleBlockRegion(**item))
                clean[key] = regions
            else:
                clean[key] = value
        return cls(**clean)

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else SETTINGS_FILE
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        source = Path(path) if path else SETTINGS_FILE
        if source.is_file():
            try:
                return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError):
                logging.getLogger("waco").warning(
                    "Could not read settings file %s; using defaults", source
                )
        return cls()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def ensure_directories(self) -> None:
        """Create the output and logging directories if needed."""
        self.archive_root.mkdir(parents=True, exist_ok=True)
        self.debug_images_dir.mkdir(parents=True, exist_ok=True)
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        for folder in (
            "01 - Confirmed YMF Drawings",
            "02 - Possible YMF Drawings",
            "03 - Shared and Standard Parts",
            "04 - Other Aircraft Models",
            "05 - Unidentified Drawings",
            "06 - Processing Errors",
        ):
            (self.archive_root / folder).mkdir(parents=True, exist_ok=True)

    def keywords(self) -> list[str]:
        """Return cleaned, de-duplicated target keywords."""
        seen: list[str] = []
        for keyword in self.target_keywords:
            text = str(keyword).strip().upper()
            if text and text not in seen:
                seen.append(text)
        if not seen:
            base = (self.target_model or "YMF").strip().upper()
            seen.append(base)
        return seen

    def workflow_config(self) -> "AppConfig":
        """Return a copy suitable for pickling to worker processes."""
        return copy.deepcopy(self)


def configure_logging(config: AppConfig, console: bool = True) -> logging.Logger:
    """Configure rotating file logs and optional console output."""
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("waco")
    logger.setLevel(getattr(logging, str(config.log_level).upper(), logging.INFO))
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    main_handler = RotatingFileHandler(
        log_dir / "waco_drawing_finder.log",
        maxBytes=int(config.log_max_bytes),
        backupCount=int(config.log_backup_count),
        encoding="utf-8",
    )
    main_handler.setLevel(logging.DEBUG)
    main_handler.setFormatter(formatter)
    logger.addHandler(main_handler)

    error_handler = RotatingFileHandler(
        log_dir / "processing_errors.log",
        maxBytes=int(config.log_max_bytes),
        backupCount=int(config.log_backup_count),
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    logger.addHandler(error_handler)

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, str(config.log_level).upper(), logging.INFO))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    return logger
