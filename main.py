"""Waco Drawing Finder - application entry point.

Keep business logic in the supporting modules; this file only handles startup,
dependency checks, logging, database/Tesseract checks, and launching the GUI.
"""
from __future__ import annotations

import argparse
import importlib.util
import logging
import multiprocessing
import sys
from pathlib import Path

REQUIRED_MODULES = {
    "PIL": "pillow",
    "cv2": "opencv-python",
    "pytesseract": "pytesseract",
    "pymupdf": "pymupdf",
    "numpy": "numpy",
    "openpyxl": "openpyxl",
    "rapidfuzz": "rapidfuzz",
    "tkinter": "tkinter (bundled with Python)",
}


def check_dependencies() -> list[str]:
    """Return human-readable descriptions of missing Python dependencies."""
    missing: list[str] = []
    for module, package in REQUIRED_MODULES.items():
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            missing.append(f"{module} (install package '{package}')")
    return missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Waco Drawing Finder")
    parser.add_argument("--settings", help="Path to a settings JSON file")
    parser.add_argument("--headless", action="store_true",
                        help="Run without the graphical interface")
    parser.add_argument("--source", action="append", default=[],
                        help="Source directory (may be repeated)")
    parser.add_argument("--output", help="Destination/output directory")
    parser.add_argument("--preset", choices=["laptop", "balanced", "desktop", "custom"],
                        help="Processing preset to apply")
    parser.add_argument("--workers", type=int, help="Number of parallel workers")
    parser.add_argument("--limit", type=int, help="Process only the first N files")
    parser.add_argument("--export", action="store_true",
                        help="Copy drawings and export Excel after a headless run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    missing = check_dependencies()
    if missing:
        print("Waco Drawing Finder cannot start - missing Python dependencies:")
        for item in missing:
            print("  -", item)
        print("Run: python -m pip install -r requirements.txt")
        return 1

    from config import AppConfig, configure_logging

    config = AppConfig.load(args.settings)
    if args.source:
        config.source_directories = [str(Path(item).expanduser().resolve()) for item in args.source]
    if args.output:
        config.destination_directory = str(Path(args.output).expanduser().resolve())
    if args.preset:
        config.apply_preset(args.preset)
    if args.workers:
        config.worker_count = max(1, int(args.workers))
    config.ensure_directories()
    logger = configure_logging(config, console=not args.headless)
    try:
        config.save(args.settings)
    except OSError as exc:
        logger.warning("Could not save settings: %s", exc)

    if args.headless:
        from ocr_engine import validate_tesseract
        from processor import run_headless

        ok, message = validate_tesseract(config.tesseract_path)
        if ok:
            logger.info("Tesseract: %s", message)
            config.ocr_version = message.split(" (")[0]
        else:
            logger.error("Tesseract is not available: %s", message)
            print("WARNING:", message)
        if not config.source_directories:
            print("No source directories configured. Use --source DIR.")
            return 2
        return run_headless(config, limit=args.limit, auto_export=args.export)

    try:
        from gui import run_gui

        return run_gui(config)
    except Exception:
        logger.exception("Fatal error in graphical interface")
        raise


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
