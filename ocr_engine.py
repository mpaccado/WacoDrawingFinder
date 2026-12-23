"""Local OCR engine and structured field extraction for Waco Drawing Finder."""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract

from classifier import extract_models_field, normalize_text
from config import AppConfig

LOGGER = logging.getLogger("waco.ocr")

# Page segmentation modes used by the different OCR modes.
PSM_MODES = {
    "standard": 6,
    "sparse": 11,
    "line": 7,
    "word": 8,
    "title_block": 6,
    "model": 11,
    "raw_line": 13,
}

INSTALL_HINT = (
    "Tesseract OCR was not found. Install it from "
    "https://github.com/UB-Mannheim/tesseract/wiki (Windows installer), "
    "then either add it to PATH or select tesseract.exe in the application."
)

LABEL_PATTERNS = {
    "drawing_number": r"(?:DRAWING|DWG)\.?\s*(?:NO\.?|NUMBER|#)",
    "part_number": r"PART\s*(?:NO\.?|NUMBER|#)",
    "part_description": r"(?:NAME|DESCRIPTION|TITLE)(?:\s+OF\s+(?:PART|DRAWING))?",
    "material": r"MATERIAL",
    "finish": r"FINISH",
    "drawing_date": r"DATE",
    "revision": r"REV(?:ISION)?\.?",
}
STOP_WORDS = (
    r"MODELS?|DRAWING|DWG|PART\s+NO|NAME|DESCRIPTION|TITLE|MATERIAL|FINISH|"
    r"DATE|REV(?:ISION)?|SCALE|SHEET|APPROVED|CHECKED|BY"
)
DATE_REGEX = re.compile(
    r"\b(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|"
    r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\.?\s+\d{1,2},?\s+\d{2,4})\b"
)


@dataclass
class OCRResult:
    """Result of one OCR call (or native PDF text extraction)."""

    raw_text: str = ""
    words: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    page_number: int = 1
    rotation: int = 0
    preprocessing_method: str = "none"
    region_name: str = "full_page"
    region_coordinates: tuple[int, int, int, int] | None = None
    duration_seconds: float = 0.0
    ocr_mode: str = "standard"
    psm: int = 6
    source: str = "ocr"          # "ocr" or "pdf_native"
    success: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["region_coordinates"] = (
            list(self.region_coordinates) if self.region_coordinates else None
        )
        return data


def _windows_candidates() -> list[Path]:
    roots = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("LOCALAPPDATA", ""),
        r"C:\\",
    ]
    relatives = [
        Path("Tesseract-OCR") / "tesseract.exe",
        Path("Programs") / "Tesseract-OCR" / "tesseract.exe",
        Path("Tesseract-OCR") / "bin" / "tesseract.exe",
    ]
    found: list[Path] = []
    for root in roots:
        if not root:
            continue
        for rel in relatives:
            found.append(Path(root) / rel)
    return found


def tesseract_candidates(configured_path: str = "") -> list[str]:
    """Return candidate Tesseract executable paths in search order."""
    candidates: list[str] = []
    if configured_path:
        configured = Path(configured_path).expanduser()
        if configured.is_file():
            return [str(configured)]
    which = shutil.which("tesseract")
    if which:
        candidates.append(which)
    if sys.platform == "win32":
        for path in _windows_candidates():
            if path.is_file():
                candidates.append(str(path))
    for extra in ("/usr/bin/tesseract", "/usr/local/bin/tesseract",
                  "/opt/homebrew/bin/tesseract"):
        if Path(extra).is_file():
            candidates.append(extra)
    return candidates


def find_tesseract(configured_path: str = "") -> str:
    """Locate tesseract.exe: configured path, PATH, standard install dirs."""
    candidates = tesseract_candidates(configured_path)
    return candidates[0] if candidates else ""


def validate_tesseract(configured_path: str = "") -> tuple[bool, str]:
    """Verify Tesseract availability and version. Returns (ok, message)."""
    executable = find_tesseract(configured_path)
    if not executable:
        return False, INSTALL_HINT
    try:
        completed = subprocess.run(
            [executable, "--version"], capture_output=True, text=True, timeout=10
        )
        output = (completed.stdout or completed.stderr or "").strip()
        first_line = output.splitlines()[0] if output else "unknown version"
        if completed.returncode != 0:
            return False, f"Tesseract failed to run: {output or completed.returncode}"
        return True, f"{first_line} ({executable})"
    except Exception as exc:
        return False, f"Tesseract could not be executed: {exc}"


class OCREngine:
    """Thin wrapper around pytesseract with modes, timeouts and parsing."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.default_language = config.ocr_language or "eng"
        self.tesseract_path = ""
        self.version = ""
        self.last_error = ""
        self.configure(resolve=False)

    def configure(self, resolve: bool = True) -> bool:
        """Resolve Tesseract and configure pytesseract. Returns success."""
        executable = find_tesseract(self.config.tesseract_path)
        if not executable:
            self.tesseract_path = ""
            self.version = ""
            self.last_error = INSTALL_HINT
            return False
        self.tesseract_path = executable
        pytesseract.pytesseract.tesseract_cmd = executable
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        if resolve:
            try:
                self.version = str(pytesseract.get_tesseract_version())
                self.last_error = ""
                return True
            except Exception as exc:
                self.version = ""
                self.last_error = f"Tesseract version check failed: {exc}"
                return False
        return True

    def check(self) -> tuple[bool, str]:
        ok, message = validate_tesseract(self.config.tesseract_path)
        if ok:
            executable = find_tesseract(self.config.tesseract_path)
            self.tesseract_path = executable
            self.version = message.split(" (")[0]
            pytesseract.pytesseract.tesseract_cmd = executable
            self.last_error = ""
        else:
            self.last_error = message
        return ok, message

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------
    def recognize(self, image: np.ndarray, mode: str = "standard",
                  language: str | None = None, timeout: float | None = None,
                  preprocessing: str = "unknown",
                  region_name: str = "full_page",
                  region_coordinates: tuple[int, int, int, int] | None = None,
                  page_number: int = 1, rotation: int = 0) -> OCRResult:
        """Run OCR on an image, returning text, word boxes and confidence."""
        start = time.perf_counter()
        psm = PSM_MODES.get(mode, PSM_MODES["standard"])
        result = OCRResult(page_number=page_number, rotation=rotation,
                           preprocessing_method=preprocessing,
                           region_name=region_name,
                           region_coordinates=region_coordinates,
                           ocr_mode=mode, psm=psm)
        if not self.tesseract_path:
            self.configure(resolve=False)
        if not self.tesseract_path:
            result.success = False
            result.error = INSTALL_HINT
            result.duration_seconds = time.perf_counter() - start
            return result
        if not isinstance(image, np.ndarray) or image.size == 0:
            result.success = False
            result.error = "Empty image supplied to OCR"
            result.duration_seconds = time.perf_counter() - start
            return result
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        lang = language or self.default_language
        # Higher quality adds DPI metadata hint and preserves word spacing.
        dpi = {"fast": 150, "balanced": 200, "thorough": 300}.get(
            str(self.config.ocr_quality).lower(), 200)
        tess_config = (
            f"--psm {psm} -l {lang} -c preserve_interword_spaces=1 "
            f"--dpi {dpi}"
        )
        effective_timeout = timeout if timeout is not None else self.config.ocr_timeout
        effective_timeout = float(effective_timeout) if effective_timeout and effective_timeout > 0 else 0
        try:
            data = pytesseract.image_to_data(
                image, lang=lang, config=tess_config,
                output_type=pytesseract.Output.DICT,
                timeout=effective_timeout,
            )
        except RuntimeError as exc:
            message = str(exc)
            if "timeout" in message.lower():
                message = f"OCR timeout after {effective_timeout:.0f}s"
            result.success = False
            result.error = message
            result.duration_seconds = time.perf_counter() - start
            return result
        except pytesseract.TesseractError as exc:
            result.success = False
            result.error = f"Tesseract error: {exc}"
            result.duration_seconds = time.perf_counter() - start
            return result
        except Exception as exc:
            result.success = False
            result.error = f"OCR failed: {exc}"
            result.duration_seconds = time.perf_counter() - start
            return result

        words: list[dict[str, Any]] = []
        lines: dict[tuple[int, int, int], list[str]] = {}
        for index, raw_word in enumerate(data.get("text", [])):
            word = str(raw_word or "").strip()
            if not word:
                continue
            try:
                conf = float(data["conf"][index])
            except (KeyError, TypeError, ValueError):
                conf = -1.0
            if conf < 0:
                continue
            box = {
                "text": word,
                "left": int(data["left"][index]),
                "top": int(data["top"][index]),
                "width": int(data["width"][index]),
                "height": int(data["height"][index]),
                "conf": conf,
            }
            words.append(box)
            key = (
                int(data.get("block_num", [0] * len(data.get("text", [])))[index]),
                int(data.get("par_num", [0] * len(data.get("text", [])))[index]),
                int(data.get("line_num", [0] * len(data.get("text", [])))[index]),
            )
            lines.setdefault(key, []).append(word)

        raw_text = "\n".join(" ".join(lines[key]) for key in sorted(lines))
        confidences = [w["conf"] for w in words if w["text"]]
        result.word_count = len(words)  # type: ignore[attr-defined]
        result.words = words
        result.raw_text = raw_text
        result.confidence = float(sum(confidences) / len(confidences)) if confidences else 0.0
        result.duration_seconds = time.perf_counter() - start
        return result

    def recognize_pdf_text(self, text: str, page_number: int = 1) -> OCRResult:
        """Wrap embedded PDF text as an OCR result with its own source label."""
        clean = (text or "").strip()
        return OCRResult(
            raw_text=clean, confidence=100.0 if clean else 0.0,
            page_number=page_number, preprocessing_method="none",
            region_name="native_pdf", ocr_mode="pdf_native", psm=0,
            source="pdf_native", success=bool(clean),
            error=None if clean else "No embedded PDF text",
        )

    # ------------------------------------------------------------------
    # Structured field extraction
    # ------------------------------------------------------------------
    @staticmethod
    def _labeled_value(lines: list[str], label: str) -> str:
        pattern = re.compile(r"\b" + label + r"\b", re.IGNORECASE)
        stop = re.compile(r"(?:^|\s)(?:" + STOP_WORDS + r")\b", re.IGNORECASE)
        for index, raw_line in enumerate(lines):
            match = pattern.search(raw_line)
            if not match:
                continue
            remainder = raw_line[match.end():]
            remainder = re.sub(r"^[\s:#.\-]+", "", remainder)
            cut = stop.search(remainder)
            if cut and cut.start() > 0:
                remainder = remainder[:cut.start()]
            value = remainder.strip(" :;,-#.")
            if not value and index + 1 < len(lines):
                next_line = lines[index + 1].strip()
                if next_line and not stop.match(" " + next_line):
                    value = next_line.strip(" :;,-#.")
            if value:
                return value[:80]
        return ""

    def extract_fields(self, text: str | None, filename: str = "") -> dict[str, Any]:
        """Extract structured engineering fields from OCR or PDF text."""
        source = text or ""
        lines = [line.strip() for line in source.splitlines() if line.strip()]
        fields: dict[str, Any] = {
            "drawing_number": "",
            "part_number": "",
            "part_description": "",
            "aircraft_models": "",
            "material": "",
            "finish": "",
            "drawing_date": "",
            "revision": "",
            "assembly_references": "",
            "related_drawings": "",
            "models_field": "",
        }
        if not source.strip():
            return fields

        for key in ("drawing_number", "part_number", "part_description",
                    "material", "finish", "drawing_date", "revision"):
            value = self._labeled_value(lines, LABEL_PATTERNS[key])
            if value:
                fields[key] = value

        if not fields["drawing_number"]:
            match = re.search(
                r"\b(?:DRAWING|DWG)\.?\s*(?:NO\.?|NUMBER|#)?\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-/.]{2,})",
                source.upper())
            if match:
                fields["drawing_number"] = match.group(1).strip(".-")
        if not fields["drawing_date"]:
            match = DATE_REGEX.search(source.upper())
            if match:
                fields["drawing_date"] = match.group(0).strip()
        if not fields["revision"]:
            match = re.search(r"\bREV(?:ISION)?\.?\s*[:#\-]?\s*([A-Z0-9]{1,3})\b", source.upper())
            if match:
                fields["revision"] = match.group(1)
        if not fields["part_description"]:
            match = re.search(
                r"\b(?:NAME|TITLE)\s*[:#\-]?\s*([A-Z0-9][^\n|]{2,60})", source.upper())
            if match:
                fields["part_description"] = match.group(1).strip(" :;,-#.")

        models_field, _label_present = extract_models_field(source)
        fields["models_field"] = models_field
        detected_models: list[str] = []
        if models_field:
            detected_models.append(models_field)
        else:
            normalized = normalize_text(source)
            for model in self.config.known_models:
                norm = normalize_text(model)
                if not norm:
                    continue
                body = r"\s*".join(re.escape(part) for part in norm.split(" "))
                if re.search(r"(?<![A-Z0-9])" + body + r"(?![A-Z0-9])", normalized):
                    upper = str(model).upper()
                    if upper not in detected_models:
                        detected_models.append(upper)
        fields["aircraft_models"] = ", ".join(detected_models)

        match = re.search(
            r"\bASS(?:EMBLY|Y)\.?\s*(?:NO\.?|DRAWING)?\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
            source.upper())
        if match:
            fields["assembly_references"] = match.group(1)
        related = re.findall(
            r"\b(?:SEE|REF(?:ERENCE)?)\s*(?:DWG\.?|DRAWING)\s*(?:NO\.?)?\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
            source.upper())
        if related:
            fields["related_drawings"] = ", ".join(dict.fromkeys(related))
        return fields
