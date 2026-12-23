"""Image and PDF loading, preprocessing, and title block detection."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from config import AppConfig

LOGGER = logging.getLogger("waco.image")
cv2.setNumThreads(1)


class DocumentError(Exception):
    """Raised when a drawing document cannot be opened or read."""


@dataclass
class PageImage:
    """A single page or frame of a drawing document."""

    page_number: int
    image: np.ndarray | None
    width: int
    height: int
    rotation: int = 0
    source_kind: str = "tiff"
    native_text: str = ""


# ---------------------------------------------------------------------------
# Document reading (lazy, one page at a time)
# ---------------------------------------------------------------------------
class DocumentReader:
    """Open a TIFF or PDF drawing and render individual pages lazily."""

    def __init__(self, path: str | Path, pdf_dpi: int = 200, max_pages: int = 0) -> None:
        self.path = Path(path)
        self.pdf_dpi = max(72, int(pdf_dpi))
        self.max_pages = max(0, int(max_pages or 0))
        self._pil_image = None
        self._pdf = None
        self.kind = ""
        self.page_count = 0
        self._open()

    def _open(self) -> None:
        if not self.path.is_file():
            raise DocumentError(f"File not found: {self.path}")
        ext = self.path.suffix.lower()
        if ext in (".tif", ".tiff"):
            try:
                from PIL import Image

                img = Image.open(self.path)
                self._pil_image = img
                try:
                    self.page_count = int(getattr(img, "n_frames", 1))
                except Exception:
                    self.page_count = 1
                self.page_count = max(1, self.page_count)
                self.kind = "tiff"
            except Exception as exc:
                raise DocumentError(f"Cannot open TIFF image: {exc}") from exc
        elif ext == ".pdf":
            try:
                import pymupdf

                doc = pymupdf.open(str(self.path))
                if doc.needs_pass:
                    doc.close()
                    raise DocumentError("PDF is password protected")
                if doc.page_count <= 0:
                    doc.close()
                    raise DocumentError("PDF contains no pages")
                self._pdf = doc
                self.page_count = int(doc.page_count)
                self.kind = "pdf"
            except DocumentError:
                raise
            except Exception as exc:
                raise DocumentError(f"Cannot open PDF: {exc}") from exc
        else:
            raise DocumentError(f"Unsupported file extension: {ext}")
        if self.max_pages > 0:
            self.page_count = min(self.page_count, self.max_pages)

    def native_text(self, page_number: int) -> str:
        """Return embedded PDF text for a page, or an empty string."""
        self._check_page(page_number)
        if self.kind != "pdf" or self._pdf is None:
            return ""
        try:
            return self._pdf[page_number - 1].get_text("text") or ""
        except Exception as exc:
            LOGGER.warning("Native PDF text extraction failed on %s p%d: %s",
                           self.path.name, page_number, exc)
            return ""

    def page_size(self, page_number: int, rotation: int = 0) -> tuple[int, int]:
        """Return (width, height) in pixels without rendering the page."""
        self._check_page(page_number)
        if self.kind == "pdf" and self._pdf is not None:
            rect = self._pdf[page_number - 1].rect
            scale = self.pdf_dpi / 72.0
            width, height = int(rect.width * scale), int(rect.height * scale)
        else:
            width, height = self._pil_image.size
        if rotation in (90, 270):
            return height, width
        return width, height

    def render_page(self, page_number: int, rotation: int = 0) -> np.ndarray:
        """Render one page as a NumPy array, applying clockwise rotation."""
        self._check_page(page_number)
        try:
            if self.kind == "pdf" and self._pdf is not None:
                import pymupdf

                pix = self._pdf[page_number - 1].get_pixmap(
                    dpi=self.pdf_dpi, colorspace=pymupdf.csGRAY, alpha=False
                )
                array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.stride
                )[:, : pix.width].copy()
            else:
                from PIL import Image

                self._pil_image.seek(page_number - 1)
                frame = self._pil_image.copy()
                if frame.mode in ("1", "L", "I", "I;16", "F"):
                    frame = frame.convert("L")
                else:
                    frame = frame.convert("RGB")
                array = np.array(frame)
        except Exception as exc:
            raise DocumentError(
                f"Failed to render page {page_number} of {self.path.name}: {exc}"
            ) from exc
        return rotate_image(array, rotation) if rotation else array

    def iter_pages(self, render_pdf_with_text: bool = False) -> Iterator[PageImage]:
        """Yield pages one at a time. PDFs with native text need no rendering."""
        for page_number in range(1, self.page_count + 1):
            native = self.native_text(page_number)
            width, height = self.page_size(page_number)
            if self.kind == "pdf" and native.strip() and not render_pdf_with_text:
                yield PageImage(page_number, None, width, height,
                                source_kind="pdf", native_text=native)
                continue
            image = self.render_page(page_number)
            yield PageImage(
                page_number, image, int(image.shape[1]), int(image.shape[0]),
                source_kind="pdf_render" if self.kind == "pdf" else "tiff",
                native_text=native,
            )

    def _check_page(self, page_number: int) -> None:
        if page_number < 1 or page_number > self.page_count:
            raise DocumentError(
                f"Page {page_number} out of range (1-{self.page_count}) for {self.path.name}"
            )

    def close(self) -> None:
        try:
            if self._pil_image is not None:
                self._pil_image.close()
        except Exception:
            pass
        try:
            if self._pdf is not None:
                self._pdf.close()
        except Exception:
            pass
        self._pil_image = None
        self._pdf = None

    def __enter__(self) -> "DocumentReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Preprocessing operations (all return new arrays; originals are untouched)
# ---------------------------------------------------------------------------
def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image array to 8-bit grayscale."""
    if image is None:
        raise ValueError("image is None")
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def is_dark_background(gray: np.ndarray, threshold: int = 110, ratio: float = 0.55) -> bool:
    """Heuristically detect white-on-dark drawings that should be inverted."""
    sample = gray[::4, ::4]
    if sample.size == 0:
        return False
    return float(np.mean(sample < threshold)) > ratio


def invert_image(gray: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(gray)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Gentle percentile contrast stretch preserving thin lettering."""
    if gray.size == 0:
        return gray
    low, high = np.percentile(gray, (1.0, 99.0))
    if high - low < 10:
        return gray
    stretched = (gray.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(gray)


def apply_otsu(gray: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def apply_adaptive_threshold(gray: np.ndarray, block_size: int = 31, c: int = 15) -> np.ndarray:
    min_dim = min(gray.shape[:2]) if gray.ndim >= 2 else 0
    size = max(3, min(block_size, min_dim - 1 if min_dim > 3 else 3))
    if size % 2 == 0:
        size -= 1
    if size < 3:
        return gray
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, size, c)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Light median denoising that leaves thin lines intact."""
    return cv2.medianBlur(gray, 3)


def _projection_score(binary: np.ndarray, angle: float) -> float:
    height, width = binary.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(binary, matrix, (width, height),
                             flags=cv2.INTER_NEAREST, borderValue=0)
    projection = rotated.sum(axis=1, dtype=np.float64)
    return float(np.var(projection))


def deskew_image(gray: np.ndarray, max_angle: float = 8.0) -> tuple[np.ndarray, float]:
    """Estimate and correct small skew angles using projection profiles."""
    height, width = gray.shape[:2]
    if min(height, width) < 40:
        return gray, 0.0
    scale = min(1.0, 600.0 / max(height, width))
    small = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if cv2.countNonZero(binary) < 50:
        return gray, 0.0
    best_angle, best_score = 0.0, _projection_score(binary, 0.0)
    steps = int(max_angle / 1.0)
    for step in range(-steps, steps + 1):
        angle = float(step)
        if angle == 0.0:
            continue
        score = _projection_score(binary, angle)
        if score > best_score:
            best_angle, best_score = angle, score
    coarse = best_angle
    for step in range(-4, 5):
        angle = coarse + step * 0.25
        if abs(angle) > max_angle or abs(angle - coarse) < 1e-9:
            continue
        score = _projection_score(binary, angle)
        if score > best_score:
            best_angle, best_score = angle, score
    if abs(best_angle) < 0.3:
        return gray, 0.0
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), best_angle, 1.0)
    rotated = cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return rotated, float(best_angle)


def rotate_image(image: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate by 0, 90, 180 or 270 degrees clockwise (exact multiples only)."""
    k = int(round(degrees / 90.0)) % 4
    if k == 0:
        return image
    if k == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def resize_controlled(image: np.ndarray, max_dimension: int) -> np.ndarray:
    """Downscale only; never upscale beyond the original resolution."""
    if max_dimension <= 0:
        return image
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_dimension:
        return image
    scale = max_dimension / float(longest)
    return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))),
                      interpolation=cv2.INTER_AREA)


def prepare_ocr_image(image: np.ndarray, max_dimension: int = 4000,
                      min_height: int = 1000, max_upscale: float = 3.0) -> np.ndarray:
    """Size an image or crop for OCR: shrink huge images, upscale tiny crops."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if max_dimension > 0 and longest > max_dimension:
        return resize_controlled(image, max_dimension)
    if height > 0 and height < min_height:
        scale = min(min_height / float(height), max_upscale)
        if max_dimension > 0:
            scale = min(scale, max_dimension / float(max(width, height)))
        if scale > 1.0:
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            interpolation = cv2.INTER_CUBIC
            return cv2.resize(image, new_size, interpolation=interpolation)
    return image


def morphological_clean(binary: np.ndarray, kernel_size: int = 2) -> np.ndarray:
    """Remove isolated specks without eroding thin engineering lines."""
    size = max(1, int(kernel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def trim_dark_border(gray: np.ndarray, max_fraction: float = 0.05, dark_level: int = 35) -> np.ndarray:
    """Trim uniformly dark scanner borders, limited to max_fraction per side."""
    height, width = gray.shape[:2]
    max_rows = max(1, int(height * max_fraction))
    max_cols = max(1, int(width * max_fraction))
    top = 0
    while top < max_rows and float(np.mean(gray[top, :])) < dark_level:
        top += 1
    bottom = height
    while height - bottom < max_rows and bottom > top + 10 and float(np.mean(gray[bottom - 1, :])) < dark_level:
        bottom -= 1
    left = 0
    while left < max_cols and float(np.mean(gray[top:bottom, left])) < dark_level:
        left += 1
    right = width
    while width - right < max_cols and right > left + 10 and float(np.mean(gray[top:bottom, right - 1])) < dark_level:
        right -= 1
    if (top, bottom, left, right) == (0, height, 0, width):
        return gray
    return gray[top:bottom, left:right]


def estimate_orientation(gray: np.ndarray) -> int:
    """Estimate whether text lines run horizontally (0) or vertically (90)."""
    height, width = gray.shape[:2]
    if min(height, width) < 60:
        return 0
    scale = min(1.0, 600.0 / max(height, width))
    small = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_var = float(np.var(binary.sum(axis=1, dtype=np.float64)))
    col_var = float(np.var(binary.sum(axis=0, dtype=np.float64)))
    if col_var > row_var * 1.15:
        return 90
    return 0


def preprocess_for_ocr(image: np.ndarray, method: str = "standard",
                       auto_invert: bool = True, use_clahe: bool = True) -> np.ndarray:
    """Apply a named preprocessing chain optimised for OCR.

    Methods: ``none``, ``minimal``, ``standard``, ``enhanced``, ``binary``, ``adaptive``.
    Output is always dark text on a light background.
    """
    gray = to_grayscale(image)
    if method == "none":
        return gray
    if auto_invert and is_dark_background(gray):
        gray = invert_image(gray)
    if method == "minimal":
        return gray
    if method in ("standard", "binary", "adaptive"):
        gray = denoise(gray)
        gray = apply_clahe(gray) if use_clahe else enhance_contrast(gray)
        if method == "binary":
            return apply_otsu(gray)
        if method == "adaptive":
            return apply_adaptive_threshold(gray)
        return gray
    if method == "enhanced":
        gray = apply_clahe(gray) if use_clahe else enhance_contrast(gray)
        gray = denoise(gray)
        skewed, angle = deskew_image(gray)
        if abs(angle) >= 0.3:
            gray = skewed
        return gray
    LOGGER.warning("Unknown preprocessing method '%s'; using standard", method)
    return preprocess_for_ocr(image, "standard", auto_invert, use_clahe)


# ---------------------------------------------------------------------------
# Title block detection
# ---------------------------------------------------------------------------
@dataclass
class RegionCandidate:
    """A possible title block crop region expressed in full-image coordinates."""

    name: str
    bbox: tuple[int, int, int, int]  # x, y, width, height
    score: float
    method: str = "region"


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh) - inter
    return inter / union if union > 0 else 0.0


class TitleBlockDetector:
    """Multi-stage title block search using regions, tables and line structure."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def fraction_candidates(self, image: np.ndarray) -> list[RegionCandidate]:
        """Build candidates from configured percentage-based crop regions."""
        height, width = image.shape[:2]
        candidates: list[RegionCandidate] = []
        for region in self.config.title_block_regions:
            if region.name == "full_page":
                continue
            x0 = int(max(0.0, min(1.0, region.x0)) * width)
            y0 = int(max(0.0, min(1.0, region.y0)) * height)
            x1 = int(max(0.0, min(1.0, region.x1)) * width)
            y1 = int(max(0.0, min(1.0, region.y1)) * height)
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            candidates.append(RegionCandidate(
                name=region.name,
                bbox=(x0, y0, x1 - x0, y1 - y0),
                score=float(region.weight) * 10.0,
                method="region",
            ))
        return candidates

    def table_candidates(self, gray: np.ndarray, max_candidates: int = 4) -> list[RegionCandidate]:
        """Detect rectangular title block tables via morphological line extraction."""
        height, width = gray.shape[:2]
        if min(height, width) < 80:
            return []
        try:
            scale = min(1.0, 1600.0 / max(height, width))
            if scale < 1.0:
                small = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = gray
            sh, sw = small.shape[:2]
            _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            h_len = max(15, sw // 25)
            v_len = max(15, sh // 25)
            h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
            v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
            horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
            vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
            mask = cv2.bitwise_or(horizontal, vertical)
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates: list[RegionCandidate] = []
            image_area = float(sw * sh)
            for contour in contours:
                bx, by, bw, bh = cv2.boundingRect(contour)
                area_frac = (bw * bh) / image_area
                if area_frac < 0.002 or area_frac > 0.45:
                    continue
                if bw < sw * 0.03 or bh < sh * 0.03:
                    continue
                aspect = bw / float(max(bh, 1))
                if aspect < 0.15 or aspect > 12.0:
                    continue
                roi = mask[by:by + bh, bx:bx + bw]
                line_density = float(cv2.countNonZero(roi)) / float(max(1, bw * bh))
                if line_density < 0.008:
                    continue
                cx = (bx + bw / 2.0) / sw
                cy = (by + bh / 2.0) / sh
                corner_bonus = 1.0
                if cx > 0.6 and cy > 0.6:
                    corner_bonus = 1.3
                elif (cx < 0.4 and cy > 0.6) or (cx > 0.6 and cy < 0.4):
                    corner_bonus = 1.15
                score = 6.0 + min(0.5, area_frac) * 20.0 + min(0.2, line_density) * 30.0
                score *= corner_bonus
                inv = 1.0 / scale if scale < 1.0 else 1.0
                x = int(max(0, bx * inv))
                y = int(max(0, by * inv))
                w = int(min(width - x, bw * inv))
                h = int(min(height - y, bh * inv))
                if w > 20 and h > 20:
                    candidates.append(RegionCandidate(
                        name=f"table_{len(candidates) + 1}",
                        bbox=(x, y, w, h),
                        score=float(score),
                        method="table",
                    ))
            candidates.sort(key=lambda c: c.score, reverse=True)
            return candidates[:max_candidates]
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.debug("Table detection failed: %s", exc)
            return []

    def find_title_blocks(self, image: np.ndarray, include_tables: bool = True,
                          max_candidates: int = 8) -> list[RegionCandidate]:
        """Return merged title block candidates ordered by confidence score."""
        gray = to_grayscale(image)
        candidates = self.fraction_candidates(gray)
        if include_tables:
            candidates.extend(self.table_candidates(gray))
        merged: list[RegionCandidate] = []
        for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
            duplicate = False
            for existing in merged:
                if box_iou(existing.bbox, candidate.bbox) > 0.75:
                    duplicate = True
                    break
            if not duplicate:
                merged.append(candidate)
            if len(merged) >= max_candidates:
                break
        return merged


class ImageProcessor:
    """High-level helper wrapping document reading and preprocessing."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detector = TitleBlockDetector(config)

    def preprocess(self, image: np.ndarray, method: str = "standard") -> np.ndarray:
        cfg = self.config
        if cfg.remove_border:
            image = trim_dark_border(to_grayscale(image))
        return preprocess_for_ocr(image, method, auto_invert=cfg.auto_invert, use_clahe=cfg.use_clahe)

    @staticmethod
    def crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        height, width = image.shape[:2]
        x, y, w, h = bbox
        x0 = max(0, min(width - 1, int(x)))
        y0 = max(0, min(height - 1, int(y)))
        x1 = max(x0 + 1, min(width, int(x + w)))
        y1 = max(y0 + 1, min(height, int(y + h)))
        return image[y0:y1, x0:x1]

    @staticmethod
    def save_debug_image(image: np.ndarray, bbox: tuple[int, int, int, int] | None,
                         path: str | Path, label: str = "") -> Path:
        """Write a JPEG debug image (never touches the original drawing)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        canvas = to_grayscale(image)
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        if bbox is not None:
            x, y, w, h = (int(v) for v in bbox)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 180, 0), 4)
            if label:
                cv2.putText(canvas, label, (x + 8, max(30, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 140, 0), 2)
        ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise OSError(f"Could not encode debug image: {target}")
        target.write_bytes(buffer.tobytes())
        return target

