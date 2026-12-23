"""Processing pipeline for Waco Drawing Finder.

Each drawing runs through a three-pass OCR strategy:

* Pass 1 - fast: native PDF text, standard title block regions, minimal
  preprocessing, exact keyword matching.
* Pass 2 - enhanced: alternative title block regions, contrast/CLAHE,
  thresholding and alternative OCR modes (only when unresolved).
* Pass 3 - difficult drawings: full-page OCR, alternate orientations and
  manual review flagging (only when still unresolved).
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from classifier import (
    CONFIRMED_YMF, OTHER_MODELS, POSSIBLE_YMF, PROCESSING_ERROR,
    SHARED_PARTS, UNIDENTIFIED_DRAWINGS, Classifier, normalize_text,
)
from config import AppConfig, TITLE_BLOCK_LABELS
from image_processor import (
    DocumentError, DocumentReader, ImageProcessor, TitleBlockDetector,
    estimate_orientation, prepare_ocr_image, rotate_image, to_grayscale,
)
from ocr_engine import OCREngine, OCRResult
from scanner import DrawingFile, FileScanner

LOGGER = logging.getLogger("waco.processor")


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return cleaned or "drawing"


class DrawingProcessor:
    """Process a single drawing file through OCR and classification."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.image_processor = ImageProcessor(config)
        self.ocr = OCREngine(config)
        self.classifier = Classifier(config)
        self.detector = TitleBlockDetector(config)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def process(self, file: DrawingFile) -> dict:
        start = time.perf_counter()
        base: dict = {
            "filename": file.filename,
            "absolute_path": file.path,
            "relative_path": file.relative_path,
            "source_directory": file.source_directory,
            "file_extension": file.extension,
            "file_size_bytes": file.size_bytes,
            "modified_timestamp": file.modified_timestamp,
            "page_count": 0,
            "fields": {},
            "classification": {},
            "pages": [],
            "ocr_results": [],
            "model_matches": [],
            "processing_time_seconds": 0.0,
            "status": "completed",
            "error_message": "",
            "ocr_version": "",
            "processing_version": self.config.processing_version,
        }
        errors: list[str] = []
        ocr_results: list[dict] = []
        pages: list[dict] = []
        try:
            with DocumentReader(
                file.path, pdf_dpi=self.config.pdf_dpi,
                max_pages=self.config.max_pages_per_document,
            ) as reader:
                base["page_count"] = reader.page_count
                for page_number in range(1, reader.page_count + 1):
                    try:
                        page_info = self._process_page(
                            reader, page_number, ocr_results, errors, file
                        )
                    except Exception as exc:
                        message = f"Page {page_number}: {exc}"
                        LOGGER.error("%s (%s)", message, file.filename)
                        errors.append(message)
                        page_info = {
                            "page_number": page_number, "image_width": 0,
                            "image_height": 0, "rotation": 0,
                            "title_block_found": False, "ocr_confidence": 0.0,
                            "processing_status": "failed",
                        }
                    pages.append(page_info)
        except DocumentError as exc:
            LOGGER.error("Cannot open %s: %s", file.path, exc)
            return self._failure(base, str(exc), start)
        except Exception as exc:
            LOGGER.exception("Unexpected failure processing %s", file.path)
            return self._failure(base, f"Unexpected error: {exc}", start)

        successful = [r for r in ocr_results if r.get("success", True)]
        if not successful and errors:
            return self._failure(base, "; ".join(errors)[:800], start)

        base["ocr_version"] = self.ocr.version or ""
        regions = [
            {
                "text": r.get("raw_text", ""),
                "region_name": r.get("region_name", "full_page"),
                "ocr_confidence": float(r.get("confidence", 0.0) or 0.0),
                "page_number": int(r.get("page_number", 1)),
                "native_text": r.get("ocr_source") == "pdf_native",
            }
            for r in ocr_results if r.get("success", True)
        ]
        classification = self.classifier.classify_collection(regions)
        combined_text = "\n".join(
            r.get("raw_text", "") for r in ocr_results
            if r.get("success", True) and r.get("raw_text")
        )
        fields = self.ocr.extract_fields(combined_text)
        if not fields.get("drawing_number"):
            fields["drawing_number"] = Path(file.filename).stem.strip()
        if not fields.get("aircraft_models") and classification.matched_models:
            fields["aircraft_models"] = ", ".join(classification.matched_models)

        model_matches: list[dict] = []
        seen: set[tuple[str, str, str]] = set()
        for item in classification.evidence:
            key = (item.get("model_name", ""), item.get("matched_text", ""),
                   item.get("match_type", ""))
            if key in seen:
                continue
            seen.add(key)
            model_matches.append({
                "model_name": item.get("model_name", ""),
                "matched_text": item.get("matched_text", ""),
                "match_type": item.get("match_type", ""),
                "match_location": item.get("location", ""),
                "match_score": item.get("score", 0.0),
                "evidence": item.get("evidence", ""),
                "page_number": item.get("page_number", 1),
            })

        for item in ocr_results:
            item.pop("error", None)

        base.update({
            "fields": fields,
            "classification": {
                "category": classification.category,
                "score": classification.score,
                "reason": classification.reason,
                "matched_models": classification.matched_models,
                "needs_manual_review": classification.needs_manual_review,
            },
            "pages": pages,
            "ocr_results": ocr_results,
            "model_matches": model_matches,
            "status": "completed",
            "error_message": ("Warnings: " + "; ".join(errors)[:400]) if errors else "",
            "processing_time_seconds": round(time.perf_counter() - start, 3),
        })
        return base

    def _failure(self, base: dict, message: str, start: float) -> dict:
        base["status"] = "failed"
        base["error_message"] = (message or "Unknown processing error")[:1000]
        base["processing_time_seconds"] = round(time.perf_counter() - start, 3)
        base["ocr_version"] = self.ocr.version or ""
        base["classification"] = {
            "category": PROCESSING_ERROR, "score": 0,
            "reason": f"Processing error: {base['error_message']}",
            "matched_models": [], "needs_manual_review": False,
        }
        return base

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _append_ocr(ocr_results: list[dict], result: OCRResult) -> None:
        ocr_results.append({
            "page_number": result.page_number,
            "region_name": result.region_name,
            "region_coordinates": (
                list(result.region_coordinates) if result.region_coordinates else None
            ),
            "preprocessing_method": result.preprocessing_method,
            "ocr_mode": result.ocr_mode,
            "raw_text": result.raw_text,
            "confidence": float(result.confidence),
            "processing_time_seconds": float(result.duration_seconds),
            "ocr_source": result.source,
            "success": bool(result.success),
        })

    def _classify_so_far(self, ocr_results: list[dict]):
        regions = [
            {
                "text": r.get("raw_text", ""),
                "region_name": r.get("region_name", "full_page"),
                "ocr_confidence": float(r.get("confidence", 0.0) or 0.0),
                "page_number": int(r.get("page_number", 1)),
                "native_text": r.get("ocr_source") == "pdf_native",
            }
            for r in ocr_results if r.get("success", True)
        ]
        return self.classifier.classify_collection(regions)

    @staticmethod
    def _labels_in_text(text: str) -> bool:
        if not text:
            return False
        normalized = normalize_text(text)
        hits = 0
        for label in TITLE_BLOCK_LABELS:
            label_norm = normalize_text(label)
            if not label_norm:
                continue
            if re.search(r"(?<![A-Z0-9])" + re.escape(label_norm) + r"(?![A-Z0-9])", normalized):
                hits += 1
                if hits >= 2:
                    return True
        return False

    def _save_debug(self, file: DrawingFile, image, bbox, name: str,
                    page_number: int, processed) -> None:
        try:
            stem = _safe_stem(file.filename)
            base = self.config.debug_images_dir
            self.image_processor.save_debug_image(
                image, bbox, base / f"{stem}_p{page_number}_{name}_region.jpg", label=name
            )
            self.image_processor.save_debug_image(
                processed, None, base / f"{stem}_p{page_number}_{name}_crop.jpg"
            )
        except Exception as exc:
            LOGGER.debug("Could not write debug image for %s: %s", file.filename, exc)

    # ------------------------------------------------------------------
    # Page processing
    # ------------------------------------------------------------------
    def _process_page(self, reader: DocumentReader, page_number: int,
                      ocr_results: list[dict], errors: list[str],
                      file: DrawingFile) -> dict:
        cfg = self.config
        start_count = len(ocr_results)
        page_info = {
            "page_number": page_number, "image_width": 0, "image_height": 0,
            "rotation": 0, "title_block_found": False, "ocr_confidence": 0.0,
            "processing_status": "completed",
        }

        # Native PDF text is the fastest, most accurate source when available.
        native_text = reader.native_text(page_number)
        if native_text.strip():
            native_result = self.ocr.recognize_pdf_text(native_text, page_number=page_number)
            self._append_ocr(ocr_results, native_result)
            quick = self._classify_so_far(ocr_results)
            if quick.category == CONFIRMED_YMF:
                width, height = reader.page_size(page_number)
                page_info.update(image_width=width, image_height=height,
                                 ocr_confidence=100.0)
                return page_info

        image = reader.render_page(page_number, rotation=0)
        gray = to_grayscale(image)
        base_rotation = 0
        if cfg.enable_advanced_preprocessing and not native_text.strip():
            hint = estimate_orientation(gray)
            if hint in (90, 270):
                base_rotation = hint
                image = rotate_image(image, base_rotation)
                gray = to_grayscale(image)
        page_info["rotation"] = base_rotation
        page_info["image_width"] = int(image.shape[1])
        page_info["image_height"] = int(image.shape[0])
        full_bbox = (0, 0, int(image.shape[1]), int(image.shape[0]))

        def ocr_crop(bbox, name: str, method: str, mode: str,
                     region_name: str | None = None, source_image=None,
                     rotation: int | None = None) -> OCRResult | None:
            base_img = image if source_image is None else source_image
            crop = self.image_processor.crop(base_img, bbox)
            processed = self.image_processor.preprocess(crop, method)
            prepared = prepare_ocr_image(
                processed, max_dimension=cfg.max_image_dimension, min_height=1000
            )
            actual_region = region_name or f"title_block:{name}"
            result = self.ocr.recognize(
                prepared, mode=mode, preprocessing=method,
                region_name=actual_region, region_coordinates=bbox,
                page_number=page_number,
                rotation=base_rotation if rotation is None else rotation,
            )
            if result.success:
                self._append_ocr(ocr_results, result)
                if self._labels_in_text(result.raw_text):
                    page_info["title_block_found"] = True
                if cfg.enable_debug_images:
                    self._save_debug(file, base_img, bbox, name, page_number, processed)
            else:
                errors.append(f"Page {page_number} region {name}: {result.error}")
                LOGGER.warning("OCR failed %s p%d %s: %s",
                               file.filename, page_number, name, result.error)
            return result

        # ---------------- Pass 1: fast recognition ----------------
        candidates = []
        if cfg.enable_title_block_detection:
            candidates = self.detector.find_title_blocks(gray)
        if candidates:
            for candidate in candidates[:2]:
                ocr_crop(candidate.bbox, candidate.name, "minimal", "title_block")
                if self._classify_so_far(ocr_results).category == CONFIRMED_YMF:
                    break
        else:
            ocr_crop(full_bbox, "full_page", "minimal", "sparse",
                     region_name="full_page")

        current = self._classify_so_far(ocr_results)
        resolved = (
            current.category == CONFIRMED_YMF
            or (current.category in (OTHER_MODELS, SHARED_PARTS)
                and page_info["title_block_found"])
        )

        # ---------------- Pass 2: enhanced recognition ----------------
        if not resolved and cfg.enable_title_block_detection and candidates:
            for candidate in candidates[2:5]:
                method = "standard" if cfg.enable_advanced_preprocessing else "minimal"
                ocr_crop(candidate.bbox, candidate.name, method, "title_block")
                if self._classify_so_far(ocr_results).category == CONFIRMED_YMF:
                    resolved = True
                    break
            if not resolved and cfg.enable_advanced_preprocessing:
                top = candidates[0]
                ocr_crop(top.bbox, f"{top.name}_enhanced", "enhanced", "title_block")
                if self._classify_so_far(ocr_results).category != CONFIRMED_YMF:
                    ocr_crop(top.bbox, f"{top.name}_binary", "binary", "title_block")
                    if not page_info["title_block_found"]:
                        ocr_crop(top.bbox, f"{top.name}_sparse", "standard", "sparse")
            elif not resolved and not page_info["title_block_found"]:
                top = candidates[0]
                ocr_crop(top.bbox, f"{top.name}_sparse", "minimal", "sparse")

        # ---------------- Pass 3: difficult drawings ----------------
        current = self._classify_so_far(ocr_results)
        unresolved = (
            current.category in (POSSIBLE_YMF, UNIDENTIFIED_DRAWINGS)
            or (not page_info["title_block_found"]
                and current.category in (OTHER_MODELS, SHARED_PARTS))
            or (current.target_evidence_present and current.category != CONFIRMED_YMF)
        )
        if cfg.enable_full_page_fallback and unresolved:
            ocr_crop(full_bbox, "full_page", "standard", "sparse",
                     region_name="full_page")
            current = self._classify_so_far(ocr_results)
            if cfg.enable_advanced_preprocessing and current.category != CONFIRMED_YMF:
                if current.category in (POSSIBLE_YMF, UNIDENTIFIED_DRAWINGS) or \
                        not current.target_evidence_present:
                    rotated = rotate_image(image, 180)
                    ocr_crop(full_bbox, "full_page_rot180", "enhanced", "sparse",
                             region_name="full_page_rot180", source_image=rotated,
                             rotation=base_rotation + 180)
                    current = self._classify_so_far(ocr_results)
                if (base_rotation != 0 and current.category != CONFIRMED_YMF
                        and current.category in (POSSIBLE_YMF, UNIDENTIFIED_DRAWINGS)):
                    try:
                        alternate = reader.render_page(page_number, rotation=270)
                    except Exception:
                        alternate = rotate_image(image, 180)
                    ocr_crop(full_bbox, "full_page_rot270", "standard",
                             "sparse", region_name="full_page_rot270",
                             source_image=alternate, rotation=270)

        page_slice = ocr_results[start_count:]
        confidences = [
            float(r.get("confidence", 0.0) or 0.0) for r in page_slice
            if r.get("success", True) and r.get("ocr_source") == "ocr"
            and float(r.get("confidence", 0.0) or 0.0) > 0
        ]
        if confidences:
            page_info["ocr_confidence"] = round(sum(confidences) / len(confidences), 2)
        elif any(r.get("ocr_source") == "pdf_native" and r.get("raw_text")
                 for r in page_slice):
            page_info["ocr_confidence"] = 100.0
        return page_info


def process_drawing_task(task: dict) -> dict:
    """Top-level worker function (picklable for Windows process pools)."""
    config: AppConfig = task["config"]
    file = DrawingFile(**task["file"])
    return DrawingProcessor(config).process(file)


def task_for_row(row: dict, config: AppConfig) -> dict:
    """Build a processing task from an existing database drawing row."""
    path = Path(row["absolute_path"])
    stat = path.stat() if path.is_file() else None
    source_dir = Path(row.get("source_directory") or str(path.parent))
    try:
        relative = path.relative_to(source_dir).as_posix()
    except ValueError:
        relative = path.name
    file = DrawingFile(
        path=str(path),
        source_directory=str(source_dir),
        relative_path=relative,
        extension=path.suffix.lower(),
        size_bytes=int(stat.st_size if stat else row.get("file_size_bytes") or 0),
        modified_timestamp=float(stat.st_mtime if stat else row.get("modified_timestamp") or 0.0),
    )
    return {"file": file.to_dict(), "config": config}


class ProcessingOrchestrator:
    """Coordinate scanning, resumable processing, worker pools and DB writes."""

    def __init__(self, config: AppConfig, database, progress_callback=None,
                 use_processes: bool | None = None) -> None:
        self.config = config
        self.db = database
        self.progress_callback = progress_callback
        self.use_processes = use_processes

    def scan(self, progress_callback=None) -> list[DrawingFile]:
        excluded = [self.config.output_directory, self.config.archive_root,
                    Path(self.config.log_dir)]
        scanner = FileScanner(
            excluded_directories=excluded, progress_callback=progress_callback
        )
        return scanner.scan(
            self.config.source_directories,
            include_subdirectories=self.config.include_subdirectories,
        )

    def prepare_tasks(self, files: list[DrawingFile] | None = None
                      ) -> tuple[list[dict], dict[str, int]]:
        """Filter out already processed unchanged files and queue the rest."""
        files = files if files is not None else self.scan()
        cfg = self.config
        tasks: list[dict] = []
        skipped = 0
        for item in files:
            existing = self.db.get_drawing_by_path(item.path)
            if existing and existing.get("processing_status") == "completed" and cfg.skip_processed:
                same_size = int(existing.get("file_size_bytes") or 0) == item.size_bytes
                modified = existing.get("modified_timestamp")
                same_time = (modified is not None and
                             abs(float(modified) - item.modified_timestamp) < 1e-6)
                if same_size and same_time:
                    if existing.get("manual_override"):
                        skipped += 1
                        continue
                    if not (cfg.reprocess_low_confidence and
                            int(existing.get("classification_score") or 0) < cfg.confirmed_threshold):
                        skipped += 1
                        continue
            if (existing and existing.get("processing_status") == "failed"
                    and cfg.skip_processed and not cfg.reprocess_failed):
                skipped += 1
                continue
            tasks.append({"file": item.to_dict(), "config": cfg})
        return tasks, {
            "total_discovered": len(files), "skipped": skipped, "queued": len(tasks),
        }

    def _failed_result(self, task: dict, exc: Exception) -> dict:
        file = task["file"]
        return {
            "filename": Path(file["path"]).name,
            "absolute_path": file["path"],
            "page_count": 0, "fields": {}, "pages": [], "ocr_results": [],
            "model_matches": [], "processing_time_seconds": 0.0,
            "status": "failed", "error_message": f"Worker failure: {exc}",
            "ocr_version": "", "processing_version": self.config.processing_version,
            "classification": {
                "category": PROCESSING_ERROR, "score": 0,
                "reason": f"Worker failure: {exc}", "matched_models": [],
                "needs_manual_review": False,
            },
        }

    def run(self, tasks: list[dict] | None = None,
            pause_event=None, stop_event=None, progress_callback=None,
            skipped: int = 0) -> dict:
        """Process tasks synchronously (call from a background thread in the GUI)."""
        import threading

        pause_event = pause_event or threading.Event()
        stop_event = stop_event or threading.Event()
        callback = progress_callback or self.progress_callback
        if tasks is None:
            tasks, stats = self.prepare_tasks()
            skipped = stats["skipped"]
        total = len(tasks)
        session_id = self.db.create_session(
            self.config.source_directories, total_files=total,
            configuration_snapshot=self.config.to_dict(),
        )
        start_time = time.perf_counter()
        processed = 0
        session_errors = 0
        session_confirmed = 0
        session_possible = 0
        current_name = ""
        status = "completed"

        def emit(run_status: str = "running", current: str = ""):
            if not callback:
                return
            elapsed = time.perf_counter() - start_time
            rate = processed / elapsed if elapsed > 0 else 0.0
            remaining = max(0, total - processed)
            eta = remaining / rate if rate > 0 else 0.0
            info = {
                "event": "progress", "status": run_status,
                "total": total, "processed": processed,
                "percent": (processed / total * 100.0) if total else 100.0,
                "elapsed": elapsed, "rate": rate, "eta": eta,
                "current": current or current_name,
                "counts": self.db.classification_counts(),
                "session_id": session_id, "errors": session_errors,
                "skipped": skipped,
            }
            try:
                callback(info)
            except Exception:
                LOGGER.exception("Progress callback failed")

        def store(drawing_id: int, result: dict, filename: str) -> None:
            nonlocal processed, session_errors, session_confirmed, session_possible
            category = (result.get("classification") or {}).get("category", "")
            if result.get("status") == "failed":
                self.db.mark_failed(
                    drawing_id, result.get("error_message", ""),
                    float(result.get("processing_time_seconds", 0.0) or 0.0),
                    result.get("classification"),
                )
                session_errors += 1
                LOGGER.error("Failed: %s - %s", filename, result.get("error_message", ""))
            else:
                self.db.save_processing_result(drawing_id, result)
                if category == CONFIRMED_YMF:
                    session_confirmed += 1
                elif category == POSSIBLE_YMF:
                    session_possible += 1
                LOGGER.info("Processed %s -> %s (%s)", filename, category,
                            (result.get("classification") or {}).get("score", 0))
            processed += 1
            if processed % 5 == 0:
                self.db.update_session_progress(
                    session_id, processed, session_confirmed, session_possible, session_errors
                )
            emit("running", filename)

        worker_count = max(1, int(self.config.worker_count))
        use_processes = (self.use_processes if self.use_processes is not None
                         else worker_count > 1)
        emit("running", "Starting")

        if not use_processes or worker_count <= 1:
            processor = DrawingProcessor(self.config)
            for task in tasks:
                if stop_event.is_set():
                    status = "cancelled"
                    break
                while pause_event.is_set() and not stop_event.is_set():
                    emit("paused", "Paused")
                    time.sleep(0.2)
                if stop_event.is_set():
                    status = "cancelled"
                    break
                file = DrawingFile(**task["file"])
                drawing_id = self.db.register_drawing(task["file"])
                emit("running", file.filename)
                try:
                    result = processor.process(file)
                except Exception as exc:
                    LOGGER.exception("Unexpected worker error for %s", file.path)
                    result = self._failed_result(task, exc)
                store(drawing_id, result, file.filename)
        else:
            from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

            task_iter = iter(tasks)
            exhausted = False
            pending: dict = {}

            def submit_more() -> None:
                nonlocal exhausted
                while len(pending) < worker_count * 2:
                    if stop_event.is_set() or pause_event.is_set():
                        return
                    try:
                        task = next(task_iter)
                    except StopIteration:
                        exhausted = True
                        return
                    drawing_id = self.db.register_drawing(task["file"])
                    future = executor.submit(process_drawing_task, task)
                    pending[future] = (drawing_id, task)

            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                while True:
                    if stop_event.is_set():
                        status = "cancelled"
                        for future in list(pending.keys()):
                            if future.cancel():
                                drawing_id, _task = pending.pop(future)
                                self.db.set_status(drawing_id, "pending")
                        if pending:
                            wait(list(pending.keys()))
                            for future in list(pending.keys()):
                                drawing_id, task = pending.pop(future)
                                try:
                                    result = future.result()
                                except Exception as exc:
                                    result = self._failed_result(task, exc)
                                store(drawing_id, result,
                                      Path(task["file"]["path"]).name)
                        break
                    if pause_event.is_set():
                        if not pending:
                            emit("paused", "Paused")
                            time.sleep(0.15)
                            continue
                    elif not exhausted:
                        submit_more()
                    if pending:
                        done, _ = wait(list(pending.keys()), timeout=0.2,
                                       return_when=FIRST_COMPLETED)
                        for future in done:
                            drawing_id, task = pending.pop(future)
                            try:
                                result = future.result()
                            except Exception as exc:
                                result = self._failed_result(task, exc)
                            store(drawing_id, result,
                                  Path(task["file"]["path"]).name)
                        continue
                    if pause_event.is_set():
                        emit("paused", "Paused")
                        time.sleep(0.15)
                        continue
                    if exhausted:
                        break
                    if stop_event.is_set():
                        status = "cancelled"
                        break

        elapsed = time.perf_counter() - start_time
        emit(status, "Finished" if status == "completed" else "Stopped")
        self.db.finish_session(
            session_id, status, processed, session_confirmed,
            session_possible, session_errors,
        )
        return {
            "session_id": session_id, "status": status, "total": total,
            "processed": processed, "skipped": skipped,
            "errors": session_errors, "elapsed_seconds": elapsed,
            "counts": self.db.classification_counts(),
        }


def run_headless(config: AppConfig, limit: int | None = None,
                 auto_export: bool = False) -> int:
    """Run scanning, processing and optional export without the GUI."""
    from config import configure_logging
    from database import DrawingDatabase
    from exporter import Exporter

    logger = configure_logging(config, console=True)
    config.ensure_directories()
    db = DrawingDatabase(config.db_path)
    try:
        reset = db.reset_interrupted()
        if reset["drawings"]:
            logger.info("Returned %d interrupted drawing(s) to pending", reset["drawings"])

        def progress(info: dict) -> None:
            if info.get("status") == "paused":
                return
            print(
                f"[{info['processed']}/{info['total']}] "
                f"{info['percent']:.1f}% | {info['current']} | "
                f"rate {info['rate']:.2f}/s | ETA {info['eta']:.0f}s",
                flush=True,
            )

        orchestrator = ProcessingOrchestrator(config, db, progress_callback=progress)
        files = orchestrator.scan()
        logger.info("Discovered %d supported drawing file(s)", len(files))
        tasks, stats = orchestrator.prepare_tasks(files)
        logger.info("Queued %d task(s); skipped %d already-processed file(s)",
                    len(tasks), stats["skipped"])
        if limit is not None:
            tasks = tasks[: max(0, int(limit))]
        summary = orchestrator.run(tasks=tasks, skipped=stats["skipped"])
        logger.info("Processing finished: %s", summary)
        if auto_export:
            result = Exporter(db, config).export_all()
            logger.info("Exported %d copied drawing(s) to %s",
                        result["copied_count"], result["archive_root"])
        return 0
    finally:
        db.close()
