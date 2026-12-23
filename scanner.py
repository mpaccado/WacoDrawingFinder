"""Source drawing discovery and file hashing for Waco Drawing Finder."""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from config import SUPPORTED_EXTENSIONS

LOGGER = logging.getLogger("waco.scanner")


@dataclass
class DrawingFile:
    """A discovered source drawing file. Original files are never modified."""

    path: str
    source_directory: str
    relative_path: str
    extension: str
    size_bytes: int
    modified_timestamp: float

    @property
    def filename(self) -> str:
        return Path(self.path).name

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_path(cls, path: Path, source_directory: Path) -> "DrawingFile":
        stat = path.stat()
        try:
            rel = path.relative_to(source_directory).as_posix()
        except ValueError:
            rel = path.name
        return cls(
            path=str(path),
            source_directory=str(source_directory),
            relative_path=rel,
            extension=path.suffix.lower(),
            size_bytes=int(stat.st_size),
            modified_timestamp=float(stat.st_mtime),
        )


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_reparse_dir(entry: os.DirEntry) -> bool:
    """Return True for directory symlinks or Windows junctions."""
    try:
        if entry.is_symlink():
            return True
        is_junction = getattr(entry, "is_junction", None)
        if callable(is_junction) and is_junction():
            return True
        if hasattr(os.path, "isjunction"):
            return bool(os.path.isjunction(entry.path))
    except OSError:
        return True
    return False


class FileScanner:
    """Recursively discover TIFF and PDF drawing files across source folders."""

    def __init__(
        self,
        supported_extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
        excluded_directories: Iterable[str | Path] | None = None,
        progress_callback: Callable[[int], None] | None = None,
    ) -> None:
        self.supported_extensions = {ext.lower() for ext in supported_extensions}
        self.excluded_directories = [Path(p).resolve() for p in (excluded_directories or [])]
        self.progress_callback = progress_callback

    def _is_excluded(self, directory: Path) -> bool:
        resolved = directory.resolve()
        for excluded in self.excluded_directories:
            if resolved == excluded or resolved.is_relative_to(excluded):
                return True
        return False

    def scan(
        self,
        source_directories: Iterable[str | Path],
        include_subdirectories: bool = True,
    ) -> list[DrawingFile]:
        """Scan all source directories and return unique drawing files.

        Overlapping source directories are de-duplicated by absolute path while
        keeping the first source directory encountered.  Directory symlinks and
        junctions are not followed.  Inaccessible directories are logged and
        skipped rather than aborting the scan.
        """
        results: list[DrawingFile] = []
        seen_paths: set[str] = set()
        seen_sources: set[str] = set()

        for raw_source in source_directories:
            source = Path(str(raw_source)).expanduser()
            try:
                source = source.resolve()
            except OSError:
                pass
            if not source.is_dir():
                LOGGER.warning("Skipping invalid source directory: %s", source)
                continue
            source_key = os.path.normcase(str(source))
            if source_key in seen_sources:
                continue
            seen_sources.add(source_key)
            if self._is_excluded(source):
                LOGGER.info("Skipping excluded directory: %s", source)
                continue

            stack = [source]
            while stack:
                current = stack.pop()
                try:
                    entries = list(os.scandir(current))
                except (PermissionError, OSError) as exc:
                    LOGGER.warning("Cannot read directory %s: %s", current, exc)
                    continue
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not include_subdirectories:
                                continue
                            if _is_reparse_dir(entry):
                                LOGGER.debug("Skipping linked directory: %s", entry.path)
                                continue
                            child = Path(entry.path)
                            if self._is_excluded(child):
                                continue
                            stack.append(child)
                        elif entry.is_file(follow_symlinks=False):
                            ext = Path(entry.name).suffix.lower()
                            if ext not in self.supported_extensions:
                                continue
                            full_path = Path(entry.path)
                            key = os.path.normcase(str(full_path.resolve()))
                            if key in seen_paths:
                                continue
                            seen_paths.add(key)
                            try:
                                results.append(DrawingFile.from_path(full_path, source))
                            except OSError as exc:
                                LOGGER.warning("Skipping inaccessible file %s: %s", full_path, exc)
                            if self.progress_callback and len(results) % 500 == 0:
                                self.progress_callback(len(results))
                    except OSError as exc:
                        LOGGER.warning("Error inspecting %s: %s", entry.path, exc)

        results.sort(key=lambda f: (os.path.normcase(f.source_directory), f.relative_path.lower()))
        return results

    def count_files(
        self,
        source_directories: Iterable[str | Path],
        include_subdirectories: bool = True,
    ) -> int:
        """Return the number of supported drawing files found."""
        return len(self.scan(source_directories, include_subdirectories=include_subdirectories))

    def detect_duplicates(self, files: Iterable[DrawingFile]) -> dict[str, list[DrawingFile]]:
        """Return groups of byte-identical files keyed by SHA-256 hash.

        Files are pre-grouped by size so only candidate duplicates are hashed.
        Similar drawing numbers are never treated as duplicates.
        """
        by_size: dict[int, list[DrawingFile]] = {}
        for item in files:
            by_size.setdefault(item.size_bytes, []).append(item)
        duplicates: dict[str, list[DrawingFile]] = {}
        for size, group in by_size.items():
            if size <= 0 or len(group) < 2:
                continue
            by_hash: dict[str, list[DrawingFile]] = {}
            for item in group:
                try:
                    digest = sha256_file(item.path)
                except OSError as exc:
                    LOGGER.warning("Could not hash %s: %s", item.path, exc)
                    continue
                by_hash.setdefault(digest, []).append(item)
            for digest, same in by_hash.items():
                if len(same) > 1:
                    duplicates[digest] = same
        return duplicates
