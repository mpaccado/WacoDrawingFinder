# Waco Drawing Finder

Waco Drawing Finder is a local Windows desktop application for discovering, OCR-processing, classifying, and cataloguing historical Waco aircraft engineering drawings (TIFF/TIF scans and PDF documents). It was built for an archive of roughly 24,000 drawings (about 2.8 GB) spread across multiple source folders, and starts with the goal of identifying every drawing applicable to the **Waco YMF / YMF-5**. The design is generic enough to search for other Waco models by editing the target model and keyword list.

The application is a reusable engineering archive management utility, not just a keyword grep: it looks for title blocks, runs staged local OCR, extracts structured fields, stores evidence in SQLite, classifies drawings with configurable heuristic scores, copies selected drawings into categorised folders, and produces a formatted Excel index.

## Key features

- Local-only operation: no paid services, no cloud, no external AI APIs.
- Processes TIF, TIFF and PDF (multi-page TIFF and PDF supported; PDF native text is used before rendering for OCR).
- Multiple source directories with recursive scanning, overlapping-source de-duplication and case-insensitive extensions.
- Never modifies, renames, moves, or deletes original drawings.
- Interruptible processing with pause / resume / stop and automatic resume after shutdown.
- Parallel processing (`concurrent.futures`) with adjustable worker count; single DB writer for safe SQLite access.
- Three-pass adaptive OCR: fast title block scan, enhanced regions/preprocessing, then full-page fallback only for unresolved drawings.
- Multi-stage title block detection (percentage regions, table detection via OpenCV morphology, label confirmation during OCR).
- Evidence-based classification with categories, 0–100 scores, stored reasons, and manual overrides that survive re-scans.
- Permanent SQLite database with FTS5 full-text search (automatic LIKE fallback) and schema versioning.
- Searchable, filterable, paginated drawing browser inside the GUI, with preview, title block preview, OCR text and evidence viewers.
- Excel workbook with 9 worksheets, conditional formatting, hyperlinks, auto-filters and formula-injection protection.
- Rotating logs (`logs/waco_drawing_finder.log`, `logs/processing_errors.log`) and a live in-app log.
- Automated pytest suite (81 tests) using synthetic drawings.

## Project structure

```text
WacoDrawingFinder/
├── main.py              Entry point (dependency checks, logging, GUI/CLI launch)
├── gui.py               Tkinter/ttk desktop interface
├── scanner.py           Source discovery, hashing, duplicate detection
├── image_processor.py   TIFF/PDF reading, preprocessing, title block detection
├── ocr_engine.py        Tesseract discovery, OCR modes, field extraction
├── classifier.py        Aircraft model matching and scoring
├── database.py          SQLite schema, persistence, search, sessions
├── exporter.py          Folder structure, safe copying, Excel & summary
├── processor.py         Three-pass pipeline, orchestration, resume, headless mode
├── config.py            Dataclass configuration, presets, JSON persistence, logging
├── requirements.txt     Third-party Python dependencies
├── README.md
├── .gitignore
├── test_drawings/       Optional small sample collection for validation (not tracked)
├── output/              Default destination directory
├── logs/                Rotating log files
└── tests/               pytest test modules
```

## System requirements

- Windows 10 or 11 (the code also runs on Linux/macOS with Tk and Tesseract available).
- Python 3.12 or newer (developed and tested with Python 3.14.7).
- Tesseract OCR 5.x installed separately (see below).
- Tkinter (bundled with the standard Windows Python installer).
- Roughly 1–2 GB free disk space for the database, logs and copied drawings, plus the space needed for any drawings you choose to copy.

## Installation

### 1. Install Python

Install Python from python.org (tick "Add python.exe to PATH" and "tcl/tk and IDLE"). Verify:

```bash
python --version
```

### 2. Open the project in PyCharm

1. Open the `WacoDrawingFinder` folder in PyCharm.
2. **Settings → Project → Python Interpreter → Add Interpreter → Add Local Interpreter → Virtualenv Environment → New** and create `.venv` inside the project. (A `.venv` is already provided in this workspace.)
3. Make sure the interpreter shown in the bottom-right corner is the project `.venv`.

> **Not using PyCharm?** Skip step 2 and use any of the terminal, launcher, VS Code, or standalone-exe options in [Alternative ways to use the app without PyCharm](#alternative-ways-to-use-the-app-without-pycharm) below. The application itself has no PyCharm dependency.

### 3. Install Python dependencies

Using the **same interpreter configured in PyCharm**:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` contains: `pillow`, `opencv-python`, `pytesseract`, `pymupdf`, `openpyxl`, `numpy`, `rapidfuzz`, `tqdm`, `pytest`. Standard-library modules (`sqlite3`, `tkinter`, `concurrent.futures`, `logging`, `hashlib`, `pathlib`) are not installed with pip.

### 4. Install Tesseract OCR (external program)

**Important:** installing the `pytesseract` Python package does **not** install Tesseract OCR. `pytesseract` is only a wrapper that calls the `tesseract.exe` executable.

Install Tesseract for Windows from the UB Mannheim build:
<https://github.com/UB-Mannheim/tesseract/wiki>

The default install location is:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

The application finds Tesseract automatically in this order:

1. The executable path configured in the GUI / settings file.
2. The system `PATH`.
3. Standard Windows installation directories (`Program Files`, `Program Files (x86)`, `%LOCALAPPDATA%`).
4. Other common locations (`C:\Tesseract-OCR`, `/usr/bin`, `/usr/local/bin`, Homebrew).

If Tesseract cannot be found, the GUI shows a clear message and a **Browse for tesseract.exe...** button; the headless mode logs the install hint. No path is hardcoded in a way that blocks moving the project to another computer.

### 5. Interpreter troubleshooting

- **`ModuleNotFoundError` for cv2/PIL/etc.** — dependencies were installed into a different Python than the one running PyCharm/main.py. Run `python -m pip install -r requirements.txt` with the project interpreter, or check PyCharm's interpreter setting.
- **`No module named pytest`** — install requirements into the project `.venv`, not a global interpreter.
- **`TesseractNotFoundError` or "Tesseract NOT found"** — install Tesseract or point the app to `tesseract.exe` with the Browse button.
- **`python` points to the wrong version** — use the full path to the `.venv` interpreter, e.g. `.venv\Scripts\python.exe`.

### Alternative ways to use the app without PyCharm

PyCharm is only an editor and interpreter manager; nothing in the application requires it. Pick whichever option below suits you.

#### Option A — Command Prompt / PowerShell with a virtual environment (recommended)

1. Open **Command Prompt** or **PowerShell** and change to the project folder:

   ```bat
   cd C:\Users\konag\PycharmProjects\WacoDrawingFinder
   ```

2. Create a virtual environment (skip this if `.venv` already exists in the folder):

   ```bat
   python -m venv .venv
   ```

3. Activate it and install dependencies:

   ```bat
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```

   In PowerShell, if activation is blocked by the execution policy, run `.venv\Scripts\Activate.ps1` after `Set-ExecutionPolicy -Scope Process RemoteSigned`, or skip activation entirely and call `.venv\Scripts\python.exe` directly as shown in Option B.

4. Launch the app:

   ```bat
   python main.py
   ```

#### Option B — Run directly with the `.venv` interpreter (no activation needed)

From the project folder in any terminal:

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

This is the most reliable approach on Windows because it removes any ambiguity about which Python is being used. From Git Bash the same paths work with forward slashes: `.venv/Scripts/python.exe main.py`.

#### Option C — Double-click launcher (no terminal knowledge required)

Create a file named `run_waco.bat` in the project folder with these lines:

```bat
@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
)
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
```

Double-clicking `run_waco.bat` creates the environment on first use, installs/updates dependencies, and opens the GUI. A similar `run_headless.bat` (or a desktop shortcut whose target is `.venv\Scripts\python.exe` with arguments `main.py --headless ...`) works for scheduled or unattended runs. You can also pin a shortcut to `.venv\Scripts\pythonw.exe` with `main.py` as its argument to launch without a console window.

#### Option D — System Python without a virtual environment

If you prefer not to use `.venv`, install the packages for your normal Python user account and run the app directly:

```bat
python -m pip install -r requirements.txt
python main.py
```

or, if `python` is not on `PATH`, use the Windows launcher:

```bat
py -3 -m pip install -r requirements.txt
py -3 main.py
```

This is the simplest route, but dependencies then share your global interpreter; Option A or B is cleaner for long-term use.

#### Option E — Visual Studio Code (or any other editor)

1. Open the project folder in VS Code (**File → Open Folder...**).
2. Install the Python extension if prompted.
3. Select `.venv\Scripts\python.exe` via **Python: Select Interpreter** in the command palette (`Ctrl+Shift+P`).
4. Open a terminal in VS Code (**Terminal → New Terminal**) and run `.venv\Scripts\python.exe main.py`, or press `F5` after creating a run configuration with `main.py` as the program.

VS Code, Sublime Text, Notepad++, or a plain terminal all work the same way: the only requirements are Python 3.12+, the packages from `requirements.txt`, and Tesseract OCR. No IDE-specific configuration is used by the code.

#### Option F — Standalone executable (no Python installed on the target PC)

Package the app with PyInstaller once (see [Optional standalone executable](#optional-standalone-executable-pyinstaller) below), then copy the resulting `dist\WacoDrawingFinder` folder to any Windows PC. Tesseract OCR must still be installed there (or its `tesseract.exe` path selected in the GUI). This is the best option when the person running the scan only needs the finished tool and should not manage Python environments.

#### Option G — Headless / scheduled runs

No GUI is required to process drawings. From Task Scheduler, a `.bat` file, or any terminal:

```bat
.venv\Scripts\python.exe main.py --headless --source "D:\Waco\Drawings" --output "D:\Waco\Output" --preset desktop --workers 6 --export
```

See [Headless command-line mode](#headless-command-line-mode-optional) for all options. Results are written to the same SQLite database and Excel workbook the GUI uses, and a later GUI session will pick up where the headless run stopped.

#### Note for users without the prebuilt `.venv`

The `.venv` folder currently in this workspace was created on this computer and should not be copied to another machine. On a new PC, follow Option A or B to recreate it (`python -m venv .venv`, then install `requirements.txt`), or use Option F to avoid Python installation altogether.

## Launching the application

From the project folder with the project interpreter:

```bash
python main.py
```

The window titled **Waco Drawing Finder** (1200 × 800, resizable) opens.

### Headless command-line mode (optional)

Useful for quick validation on a small sample:

```bash
python main.py --headless --source "D:\Waco\Drawings1" --source "D:\Waco\Drawings2" ^
  --output "D:\Waco\Output" --preset balanced --limit 5 --export
```

Options: `--settings FILE`, `--source DIR` (repeatable), `--output DIR`, `--preset laptop|balanced|desktop|custom`, `--workers N`, `--limit N`, `--export`.

## Using the GUI

### Source directories

Add one or more source folders with **Add Folder...**. Subdirectories are included when **Include subdirectories** is checked. The estimated file count is shown below the list and updates when folders change. Folder symlinks/junctions are not followed, and the output/log folders are excluded from scanning. Overlapping source folders never cause a file to be processed twice.

### Destination directory

Choose the output folder with **Browse...**. The application creates the `Waco Aircraft Archive` folder structure, the SQLite database, the Excel index and the summary inside it. **Open Output Folder** opens it in File Explorer.

### Aircraft model search

- **Target model** — defaults to `YMF`.
- **Target keywords** — one per line, defaults to `YMF`, `YMF-5`, `YMF5`, `YMF 5`, `WACO YMF`, `WACO YMF-5`. Edit freely; matching is case-insensitive and punctuation/whitespace-normalised.
- **Exact keyword matching**, **Approximate matching (RapidFuzz)**, **Detect shared and standard parts** toggles.

### Processing configuration and presets

| Preset | Workers | PDF DPI | Max image dimension | OCR quality | Advanced preprocessing | Full-page fallback |
|---|---|---|---|---|---|---|
| Laptop / Low resource (default) | 1 | 150 | 3200 | fast | off | off |
| Balanced | 2 | 200 | 4000 | balanced | on | on |
| High-performance desktop | 2–8 (CPU based) | 300 | 6000 | thorough | on | on |
| Custom | user choice | user choice | — | user choice | user choice | user choice |

Other controls: number of parallel workers (1–16), OCR quality, PDF rendering DPI, maximum OCR timeout per call, advanced preprocessing, title block detection, full-page fallback, debug image generation, skip previously processed drawings, reprocess failed drawings, and reprocess low-confidence drawings.

The preset and all settings are saved to `waco_settings.json` in the project directory. Paths are stored as chosen on this machine; no user-specific path is baked into the code.

### Processing controls

- **Scan Folders** — discover TIFF/PDF files, report counts and byte-identical duplicates (SHA-256).
- **Start Processing** — scan and process new/changed files. Interrupted records left as `processing` are returned to `pending` first.
- **Pause** — stop submitting new drawings; active OCR jobs finish and are saved. The run stays paused until **Resume** (or **Stop**).
- **Resume** — continue submitting queued drawings.
- **Stop** — cancel pending jobs, save completed results, and mark the session `cancelled`. Active OCR calls may need to finish or reach the configured OCR timeout before the run ends; the GUI shows "Stopping...". Closing the window during processing asks for confirmation.
- **Export Excel Report** — copy selected categories of drawings and generate the Excel workbook + summary in a background thread.
- **Open Output Folder**.

### Progress display

Shows total files discovered, processed, percent complete, speed (files/sec), elapsed time, estimated remaining time, current file, and counts for Confirmed YMF, Possible YMF, Shared/Standard, Other Aircraft Models, Unidentified, and Errors. The log pane shows processing progress, warnings, errors, OCR failures, classification results and export completion.

### Drawing database browser

The **Drawing Database** tab loads records page by page (100 per page) so large archives stay responsive. You can search by filename, drawing number, part description, aircraft model, classification reason and raw OCR text; filter by classification and processing status; sort by confidence (default ordering).

Actions on selected rows:

- **Open Original** — open the original drawing in its default application.
- **View Preview** — first page rendered in an image window.
- **View Title Block** — the stored title block crop rendered from the original with its recorded rotation.
- **View OCR Text** — full OCR results with page, region, OCR mode, preprocessing, confidence and source (OCR vs native PDF).
- **View Evidence** — classification reason, score, matched models, evidence records, override status and notes.
- **Change Classification** — manual override with notes; preserved across re-scans.
- **Add Notes** — manual notes.
- **Reprocess Selected** — queue selected drawings for reprocessing (stop current processing first).
- **Copy Selected** — copy selected drawings to their category folders regardless of default copy settings.
- **Export Filtered...** — save an Excel workbook restricted to the current search/filter.

### Tesseract section

Shows the detected executable and version. **Browse for tesseract.exe...** lets you select the executable; **Verify** runs `tesseract --version`. The status line and log report readiness or installation guidance.

## Processing pipeline

```text
Discover source files (scan, de-duplicate paths)
  -> Skip unchanged completed files / retry failed or low-confidence as configured
  -> Open TIFF or PDF (page by page, lazy)
  -> Extract native PDF text if available (fast path: confirmed match can finish the page)
  -> Render page; optional orientation estimate (0 / 90)
  -> Detect title block candidates (percentage regions + OpenCV table/line detection)
  -> Pass 1: fast OCR on primary regions, minimal preprocessing
  -> Pass 2: remaining regions, standard/enhanced/binary preprocessing, alternative OCR modes
  -> Pass 3: full-page fallback, alternate orientations, manual review flagging
  -> Extract structured fields (drawing no., part no., description, models, material, finish, date, rev, assy refs)
  -> Classify with evidence and score
  -> Store drawings, pages, OCR results, model matches, session in SQLite
  -> Copy relevant drawings and generate Excel index + summary (Export)
```

Pass 2 and Pass 3 only run when the drawing is not yet resolved (not Confirmed, or conflicting/incomplete evidence). Laptop mode disables the full-page fallback by default to protect performance; Balanced/Desktop enable it. Debug images (when enabled) are written to `Waco Aircraft Archive/07 - OCR Debug Images/` showing the detected crop rectangle and the processed OCR crop for each attempt.

OCR modes map to Tesseract page segmentation modes: `standard` and `title_block` = PSM 6, `line` = PSM 7, `word` = PSM 8, `sparse` and `model` = PSM 11, `raw_line` = PSM 13. Every OCR call has a timeout (default 60–90 s) and OCR errors never abort processing of the remaining archive.

Preprocessing operations available (combined in named chains rather than all applied at once): grayscale, auto inversion of white-on-dark drawings, contrast stretch, CLAHE, Otsu threshold, adaptive threshold, light median denoise, projection-profile deskew, 90° rotation correction, controlled resizing (never upscales full pages; upscales small title block crops up to 3× for small lettering), morphological cleaning, dark-border trimming. Processing always works on in-memory copies; originals are opened read-only.

## Classification

Categories:

- **Confirmed YMF** — clear target designation in the MODELS field or other authoritative annotation (score 90–100). May also list additional models.
- **Possible YMF** — approximate OCR variation (e.g. `YNF` for `YMF`), target reference outside the title block, or insufficient confidence for confirmation (score 60–89). Flagged for manual review.
- **Shared and Standard Parts** — explicit standard/shared indicators (`STANDARD PART`, `STD PART`, `SHARED PART`, `ALL MODELS`, `UNIVERSAL`, hardware numbers such as `AN960-10`) or drawings applicable to multiple non-target models. Not assumed to apply to the YMF.
- **Other Aircraft Models** — clear evidence for another known Waco model and no target evidence (e.g. `UMF`, `YKC`, `UPF-7`, `YKS`, `UKC`, `ZKS`, `CJC`).
- **Unidentified Drawings** — no readable model information / missing title block / weak evidence below 60.
- **Processing Error** — unreadable file, corrupted document, password-protected PDF, OCR timeout on every attempt, unsupported condition.

Scoring highlights (configurable thresholds in `config.py`): exact target in the MODELS field = 85 base; exact target in a title block region = 78; native PDF text = 62; full page = 52; approximate/fuzzy in MODELS field = 58, title block = 40; plus bonuses for a present MODELS label (+10), recognition in multiple regions/preprocessing methods (+10), multiple target keywords (+5), minus a penalty when a conflicting designation appears in the MODELS field (−10). OCR confidence scales OCR-derived evidence (`0.65 + 0.35 × conf/100`). Fuzzy token matching is only allowed in authoritative locations, never across the whole page. OCR-confusable variants (YNF, VMF, YM F, YMF-S, YMF5, etc.) are handled by explicit variant regexes and reported as `ocr_variant` evidence.

Every classification stores a human-readable reason plus structured evidence (model, matched text, match type, location, score, page, region). Scores are heuristics, not calibrated probabilities. Standard parts are never automatically counted as YMF.

## Output structure

Inside the destination directory:

```text
Waco Aircraft Archive/
├── 01 - Confirmed YMF Drawings/
├── 02 - Possible YMF Drawings/
├── 03 - Shared and Standard Parts/
├── 04 - Other Aircraft Models/
├── 05 - Unidentified Drawings/
├── 06 - Processing Errors/
├── 07 - OCR Debug Images/
├── Waco Master Drawing Index.xlsx
├── waco_drawings.db
└── Processing Summary.txt
```

By default only **Confirmed** and **Possible** drawings are copied during export; the other categories are optional flags in `config.py` (`copy_shared`, `copy_other`, `copy_unidentified`, `copy_errors`). Selected-drawing copies preserve the original filename and relative path. If a destination file exists with identical content the copy is skipped; if it exists with different content the source is never overwritten — a deterministic suffix (`name__2.ext`, `name__3.ext`, ...) is used instead.

### SQLite database (`waco_drawings.db`)

Tables:

- `drawings` — one record per unique source path with metadata, SHA-256 slot, extracted fields, classification, score/reason, processing status, timing, manual override/notes, error message.
- `drawing_pages` — per page: dimensions, rotation, title block found flag, OCR confidence, status.
- `ocr_results` — raw OCR text per page/region with coordinates, preprocessing method, OCR mode, confidence, duration, and `ocr_source` (`ocr` or `pdf_native`).
- `model_matches` — individual model evidence rows.
- `processing_sessions` — run start/end, source dirs, totals, counts, status, configuration snapshot.
- `schema_version` — schema versioning/migration hook.
- `drawings_fts` — FTS5 full-text index over filename, drawing number, part number/description, aircraft models, reason and raw OCR text (with automatic LIKE fallback if FTS5 is unavailable).

Parameterised SQL is used throughout; foreign keys are enforced, WAL mode and NORMAL synchronous mode are enabled, and writes are guarded by a lock on one connection owned by the orchestrating thread (worker processes never write to SQLite). Status values: `pending`, `processing`, `completed`, `failed`, `cancelled` (session). Child pages/OCR/evidence are replaced transactionally on each save, so no duplicate rows accumulate.

### Excel report (`Waco Master Drawing Index.xlsx`)

Nine worksheets: **Dashboard**, **Master Drawing Index**, **Confirmed YMF**, **Possible YMF**, **Shared and Standard Parts**, **Other Aircraft Models**, **Unidentified Drawings**, **Processing Errors**, **Processing Statistics**. Columns include filename, drawing/part number, description, aircraft models, classification, score, reason, material, finish, date, revision, page count, OCR confidence, processing date, original source path, hyperlink to original drawing, hyperlink to copied drawing (when copied), manual review status, notes and a limited OCR text preview. Formatting: bold coloured headers, frozen header row, auto-filters, sensible column widths, alternating rows, conditional colouring of scores (≥90 green, 60–89 yellow, <60 red), summary counts and percent processed. OCR-derived and notes text is truncated and prefixed with `'` when it starts with `=`, `+`, `-`, `@`, tab or CR to prevent formula injection. Full raw OCR text stays in SQLite.

## Resume and recovery

- A drawing is registered as `processing` only when submitted; results are committed as each drawing completes (and session progress every five drawings).
- On startup / start processing, any record left in `processing` is returned to `pending`, running sessions are marked `interrupted`, and completed results are preserved. Previously processed files whose size and modification time are unchanged are skipped, so work resumes without repeating completed OCR.
- **Pause** stops new submissions and lets active jobs finish; **Resume** continues. **Stop** cancels pending jobs where possible and waits for active OCR calls to finish or hit their timeout, saving completed results. The database is not corrupted by interruption.
- Failed drawings can be retried by keeping **Reprocess failed drawings** checked (default) or by selecting them and using **Reprocess Selected**. Manual classification overrides and notes are always preserved on reprocessing.

## Duplicates and revisions

Exact binary duplicates are detected with SHA-256 (size pre-grouping) and reported during scanning, but every file still gets its own database record; revisions, frames, and different scans with similar drawing numbers are never discarded or merged. Original filenames including revision suffixes and frame identifiers (e.g. `19479.TIF`, `20343-1B.tif`, `21226 FR. 1.TIF`) are preserved.

## Testing

Run the automated suite from the project directory with the project interpreter:

```bash
python -m pytest -q
```

The suite currently contains **81 tests** covering scanner discovery/dedup/preservation, image/PDF reading and preprocessing, title block detection, OCR modes/timeouts/field extraction, classifier categories/scoring/false-positive prevention, database persistence/search/resume/manual overrides, Excel generation/formula safety/collision handling, configuration presets, and an end-to-end synthetic processing/export/resume pipeline. Tests use temporary directories and synthetic images/PDFs; OCR-dependent tests skip automatically when Tesseract is not installed. The suite was last executed with `pytest 9.2.0` on Python 3.14.7 / Tesseract 5.5.6: `81 passed`.

### Validation workflow on real drawings

1. Put about five representative drawings in `test_drawings/` (or point a source folder at them).
2. Process them (Laptop or Balanced preset, optionally with debug images enabled).
3. In the Drawing Database tab review each drawing's Title Block view, OCR Text and Evidence.
4. Compare recognised models against manual readings; use **Change Classification** to correct and add notes.
5. Repeat with roughly 100 representative drawings. Use the exported Excel sheets to compute validation metrics against manually verified labels: true positives, false positives, false negatives, precision, recall, unidentified drawing rate, and average processing time (Processing Statistics sheet / summary).
6. Adjust preprocessing, preset, keywords, fuzzy threshold or category thresholds in `config.py`/GUI, rerun on the sample, and proceed to the full archive only after acceptable results. Prioritise recall during initial YMF discovery: a Possible YMF needing review is preferable to missing a relevant drawing.

## Known limitations

- Conventional Tesseract OCR handles handwritten engineering lettering poorly; handwritten model designations often land in Possible YMF or Unidentified Drawings and require manual review. No handwriting recognition is claimed.
- Highly damaged, faded, heavily skewed or very small historical lettering can defeat title block detection and OCR; full-page fallback may not recover it.
- OCR variations are heuristics; false positives and misses are possible, especially on multi-model drawings and standard hardware references.
- Classification scores are configurable heuristics, not calibrated probabilities.
- PDF native text is trusted as-is and labelled `pdf_native`; if a PDF has partial embedded text, additional OCR only occurs when the native text alone is not a confirmed match.
- Very large multi-page documents take time proportional to page count; processing all pages is the default (set `max_pages_per_document` in `config.py` to limit).
- The GUI preview renders page 1 only.
- Excel hyperlinks point to absolute file paths on the machine that generated them.
- Tesseract language data for `eng` is assumed; other languages can be configured via `ocr_language` if the corresponding Tesseract data is installed.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Missing Python dependencies at startup | Run `python -m pip install -r requirements.txt` with the PyCharm interpreter |
| Tesseract not found | Install Tesseract or use **Browse for tesseract.exe...**; verify with **Verify** |
| Processing is slow on a laptop | Use Laptop preset (1 worker, fast OCR, 150 DPI, no full-page fallback); test on 5–100 files first |
| `database is locked` | Ensure only one application instance processes the same output/database; WAL mode and lock-protected single writer handle normal concurrency |
| Corrupted TIFF/PDF | Recorded as Processing Error with the error message; other drawings continue. Retry after fixing the file |
| Password-protected PDF | Reported as an error ("PDF is password protected") and categorised as Processing Error |
| Excel file open/locked | Close the workbook before re-exporting, then run Export again |
| Partial directory permissions | Inaccessible folders/files are logged and skipped; check `logs/processing_errors.log` |
| Interpreter mismatch | Use `.venv\Scripts\python.exe` explicitly from the command line |

Logs rotate automatically (`2 MB`, 5 backups) in `logs/`.

## Moving the project to a faster Windows desktop

Do **not** copy the `.venv` folder between computers. Instead:

1. Copy the project directory (source files, tests, README, requirements.txt) to the desktop.
2. Install a compatible Python 3.12+ version on the desktop.
3. Create a new virtual environment in the project folder (PyCharm or `python -m venv .venv`).
4. Activate it and run `python -m pip install -r requirements.txt`.
5. Install Tesseract OCR on the desktop (or set the path in the app).
6. Open the project in PyCharm or launch `python main.py`.
7. Select the source and destination directories, choose the **High-performance desktop** preset, and run a small validation sample before the full archive.

The database and output folder can either be copied to the desktop or recreated there; copying the existing `Waco Aircraft Archive` preserves prior results and resume state because records are keyed by absolute source path, which you may need to re-point by rescanning if source paths differ.

## Optional standalone executable (PyInstaller)

PyInstaller is not a runtime dependency; install it separately when packaging:

```bash
python -m pip install pyinstaller
python -m PyInstaller --noconfirm --onedir --windowed --name WacoDrawingFinder main.py
```

Prefer `--onedir` for easier debugging and dependency management. The bundled application still needs Tesseract OCR available on the target computer (installed at the standard location, on PATH, or selected in the GUI). Keep `tessdata` with the Tesseract installation; if you bundle Tesseract, place it next to the executable and select it / add it to PATH. User settings are stored as `waco_settings.json` beside the project/executable; the output and log folders are created on demand.

## Architecture notes

- `config.py` owns all tunables and presets and never imports other application modules (no circular imports).
- `scanner.py` only reads source metadata/hashes; it never writes to source folders.
- `image_processor.py` opens pages lazily and returns new arrays from every operation.
- `ocr_engine.py` isolates pytesseract and Tesseract discovery; a future handwriting or AI vision engine can be added behind the same `recognize()` result shape (`OCRResult`) without redesigning the pipeline.
- `classifier.py` is pure text/regex/fuzzy logic with no I/O, making it easy to test and extend.
- `database.py` is the only module that writes SQLite; worker processes return plain dictionaries and the orchestrator thread stores them.
- `processor.py` implements the per-drawing pipeline (`DrawingProcessor`), task orchestration/resume (`ProcessingOrchestrator`) and headless mode (`run_headless`).
- `exporter.py` owns output folders, safe copying and Excel/summary generation.
- `gui.py` never runs OCR on the Tk main thread; background threads post events to a queue consumed by `root.after()`.

## Future expansion ideas

These are intentionally not part of the initial implementation but fit the architecture: importing a verified Waco YMF parts catalog or master drawing number list to match part numbers against non-explicit drawings (a strong next step for finding YMF-compatible drawings that lack a MODELS field), assembly cross-referencing and part relationship maps, revision comparison, thumbnail galleries, semantic document search, advanced handwriting/local vision models, and additional aircraft manufacturers/archives.

## Project completion summary

### Implemented architecture

| File | Responsibility |
|---|---|
| `main.py` | Dependency checks, logging, DB/Tesseract check, GUI launch, optional `--headless` CLI, `multiprocessing.freeze_support()` |
| `config.py` | `AppConfig` dataclass, laptop/balanced/desktop/custom presets, JSON settings persistence, rotating log setup |
| `scanner.py` | Multi-source recursive discovery, overlap de-duplication, symlink/junction avoidance, SHA-256 hashing, byte-duplicate detection |
| `image_processor.py` | Lazy TIFF/PDF page reader (native PDF text first), preprocessing chains, deskew, orientation, controlled resizing, fraction + OpenCV table title-block detection, debug images |
| `ocr_engine.py` | Tesseract auto-discovery (configured → PATH → standard dirs), version validation, PSM 6/7/8/11/13 modes, timeouts, word boxes/confidence, structured field extraction, native PDF source labelling |
| `classifier.py` | Normalised exact/variant/fuzzy matching, MODELS-field weighting, shared-part and other-model detection, evidence + 0–100 scoring, manual-review flag |
| `database.py` | Normalised SQLite schema (6 tables), FTS5 with LIKE fallback, WAL, foreign keys, parameterised queries, sessions, interrupted reset, override preservation |
| `exporter.py` | Archive folder structure, collision-safe copies, 9-sheet Excel workbook with formatting/hyperlinks/formula-injection protection, summary text |
| `processor.py` | Per-drawing three-pass pipeline, bounded process-pool orchestration with pause/resume/stop, skip/changed detection, DB registration before work, headless runner |
| `gui.py` | 1200×800 ttk interface: sources/destination/model search/config/presets/Tesseract/controls/progress/log and paginated database browser with previews, title block, OCR text, evidence, overrides, notes, reprocess, copy, filtered export |
| `tests/` | 8 test modules covering every core module plus end-to-end pipeline/resume/export |

### Launching

```bash
# In the project folder, using the PyCharm .venv interpreter:
.venv\Scripts\python.exe main.py

# Headless validation on a small sample:
.venv\Scripts\python.exe main.py --headless --source "D:\Drawings" --output "D:\Output" --preset laptop --limit 5 --export
```

### Verification actually run

- `.venv\Scripts\python.exe -m pip install -r requirements.txt` — installed missing `pytest`/`tqdm` into the project venv.
- **`pytest -q`: 81 passed** (last run after all edits).
- **GUI smoke test**: window created with title “Waco Drawing Finder”, 1200×800, both tabs built, config sync and close worked; Tesseract detected at `C:\Program Files\Tesseract-OCR\tesseract.exe` (5.5.6).
- **Headless CLI run** on a synthetic drawing: discovered, classified Confirmed YMF (99), copied, generated DB/Excel/summary; exit code 0.
- **Pipeline integration test** with YMF TIFF, nested YMF TIFF, UMF TIFF, inverted YMF TIFF, native-text PDF, blank TIFF, and corrupted TIFF: correct classifications, 1 processing error, originals unchanged, skip/resume/override/export verified.

### Known limitations

- Handwritten engineering lettering is a known conventional-OCR weakness; such drawings land in Possible/Unidentified and are flagged for review.
- Classification scores are configurable heuristics, not calibrated probabilities.
- GUI appearance was not visually inspected (instantiating the window was verified; no screenshots taken).
- Preview shows page 1 only; Excel hyperlinks use absolute paths from the generating machine.
- Parallel process-pool mode (`workers > 1`) is code-verified but was not exercised end-to-end in the test run; tests use the sequential worker path.

### External requirements

- Tesseract OCR must be installed separately (it already is here). The app reports clear install guidance and offers a Browse button if missing.
- No other external installs remain; all Python dependencies are in `requirements.txt` and installed in `.venv`.

### Recommended validation on real Waco drawings

1. Copy 5 representative drawings into `test_drawings/` (or select that folder as a source) and process with the Laptop or Balanced preset, optionally enabling debug images.
2. Review Title Block, OCR Text and Evidence for each; compare against manual readings and correct with **Change Classification** + notes.
3. Repeat with ~100 drawings, export the Excel workbook, and compute true/false positives/negatives, precision, recall, unidentified rate and average time from the Confirmed/Possible/Unidentified sheets and Processing Statistics.
4. Tune keywords, fuzzy threshold, preprocessing or category thresholds, then run the full archive (prefer the Desktop preset with 4–8 workers).

## Requirements checklist

Acceptance verified in this workspace: `main.py` launches; the GUI opens (Tk smoke-tested; visual appearance not reviewed manually); multiple source directories and TIFF/PDF discovery work; multi-page TIFF/PDF supported; title block detection and OCR extract text; YMF references are classified with evidence; SQLite stores results and supports search; previously processed files are skipped; interrupted processing resumes; relevant drawings copy safely; Excel index generates; manual review/overrides persist; originals remain unchanged; GUI work runs off the main thread; 81 automated tests pass. Tesseract OCR 5.5.6 was already installed externally; if absent, the app reports installation instructions instead of crashing.
