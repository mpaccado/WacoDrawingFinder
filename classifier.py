"""Aircraft model classification for Waco Drawing Finder.

Classification scores are configurable heuristics (0-100), not calibrated
probabilities.  Evidence and explanations are stored for every decision.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

from rapidfuzz import fuzz

from config import AppConfig

CONFIRMED_YMF = "Confirmed YMF"
POSSIBLE_YMF = "Possible YMF"
SHARED_PARTS = "Shared and Standard Parts"
OTHER_MODELS = "Other Aircraft Models"
UNIDENTIFIED_DRAWINGS = "Unidentified Drawings"
UNIDENTIFIED = UNIDENTIFIED_DRAWINGS
PROCESSING_ERROR = "Processing Error"

ALL_CLASSIFICATIONS = [
    CONFIRMED_YMF, POSSIBLE_YMF, SHARED_PARTS, OTHER_MODELS,
    UNIDENTIFIED, PROCESSING_ERROR,
]

# Base points by evidence location and match kind.
TARGET_WEIGHTS = {
    ("models_field", "exact"): 85,
    ("title_block", "exact"): 78,
    ("native", "exact"): 62,
    ("full_page", "exact"): 52,
    ("models_field", "fuzzy"): 58,
    ("title_block", "fuzzy"): 40,
    ("native", "fuzzy"): 36,
    ("full_page", "fuzzy"): 15,
}

OTHER_WEIGHTS = {
    "models_field": 75,
    "title_block": 55,
    "native": 45,
    "full_page": 35,
}

# Character confusions commonly produced by OCR on engineering lettering.
CONFUSABLES = {
    "Y": "[YV]", "M": "[MN]", "F": "F", "U": "[UV]", "V": "[YV]",
    "K": "[KX]", "C": "[CG]", "P": "[PR]", "S": "[S5]", "Z": "[Z2]",
    "O": "[O0Q]", "I": "[I1L]", "L": "[L1I]", "B": "[B8]", "G": "[G6]",
    "D": "[DO]", "N": "[NM]", "5": "[5S]", "0": "[0O]", "1": "[1I]",
    "2": "[2Z]", "6": "[6G]", "7": "[7T]", "8": "[8B]",
}
CONFUSABLE_CLASSES = {"Y": "YV", "V": "YV", "M": "MN", "N": "MN", "U": "UV",
                      "K": "KX", "C": "CG", "P": "PR", "S": "S5", "5": "S5",
                      "Z": "Z2", "2": "Z2", "O": "O0Q", "0": "O0Q", "Q": "O0Q",
                      "I": "I1L", "L": "L1I", "1": "I1L", "B": "B8", "8": "B8",
                      "G": "G6", "6": "G6", "D": "DO", "7": "7T", "T": "7T"}

SHARED_PATTERNS = [
    (r"\bSTANDARD\s+(?:PART|PARTS|HARDWARE|COMMERCIAL|COMPONENT|COMPONENTS)\b", "STANDARD PART"),
    (r"\bSTD\s+(?:PART|PARTS|HARDWARE)\b", "STD PART"),
    (r"\bSHARED\s+(?:PART|PARTS|COMPONENT|COMPONENTS)\b", "SHARED PART"),
    (r"\bCOMMERCIAL\s+(?:PART|PARTS|STANDARD)\b", "COMMERCIAL PART"),
    (r"\bALL\s+MODELS\b", "ALL MODELS"),
    (r"\bUNIVERSAL\b", "UNIVERSAL"),
    (r"\b(?:STOCK|PROPRIETARY)\s+PART\b", "STOCK PART"),
    (r"\b(?:AN|MS|NAS)\s?\d{2,6}(?:\s\d{1,3})?\b", "STANDARD HARDWARE NUMBER"),
]


def normalize_text(text: str | None) -> str:
    """Uppercase, remove punctuation, and collapse whitespace.

    Hyphens and slashes become spaces, so ``YMF-5`` and ``YMF 5`` normalize to
    the same token sequence.  Only ASCII letters and digits are retained.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).upper()
    chars: list[str] = []
    for ch in text:
        if ch.isascii() and ch.isalnum():
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


MODELS_LABEL_RE = re.compile(r"\bMODELS?\b")
STOP_LABEL_RE = re.compile(
    r"(?:^|\s)(?:DRAWN|DATE|SCALE|MATERIAL|FINISH|NAME|PART(?:\s+NO)?|DWG|"
    r"DRAWING|CHECKED|APPROVED|REV(?:ISION)?|SHEET|TITLE|ASSY|ASSEMBLY|BY)\b"
)


def extract_models_field(text: str | None) -> tuple[str, bool]:
    """Locate the MODELS/MODEL title block field.

    Returns ``(field_text, label_present)``.  The value is taken from the same
    line after the label, or from the following non-empty line if the label
    stands alone.
    """
    if not text:
        return "", False
    lines = str(text).splitlines()
    for index, raw_line in enumerate(lines):
        line = raw_line.upper()
        match = MODELS_LABEL_RE.search(line)
        if not match:
            continue
        remainder = line[match.end():]
        remainder = re.sub(r"^\s*[:#.\-]*\s*", "", remainder)
        remainder = re.sub(r"^(?:NO\.?|NUMBER|#)\s*[:#.\-]?\s*", "", remainder)
        stop = STOP_LABEL_RE.search(remainder)
        if stop and stop.start() > 0:
            remainder = remainder[:stop.start()]
        value = remainder.strip(" :;,-#.")
        if not value and index + 1 < len(lines):
            next_line = lines[index + 1].strip()
            if next_line and not STOP_LABEL_RE.match(" " + next_line):
                value = next_line.strip(" :;,-#.")
        value = re.sub(r"[^A-Z0-9\-. /,&]", " ", value)
        value = " ".join(value.split())[:80]
        return value, True
    return "", False


def _compact(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", normalize_text(text))


def _variant_regex(keyword_norm: str) -> re.Pattern[str]:
    """Build a regex matching OCR confusions of a normalized keyword."""
    pieces: list[str] = []
    for ch in keyword_norm:
        if ch == " ":
            pieces.append(r"\s*")
        elif ch in CONFUSABLE_CLASSES:
            cls = CONFUSABLE_CLASSES[ch]
            pieces.append("[" + cls + "]" if len(cls) > 1 else cls)
        else:
            pieces.append(re.escape(ch))
    compact = keyword_norm.replace(" ", "")
    suffix = r"(?:\s*S)?" if len(compact) <= 4 and not any(c.isdigit() for c in compact) else ""
    return re.compile(r"(?<![A-Z0-9])" + "".join(pieces) + suffix + r"(?![A-Z0-9])")


@dataclass
class MatchEvidence:
    """One piece of evidence supporting a model match."""

    model_name: str
    matched_text: str
    match_type: str          # exact_keyword | ocr_variant | fuzzy | other_model
    location: str            # models_field | title_block | native | full_page
    score: float
    evidence: str
    page_number: int = 1
    ocr_confidence: float = 100.0
    region_name: str = "full_page"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegionAnalysis:
    """Analysis of a single OCR text region."""

    region_name: str
    page_number: int
    authority: str
    target_evidence: list[MatchEvidence] = field(default_factory=list)
    other_evidence: list[MatchEvidence] = field(default_factory=list)
    other_models: list[str] = field(default_factory=list)
    shared_parts: bool = False
    shared_reason: str = ""
    models_field: str = ""
    models_label_present: bool = False
    ocr_confidence: float = 100.0


@dataclass
class ClassificationResult:
    """Final classification for a drawing (or region)."""

    category: str
    score: int
    reason: str
    matched_models: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    needs_manual_review: bool = False
    models_field: str = ""
    target_evidence_present: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Classifier:
    """Identify target aircraft models using weighted, evidence-based rules."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.target_model = normalize_text(config.target_model) or "YMF"
        self.keywords = config.keywords()
        self.exact_matching = bool(config.exact_matching)
        self.approximate_matching = bool(config.approximate_matching)
        self.shared_part_detection = bool(config.shared_part_detection)
        self.fuzzy_threshold = int(config.fuzzy_threshold)
        self.confirmed_threshold = int(config.confirmed_threshold)
        self.possible_threshold = int(config.possible_threshold)

        self.keyword_norms: list[tuple[str, str]] = [
            (kw, normalize_text(kw)) for kw in self.keywords if normalize_text(kw)
        ]
        self.exact_patterns: list[tuple[str, str, re.Pattern[str]]] = []
        self.variant_patterns: list[tuple[str, str, re.Pattern[str]]] = []
        for kw, kw_norm in self.keyword_norms:
            pattern = re.compile(
                r"(?<![A-Z0-9])" + re.escape(kw_norm) + r"(?![A-Z0-9])"
            )
            self.exact_patterns.append((kw, kw_norm, pattern))
            self.variant_patterns.append((kw, kw_norm, _variant_regex(kw_norm)))
        self.exact_norm_set = {kw_norm for _, kw_norm in self.keyword_norms}
        self.fuzzy_keywords = [
            (kw, _compact(kw)) for kw, _ in self.keyword_norms if _compact(kw)
        ]

        # Build other-model regexes, excluding target-related designations.
        target_compact = _compact(self.target_model)
        others: list[str] = []
        for model in list(config.known_models):
            name = str(model).strip().upper()
            if not name or name in others:
                continue
            compact = _compact(name)
            if not compact:
                continue
            if compact == target_compact or compact.startswith(target_compact):
                continue
            if any(compact == _compact(k) or compact in _compact(k) for k in self.keywords):
                continue
            others.append(name)
        others.sort(key=lambda m: len(_compact(m)), reverse=True)
        self.other_model_patterns: list[tuple[str, str, re.Pattern[str]]] = []
        for name in others:
            norm = normalize_text(name)
            body = r"\s*".join(re.escape(part) for part in norm.split(" ") if part)
            if not body:
                continue
            self.other_model_patterns.append((
                name, _compact(name),
                re.compile(r"(?<![A-Z0-9])" + body + r"(?![A-Z0-9])"),
            ))
        self.other_model_compacts = {compact for _, compact, _ in self.other_model_patterns}

    # ------------------------------------------------------------------
    # Matching helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _authority(region_name: str, native_text: bool = False) -> str:
        rn = (region_name or "").lower()
        if "models" in rn:
            return "models_field"
        if ("title" in rn or "region" in rn or
                rn.startswith(("lower", "upper", "right", "left", "corner", "table"))):
            return "title_block"
        if "native" in rn or "pdf" in rn or native_text:
            return "native"
        return "full_page"

    def detect_shared_parts(self, text: str | None) -> tuple[bool, str]:
        """Detect explicit standard/shared part indicators."""
        if not self.shared_part_detection or not text:
            return False, ""
        padded = " " + normalize_text(text) + " "
        for pattern, label in SHARED_PATTERNS:
            if re.search(pattern, padded):
                return True, label
        return False, ""

    def _scan_target_text(self, text: str, authority: str, region_name: str,
                          page_number: int, ocr_confidence: float,
                          location: str | None = None) -> list[MatchEvidence]:
        """Find target keyword, OCR-variant and fuzzy matches in one text block."""
        if not text:
            return []
        normalized = normalize_text(text)
        if not normalized:
            return []
        conf = max(0.0, min(100.0, float(ocr_confidence)))
        factor = 0.65 + 0.35 * (conf / 100.0)
        loc = location or authority
        evidence: list[MatchEvidence] = []
        seen: set[tuple[str, str, str]] = set()

        def add(model_name: str, matched_text: str, match_type: str,
                kind: str, description: str) -> None:
            key = (model_name, matched_text, match_type)
            if key in seen:
                return
            seen.add(key)
            base = TARGET_WEIGHTS.get((authority, kind), 10)
            evidence.append(MatchEvidence(
                model_name=model_name, matched_text=matched_text,
                match_type=match_type, location=loc, score=float(base * factor),
                evidence=description, page_number=page_number,
                ocr_confidence=conf, region_name=region_name,
            ))

        variant_spans: list[tuple[int, int]] = []
        if self.approximate_matching:
            for kw, _kw_norm, pattern in self.variant_patterns:
                for match in pattern.finditer(normalized):
                    matched = " ".join(match.group(0).split())
                    if not matched or matched in self.exact_norm_set:
                        continue
                    variant_spans.append(match.span())
                    add(kw, matched, "ocr_variant", "fuzzy",
                        f"Approximate OCR variation '{matched}' for '{kw}'")

        exact_tokens: set[str] = set()
        if self.exact_matching:
            for kw, _kw_norm, pattern in self.exact_patterns:
                for match in pattern.finditer(normalized):
                    start, end = match.span()
                    inside_variant = any(
                        vs <= start and end <= ve and (vs, ve) != (start, end)
                        for vs, ve in variant_spans
                    )
                    if inside_variant:
                        continue
                    matched = " ".join(match.group(0).split())
                    exact_tokens.add(matched)
                    add(kw, matched, "exact_keyword", "exact",
                        f"Exact keyword '{matched}' for '{kw}'")

        # Fuzzy token matching is only allowed in authoritative locations.
        if self.approximate_matching and authority in ("models_field", "title_block", "native"):
            for token in normalized.split():
                if len(token) < 3 or not token.isalnum():
                    continue
                if token in exact_tokens or token in self.other_model_compacts:
                    continue
                if any(token == kw_c for _, kw_c in self.fuzzy_keywords):
                    continue
                best_ratio, best_kw = 0.0, ""
                for kw, kw_c in self.fuzzy_keywords:
                    if len(kw_c) < 3:
                        continue
                    ratio = float(fuzz.ratio(token, kw_c))
                    if ratio >= self.fuzzy_threshold and ratio > best_ratio:
                        best_ratio, best_kw = ratio, kw
                if best_kw:
                    add(best_kw, token, "fuzzy", "fuzzy",
                        f"Approximate token '{token}' resembles '{best_kw}' "
                        f"({best_ratio:.0f}% similarity)")
        evidence.sort(key=lambda e: e.score, reverse=True)
        return evidence

    def detect_other_models(self, text: str, authority: str, region_name: str = "",
                            page_number: int = 1,
                            ocr_confidence: float = 100.0) -> list[MatchEvidence]:
        """Detect known non-target Waco model designations."""
        normalized = normalize_text(text)
        if not normalized or not self.other_model_patterns:
            return []
        conf = max(0.0, min(100.0, float(ocr_confidence)))
        factor = 0.65 + 0.35 * (conf / 100.0)
        base = OTHER_WEIGHTS.get(authority, 30)
        location = "MODELS field" if authority == "models_field" else authority
        spans: list[tuple[int, int]] = []
        results: list[MatchEvidence] = []
        seen_models: set[str] = set()
        for name, _compact_name, pattern in self.other_model_patterns:
            for match in pattern.finditer(normalized):
                start, end = match.span()
                if any(not (end <= a or start >= b) for a, b in spans):
                    continue
                spans.append((start, end))
                if name in seen_models:
                    continue
                seen_models.add(name)
                results.append(MatchEvidence(
                    model_name=name, matched_text=" ".join(match.group(0).split()),
                    match_type="other_model", location=location,
                    score=float(base * factor),
                    evidence=f"Other aircraft model '{name}' detected",
                    page_number=page_number, ocr_confidence=conf,
                    region_name=region_name,
                ))
        results.sort(key=lambda e: e.score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Region analysis and aggregation
    # ------------------------------------------------------------------
    def analyze_region(self, text: str | None, region_name: str = "full_page",
                       ocr_confidence: float = 100.0, page_number: int = 1,
                       native_text: bool = False) -> RegionAnalysis:
        authority = self._authority(region_name, native_text)
        analysis = RegionAnalysis(region_name=region_name, page_number=page_number,
                                  authority=authority, ocr_confidence=ocr_confidence)
        if not text or not str(text).strip():
            return analysis

        models_field, label_present = extract_models_field(text)
        analysis.models_field = models_field
        analysis.models_label_present = label_present

        target_map: dict[tuple[str, str, str], MatchEvidence] = {}
        other_map: dict[str, MatchEvidence] = {}

        def merge_target(items: list[MatchEvidence]) -> None:
            for item in items:
                key = (item.model_name, item.matched_text, item.match_type)
                existing = target_map.get(key)
                if existing is None or item.score > existing.score:
                    target_map[key] = item

        def merge_other(items: list[MatchEvidence]) -> None:
            for item in items:
                existing = other_map.get(item.model_name)
                if existing is None or item.score > existing.score:
                    other_map[item.model_name] = item

        if models_field:
            merge_target(self._scan_target_text(
                models_field, "models_field", region_name, page_number,
                ocr_confidence, location="MODELS field"))
            merge_other(self.detect_other_models(
                models_field, "models_field", region_name, page_number, ocr_confidence))

        merge_target(self._scan_target_text(
            text, authority, region_name, page_number, ocr_confidence))
        merge_other(self.detect_other_models(
            text, authority, region_name, page_number, ocr_confidence))

        analysis.target_evidence = sorted(target_map.values(),
                                          key=lambda e: e.score, reverse=True)
        analysis.other_evidence = sorted(other_map.values(),
                                         key=lambda e: e.score, reverse=True)
        analysis.other_models = [e.model_name for e in analysis.other_evidence]
        shared, shared_reason = self.detect_shared_parts(text)
        analysis.shared_parts = shared
        analysis.shared_reason = shared_reason
        return analysis

    def classify_collection(self, regions: list[Any]) -> ClassificationResult:
        """Classify a drawing from a list of OCR region dictionaries.

        Each region dict has ``text``, ``region_name``, ``ocr_confidence``,
        ``page_number`` and optional ``native_text``.
        """
        analyses: list[RegionAnalysis] = []
        for region in regions or []:
            if isinstance(region, str):
                analyses.append(self.analyze_region(region))
            else:
                analyses.append(self.analyze_region(
                    text=region.get("text", ""),
                    region_name=region.get("region_name", "full_page"),
                    ocr_confidence=float(region.get("ocr_confidence", 100.0)),
                    page_number=int(region.get("page_number", 1)),
                    native_text=bool(region.get("native_text", False)),
                ))
        return self._aggregate(analyses)

    def classify(self, text: str | None, region_name: str = "full_page",
                 ocr_confidence: float = 100.0, page_number: int = 1,
                 native_text: bool = False) -> ClassificationResult:
        """Classify a single text block."""
        return self.classify_collection([{
            "text": text or "", "region_name": region_name,
            "ocr_confidence": ocr_confidence, "page_number": page_number,
            "native_text": native_text,
        }])

    def _aggregate(self, analyses: list[RegionAnalysis]) -> ClassificationResult:
        target: list[MatchEvidence] = []
        other: list[MatchEvidence] = []
        seen_target: set[tuple[int, str, str, str, str]] = set()
        seen_other: set[str] = set()
        label_present = False
        models_field = ""
        shared = False
        shared_reasons: list[str] = []

        for analysis in analyses:
            if analysis.models_label_present:
                label_present = True
                if analysis.models_field and not models_field:
                    models_field = analysis.models_field
            if not models_field and analysis.models_field:
                models_field = analysis.models_field
            for item in analysis.target_evidence:
                key = (item.page_number, item.region_name, item.model_name,
                       item.matched_text, item.match_type)
                if key in seen_target:
                    continue
                seen_target.add(key)
                target.append(item)
            for item in analysis.other_evidence:
                if item.model_name in seen_other:
                    continue
                seen_other.add(item.model_name)
                other.append(item)
            if analysis.shared_parts:
                shared = True
                if analysis.shared_reason:
                    shared_reasons.append(analysis.shared_reason)

        other.sort(key=lambda e: e.score, reverse=True)
        other_models = [e.model_name for e in other]
        if len(other_models) >= 2:
            shared = True
            shared_reasons.append(
                "Applicable to multiple aircraft models: " + ", ".join(other_models))

        target.sort(key=lambda e: e.score, reverse=True)
        score = 0.0
        notes: list[str] = []
        if target:
            score = target[0].score
            if label_present:
                score += 10.0
                notes.append("MODELS label present (+10)")
            distinct_regions = {(e.page_number, e.region_name) for e in target}
            if len(distinct_regions) >= 2:
                score += 10.0
                notes.append("target recognized in multiple regions (+10)")
            distinct_models = {e.model_name for e in target}
            if len(distinct_models) >= 2:
                score += 5.0
                notes.append("multiple target keywords matched (+5)")
            if target[0].location != "MODELS field" and any(
                    e.location == "MODELS field" for e in other):
                score -= 10.0
                notes.append("conflicting designation in MODELS field (-10)")
            score = max(0.0, min(100.0, score))
        score_int = int(round(score)) if target else 0

        if target and score_int >= self.confirmed_threshold:
            category = CONFIRMED_YMF
        elif target and score_int >= self.possible_threshold:
            category = POSSIBLE_YMF
        elif shared:
            category = SHARED_PARTS
        elif other_models:
            category = OTHER_MODELS
        else:
            category = UNIDENTIFIED_DRAWINGS

        matched_models: list[str] = []
        for item in target + other:
            if item.model_name not in matched_models:
                matched_models.append(item.model_name)

        needs_review = (
            category in (POSSIBLE_YMF, UNIDENTIFIED_DRAWINGS)
            or (bool(target) and score_int < self.possible_threshold)
        )

        reasons: list[str] = []
        if target:
            best = target[0]
            reasons.append(
                f"{best.evidence} in {best.location} "
                f"(OCR confidence {best.ocr_confidence:.0f}%, base score {best.score:.0f})")
            if len(target) > 1:
                reasons.append(f"{len(target)} target evidence items")
            reasons.extend(notes)
            reasons.append(f"Final score {score_int}")
        else:
            reasons.append("No target model evidence found")
        if label_present:
            reasons.append(f"MODELS field: '{models_field}'" if models_field
                           else "MODELS label present without readable value")
        else:
            reasons.append("No MODELS field detected")
        if other_models:
            reasons.append("Other aircraft models: " + ", ".join(other_models))
        if shared:
            reasons.append("Shared/standard indicators: " +
                           "; ".join(dict.fromkeys(shared_reasons)))
        if category == POSSIBLE_YMF:
            reasons.append("Flagged for manual review")
        elif category == UNIDENTIFIED_DRAWINGS:
            reasons.append("Insufficient evidence; flagged for manual review")

        return ClassificationResult(
            category=category,
            score=score_int,
            reason=" | ".join(reasons)[:1500],
            matched_models=matched_models,
            evidence=[item.to_dict() for item in target + other],
            needs_manual_review=needs_review,
            models_field=models_field,
            target_evidence_present=bool(target),
        )
