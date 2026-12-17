"""PDF text cleaning and module-chunk extraction for UdS Modulhandbuch."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

import pymupdf

# UdS Modulhandbuch PDF maps uppercase letters and bold/italic 'f' glyphs
# into Unicode Private Use Area codepoints in its ToUnicode CMap.
PUA_MAP: dict[str, str] = {
    "\ue001": "A",
    "\ue002": "B",
    "\ue003": "C",
    "\ue004": "D",
    "\ue005": "E",
    "\ue006": "F",
    "\ue008": "H",
    "\ue009": "I",
    "\ue00b": "K",
    "\ue00c": "L",
    "\ue00d": "M",
    "\ue00e": "N",
    "\ue00f": "O",
    "\ue012": "R",
    "\ue014": "T",
    "\ue015": "U",
    "\ue018": "f",
    "\ue01c": "f",
    "\ue01f": "f",
    "\ue034": "Ü",
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}

# The PDF font maps the 'ft' ligature to 'f'; repair known affected stems without
# touching legitimate 'of' / 'off' words.
FT_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bSofware"), "Software"),
    (re.compile(r"\bsofware"), "software"),
    (re.compile(r"\bAfer\b"), "After"),
    (re.compile(r"\bafer\b"), "after"),
    (re.compile(r"\bOfen\b"), "Often"),
    (re.compile(r"\bofen\b"), "often"),
    (re.compile(r"\bshifs\b"), "shifts"),
    (re.compile(r"\bshif\b"), "shift"),
    (re.compile(r"([Ee]igenschaf)(en)\b"), r"\1t\2"),
    (re.compile(r"([Ww]issenschaf)(lich\w*)"), r"\1t\2"),
    (re.compile(r"([Nn]aturwissenschaf)(lich\w*)"), r"\1t\2"),
    (re.compile(r"([Ss]chrif)(lich\w*)"), r"\1t\2"),
    (re.compile(r"([Bb]eauf)(rag\w*)"), r"\1t\2"),
    (re.compile(r"\büberprüf\b"), "überprüft"),
]

# Known real hyphenated prefixes that must keep their hyphen across line wraps.
KEEP_HYPHEN_PREFIXES = (
    "Cyber",
    "Bachelor",
    "Audio",
    "Monte",
    "Non",
    "Semi",
    "Multi",
    "Object",
    "Client",
    "Peer",
    "Time",
    "Real",
    "High",
    "Low",
    "Pre",
    "Post",
    "Sub",
    "Co",
    "Re",
    "e",
    "I",
    "II",
)


class ModuleChunk(TypedDict):
    """Cleaned raw text chunk and metadata for a single handbook module."""

    index: int
    canonical_name: str
    section: str
    page_start: int
    raw_text: str


def clean_pdf_text(text: str) -> str:
    """Repair PUA ToUnicode mappings and broken 'ft' ligatures in extracted text."""
    for src, dst in PUA_MAP.items():
        text = text.replace(src, dst)
    text = text.replace("seigenschafen", "seigenschaften")
    text = text.replace("Eigenschafen", "Eigenschaften")
    text = text.replace("eigenschafen", "eigenschaften")
    for pattern, repl in FT_REPLACEMENTS:
        text = pattern.sub(repl, text)
    return text


def rejoin_wrapped_hyphens(text: str) -> str:
    """Rejoin soft line-break hyphenations while preserving genuine compounds."""

    def _replace(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        if left in KEEP_HYPHEN_PREFIXES or right[0].isupper():
            return f"{left}-{right}"
        return f"{left}{right}"

    return re.sub(r"([A-Za-zÄÖÜäöüß]{2,})-\s*\n\s*([A-Za-zÄÖÜäöüß]{2,})", _replace, text)


def _extract_page_rawdict(page: pymupdf.Page) -> str:
    """Reconstruct page lines with explicit space insertion based on char bounding boxes."""
    page_dict = page.get_text("rawdict")
    lines_out: list[str] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            parts: list[str] = []
            prev_x1: float | None = None
            for span in line.get("spans", []):
                size = float(span.get("size", 10.0) or 10.0)
                for ch in span.get("chars", []):
                    char = ch["c"]
                    x0, _, x1, _ = ch["bbox"]
                    if prev_x1 is not None and char != " " and (not parts or parts[-1] != " "):
                        if x0 - prev_x1 > 0.12 * size:
                            parts.append(" ")
                    parts.append(char)
                    prev_x1 = x1
            line_str = "".join(parts).strip()
            if line_str:
                lines_out.append(line_str)
    return clean_pdf_text("\n".join(lines_out))


def extract_module_chunks(pdf_path: Path) -> list[ModuleChunk]:
    """Read modulhandbuch.pdf with PyMuPDF and split it into clean module chunks."""
    doc = pymupdf.open(pdf_path)
    try:
        pages_text = [_extract_page_rawdict(page) for page in doc]
    finally:
        doc.close()

    chunks_raw: list[tuple[int, str, list[str]]] = []
    current_section = "Other"
    current_section_for_chunk = "Other"
    current_page = 0
    current_lines: list[str] = []

    for page_num, page_text in enumerate(pages_text[3:], start=4):
        lines = page_text.splitlines()
        while lines and re.fullmatch(r"\d+", lines[-1].strip()):
            lines.pop()
        if lines and lines[0].strip().startswith("Modulbereich "):
            current_section = " ".join(l.strip() for l in lines[1:] if l.strip()) or "Other"
            continue
        if any(line.strip() == "Studiensem." for line in lines[:6]):
            if current_lines:
                chunks_raw.append((current_page, current_section_for_chunk, current_lines))
            current_page = page_num
            current_section_for_chunk = current_section
            current_lines = list(lines)
        elif current_lines:
            current_lines.extend(lines)

    if current_lines:
        chunks_raw.append((current_page, current_section_for_chunk, current_lines))

    results: list[ModuleChunk] = []
    for idx, (page_start, section, lines) in enumerate(chunks_raw):
        idx_sem = next(i for i, l in enumerate(lines) if l.strip() == "Studiensem.")
        header_lines = [l.strip() for l in lines[:idx_sem] if l.strip()]
        canonical_name = header_lines[0] if header_lines else f"Module {idx + 1}"
        cleaned_body = rejoin_wrapped_hyphens("\n".join(lines))
        results.append(
            ModuleChunk(
                index=idx + 1,
                canonical_name=canonical_name,
                section=section,
                page_start=page_start,
                raw_text=cleaned_body,
            )
        )
    return results
