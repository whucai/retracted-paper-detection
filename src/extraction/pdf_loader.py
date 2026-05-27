from __future__ import annotations

"""
PDF text extraction and IMRaD section splitting for scientific papers.

Extracts full text from PDF and segments into IMRaD sections
for per-section argumentation graph extraction.
"""

import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# IMRaD section header patterns
SECTION_PATTERNS = {
    "introduction": re.compile(
        r'(?i)^\s*(?:1\.?\s*)?(?:introduction|background|related\s+work)\s*$'
    ),
    "methods": re.compile(
        r'(?i)^\s*(?:2\.?\s*)?(?:methods?|methodology|materials?\s*(?:and|&)\s*methods?|'
        r'experimental?\s*(?:setup|design|procedure)|approach)\s*$'
    ),
    "results": re.compile(
        r'(?i)^\s*(?:3\.?\s*)?(?:results?|findings|experiments?(?:\s*and\s*analysis)?'
        r'|evaluation)\s*$'
    ),
    "discussion": re.compile(
        r'(?i)^\s*(?:4\.?\s*)?(?:discussion|conclusion|analysis\s*(?:and|&)\s*discussion'
        r'|general\s*discussion)\s*$'
    ),
    "conclusion": re.compile(
        r'(?i)^\s*(?:5\.?\s*)?(?:conclusion|summary|concluding\s*remarks'
        r'|future\s*work)\s*$'
    ),
}

SECTION_ALIASES = {
    "introduction": ["introduction", "background", "related work"],
    "methods": ["methods", "methodology", "materials and methods", "experimental setup"],
    "results": ["results", "findings", "experiments", "evaluation"],
    "discussion": ["discussion", "analysis and discussion", "general discussion"],
    "conclusion": ["conclusion", "summary", "concluding remarks", "future work"],
}


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract full text from a PDF file.

    Tries multiple backends: pymupdf (fitz) → pdfplumber → pdftotext CLI.
    """
    pdf_path = Path(pdf_path)

    # Try pymupdf first (best quality)
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"pymupdf failed: {e}")

    # Try pdfplumber
    try:
        import pdfplumber
        with pdfplumber.open(str(pdf_path)) as pdf:
            text = ""
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
        if text.strip():
            return text
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"pdfplumber failed: {e}")

    # Try pdftotext CLI
    import subprocess
    try:
        result = subprocess.run(
            ["pdftotext", str(pdf_path), "-"], capture_output=True, text=True
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
    except FileNotFoundError:
        pass

    logger.error(f"Could not extract text from {pdf_path}")
    return ""


def detect_sections(text: str) -> dict[str, str]:
    """Detect IMRaD section boundaries in paper text.

    Uses heading pattern matching and section numbering heuristics.

    Returns:
        dict mapping section_name → section_text
    """
    lines = text.split("\n")
    sections: dict[str, list[tuple[int, str]]] = {}  # section → [(line_idx, heading)]

    # Scan for section headings
    for i, line in enumerate(lines):
        line_clean = line.strip()
        for section_name, pattern in SECTION_PATTERNS.items():
            if pattern.match(line_clean):
                sections.setdefault(section_name, []).append((i, line_clean))

    # Build section ranges
    section_ranges: list[tuple[int, int, str]] = []  # (start, end, section_name)
    all_matches = []
    for section_name, matches in sections.items():
        for line_idx, heading in matches:
            all_matches.append((line_idx, section_name))

    all_matches.sort()

    for i, (start_idx, section_name) in enumerate(all_matches):
        if i + 1 < len(all_matches):
            end_idx = all_matches[i + 1][0]
        else:
            end_idx = len(lines)
        section_ranges.append((start_idx, end_idx, section_name))

    # Extract section text
    result: dict[str, str] = {}
    for start_idx, end_idx, section_name in section_ranges:
        section_lines = lines[start_idx:end_idx]
        # Remove the heading line itself
        section_text = "\n".join(section_lines[1:]).strip()
        if section_text:
            if section_name in result:
                result[section_name] += "\n" + section_text
            else:
                result[section_name] = section_text

    # If no sections detected, put everything in "introduction"
    if not result:
        result["introduction"] = text

    return result


def clean_text(text: str) -> str:
    """Clean extracted text: remove excessive whitespace, normalize unicode."""
    # Remove reference section (usually after conclusions)
    ref_match = re.search(
        r'(?i)\n\s*(?:references?|bibliography|works?\s*cited)\s*\n', text
    )
    if ref_match:
        text = text[:ref_match.start()]

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Fix common PDF extraction artifacts
    text = re.sub(r'-\s+', '', text)  # hyphenated line breaks
    text = text.strip()

    return text


def load_paper_sections(pdf_path: str | Path) -> dict[str, str]:
    """Load a paper PDF and split into cleaned IMRaD sections.

    This is the main entry point for the extraction pipeline.

    Returns:
        dict mapping section_name → cleaned_section_text
    """
    raw_text = extract_text_from_pdf(pdf_path)
    if not raw_text:
        return {}

    sections = detect_sections(raw_text)

    # Clean each section
    cleaned = {}
    for section_name, section_text in sections.items():
        cleaned[section_name] = clean_text(section_text)

    logger.info(
        f"Loaded paper from {pdf_path}: "
        f"{len(cleaned)} sections, "
        f"{sum(len(t) for t in cleaned.values())} total chars"
    )

    return cleaned
