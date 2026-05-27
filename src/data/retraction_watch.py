from __future__ import annotations

"""
Retraction Watch data loading and matched control sampling.

Uses the Retraction Watch Database (retractionwatch.com) and OpenAlex API
for bibliometric feature extraction and Coarsened Exact Matching (CEM).
"""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import requests
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Retraction Watch CSV columns of interest
RW_COLS = [
    "RetractionDate", "RetractionNature", "Reason", "Title", "Author",
    "Journal", "Publisher", "OriginalPaperDate", "OriginalPaperDOI",
    "ArticleType", "Country", "Field",
]

# Retraction reason categories (mapping from RW free-text to standardized)
REASON_CATEGORIES = {
    "fabrication": ["fabricat", "falsif", "fake", "made up", "invent", "manufactur"],
    "plagiarism": ["plagiar", "duplicat", "self-plagiar"],
    "image": ["image", "figure", "western blot", "microscop", "photo"],
    "data_error": ["error", "mistake", "wrong", "incorrect", "miscalculat"],
    "ethics": ["ethics", "irb", "consent", "approval", "ethical"],
    "authorship": ["authorship", "author dispute", "fake author", "guest author"],
    "peer_review": ["peer review", "fake review", "review fabrication", "review rigging"],
    "paper_mill": ["paper mill", "factory", "systematic manipul", "tortured phrase"],
    "concern": ["expression of concern", "concern"],
    "other": [],
}


def load_retraction_watch(csv_path: str | Path) -> pd.DataFrame:
    """Load and clean the Retraction Watch CSV dump."""
    df = pd.read_csv(csv_path, low_memory=False)
    available_cols = [c for c in RW_COLS if c in df.columns]
    df = df[available_cols].copy()

    # Normalize dates
    if "OriginalPaperDate" in df.columns:
        df["pub_year"] = pd.to_datetime(
            df["OriginalPaperDate"], errors="coerce"
        ).dt.year
    if "RetractionDate" in df.columns:
        df["retraction_year"] = pd.to_datetime(
            df["RetractionDate"], errors="coerce"
        ).dt.year

    # Categorize retraction reasons
    if "Reason" in df.columns:
        df["reason_category"] = df["Reason"].apply(_categorize_reason)

    logger.info(f"Loaded {len(df)} retracted papers from Retraction Watch")
    return df


def _categorize_reason(reason: str) -> str:
    if pd.isna(reason):
        return "unknown"
    reason_lower = reason.lower()
    for category, keywords in REASON_CATEGORIES.items():
        for kw in keywords:
            if kw in reason_lower:
                return category
    return "other"


@dataclass
class PaperMetadata:
    """Metadata for a single paper (retracted or control)."""
    doi: str
    title: str
    authors: list[str]
    journal: str
    publisher: str
    pub_year: int
    field: str
    article_type: str
    citation_count: int = 0
    is_retracted: bool = False
    retraction_reason: Optional[str] = None

    # Bibliometric features (Liu et al. 2025 baseline)
    author_h_index_mean: float = 0.0
    author_h_index_max: float = 0.0
    author_count: int = 0
    reference_count: int = 0
    journal_impact_factor: float = 0.0
    self_citation_ratio: float = 0.0
    international_collab: bool = False
    collaboration_country_count: int = 0

    # OpenAlex ID for API lookup
    openalex_id: Optional[str] = None


def fetch_openalex_work(doi: str, email: str = "") -> Optional[dict]:
    """Fetch paper metadata from OpenAlex by DOI."""
    url = f"https://api.openalex.org/works/doi:{doi}"
    params = {"mailto": email} if email else {}
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 404:
            return None
        else:
            logger.warning(f"OpenAlex {resp.status_code} for {doi}")
            return None
    except requests.RequestException as e:
        logger.warning(f"OpenAlex request failed for {doi}: {e}")
        return None


def fetch_openalex_author(author_id: str, email: str = "") -> Optional[dict]:
    """Fetch author metadata from OpenAlex."""
    url = f"https://api.openalex.org/authors/{author_id}"
    params = {"mailto": email} if email else {}
    try:
        resp = requests.get(url, params=params, timeout=10)
        return resp.json() if resp.status_code == 200 else None
    except requests.RequestException:
        return None


def extract_bibliometric_features(oa_work: dict, email: str = "") -> dict:
    """Extract bibliometric features from an OpenAlex work object.

    These correspond to the Liu et al. (2025, IPM) feature set.
    """
    features = {}

    # Citation count
    features["citation_count"] = oa_work.get("cited_by_count", 0)

    # Author count and h-index
    authorships = oa_work.get("authorships", [])
    features["author_count"] = len(authorships)

    author_h_indices = []
    author_countries = set()
    for auth in authorships:
        author_obj = auth.get("author", {})
        if author_obj:
            author_id = author_obj.get("id", "").split("/")[-1]
            if author_id:
                author_data = fetch_openalex_author(author_id, email)
                if author_data:
                    h_idx = author_data.get("summary_stats", {}).get("h_index", 0) or 0
                    author_h_indices.append(h_idx)
                time.sleep(0.1)  # Rate limiting

        # Countries from raw_affiliation_strings
        for inst in auth.get("institutions", []):
            country = inst.get("country_code", "")
            if country:
                author_countries.add(country)

    features["author_h_index_mean"] = np.mean(author_h_indices) if author_h_indices else 0
    features["author_h_index_max"] = np.max(author_h_indices) if author_h_indices else 0
    features["collaboration_country_count"] = len(author_countries)
    features["international_collab"] = len(author_countries) > 1

    # Reference count
    features["reference_count"] = len(oa_work.get("referenced_works", []))

    # Journal info
    journal = oa_work.get("primary_location", {}).get("source", {}) or {}
    features["journal_impact_factor"] = 0.0  # OpenAlex doesn't provide IF; use Scopus/WoS
    features["journal_name"] = journal.get("display_name", "")

    # Self-citation estimate (simplified — would need citation-level data for accuracy)
    features["self_citation_ratio"] = 0.0

    return features


def coarsened_exact_match(
    retracted_df: pd.DataFrame,
    control_candidates_df: pd.DataFrame,
    match_cols: list[str],
    n_controls: int = 5,
) -> pd.DataFrame:
    """Simple Coarsened Exact Matching on specified columns.

    Matches each retracted paper to n_controls control papers
    with the same values on match_cols.
    """
    matched = []
    for _, row in retracted_df.iterrows():
        mask = pd.Series(True, index=control_candidates_df.index)
        for col in match_cols:
            if col in control_candidates_df.columns and col in row.index:
                mask &= control_candidates_df[col] == row[col]

        candidates = control_candidates_df[mask]
        if len(candidates) == 0:
            continue

        n_sample = min(n_controls, len(candidates))
        sampled = candidates.sample(n_sample, random_state=42)
        for _, ctrl_row in sampled.iterrows():
            matched.append({
                "retracted_doi": row.get("OriginalPaperDOI", ""),
                "retracted_title": row.get("Title", ""),
                "retracted_year": row.get("pub_year", ""),
                "retracted_reason": row.get("reason_category", ""),
                "control_doi": ctrl_row.get("doi", ""),
                "control_title": ctrl_row.get("title", ""),
                "control_year": ctrl_row.get("publication_year", ""),
            })

    logger.info(f"Matched {len(retracted_df)} retracted → {len(matched)} control pairs")
    return pd.DataFrame(matched)


def build_dataset(
    rw_csv: str,
    output_dir: str | Path,
    email: str = "",
    n_sample: int = 200,
    n_controls: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the full dataset: retracted papers + matched controls with bibliometric features.

    Returns (retracted_df, matched_controls_df).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and sample retracted papers
    df = load_retraction_watch(rw_csv)
    df = df.dropna(subset=["OriginalPaperDOI"]).copy()

    # Filter to papers with retraction reasons for stratification
    df_with_reasons = df[df["reason_category"] != "unknown"]
    if len(df_with_reasons) < n_sample:
        logger.warning(
            f"Only {len(df_with_reasons)} papers with known reasons; using all"
        )
        n_sample = len(df_with_reasons)

    sampled = df_with_reasons.sample(min(n_sample, len(df_with_reasons)), random_state=42)

    logger.info(f"Sampled {len(sampled)} retracted papers for analysis")

    # Fetch bibliometric features for retracted papers
    features_list = []
    for _, row in sampled.iterrows():
        doi = row["OriginalPaperDOI"]
        oa_data = fetch_openalex_work(doi, email)
        if oa_data:
            feats = extract_bibliometric_features(oa_data, email)
            feats["doi"] = doi
            feats["title"] = row.get("Title", "")
            feats["retraction_reason"] = row.get("reason_category", "")
            feats["pub_year"] = row.get("pub_year", "")
            feats["is_retracted"] = True
            features_list.append(feats)
        time.sleep(0.1)

    retracted_features = pd.DataFrame(features_list)
    retracted_features.to_csv(output_dir / "retracted_bibliometric_features.csv", index=False)

    # Save for later use
    logger.info(f"Extracted bibliometric features for {len(retracted_features)} retracted papers")
    return retracted_features, pd.DataFrame()  # controls TBD with actual normal paper data
