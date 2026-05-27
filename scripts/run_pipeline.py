#!/usr/bin/env python3
from __future__ import annotations

"""
Main pipeline: extract argumentation graphs → compute metrics → classify.

Usage:
    python scripts/run_pipeline.py --paper-dir data/papers/ --output outputs/
    python scripts/run_pipeline.py --paper-dir data/papers/ --model gpt-4o --extract-only
    python scripts/run_pipeline.py --metrics-csv outputs/all_metrics.csv --analyze-only
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.pdf_loader import load_paper_sections
from src.extraction.arg_graph import (
    extract_full_paper_graph,
    ArgumentationGraph,
)
from src.metrics.graph_metrics import compute_all_metrics, field_normalize
from src.analysis.classify import (
    compute_statistical_tests,
    run_classification,
    compare_feature_sets,
    run_by_retraction_reason,
    run_shap_analysis,
    GRAPH_METRICS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Argumentation graph retraction detection pipeline")
    p.add_argument("--paper-dir", type=str, help="Directory containing paper PDFs")
    p.add_argument("--output", type=str, default="outputs", help="Output directory")
    p.add_argument("--model", type=str, default="gpt-4o", help="LLM model for extraction")
    p.add_argument("--api-key", type=str, default="", help="OpenAI API key (or set OPENAI_API_KEY)")
    p.add_argument("--extract-only", action="store_true", help="Only extract graphs, skip analysis")
    p.add_argument("--analyze-only", action="store_true", help="Only run analysis on existing metrics")
    p.add_argument("--metrics-csv", type=str, help="Path to precomputed metrics CSV")
    p.add_argument("--labels-csv", type=str, help="Path to labels CSV (doi,is_retracted,retraction_reason)")
    p.add_argument("--max-papers", type=int, default=50, help="Max papers to process")
    p.add_argument("--multi-llm", action="store_true", help="Extract with multiple LLMs for stability")
    return p.parse_args()


def setup_llm_client(api_key: str = ""):
    """Setup OpenAI-compatible client."""
    import os
    from openai import OpenAI

    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        logger.warning("No API key provided; extraction will be skipped")
        return None

    return OpenAI(api_key=key)


def extract_phase(
    paper_dir: str,
    output_dir: str,
    client,
    model: str = "gpt-4o",
    max_papers: int = 50,
) -> list[dict]:
    """Phase 2-4: Extract argumentation graphs and compute metrics."""
    paper_dir = Path(paper_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(paper_dir.glob("*.pdf"))[:max_papers]
    logger.info(f"Processing {len(pdf_files)} papers from {paper_dir}")

    all_metrics = []

    for pdf_path in pdf_files:
        paper_id = pdf_path.stem
        logger.info(f"--- Processing: {paper_id} ---")

        # Load and split into sections
        sections = load_paper_sections(pdf_path)
        if not sections:
            logger.warning(f"No text extracted from {pdf_path}; skipping")
            continue

        # Extract argumentation graph
        if client:
            graph = extract_full_paper_graph(
                paper_id=paper_id,
                paper_title=paper_id.replace("_", " "),
                sections=sections,
                llm_client=client,
                model=model,
            )
        else:
            # Dry run — empty graph
            graph = ArgumentationGraph(paper_id=paper_id)

        # Save graph
        graph_file = output_dir / "graphs" / f"{paper_id}.json"
        graph_file.parent.mkdir(parents=True, exist_ok=True)
        graph_file.write_text(json.dumps(graph.to_dict(), indent=2, ensure_ascii=False))

        # Compute metrics
        metrics = compute_all_metrics(graph)
        metrics["paper_id"] = paper_id
        all_metrics.append(metrics)

        logger.info(f"  {paper_id}: SDI={metrics['SDI']:.3f}, GCS={metrics['GCS']:.3f}, "
                     f"ECI={metrics['ECI']:.3f}, LIS={metrics['LIS']:.3f}")

    # Save metrics
    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = output_dir / "all_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"Saved metrics for {len(metrics_df)} papers to {metrics_path}")

    return all_metrics


def analyze_phase(
    metrics_df: pd.DataFrame,
    labels_df: pd.DataFrame | None,
    output_dir: str,
):
    """Phase 5-6: Statistical analysis and classification."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Merge with labels if available
    if labels_df is not None:
        df = metrics_df.merge(labels_df, on="paper_id", how="inner")
    else:
        logger.warning("No labels provided; running with synthetic labels for testing")
        df = metrics_df.copy()
        # Synthetic labels for pipeline testing
        rng = np.random.default_rng(42)
        df["is_retracted"] = rng.integers(0, 2, len(df))
        df["retraction_reason"] = rng.choice(
            ["fabrication", "plagiarism", "image", "data_error", "ethics"],
            len(df),
        )

    logger.info(f"Analyzing {len(df)} papers ({df['is_retracted'].sum()} retracted)")

    # Split retracted vs control
    ret_df = df[df["is_retracted"] == 1]
    ctrl_df = df[df["is_retracted"] == 0]

    # 1. Statistical tests
    logger.info("Running statistical tests...")
    stat_results = compute_statistical_tests(ret_df, ctrl_df)
    stat_results.to_csv(output_dir / "statistical_tests.csv", index=False)

    n_sig = stat_results["significant_005"].sum()
    logger.info(f"  {n_sig}/{len(stat_results)} metrics significant at p<0.05")

    # Top differentiating metrics
    top_metrics = stat_results.head(10)
    for _, row in top_metrics.iterrows():
        sig = "***" if row["significant_001"] else "**" if row["significant_005"] else ""
        logger.info(
            f"  {row['metric']}: p={row['p_value']:.4f} {sig} "
            f"d={row['cohens_d']:.2f} "
            f"(ret={row['mean_retracted']:.3f} vs ctrl={row['mean_control']:.3f})"
        )

    # 2. Classification
    logger.info("Running classification...")
    cls_results = compare_feature_sets(df)
    with open(output_dir / "classification_results.json", "w") as f:
        json.dump(cls_results, f, indent=2)

    for feat_set, res in cls_results.items():
        logger.info(
            f"  {feat_set}: LR AUC={res['lr_roc_auc_mean']:.3f}±{res['lr_roc_auc_std']:.3f}, "
            f"RF AUC={res['rf_roc_auc_mean']:.3f}±{res['rf_roc_auc_std']:.3f}"
        )

    # 3. SHAP analysis
    logger.info("Running SHAP analysis...")
    shap_results = run_shap_analysis(df)
    with open(output_dir / "shap_analysis.json", "w") as f:
        json.dump(shap_results, f, indent=2)

    # 4. Per-reason analysis
    if "retraction_reason" in df.columns:
        logger.info("Running per-reason analysis...")
        reason_results = run_by_retraction_reason(df)
        with open(output_dir / "per_reason_results.json", "w") as f:
            json.dump(reason_results, f, indent=2)

    return stat_results, cls_results


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        # Extraction phase
        client = setup_llm_client(args.api_key)
        extract_phase(
            paper_dir=args.paper_dir or "data/papers",
            output_dir=args.output,
            client=client,
            model=args.model,
            max_papers=args.max_papers,
        )

    if not args.extract_only:
        # Analysis phase
        metrics_csv = args.metrics_csv or str(output_dir / "all_metrics.csv")
        if not Path(metrics_csv).exists():
            logger.error(f"Metrics CSV not found: {metrics_csv}")
            logger.info("Run with --extract-only first, or provide --metrics-csv")
            sys.exit(1)

        metrics_df = pd.read_csv(metrics_csv)

        labels_df = None
        if args.labels_csv and Path(args.labels_csv).exists():
            labels_df = pd.read_csv(args.labels_csv)

        analyze_phase(metrics_df, labels_df, args.output)


if __name__ == "__main__":
    main()
