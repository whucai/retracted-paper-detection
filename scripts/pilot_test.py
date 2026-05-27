#!/usr/bin/env python3
from __future__ import annotations

"""
Pilot test: extract argumentation graphs from a small set of papers
and run statistical comparison to validate the hypothesis.

This is the gating item — if signal isn't present in the pilot,
reconsider before scaling to full dataset.

Usage:
    python scripts/pilot_test.py --paper-dir data/pilot/ --output outputs/pilot/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.pdf_loader import load_paper_sections
from src.extraction.arg_graph import extract_full_paper_graph
from src.metrics.graph_metrics import compute_all_metrics
from src.analysis.classify import compute_statistical_tests, run_classification

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_pilot(
    retracted_dir: str,
    control_dir: str,
    output_dir: str,
    api_key: str = "",
    model: str = "gpt-4o",
    n_papers: int = 20,
):
    """Run pilot extraction on N retracted + N control papers."""
    import os
    import random
    from openai import OpenAI

    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    client = OpenAI(api_key=key) if key else None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {"retracted": [], "control": []}

    for label, paper_dir in [("retracted", retracted_dir), ("control", control_dir)]:
        pdfs = sorted(Path(paper_dir).glob("*.pdf"))[:n_papers]

        # Dry-run: no PDFs found → generate synthetic graphs directly
        if not pdfs and not client:
            from src.extraction.arg_graph import ArgumentationGraph, ArgNode, ArgEdge
            logger.info(f"Dry-run: generating {n_papers} synthetic graphs for {label}")
            for i in range(n_papers):
                paper_id = f"{label}_paper_{i}"
                graph = ArgumentationGraph(paper_id=paper_id)
                rng = random.Random(hash(paper_id))
                sections = ['introduction', 'methods', 'results', 'discussion']
                n_types = ['claim', 'premise', 'evidence', 'limitation']
                for j in range(rng.randint(5, 20)):
                    graph.nodes.append(ArgNode(
                        id=f'n{j}',
                        node_type=rng.choice(n_types),
                        text=f'Test node {j}',
                        section=rng.choice(sections),
                        confidence=0.9,
                    ))
                e_types = ['support', 'refinement']
                for j in range(rng.randint(3, 15)):
                    src = f'n{rng.randint(0, len(graph.nodes)-1)}'
                    tgt = f'n{rng.randint(0, len(graph.nodes)-1)}'
                    if src != tgt:
                        graph.edges.append(ArgEdge(
                            source_id=src, target_id=tgt,
                            edge_type=rng.choice(e_types),
                            confidence=0.9,
                        ))
                metrics = compute_all_metrics(graph)
                metrics["paper_id"] = paper_id
                metrics["is_retracted"] = 1 if label == "retracted" else 0
                results[label].append(metrics)
                logger.info(f"  {paper_id}: SDI={metrics['SDI']:.3f} GCS={metrics['GCS']:.3f} "
                             f"ECI={metrics['ECI']:.3f} LIS={metrics['LIS']:.3f}")
            continue

        for pdf_path in pdfs:
            paper_id = f"{label}_{pdf_path.stem}"
            logger.info(f"Processing: {paper_id}")

            sections = load_paper_sections(pdf_path)
            if not sections:
                logger.warning(f"  No text from {pdf_path}, skipping")
                continue

            if client:
                graph = extract_full_paper_graph(
                    paper_id=paper_id,
                    paper_title=pdf_path.stem.replace("_", " "),
                    sections=sections,
                    llm_client=client,
                    model=model,
                )
            else:
                # Dry-run with synthetic graph for code testing
                from src.extraction.arg_graph import ArgumentationGraph, ArgNode, ArgEdge
                graph = ArgumentationGraph(paper_id=paper_id)
                # Simulate some graph structure for testing
                import random
                rng = random.Random(hash(paper_id))
                sections = ['introduction', 'methods', 'results', 'discussion']
                n_types = ['claim', 'premise', 'evidence', 'limitation']
                for i in range(rng.randint(5, 20)):
                    graph.nodes.append(ArgNode(
                        id=f'n{i}',
                        node_type=rng.choice(n_types),
                        text=f'Test node {i}',
                        section=rng.choice(sections),
                        confidence=0.9,
                    ))
                e_types = ['support', 'refinement']
                for i in range(rng.randint(3, 15)):
                    src = f'n{rng.randint(0, len(graph.nodes)-1)}'
                    tgt = f'n{rng.randint(0, len(graph.nodes)-1)}'
                    if src != tgt:
                        graph.edges.append(ArgEdge(
                            source_id=src, target_id=tgt,
                            edge_type=rng.choice(e_types),
                            confidence=0.9,
                        ))

            # Save graph
            graph_dir = output_dir / "graphs"
            graph_dir.mkdir(parents=True, exist_ok=True)
            (graph_dir / f"{paper_id}.json").write_text(
                json.dumps(graph.to_dict(), indent=2, ensure_ascii=False)
            )

            # Compute metrics
            metrics = compute_all_metrics(graph)
            metrics["paper_id"] = paper_id
            metrics["is_retracted"] = 1 if label == "retracted" else 0
            results[label].append(metrics)

            logger.info(f"  SDI={metrics['SDI']:.3f} GCS={metrics['GCS']:.3f} "
                         f"ECI={metrics['ECI']:.3f} LIS={metrics['LIS']:.3f}")

    # Combine and save
    all_data = results["retracted"] + results["control"]
    df = pd.DataFrame(all_data)
    df.to_csv(output_dir / "pilot_metrics.csv", index=False)

    # Statistical comparison
    if results["retracted"] and results["control"]:
        ret_df = pd.DataFrame(results["retracted"])
        ctrl_df = pd.DataFrame(results["control"])

        logger.info("\n" + "=" * 60)
        logger.info("PILOT RESULTS — Statistical Comparison")
        logger.info("=" * 60)

        stat_results = compute_statistical_tests(ret_df, ctrl_df)
        stat_results.to_csv(output_dir / "pilot_statistical_tests.csv", index=False)

        n_sig = stat_results["significant_005"].sum()
        logger.info(f"\n{n_sig}/{len(stat_results)} metrics significant at p<0.05\n")

        for _, row in stat_results.head(8).iterrows():
            sig = "***" if row["significant_001"] else "**" if row["significant_005"] else ""
            logger.info(
                f"  {row['metric']:30s} p={row['p_value']:.4f} {sig} "
                f"d={row['cohens_d']:+.2f} "
                f"(ret={row['mean_retracted']:.3f} ctrl={row['mean_control']:.3f})"
            )

        # Classification
        cls_results = run_classification(df)
        logger.info(f"\nClassification (LR): AUC={cls_results['lr_roc_auc_mean']:.3f}±{cls_results['lr_roc_auc_std']:.3f}")

        # Verdict
        if n_sig >= 2 and cls_results['lr_roc_auc_mean'] > 0.6:
            verdict = "POSITIVE — argument graph topology shows signal for retraction detection"
        elif n_sig >= 1:
            verdict = "WEAK POSITIVE — some signal, needs larger scale to confirm"
        else:
            verdict = "NEGATIVE — no significant signal in pilot"

        logger.info(f"\nVERDICT: {verdict}")

        # Save verdict
        (output_dir / "pilot_verdict.txt").write_text(verdict)

        return verdict, stat_results, cls_results

    return "INCONCLUSIVE — insufficient data", None, None


def parse_args():
    p = argparse.ArgumentParser(description="Pilot test for argumentation graph metrics")
    p.add_argument("--retracted-dir", type=str, default="data/pilot/retracted",
                   help="Directory with retracted paper PDFs")
    p.add_argument("--control-dir", type=str, default="data/pilot/control",
                   help="Directory with control paper PDFs")
    p.add_argument("--output", type=str, default="outputs/pilot", help="Output directory")
    p.add_argument("--model", type=str, default="gpt-4o", help="LLM model")
    p.add_argument("--api-key", type=str, default="", help="OpenAI API key")
    p.add_argument("--n-papers", type=int, default=20, help="Papers per group")
    p.add_argument("--dry-run", action="store_true",
                   help="Run without LLM (synthetic graphs for pipeline testing)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dry_run:
        logger.info("DRY RUN mode — using synthetic graphs for pipeline testing")
        import os
        os.environ["OPENAI_API_KEY"] = ""  # Force empty, triggering dry-run path
    run_pilot(
        retracted_dir=args.retracted_dir,
        control_dir=args.control_dir,
        output_dir=args.output,
        api_key=args.api_key,
        model=args.model,
        n_papers=args.n_papers,
    )
