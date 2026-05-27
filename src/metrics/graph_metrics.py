from __future__ import annotations

"""
Graph topology metrics for argumentation graph analysis.

Computes interpretable graph-theoretic metrics that measure argumentation quality:
- SDI: Support Debt Index (unsupported claims ratio)
- GCS: Graph Coherence Score (cross-section connectivity)
- ECI: Evidence Concentration Index (claim-to-evidence Gini)
- LIS: Limitation Integration Score (limitation node centrality)

Each metric has a clear argumentation-semantic interpretation.
"""


import logging
from typing import Optional

import numpy as np
from collections import Counter

logger = logging.getLogger(__name__)


def compute_sdi(graph) -> dict:
    """Support Debt Index — ratio of unsupported claims to total claims.

    A claim is "supported" if it has at least one incoming support edge
    from a premise or evidence node. Main/conclusion claims with no
    support path from evidence are "in debt."

    Returns:
        dict with SDI and related sub-metrics
    """
    claims = [n for n in graph.nodes if n.node_type == "claim"]
    if not claims:
        return {"SDI": 0.0, "sdi_weighted": 0.0, "n_claims": 0, "n_unsupported_claims": 0}

    # Build adjacency: which nodes support which claims
    supported_claims = set()
    for edge in graph.edges:
        if edge.edge_type == "support":
            supported_claims.add(edge.target_id)

    unsupported = [n for n in claims if n.id not in supported_claims]

    # Weighted SDI: claims farther from evidence are weighted higher
    distances = _compute_evidence_distances(graph)
    weighted_sdi = 0.0
    if distances:
        claim_dists = []
        for n in claims:
            dist = distances.get(n.id)
            if dist is not None:
                claim_dists.append(min(dist, 10) / 10)  # normalize to [0,1]
        if claim_dists:
            weighted_sdi = np.mean(claim_dists)

    return {
        "SDI": len(unsupported) / len(claims),
        "sdi_weighted": weighted_sdi,
        "n_claims": len(claims),
        "n_unsupported_claims": len(unsupported),
        "unsupported_ratio": len(unsupported) / len(claims) if claims else 0,
    }


def _compute_evidence_distances(graph) -> dict[str, float]:
    """BFS from evidence nodes to all reachable nodes."""
    evidence_ids = {n.id for n in graph.nodes if n.node_type == "evidence"}
    if not evidence_ids:
        return {}

    # Build adjacency list (reversed: target → source for upstream search)
    adj: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.edge_type in ("support", "refinement"):
            adj.setdefault(edge.target_id, []).append(edge.source_id)

    # BFS from each evidence node
    distances: dict[str, float] = {}
    for ev_id in evidence_ids:
        queue = [(ev_id, 0)]
        visited = {ev_id}
        while queue:
            node, dist = queue.pop(0)
            if node not in distances or dist < distances[node]:
                distances[node] = dist
            for pred in adj.get(node, []):
                if pred not in visited:
                    visited.add(pred)
                    queue.append((pred, dist + 1))

    return distances


def compute_gcs(graph) -> dict:
    """Graph Coherence Score — cross-section connectivity analysis.

    Measures whether the argument graph is coherently connected across
    IMRaD sections, or fragmented into isolated components.

    Returns:
        dict with GCS and related sub-metrics
    """
    # Group nodes by section
    sections: dict[str, list] = {}
    for n in graph.nodes:
        sections.setdefault(n.section, []).append(n)

    # Cross-section edges
    cross_section_edges = 0
    total_edges = len(graph.edges)
    for edge in graph.edges:
        src_node = _find_node(graph, edge.source_id)
        tgt_node = _find_node(graph, edge.target_id)
        if src_node and tgt_node and src_node.section != tgt_node.section:
            cross_section_edges += 1

    cross_section_ratio = cross_section_edges / total_edges if total_edges > 0 else 0

    # Weakly connected components
    n_components = _count_weak_components(graph)

    # Modularity by section (simplified: fraction of within-section edges)
    within_section = total_edges - cross_section_edges
    section_modularity = within_section / total_edges if total_edges > 0 else 0

    # Reachability: can conclusion claims be reached from methods/results evidence?
    conclusion_claims = [n for n in graph.nodes if n.node_type == "claim" and n.section == "discussion"]
    methods_evidence = [n for n in graph.nodes
                        if n.node_type == "evidence" and n.section in ("methods", "results")]

    reachable_count = 0
    if conclusion_claims and methods_evidence:
        # Build reachability via BFS
        reachable = _compute_reachable_set(graph, methods_evidence)
        for c in conclusion_claims:
            if c.id in reachable:
                reachable_count += 1

    conclusion_reachability = reachable_count / len(conclusion_claims) if conclusion_claims else 1.0

    # Coherence: higher = more cross-section integration
    gcs = cross_section_ratio * (1 / max(n_components, 1)) * conclusion_reachability

    return {
        "GCS": gcs,
        "cross_section_edge_ratio": cross_section_ratio,
        "n_components": n_components,
        "section_modularity": section_modularity,
        "conclusion_reachability": conclusion_reachability,
        "n_conclusion_claims": len(conclusion_claims),
        "n_cross_section_edges": cross_section_edges,
    }


def _find_node(graph, node_id: str):
    for n in graph.nodes:
        if n.id == node_id:
            return n
    return None


def _count_weak_components(graph) -> int:
    """Count weakly connected components in the argument graph."""
    if not graph.nodes:
        return 0

    # Build undirected adjacency
    adj: dict[str, set[str]] = {n.id: set() for n in graph.nodes}
    for edge in graph.edges:
        adj.setdefault(edge.source_id, set()).add(edge.target_id)
        adj.setdefault(edge.target_id, set()).add(edge.source_id)

    visited: set[str] = set()
    components = 0
    for node_id in adj:
        if node_id not in visited:
            components += 1
            stack = [node_id]
            while stack:
                v = stack.pop()
                if v not in visited:
                    visited.add(v)
                    stack.extend(adj.get(v, set()) - visited)

    return components


def _compute_reachable_set(graph, source_nodes: list) -> set[str]:
    """BFS from source nodes following support edges forward."""
    adj: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.edge_type in ("support", "refinement"):
            adj.setdefault(edge.source_id, []).append(edge.target_id)

    reachable: set[str] = set()
    for src in source_nodes:
        queue = [src.id]
        visited = {src.id}
        while queue:
            node = queue.pop(0)
            reachable.add(node)
            for nxt in adj.get(node, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

    return reachable


def compute_eci(graph) -> dict:
    """Evidence Concentration Index — Gini coefficient of claim-to-evidence distribution.

    Detects "evidence bottlenecks" where many claims depend on few evidence nodes.
    High ECI = fragile argument structure.

    Returns:
        dict with ECI and related sub-metrics
    """
    evidence_nodes = [n for n in graph.nodes if n.node_type == "evidence"]
    if not evidence_nodes:
        return {"ECI": 0.0, "evidence_gini": 0.0, "n_evidence": 0}

    # Count how many claims each evidence node supports
    evidence_support_counts: dict[str, int] = {n.id: 0 for n in evidence_nodes}
    for edge in graph.edges:
        if edge.edge_type == "support" and edge.source_id in evidence_support_counts:
            evidence_support_counts[edge.source_id] += 1

    counts = list(evidence_support_counts.values())
    gini = _gini_coefficient(counts) if counts else 0.0

    # Max betweenness in the evidence subgraph
    max_betweenness = 0.0
    if len(evidence_nodes) > 1:
        betweenness = _compute_betweenness(graph, evidence_nodes)
        max_betweenness = max(betweenness.values()) if betweenness else 0.0

    return {
        "ECI": gini,
        "evidence_gini": gini,
        "n_evidence": len(evidence_nodes),
        "max_evidence_betweenness": max_betweenness,
    }


def _gini_coefficient(values: list) -> float:
    """Compute Gini coefficient of a distribution."""
    if not values or sum(values) == 0:
        return 0.0
    arr = np.array(sorted(values), dtype=float)
    n = len(arr)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1) / n)


def _compute_betweenness(graph, evidence_nodes: list) -> dict[str, float]:
    """Compute betweenness centrality for evidence nodes."""
    # Simplified betweenness on the support subgraph
    betweenness: dict[str, float] = {n.id: 0.0 for n in evidence_nodes}

    # Build adjacency
    adj: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.edge_type == "support":
            adj.setdefault(edge.source_id, []).append(edge.target_id)
            adj.setdefault(edge.target_id, []).append(edge.source_id)

    all_nodes = list(adj.keys())
    for i, s in enumerate(all_nodes):
        # BFS shortest paths
        paths: dict[str, list[list[str]]] = {s: [[s]]}
        queue = [s]
        while queue:
            v = queue.pop(0)
            for w in adj.get(v, []):
                if w not in paths:
                    paths[w] = [p + [w] for p in paths[v]]
                    queue.append(w)
                elif len(paths[v][0]) + 1 == len(paths[w][0]):
                    paths[w].extend(p + [w] for p in paths[v])

        for t in all_nodes[i + 1:]:
            if t not in paths:
                continue
            sp = paths[t]
            for ev in evidence_nodes:
                if ev.id not in (s, t):
                    count = sum(1 for p in sp if ev.id in p)
                    if sp:
                        betweenness[ev.id] += count / len(sp)

    return betweenness


def compute_lis(graph) -> dict:
    """Limitation Integration Score — how well limitations connect to the argument graph.

    Normal papers integrate limitations into the argument via refinement edges.
    Fraudulent papers: limitations absent or isolated.

    Returns:
        dict with LIS and related sub-metrics
    """
    limitations = [n for n in graph.nodes if n.node_type == "limitation"]
    all_nodes = graph.nodes

    if not limitations:
        return {
            "LIS": 0.0,
            "n_limitations": 0,
            "isolated_limitations": 0,
            "limitation_degree_ratio": 0.0,
        }

    # Compute degree of each node
    degrees: dict[str, int] = {}
    for edge in graph.edges:
        degrees[edge.source_id] = degrees.get(edge.source_id, 0) + 1
        degrees[edge.target_id] = degrees.get(edge.target_id, 0) + 1

    avg_degree = np.mean(list(degrees.values())) if degrees else 0.0
    lim_avg_degree = np.mean([degrees.get(n.id, 0) for n in limitations])

    # Isolated limitations: degree 0
    isolated = sum(1 for n in limitations if degrees.get(n.id, 0) == 0)

    # Limitation degree ratio: are limitations as connected as other nodes?
    degree_ratio = lim_avg_degree / avg_degree if avg_degree > 0 else 0.0

    # Refinement edges from/to limitations
    refinement_count = sum(
        1 for e in graph.edges
        if e.edge_type == "refinement"
        and (e.source_id in {n.id for n in limitations}
             or e.target_id in {n.id for n in limitations})
    )

    # LIS: higher = better integrated
    lis = degree_ratio * (1 - isolated / len(limitations))

    return {
        "LIS": lis,
        "n_limitations": len(limitations),
        "isolated_limitations": isolated,
        "limitation_degree_ratio": degree_ratio,
        "limitation_refinement_edges": refinement_count,
    }


def compute_inferential_leap_length(graph) -> dict:
    """Inferential Leap Length — mean shortest path from evidence to conclusion claims.

    Longer paths = more reasoning steps. Abnormally short paths from weak evidence
    to broad conclusions may indicate overstatement.

    Returns:
        dict with ILL and related sub-metrics
    """
    evidence_nodes = [n for n in graph.nodes if n.node_type == "evidence"]
    conclusion_claims = [n for n in graph.nodes
                         if n.node_type == "claim" and n.section in ("discussion", "conclusion")]

    if not evidence_nodes or not conclusion_claims:
        return {"ILL": 0.0, "mean_evidence_to_conclusion_path": 0.0}

    # BFS from each evidence to each conclusion
    distances = _compute_evidence_distances(graph)

    path_lengths = []
    for cc in conclusion_claims:
        if cc.id in distances:
            path_lengths.append(distances[cc.id])

    mean_path = np.mean(path_lengths) if path_lengths else 0.0
    # Normalize: typical paper should have ~3-5 steps; >8 or <2 is anomalous
    ill = abs(mean_path - 4.0) / 4.0  # deviation from "normal" path length

    return {
        "ILL": ill,
        "mean_evidence_to_conclusion_path": mean_path,
        "min_path": min(path_lengths) if path_lengths else 0,
        "max_path": max(path_lengths) if path_lengths else 0,
        "n_paths_computed": len(path_lengths),
    }


def compute_all_metrics(graph) -> dict:
    """Compute all argumentation graph topology metrics.

    Returns a flat dict of all metrics for downstream analysis.
    """
    metrics = {}
    metrics.update(compute_sdi(graph))
    metrics.update(compute_gcs(graph))
    metrics.update(compute_eci(graph))
    metrics.update(compute_lis(graph))
    metrics.update(compute_inferential_leap_length(graph))

    # Additional basic graph statistics
    metrics["n_nodes"] = len(graph.nodes)
    metrics["n_edges"] = len(graph.edges)
    metrics["n_support_edges"] = sum(1 for e in graph.edges if e.edge_type == "support")
    metrics["n_attack_edges"] = sum(1 for e in graph.edges if e.edge_type == "attack")
    metrics["n_refinement_edges"] = sum(1 for e in graph.edges if e.edge_type == "refinement")

    # Node type distribution
    type_counts = Counter(n.node_type for n in graph.nodes)
    for nt in ("claim", "premise", "evidence", "limitation", "hypothesis", "method", "result"):
        metrics[f"n_{nt}"] = type_counts.get(nt, 0)

    # Edge density
    n = len(graph.nodes)
    max_edges = n * (n - 1)
    metrics["edge_density"] = len(graph.edges) / max_edges if max_edges > 0 else 0.0

    return metrics


def field_normalize(
    paper_metrics: dict,
    control_metrics_list: list[dict],
) -> dict:
    """Compute field-normalized Z-scores for each metric against controls.

    Args:
        paper_metrics: Metrics dict for a single paper
        control_metrics_list: List of metrics dicts for matched controls

    Returns:
        dict with Z-scores and absolute values
    """
    result = {}
    for key in paper_metrics:
        control_vals = [c.get(key, 0) for c in control_metrics_list]
        mean = np.mean(control_vals) if control_vals else 0.0
        std = np.std(control_vals) if control_vals else 1.0
        if std == 0:
            std = 1.0

        z_score = (paper_metrics[key] - mean) / std
        result[f"{key}_z"] = z_score
        result[key] = paper_metrics[key]

    # Composite FNAD: mean absolute Z-score across key metrics
    key_metrics = ["SDI", "GCS", "ECI", "LIS", "ILL"]
    z_scores = [abs(result.get(f"{m}_z", 0)) for m in key_metrics]
    result["FNAD"] = float(np.mean(z_scores))

    return result
