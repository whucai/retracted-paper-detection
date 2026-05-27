from __future__ import annotations

"""
LLM-based argumentation graph extraction from scientific papers.

Extracts structured argumentation graphs (claim-premise-evidence with
support/attack/refinement edges) from full-text scientific papers
using LLM APIs (OpenAI-compatible).

Based on argument mining methodology from:
- Lawrence & Reed (2020), "Argument Mining: A Survey"
- Lauscher et al. (2018), "An Argument-Annotated Corpus of Scientific Publications"
- Kirschner et al. (2015), "Linking the Thoughts"
- GraphEval (ICLR 2025)
"""

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Node types in the argumentation graph
NODE_TYPES = ["claim", "premise", "evidence", "limitation", "hypothesis", "method", "result"]

# Edge types (relations) in the argumentation graph
EDGE_TYPES = ["support", "attack", "refinement", "exemplification", "contrast"]


@dataclass
class ArgNode:
    """A node in an argumentation graph."""
    id: str
    node_type: str  # claim, premise, evidence, limitation, etc.
    text: str       # The actual text span from the paper
    section: str    # IMRaD section: introduction, methods, results, discussion
    confidence: float = 1.0  # LLM extraction confidence


@dataclass
class ArgEdge:
    """A directed edge in an argumentation graph."""
    source_id: str
    target_id: str
    edge_type: str  # support, attack, refinement
    confidence: float = 1.0


@dataclass
class ArgumentationGraph:
    """Full argumentation graph extracted from a paper."""
    paper_id: str
    paper_title: str = ""
    nodes: list[ArgNode] = field(default_factory=list)
    edges: list[ArgEdge] = field(default_factory=list)
    extraction_model: str = ""
    extraction_timestamp: str = ""

    @property
    def n_claims(self) -> int:
        return sum(1 for n in self.nodes if n.node_type == "claim")

    @property
    def n_evidence(self) -> int:
        return sum(1 for n in self.nodes if n.node_type == "evidence")

    @property
    def n_premises(self) -> int:
        return sum(1 for n in self.nodes if n.node_type == "premise")

    @property
    def n_limitations(self) -> int:
        return sum(1 for n in self.nodes if n.node_type == "limitation")

    @property
    def n_support_edges(self) -> int:
        return sum(1 for e in self.edges if e.edge_type == "support")

    def to_dict(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "paper_title": self.paper_title,
            "nodes": [
                {"id": n.id, "type": n.node_type, "text": n.text,
                 "section": n.section, "confidence": n.confidence}
                for n in self.nodes
            ],
            "edges": [
                {"source": e.source_id, "target": e.target_id,
                 "type": e.edge_type, "confidence": e.confidence}
                for e in self.edges
            ],
            "extraction_model": self.extraction_model,
            "extraction_timestamp": self.extraction_timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ArgumentationGraph":
        g = cls(
            paper_id=data["paper_id"],
            paper_title=data.get("paper_title", ""),
            extraction_model=data.get("extraction_model", ""),
            extraction_timestamp=data.get("extraction_timestamp", ""),
        )
        g.nodes = [
            ArgNode(id=n["id"], node_type=n["type"], text=n["text"],
                    section=n.get("section", "unknown"),
                    confidence=n.get("confidence", 1.0))
            for n in data["nodes"]
        ]
        g.edges = [
            ArgEdge(source_id=e["source"], target_id=e["target"],
                    edge_type=e["type"], confidence=e.get("confidence", 1.0))
            for e in data["edges"]
        ]
        return g


# System prompt for argumentation graph extraction
EXTRACTION_SYSTEM_PROMPT = """You are an expert in computational argumentation and scientific discourse analysis.
Your task is to extract a structured argumentation graph from scientific paper text.

An argumentation graph represents the logical structure of a paper:
- **Nodes** are argumentative units: claims, premises, evidence, limitations, hypotheses, methods, results
- **Edges** represent relationships: support, attack, refinement, exemplification, contrast

Follow these rules:
1. Extract ALL significant claims, premises, evidence statements, and limitations
2. For each node, identify which IMRaD section it belongs to
3. Connect nodes with directed edges based on argumentative relationships
4. Use the EXACT text from the paper for each node (do not paraphrase)
5. Assign confidence scores (0-1) based on how clearly the argumentative role is expressed
6. Mark nodes that are main/central claims vs supporting claims"""

EXTRACTION_USER_PROMPT_TEMPLATE = """Extract the argumentation graph from the following scientific paper section.

## Paper Title
{paper_title}

## Section: {section_name}

## Section Text
{section_text}

## Instructions
Extract all argumentative units from this section and their relationships.

Return a JSON object with this structure:
{{
  "nodes": [
    {{
      "id": "unique_node_id",
      "type": "claim|premise|evidence|limitation|hypothesis|method|result",
      "text": "exact text from paper",
      "section": "{section_name}",
      "is_main_claim": true/false,
      "confidence": 0.0-1.0
    }}
  ],
  "edges": [
    {{
      "source": "source_node_id",
      "target": "target_node_id",
      "type": "support|attack|refinement|exemplification|contrast",
      "confidence": 0.0-1.0
    }}
  ]
}}

## Example
For a paper claiming "X improves Y", a proper graph would have:
- Evidence nodes (experimental results in Results section)
- Claim nodes (interpretations in Discussion)
- Support edges from evidence to claims
- Limitation nodes with refinement edges to claims they qualify

Return ONLY valid JSON. No additional text."""


def build_extraction_prompt(
    paper_title: str,
    section_name: str,
    section_text: str,
) -> tuple[str, str]:
    """Build system and user prompts for argumentation graph extraction."""
    user_prompt = EXTRACTION_USER_PROMPT_TEMPLATE.format(
        paper_title=paper_title,
        section_name=section_name,
        section_text=section_text[:8000],  # Truncate for context window
    )
    return EXTRACTION_SYSTEM_PROMPT, user_prompt


def parse_llm_response(response_text: str) -> dict:
    """Parse LLM JSON response, handling common formatting issues."""
    # Try direct JSON parse
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response_text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding JSON object between { and }
    brace_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    logger.error(f"Failed to parse LLM response: {response_text[:200]}...")
    return {"nodes": [], "edges": []}


def extract_graph_from_section(
    paper_title: str,
    section_name: str,
    section_text: str,
    llm_client,
    model: str = "gpt-4o",
) -> dict:
    """Extract argumentation graph from a single paper section.

    Args:
        paper_title: Title of the paper
        section_name: IMRaD section name
        section_text: Full text of the section
        llm_client: OpenAI-compatible client
        model: Model name

    Returns:
        dict with nodes and edges from this section
    """
    system_prompt, user_prompt = build_extraction_prompt(
        paper_title, section_name, section_text
    )

    try:
        response = llm_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )
        result_text = response.choices[0].message.content
        return parse_llm_response(result_text or "{}")
    except Exception as e:
        logger.error(f"LLM extraction failed for section {section_name}: {e}")
        return {"nodes": [], "edges": []}


def merge_section_graphs(
    paper_id: str,
    paper_title: str,
    section_graphs: list[dict],
    model: str,
) -> ArgumentationGraph:
    """Merge per-section argumentation graphs into one paper-level graph.

    Re-indexes node IDs to ensure uniqueness across sections.
    """
    graph = ArgumentationGraph(
        paper_id=paper_id,
        paper_title=paper_title,
        extraction_model=model,
    )

    node_counter = 0
    id_mapping: dict[str, str] = {}

    for section_data in section_graphs:
        for node in section_data.get("nodes", []):
            new_id = f"n{node_counter}"
            id_mapping[node["id"]] = new_id
            node_counter += 1

            graph.nodes.append(ArgNode(
                id=new_id,
                node_type=node.get("type", "claim"),
                text=node.get("text", ""),
                section=node.get("section", "unknown"),
                confidence=node.get("confidence", 1.0),
            ))

    for section_data in section_graphs:
        for edge in section_data.get("edges", []):
            src = id_mapping.get(edge["source"])
            tgt = id_mapping.get(edge["target"])
            if src and tgt:
                graph.edges.append(ArgEdge(
                    source_id=src,
                    target_id=tgt,
                    edge_type=edge.get("type", "support"),
                    confidence=edge.get("confidence", 1.0),
                ))

    return graph


def extract_full_paper_graph(
    paper_id: str,
    paper_title: str,
    sections: dict[str, str],
    llm_client,
    model: str = "gpt-4o",
) -> ArgumentationGraph:
    """Extract a complete argumentation graph from all sections of a paper.

    Args:
        paper_id: Unique paper identifier (DOI or key)
        paper_title: Paper title
        sections: Dict mapping section_name → section_text
        llm_client: OpenAI-compatible client
        model: LLM model name

    Returns:
        Complete merged ArgumentationGraph
    """
    section_graphs = []
    for section_name, section_text in sections.items():
        if not section_text.strip():
            continue
        logger.info(f"Extracting from section: {section_name} ({len(section_text)} chars)")
        graph_data = extract_graph_from_section(
            paper_title, section_name, section_text, llm_client, model
        )
        # Tag section name in nodes
        for node in graph_data.get("nodes", []):
            node["section"] = section_name
        section_graphs.append(graph_data)

    merged = merge_section_graphs(paper_id, paper_title, section_graphs, model)
    logger.info(
        f"Extracted graph: {len(merged.nodes)} nodes, "
        f"{len(merged.edges)} edges from {len(section_graphs)} sections"
    )
    return merged


def compute_extraction_stability(
    paper_id: str,
    paper_title: str,
    sections: dict[str, str],
    clients: list,  # list of (client, model_name) tuples
) -> dict:
    """Compute extraction stability across multiple LLMs.

    Returns metrics on node/edge agreement across extraction runs.
    """
    graphs = []
    for client, model in clients:
        g = extract_full_paper_graph(paper_id, paper_title, sections, client, model)
        graphs.append(g)

    if len(graphs) < 2:
        return {"stability": 1.0, "node_jaccard": 1.0, "edge_jaccard": 1.0}

    # Compute pairwise Jaccard similarities on node types and edge types
    node_jaccards = []
    edge_jaccards = []
    for i in range(len(graphs)):
        for j in range(i + 1, len(graphs)):
            types_i = {n.node_type for n in graphs[i].nodes}
            types_j = {n.node_type for n in graphs[j].nodes}
            node_jaccards.append(
                len(types_i & types_j) / len(types_i | types_j) if types_i | types_j else 0
            )

            edge_i = {(e.source_id[:2], e.target_id[:2], e.edge_type) for e in graphs[i].edges}
            edge_j = {(e.source_id[:2], e.target_id[:2], e.edge_type) for e in graphs[j].edges}
            edge_jaccards.append(
                len(edge_i & edge_j) / len(edge_i | edge_j) if edge_i | edge_j else 0
            )

    return {
        "stability": (np.mean(node_jaccards) + np.mean(edge_jaccards)) / 2,
        "node_jaccard": float(np.mean(node_jaccards)),
        "edge_jaccard": float(np.mean(edge_jaccards)),
    }


import numpy as np
