"""Hyperparameters of GeneFacet (backbone + contextual head).

The graph has four node types: gene, term (GO), tissue (GTEx) and cell_type
(Cell Ontology / Tabula Sapiens). Defaults are the values used in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    """All hyperparameters for backbone + contextual head."""

    # --------------- Architecture ---------------
    d_model: int = 256
    num_gnn_layers: int = 2
    num_heads_gat: int = 4  # heads for TransformerConv on gene-tissue/cell_type
    num_heads_context: int = 4  # heads for cross-attention contextual head
    num_context_layers: int = 2  # cross-attention layers
    dropout: float = 0.1
    temperature: float = 0.07  # InfoNCE temperature

    # --------------- Input dimensions (fixed by graph) ---------------
    term_input_dim: int = 768
    gene_input_dim: int = 15
    tissue_input_dim: int = 768
    cell_type_input_dim: int = 768
    edge_attr_dim: int = 2  # [log_tpm, tau]

    # --------------- Training ---------------
    lr_backbone: float = 1e-3
    lr_context: float = 1e-4
    weight_decay: float = 1e-5
    num_negatives: int = 64  # negatives per positive in InfoNCE
    seed: int = 42

    # Phase epochs
    epochs_phase1: int = 100
    epochs_phase2: int = 200

    # Context sampling
    context_tissues_range: List[int] = field(default_factory=lambda: [1, 10])
    context_celltypes_range: List[int] = field(default_factory=lambda: [3, 20])
    context_terms_range: List[int] = field(default_factory=lambda: [5, 50])
    n_contexts_per_epoch: int = 128

    # Loss weights (Phase 2)
    lambda_ctx_contrastive: float = 1.0
    lambda_ctx_discrimination: float = 0.5
    lambda_ctx_similarity: float = 0.3
    discrimination_margin: float = 0.1

    # Term-term relations to collapse into ("term", "go_rel", "term")
    term_term_relations: List[str] = field(
        default_factory=lambda: [
            "is_a",
            "part_of",
            "regulates",
            "has_part",
            "negatively_regulates",
            "positively_regulates",
            "occurs_in",
            "happens_during",
            "ends_during",
            "rev_is_a",
            "rev_part_of",
            "rev_regulates",
            "rev_has_part",
            "rev_negatively_regulates",
            "rev_positively_regulates",
            "rev_occurs_in",
            "rev_happens_during",
            "rev_ends_during",
        ]
    )

    # Cell-type--cell-type relations to collapse into ("cell_type", "cl_rel", "cell_type")
    cl_relations: List[str] = field(
        default_factory=lambda: [
            "is_a",
            "BFO:0000050",
            "BFO:0000051",
            "RO:0001000",
            "RO:0002103",
            "RO:0002120",
            "RO:0002130",
            "RO:0002134",
            "RO:0002202",
            "RO:0002203",
            "RO:0002207",
            "RO:0002210",
            "RO:0002220",
            "RO:0002387",
            "RO:0002388",
            "rev_is_a",
            "rev_BFO:0000050",
            "rev_BFO:0000051",
            "rev_RO:0001000",
            "rev_RO:0002103",
            "rev_RO:0002120",
            "rev_RO:0002130",
            "rev_RO:0002134",
            "rev_RO:0002202",
            "rev_RO:0002203",
            "rev_RO:0002207",
            "rev_RO:0002210",
            "rev_RO:0002220",
            "rev_RO:0002387",
            "rev_RO:0002388",
        ]
    )
