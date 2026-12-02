"""How distinct are context tokens? python -m experiments.analyses.context_tokens.

For tissue, cell-type and GO-term nodes, reports the mean off-diagonal cosine
similarity and the participation ratio (effective dimensionality) of their
PubMedBERT input features and of their cached backbone embeddings, which are
the keys and values the contextual head attends to.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from genefacet import paths
from genefacet.evaluation.utils import load_graph, load_model

GRAPH = paths.GRAPH
CHECKPOINT = paths.PRIMARY_CKPT
OUTPUT = paths.ANALYSES
MAX_NODES = 3000  # subsample large node types for the pairwise matrix


def describe(x: torch.Tensor, rng: np.random.Generator) -> dict:
    if x.size(0) > MAX_NODES:
        x = x[torch.from_numpy(rng.choice(x.size(0), MAX_NODES, replace=False))]
    e = F.normalize(x.float(), dim=-1)
    sim = e @ e.T
    off = sim[~torch.eye(sim.size(0), dtype=torch.bool)]
    centred = x.float() - x.float().mean(0)
    eig = torch.linalg.svdvals(centred) ** 2
    return {"n": x.size(0), "mean_cos": off.mean().item(), "p05_cos": off.quantile(0.05).item(),
            "min_cos": off.min().item(), "participation_ratio": (eig.sum() ** 2 / (eig ** 2).sum()).item()}


@torch.no_grad()
def main():
    rng = np.random.default_rng(0)
    data = load_graph(GRAPH)
    model = load_model(CHECKPOINT, device="cpu")
    h = model.encode_global(data)
    rows = []
    for node_type in ("tissue", "cell_type", "term"):
        rows.append({"node_type": node_type, "space": "input (PubMedBERT)", **describe(data[node_type].x, rng)})
        rows.append({"node_type": node_type, "space": "backbone output", **describe(h[node_type], rng)})
    out = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT / "context_token_distinctness.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
