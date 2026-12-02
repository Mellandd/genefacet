"""Do gene embeddings encode genomic proximity? python -m experiments.analyses.genomic_proximity.

Compares cosine similarity of gene pairs on the same chromosome within 1 Mb (and
1-5 Mb) with random pairs, as an AUROC so that representations are comparable. Positional
gene sets (ClinVar CNVs) favour representations where neighbours are similar.
"""

import gzip
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from genefacet import paths
from genefacet.evaluation.utils import load_graph, load_model

GTF = paths.ENSEMBL_GTF
GRAPH = paths.GRAPH
CHECKPOINT = paths.PRIMARY_CKPT
EXTRA = {name: paths.EXTERNAL_EMBEDDINGS[name] for name in ("scgpt", "geneformer", "gene2vec", "esm2")}
OUTPUT = paths.ANALYSES
WINDOWS = [(0, 1e6), (1e6, 5e6)]
N_PAIRS = 200_000


def gene_positions() -> pd.DataFrame:
    rows = []
    name_re = re.compile(r'gene_name "([^"]+)"')
    with gzip.open(GTF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            f = line.split("\t", 9)
            if f[2] != "gene":
                continue
            m = name_re.search(f[8])
            if m:
                rows.append((m.group(1), f[0], (int(f[3]) + int(f[4])) / 2))
    return pd.DataFrame(rows, columns=["symbol", "chrom", "mid"]).drop_duplicates("symbol", keep=False)


def pair_cos(emb: torch.Tensor, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    keep = ((emb[a].abs().sum(1) > 0) & (emb[b].abs().sum(1) > 0)).numpy()  # skip zero-filled genes
    e = F.normalize(emb, dim=-1)
    return (e[a[keep]] * e[b[keep]]).sum(1).numpy()


def main():
    rng = np.random.default_rng(0)
    data = load_graph(GRAPH)
    pos = gene_positions()
    pos = pos[pos.symbol.isin(data.gene_to_idx)].assign(idx=lambda d: d.symbol.map(data.gene_to_idx))
    model = load_model(CHECKPOINT, device="cpu")
    with torch.no_grad():
        global_emb = model.encode_global(data)["gene"].cpu()
    embs = {"gnn_global": global_emb}
    embs.update({k: torch.load(v, map_location="cpu", weights_only=True).float() for k, v in EXTRA.items()})

    pairs = {}
    for lo, hi in WINDOWS:
        a_all, b_all = [], []
        for _, chrom in pos.sort_values("mid").groupby("chrom"):
            mid, idx = chrom.mid.to_numpy(), chrom.idx.to_numpy()
            for i in range(len(mid)):
                j = np.arange(i + 1, len(mid))
                d = mid[j] - mid[i]
                sel = j[(d > lo) & (d <= hi)]
                a_all.append(np.full(len(sel), idx[i])); b_all.append(idx[sel])
        a, b = np.concatenate(a_all), np.concatenate(b_all)
        take = rng.choice(len(a), min(N_PAIRS, len(a)), replace=False)
        pairs[f"{lo/1e6:g}-{hi/1e6:g} Mb"] = (a[take], b[take])
    idx = pos.idx.to_numpy()
    pairs["random"] = (rng.choice(idx, N_PAIRS), rng.choice(idx, N_PAIRS))

    # Cosine scales differ between spaces, so compare near and random pairs by AUROC.
    rows = []
    for name, e in embs.items():
        cos = {k: pair_cos(e, *p) for k, p in pairs.items()}
        row = {"representation": name, **{f"mean_cos {k}": v.mean() for k, v in cos.items()}}
        for k in pairs:
            if k != "random":
                y = np.r_[np.ones(len(cos[k])), np.zeros(len(cos["random"]))]
                row[f"AUROC {k} vs random"] = roc_auc_score(y, np.r_[cos[k], cos["random"]])
        rows.append(row)
    out = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT / "genomic_proximity_similarity.csv", index=False)
    print(f"{len(pos)} graph genes with GRCh38 positions")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
