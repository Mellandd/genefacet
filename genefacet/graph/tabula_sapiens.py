"""Tabula Sapiens gene x cell-type expression weights.

Cells are grouped by Cell Ontology ID (CL terms of the CL subgraph with at least
``min_cells`` cells). Expression is ``log(1 + mean counts)`` per gene and cell
type; ``tau`` is the specificity index across cell types. Genes expressed in
fewer than ``min_celltypes`` cell types are dropped. The sparse matrix is read
column by column from the H5AD file, so the 45 GB dataset never has to fit in
memory.
"""

from __future__ import annotations

import argparse
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from genefacet import paths

H5AD_URL = "https://datasets.cellxgene.cziscience.com/5a495302-b7cd-4bf9-853e-95627b00bb03.h5ad"


def _gene_columns(adata, universe: set) -> tuple[np.ndarray, list[str]]:
    names = (adata.var["feature_name"] if "feature_name" in adata.var.columns else adata.var_names)
    names = np.asarray(names.astype(str))
    mask = np.array([n in universe for n in names])
    if mask.sum() == 0:
        names = np.asarray(adata.var_names.astype(str))
        mask = np.array([n in universe for n in names])
    cols = np.where(mask)[0]
    return cols, [names[i] for i in cols]


def build_celltype_weights(
    h5ad: Path = paths.TABULA_SAPIENS_H5AD,
    output: Path = paths.CELLTYPE_WEIGHTS,
    min_cells: int = 10,
    min_celltypes: int = 50,
) -> pd.DataFrame:
    import anndata
    import h5py

    if not h5ad.exists():
        h5ad.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["wget", "-q", "--show-progress", "-O", str(h5ad), H5AD_URL], check=True)

    adata = anndata.read_h5ad(str(h5ad), backed="r")
    with open(paths.GENE_UNIVERSE, "rb") as fh:
        universe = set(pickle.load(fh))
    gene_cols, gene_symbols = _gene_columns(adata, universe)
    print(f"[tabula] {adata.n_obs} cells, {len(gene_cols)} of {len(universe)} universe genes matched")

    obs_cl = adata.obs["cell_type_ontology_term_id"].values
    cl_terms = set(torch.load(paths.CL_GRAPH, map_location="cpu", weights_only=False).name_to_idx)
    unique_cl, counts = np.unique(obs_cl, return_counts=True)
    valid_cl = unique_cl[np.isin(unique_cl, list(cl_terms)) & (counts >= min_cells)]
    cl_to_col = {cl_id: i for i, cl_id in enumerate(valid_cl)}
    n_cells_per_ct = np.array([int(np.sum(obs_cl == cl_id)) for cl_id in valid_cl])
    print(f"[tabula] {len(valid_cl)} cell types with >= {min_cells} cells")

    sums = np.zeros((len(gene_cols), len(valid_cl)), dtype=np.float64)
    with h5py.File(str(h5ad), "r") as f:  # CSC matrix: one contiguous slice per gene
        indptr = f["X"]["indptr"][:]
        values_ds, rows_ds = f["X"]["data"], f["X"]["indices"]
        for g, col in enumerate(gene_cols):
            start, end = int(indptr[col]), int(indptr[col + 1])
            if start == end:
                continue
            for cl_id, val in zip(obs_cl[rows_ds[start:end]], values_ds[start:end]):
                if cl_id in cl_to_col:
                    sums[g, cl_to_col[cl_id]] += val
            if (g + 1) % 5000 == 0:
                print(f"  [stream] {g + 1}/{len(gene_cols)} genes")

    expr_log = np.log1p(sums / np.maximum(n_cells_per_ct.reshape(1, -1), 1)).astype(np.float32)
    keep = (expr_log > 0).sum(axis=1) >= min_celltypes
    with np.errstate(divide="ignore", invalid="ignore"):
        xhat = expr_log / expr_log.max(axis=1).reshape(-1, 1)
    xhat[~np.isfinite(xhat)] = 0.0
    tau = (1 - xhat).sum(axis=1) / max(len(valid_cl) - 1, 1)

    gene_i, ct_i = np.nonzero(keep[:, None] & (expr_log > 0))  # row-major: gene, then cell type
    df = pd.DataFrame({
        "Description": np.asarray(gene_symbols, dtype=object)[gene_i],
        "CL_ID": valid_cl[ct_i],
        "e_expr_log1p": expr_log[gene_i, ct_i],
        "tissue_specificity_tau": tau[gene_i],
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"[tabula] {int(keep.sum())} genes in >= {min_celltypes} cell types, {len(df)} edges -> {paths.rel(output)}")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min-cells", type=int, default=10)
    p.add_argument("--min-celltypes", type=int, default=50)
    args = p.parse_args()
    build_celltype_weights(min_cells=args.min_cells, min_celltypes=args.min_celltypes)
