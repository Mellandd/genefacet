"""GTEx v11 gene-tissue expression weights.

GTEx sub-tissue columns are mapped onto the 45 NCI Thesaurus tissue labels
(sub-regions averaged), expression is ``log(1 + median TPM)`` and ``tau`` is the
tissue-specificity index of each gene across the mapped tissues.
"""

from __future__ import annotations

import pickle
import re

import numpy as np
import pandas as pd

from genefacet import paths

# GTEx v11 cell-type-resolved columns without a direct NCI match.
MANUAL_MAP = {
    "Colon_Transverse_Mixed_Cell": "Colon - Transverse",
    "Colon_Transverse_Mucosa": "Colon - Transverse",
    "Colon_Transverse_Muscularis": "Colon - Transverse",
    "Liver_Hepatocyte": "Liver",
    "Liver_Mixed_Cell": "Liver",
    "Liver_Portal_Tract": "Liver",
    "Pancreas_Acini": "Pancreas",
    "Pancreas_Islets": "Pancreas",
    "Pancreas_Mixed_Cell": "Pancreas",
    "Small_Intestine_Terminal_Ileum_Lymphoid_Aggregate": "Small Intestine - Terminal Ileum",
    "Small_Intestine_Terminal_Ileum_Mixed_Cell": "Small Intestine - Terminal Ileum",
    "Stomach_Mixed_Cell": "Stomach",
    "Stomach_Mucosa": "Stomach",
    "Stomach_Muscularis": "Stomach",
}


def normalize_tissue(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def build_gtex_weights() -> pd.DataFrame:
    data = pd.read_csv(paths.GTEX_MEDIAN_TPM, sep="\t", skiprows=2, compression="gzip")
    if "Name" in data.columns:
        data = data.drop(columns=["Name"])
    with open(paths.GENE_UNIVERSE, "rb") as fh:
        universe = pickle.load(fh)
    data = data[data["Description"].isin(universe)].reset_index(drop=True)

    nci_map = {normalize_tissue(t): t for t in pd.read_csv(paths.NCI_TISSUES)["Tissue"]}
    mapped_cols = {}
    for col in (c for c in data.columns if c != "Description"):
        if col in MANUAL_MAP:
            mapped_cols[col] = MANUAL_MAP[col]
        elif (key := normalize_tissue(col.replace("_", " "))) in nci_map:
            mapped_cols[col] = nci_map[key]

    expr = data[list(mapped_cols)].rename(columns=mapped_cols)
    expr["Description"] = data["Description"]
    expr = expr.groupby("Description", sort=False).mean(numeric_only=True)
    expr = expr.T.groupby(level=0).mean().T  # average sub-regions mapped to the same tissue
    e_expr = np.log1p(expr.astype(float))

    n_tissues = e_expr.shape[1]
    max_expr = e_expr.max(axis=1)
    xhat = e_expr.div(max_expr.replace(0, np.nan), axis=0)
    tau = ((1 - xhat).sum(axis=1) / (n_tissues - 1)).fillna(0.0)

    long = e_expr.reset_index().melt(id_vars="Description", var_name="Tissue", value_name="e_tpm_log1p")
    long["tissue_specificity_tau"] = long["Description"].map(tau)
    long.to_csv(paths.GTEX_WEIGHTS, index=False)
    print(f"[gtex] {n_tissues} tissues, {len(long)} gene-tissue rows -> {paths.rel(paths.GTEX_WEIGHTS)}")
    return long


if __name__ == "__main__":
    build_gtex_weights()
