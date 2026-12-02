"""Result figures of the paper (Figs. 2-4) from saved results: python -m paper.figures.

Also called by ``paper.build_assets``. Writes vector PDFs with the file names used by
the manuscript, plus SVG/PNG copies and ``figure_review.pdf``. Figure 1 is a TikZ
drawing (``paper/figures/architecture.tex``).
"""

from __future__ import annotations

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


from genefacet import paths

OUT = paths.PAPER_FIGURES
RUNS = paths.REPLICATIONS / "summary" / "metrics_by_seed.csv"
GENERATED = paths.PAPER_GENERATED
PANEL_SUMMARY = paths.PANEL_RETRIEVAL / "prioritization_summary.csv"
FOCUS = "gnn_ctx_improved_ct"
INK = "#243746"
MUTED = "#526575"
TEAL = "#007F73"
BLUE = "#466D98"
GOLD = "#B87816"
GRAY = "#7C858D"
PURPLE = "#8064A2"
GRID = "#E4E9ED"
GLOBAL = "#9AA3AC"  # light gray: separable from TEAL also under colour-vision deficiency
STYLE = {
    "font.family": "Liberation Sans", "font.size": 10,
    "axes.labelsize": 10, "axes.titlesize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": "#B3BEC6", "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "contextual-heterognn-paper",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}
PDF_META = {"Creator": "paper.figures", "CreationDate": None, "ModDate": None}

# ---- Result-figure template (figures 2-4) ----------------------------------
# Drawn at final print size (text width 6.5 in) so that type renders at 7-8.5 pt.
OURS = "#1F5FAD"        # GeneFacet: the only accent colour
BACKBONE = "#59636E"    # its global backbone (dark grey)
OTHER = "#BAC1C8"       # external representations (light grey)
REF = "#8A6D1F"         # reference lines (GO-semantic similarity)
TEMPLATE = {
    "font.family": "Liberation Sans", "font.size": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.bf": "Liberation Sans:bold",
    "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.edgecolor": "#9AA3AC", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0,
    "xtick.major.size": 2.5, "xtick.color": "#4A5560", "ytick.color": "#1E2A35",
    "text.color": "#1E2A35", "axes.labelcolor": "#1E2A35",
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "contextual-heterognn-paper",
    "figure.facecolor": "white", "savefig.facecolor": "white",
}
METHOD_LABELS = {
    "gnn_ctx_improved_ct": "GeneFacet", "gnn_ctx_target_term": "GeneFacet",
    "gnn_global": "Global backbone", "gnn_global_seed": "Global backbone",
    "scgpt_token": "scGPT", "geneformer_token": "Geneformer", "gene2vec": "Gene2Vec",
    "esm2": "ESM-2", "node2vec": "Node2Vec", "onto2vec": "Onto2Vec",
}


def _method_color(method):
    if method in ("gnn_ctx_improved_ct", "gnn_ctx_target_term"):
        return OURS
    if method in ("gnn_global", "gnn_global_seed"):
        return BACKBONE
    return OTHER


def _panel_letter(ax, letter, title):
    ax.set_title(f"$\\bf{{{letter}}}$   {title}", loc="left", pad=6)


def _hbars(ax, methods, values, errors=None, fmt="{:.3f}", start=0.0, xmax=None, ours_inside=False):
    """Horizontal bars, first method on top, value printed after each bar."""
    y = np.arange(len(methods))
    colors = [_method_color(m) for m in methods]
    ax.barh(y, np.asarray(values) - start, left=start, height=0.64, color=colors, zorder=2)
    if errors is not None:
        for yy, v, e in zip(y, values, errors):
            if e is not None and np.isfinite(e) and e > 0:
                ax.plot([v - e, v + e], [yy, yy], color="#1E2A35", linewidth=0.8, zorder=3)
    span = (xmax if xmax is not None else max(values)) - start
    errs = errors if errors is not None else [0.0] * len(values)
    for yy, v, m, e in zip(y, values, methods, errs):
        e = e if (e is not None and np.isfinite(e)) else 0.0
        if ours_inside and _method_color(m) == OURS:
            ax.text(v - e - 0.015 * span, yy, fmt.format(v), va="center", ha="right", fontsize=7,
                    color="white", weight="bold")
            continue
        ax.text(v + e + 0.015 * span, yy, fmt.format(v), va="center", fontsize=7,
                weight="bold" if _method_color(m) == OURS else "normal")
    ax.set_yticks(y, [METHOD_LABELS.get(m, m) for m in methods])
    for label, m in zip(ax.get_yticklabels(), methods):
        if _method_color(m) == OURS:
            label.set_fontweight("bold")
    ax.set_ylim(len(methods) - 0.45, -0.55)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E6EAEE", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)



def _values(frame, experiment, method, metric, source="all", condition="default"):
    part = frame.loc[
        frame.experiment.eq(experiment) & frame.method.eq(method)
        & frame.metric.eq(metric) & frame.source.eq(source)
        & frame.condition.eq(condition)
    ].sort_values("seed")
    if part.seed.tolist() != [1, 2, 3]:
        raise ValueError(f"Expected three unique runs: {experiment}/{method}/{metric}/{source}/{condition}")
    values = part.value.to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite figure input")
    return values


EMBEDDINGS = ["scgpt_token", "geneformer_token", "gene2vec", "esm2", "node2vec", "onto2vec"]


def source_comparison(means):
    """Recall@100 of every representation in each resource (heatmap, row-normalized colour)."""
    groups = [("Curated\ndisease genes", ["gencc", "orphanet", "panels"]),
              ("Phenotypes", ["hpo"]),
              ("Variants and\nassociations", ["gwas", "clinvar", "phewas"])]
    names = {"gencc": "GenCC", "orphanet": "Orphanet", "panels": "Genomics England",
             "hpo": "HPO", "gwas": "GWAS", "clinvar": "ClinVar", "phewas": "PheWAS"}
    methods = ["gnn_ctx_improved_ct", "gnn_global", *EMBEDDINGS]
    table = means.pivot_table(index="source", columns="scorer", values="recall@100_mean")
    counts = means.drop_duplicates("source").set_index("source")["n"]
    if missing := set(methods) - set(table.columns):
        raise ValueError(f"Benchmark means lack {sorted(missing)}")
    rows = [s for _, members in groups for s in members]
    values = table.loc[rows, methods].to_numpy(float)
    rel = values / values.max(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 2.75))
    fig.subplots_adjust(left=0.30, right=0.995, top=0.82, bottom=0.03)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#F4F7FB", "#9DBBDF", "#1F5FAD"])
    ax.imshow(rel, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        best = int(np.argmax(values[i]))
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if rel[i, j] > 0.72 else "#1E2A35",
                    weight="bold" if j == best else "normal")
    ax.add_patch(patches.Rectangle((-0.5, -0.5), 1, len(rows), fill=False, edgecolor="#1E2A35", linewidth=1.0))
    heads = {"gnn_ctx_improved_ct": "GeneFacet", "gnn_global": "Global\nbackbone"}
    ax.set_xticks(range(len(methods)), [heads.get(m, METHOD_LABELS[m]) for m in methods], rotation=0)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_yticks(range(len(rows)), [f"{names[s]} ({int(counts[s]):,})" for s in rows])
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    start = 0
    for label, members in groups:
        end = start + len(members)
        ax.text(-0.36, (start + end - 1) / 2, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7.5, color="#4A5560", linespacing=1.1)
        if end < len(rows):
            ax.axhline(end - 0.5, color="white", linewidth=3)
        start = end
    return fig


def panel_retrieval(_frame=None):
    """Genomics England panels: Recall@100 and Recall@500 for every representation."""
    summary = pd.read_csv(PANEL_SUMMARY)
    summary = summary[summary.candidate_pool.eq("all_graph")]
    methods = ["gnn_ctx_improved_ct", "gnn_global", *EMBEDDINGS]
    sizes = [5, 10, 20]
    mean = summary.groupby(["seed_size", "scorer"])[["recall@100_mean", "recall@500_mean"]].mean()
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.2), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.93, bottom=0.07, hspace=0.42, wspace=0.12)
    letters = iter("abcdef")
    for r, (metric, xmax, label) in enumerate([("recall@100_mean", 0.15, "Recall@100"),
                                               ("recall@500_mean", 0.30, "Recall@500")]):
        for c, size in enumerate(sizes):
            ax = axes[r, c]
            vals = [mean.loc[(size, m), metric] for m in methods]
            _hbars(ax, methods, vals, xmax=xmax)
            ax.set_xlim(0, xmax * 1.12)
            ax.xaxis.set_major_locator(MultipleLocator(0.05 if xmax < 0.2 else 0.1))
            _panel_letter(ax, next(letters), f"{label}, {size} seeds")
    return fig


def go_recovery(frame):
    """Recovery of masked GO annotations (three masked graphs)."""
    methods = ["gnn_ctx_target_term", "gnn_global_seed", "scgpt_token", "geneformer_token", "gene2vec", "esm2"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.86, bottom=0.17, wspace=0.12)
    for ax, (metric, letter, title, start, xmax) in zip(axes, [
        ("auroc", "a", "AUROC", 0.5, 0.95), ("recall@100", "b", "Recall@100", 0.0, 0.25)], strict=True):
        vals, errs = [], []
        for m in methods:
            v = _values(frame, "go_holdout", m, metric, "go")
            vals.append(v.mean()); errs.append(v.std(ddof=1))
        _hbars(ax, methods, vals, errors=errs, start=start, xmax=xmax, ours_inside=True)
        ref = np.mean([_values(frame, "go_holdout", m, metric, "go").mean() for m in ("resnik", "lin")])
        ax.axvline(ref, color=REF, linestyle=(0, (3, 2)), linewidth=0.9, zorder=4)
        ax.text(ref, -0.75, "GO semantic\n(Resnik, Lin)", ha="center", va="bottom", fontsize=6.5,
                color=REF, linespacing=1.0)
        ax.set_xlim(start, xmax)
        _panel_letter(ax, letter, title)
        ax.title.set_position((0, 1.12))
    return fig


def build_figures():
    """Render only figures, preserving all saved results and manuscript tables."""
    frame = pd.read_csv(RUNS)
    means = pd.read_csv(GENERATED / "l5_v2_source_means.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    # Figure 1 (architecture) is a TikZ drawing: paper/figures/architecture.tex.
    renderers = [
        ("panel_retrieval_replication", lambda: panel_retrieval()),
        ("l5_v2_source_deltas", lambda: source_comparison(means)),
        ("go_holdout_comparison", lambda: go_recovery(frame)),
    ]
    with plt.rc_context(STYLE), PdfPages(OUT / "figure_review.pdf", metadata=PDF_META) as review:
        for name, render in renderers:
            with plt.rc_context(TEMPLATE):
                fig = render()
            fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.12, metadata=PDF_META)
            fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.12,
                        metadata={"Date": None, "Creator": "paper.figures"})
            fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.12, dpi=300)
            review.savefig(fig, bbox_inches="tight", pad_inches=0.12)
            plt.close(fig)
            print(f"[figures] {name}: PDF, SVG, PNG")
    manifest = {
        "renderer": "paper.figures",
        "inputs": [{"path": paths.rel(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in [RUNS, PANEL_SUMMARY, GENERATED / "l5_v2_source_means.csv"]],
        "figures": [name for name, _ in renderers],
        "intervals": {"go_holdout_comparison": "sample SD across three masked graphs"},
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"[figures] review: {paths.rel(OUT / 'figure_review.pdf')}")


if __name__ == "__main__":
    build_figures()
