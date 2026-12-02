"""Statistical helpers for evaluation ablations."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def finite_array(values: Iterable[float]) -> np.ndarray:
    """Return a 1-D float array with non-finite values removed."""
    arr = np.asarray(list(values), dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def bootstrap_ci(
    values: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap a confidence interval for the mean of finite values."""
    vals = finite_array(values)
    if vals.size == 0:
        return float("nan"), float("nan")
    if vals.size == 1 or n_bootstrap <= 0:
        mean = float(vals.mean())
        return mean, mean

    rng = np.random.default_rng(seed)
    samples = rng.choice(vals, size=(int(n_bootstrap), vals.size), replace=True)
    means = samples.mean(axis=1)
    alpha = 1.0 - float(ci)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def paired_delta_stats(
    baseline: Iterable[float],
    variant: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Compute paired delta statistics for variant - baseline.

    Non-finite pairs are dropped. Positive deltas mean the variant improves over
    the baseline for metrics where larger is better.
    """
    b = np.asarray(list(baseline), dtype=float).reshape(-1)
    v = np.asarray(list(variant), dtype=float).reshape(-1)
    n = min(b.size, v.size)
    b = b[:n]
    v = v[:n]
    mask = np.isfinite(b) & np.isfinite(v)
    b = b[mask]
    v = v[mask]

    out = {
        "n": int(b.size),
        "baseline_mean": float("nan"),
        "variant_mean": float("nan"),
        "delta_mean": float("nan"),
        "delta_ci_low": float("nan"),
        "delta_ci_high": float("nan"),
        "p_ttest_rel": float("nan"),
        "p_wilcoxon": float("nan"),
        "cohen_dz": float("nan"),
    }
    if b.size == 0:
        return out

    delta = v - b
    out["baseline_mean"] = float(b.mean())
    out["variant_mean"] = float(v.mean())
    out["delta_mean"] = float(delta.mean())
    out["delta_ci_low"], out["delta_ci_high"] = bootstrap_ci(
        delta, n_bootstrap=n_bootstrap, ci=ci, seed=seed
    )

    if b.size >= 2:
        try:
            out["p_ttest_rel"] = float(stats.ttest_rel(v, b, nan_policy="omit").pvalue)
        except Exception:
            pass
        try:
            if np.any(delta != 0):
                out["p_wilcoxon"] = float(stats.wilcoxon(v, b, zero_method="wilcox").pvalue)
            else:
                out["p_wilcoxon"] = 1.0
        except Exception:
            pass
        sd = float(delta.std(ddof=1))
        if sd > 0:
            out["cohen_dz"] = float(delta.mean() / sd)
    elif b.size == 1:
        out["p_ttest_rel"] = 1.0 if delta[0] == 0 else float("nan")
        out["p_wilcoxon"] = 1.0 if delta[0] == 0 else float("nan")

    return out


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    adj = np.full(p.shape, np.nan, dtype=float)
    mask = np.isfinite(p)
    if not mask.any():
        return adj

    vals = p[mask]
    order = np.argsort(vals)
    ranked = vals[order]
    m = float(len(ranked))
    q = ranked * m / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    restored = np.empty_like(q)
    restored[order] = q
    adj[mask] = restored
    return adj


def add_multipletest_columns(
    df: pd.DataFrame,
    *,
    p_cols: Sequence[str] = ("p_ttest_rel", "p_wilcoxon"),
    group_cols: Sequence[str] = ("dataset", "metric"),
) -> pd.DataFrame:
    """Add Bonferroni and BH corrections for p-value columns.

    Corrections are applied within ``group_cols`` when those columns exist;
    otherwise each p-value column is corrected across the full table.
    """
    out = df.copy()
    groups = [c for c in group_cols if c in out.columns]

    def _apply(idx: pd.Index, col: str) -> None:
        vals = out.loc[idx, col].astype(float)
        finite = vals[np.isfinite(vals)]
        m = max(int(finite.size), 1)
        out.loc[idx, f"{col}_bonferroni"] = np.minimum(vals * m, 1.0)
        out.loc[idx, f"{col}_bh"] = benjamini_hochberg(vals.to_numpy())

    for col in p_cols:
        if col not in out.columns:
            continue
        out[f"{col}_bonferroni"] = np.nan
        out[f"{col}_bh"] = np.nan
        if groups:
            for _, sub in out.groupby(groups, dropna=False):
                _apply(sub.index, col)
        else:
            _apply(out.index, col)
    return out
