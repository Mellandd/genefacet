"""PanelApp version history around the GO snapshot: python -m experiments.panelapp_history.

This is how the pinned snapshot in ``data/resources/panelapp`` was obtained (run on
2026-10-06). For each of the 16 local Genomics England panels it finds the panel
version at the GO/GAF snapshot date (2024-11-04; latest retrievable version created
on or before it) and the current version, and counts seeds and later-curated genes.

The current version depends on the day the script is run, so re-running it queries
the live API and yields a newer snapshot. Outputs go to ``--output`` (default
``data/external/panelapp_snapshot``) and raw API responses to
``data/external/panelapp_cache``; the paper's temporal test reads the pinned copy.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from genefacet import paths
from genefacet.evaluation.hpo_evaluation import _build_graph_arrays
from genefacet.evaluation.utils import load_graph


API = "https://panelapp.genomicsengland.co.uk/api/v1"
CACHE = paths.EXTERNAL / "panelapp_cache"
CUTOFF = "2024-11-04T23:59:59Z"  # GAF snapshot used to build the graph
STATUS = {"3": "green", "2": "amber", "1": "red", "0": "red"}


def get(url, cache_file, sleep):
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "genefacet research (panel history)",
                                                       "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
            break
        except Exception as exc:  # noqa: BLE001 - retry any network error
            if getattr(exc, "code", None) == 404:
                data = None
                break
            if attempt == 7:
                raise
            # 429: honour Retry-After when given, otherwise back off for a minute or more.
            retry_after = getattr(exc, "headers", None) and exc.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else (
                60 * (attempt + 1) if getattr(exc, "code", None) == 429 else 5 * (attempt + 1))
            print(f"  retry in {wait:.0f}s {url}: {exc}", flush=True)
            time.sleep(wait)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    time.sleep(sleep)
    return data


def list_panels(sleep):
    panels, url, page = [], f"{API}/panels/", 1
    while url:
        d = get(url, CACHE / f"panels_page{page}.json", sleep)
        panels += d["results"]
        url, page = d["next"], page + 1
    return panels


def version_at(pid, current, cutoff, sleep):
    """Latest existing panel version created on or before ``cutoff`` (None if none).

    The activity log is unreliable for some panels (versions that cannot be
    retrieved), so versions are probed directly: binary search on the minor
    number within a major (creation dates increase with the version), moving to
    the previous major when ``major.0`` is already after the cutoff.
    """
    def created(v):
        d = get(f"{API}/panels/{pid}/?version={v}", CACHE / f"{pid}_v{v}.json", sleep)
        return None if d is None else d["version_created"]

    major, minor = (int(x) for x in current.split("."))
    if created(current) <= cutoff:
        return current
    while major >= 0:
        c0 = created(f"{major}.0")
        if c0 is not None and c0 <= cutoff:
            hi = minor
            if hi is None:  # unknown top of a previous major: exponential probe
                hi = 1
                while created(f"{major}.{hi}") is not None:
                    hi *= 2
            lo = 0  # invariant: major.lo exists and was created <= cutoff
            while lo < hi:
                mid = (lo + hi + 1) // 2
                c = created(f"{major}.{mid}")
                if c is not None and c <= cutoff:
                    lo = mid
                else:
                    hi = mid - 1
            return f"{major}.{lo}"
        major, minor = major - 1, None
    return None


def gene_status(panel_json):
    """{symbol: status} for gene entities of one panel version."""
    out = {}
    for g in panel_json.get("genes", []):
        sym = g["gene_data"]["gene_symbol"]
        out[sym] = STATUS.get(str(g["confidence_level"]), "red")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", default=CUTOFF)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--output", default=str(paths.EXTERNAL / "panelapp_snapshot"))
    args = parser.parse_args()
    output = Path(args.output)

    data = load_graph(paths.GRAPH)
    ga = _build_graph_arrays(data.cpu())
    idx = data.gene_to_idx
    go_degree = pd.DataFrame({"g": ga.gk_src, "t": ga.gk_dst}).drop_duplicates().groupby("g").size()
    local = {p.stem for p in paths.PANELS_DIR.glob("*.tsv")}

    # Local file names replace "/" with "_".
    panels = [p for p in list_panels(args.sleep) if p["name"].replace("/", "_") in local]
    missing = sorted(local - {p["name"].replace("/", "_") for p in panels})
    if missing:
        print(f"Local panels not found in PanelApp by name: {missing}", flush=True)
    print(f"{len(panels)} panels", flush=True)

    summary, genes = [], []
    for i, p in enumerate(panels, 1):
        pid = p["id"]
        v_now = p["version"]
        v_cut = version_at(pid, v_now, args.cutoff, args.sleep)
        if v_cut is None:
            summary.append({"panel_id": pid, "name": p["name"], "note": "no version before cutoff"})
            continue
        v_cut_date = get(f"{API}/panels/{pid}/?version={v_cut}", CACHE / f"{pid}_v{v_cut}.json",
                         args.sleep)["version_created"][:10]
        cut = gene_status(get(f"{API}/panels/{pid}/?version={v_cut}", CACHE / f"{pid}_v{v_cut}.json", args.sleep))
        now = gene_status(get(f"{API}/panels/{pid}/?version={v_now}", CACHE / f"{pid}_v{v_now}.json", args.sleep))
        seeds = sorted(g for g, s in cut.items() if s == "green")
        new = sorted(g for g, s in now.items() if s == "green" and cut.get(g) != "green")
        dropped = sorted(g for g in seeds if now.get(g) != "green")
        for g in new:
            gi = idx.get(g)
            genes.append({"panel_id": pid, "panel": p["name"], "gene": g,
                          "status_at_cutoff": cut.get(g, "absent"), "in_graph": gi is not None,
                          "go_degree": int(go_degree.get(gi, 0)) if gi is not None else np.nan})
        seeds_in = [g for g in seeds if g in idx]
        new_in = [g for g in new if g in idx]
        summary.append({
            "panel_id": pid, "name": p["name"], "disease_group": p.get("disease_group"),
            "types": ";".join(t["slug"] for t in p.get("types", [])),
            "local": p["name"].replace("/", "_") in local, "cutoff_version": v_cut, "cutoff_version_date": v_cut_date,
            "current_version": v_now, "current_date": p.get("version_created", "")[:10],
            "n_seeds": len(seeds), "n_seeds_in_graph": len(seeds_in),
            "n_new_green": len(new), "n_new_absent_at_cutoff": sum(cut.get(g) is None for g in new),
            "n_new_promoted": sum(cut.get(g) in ("amber", "red") for g in new),
            "n_new_in_graph": len(new_in),
            "n_new_in_graph_with_go": sum(go_degree.get(idx[g], 0) > 0 for g in new_in),
            "n_dropped_green": len(dropped), "note": "",
        })
        if i % 25 == 0:
            print(f"[{i}/{len(panels)}] {p['name']}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(summary)
    s.to_csv(output / "panel_summary.csv", index=False)
    pd.DataFrame(genes).to_csv(output / "new_green_genes.csv", index=False)
    (output / "metadata.json").write_text(json.dumps({
        "api": API, "cutoff": args.cutoff, "n_panels": len(panels),
        "cutoff_version": "latest retrievable version whose version_created is on or before the cutoff",
        "seeds": "Green (confidence_level 3) genes at the cutoff version",
        "targets": "Green genes at the current version that were not Green at the cutoff",
        "graph": paths.rel(paths.GRAPH),
        "retrieved": time.strftime("%Y-%m-%d"),
    }, indent=2) + "\n")
    ok = s[s.note == ""]
    print(ok.sort_values("n_new_in_graph", ascending=False)
          [["name", "n_seeds_in_graph", "n_new_green", "n_new_absent_at_cutoff", "n_new_promoted",
            "n_new_in_graph", "local"]].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
