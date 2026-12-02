"""Normalized gene-set catalog helpers for Level 5 prioritization.

The catalog is intentionally simple and file based:

* ``gene_sets.csv`` has one row per benchmark set.
* ``gene_set_members.csv`` has one row per raw gene membership.
* ``source_manifest.json`` records which sources were loaded or skipped.

No downloader is implemented here. External sources are read from local files
when provided, and sources that require credentials or licensed access are
reported as skipped in the manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import pandas as pd
from torch_geometric.data import HeteroData

from .hpo_evaluation import load_hpo_phenotypes
from .utils import load_panels


CATALOG_SET_COLUMNS = [
    "set_id",
    "source",
    "name",
    "disease_id",
    "evidence_type",
    "n_genes_raw",
    "n_genes_in_graph",
    "source_version",
]
CATALOG_MEMBER_COLUMNS = [
    "set_id",
    "gene_symbol",
    "raw_symbol",
    "in_graph",
    "evidence_level",
]

GENCC_ALLOWED_CLASSIFICATIONS = {"Definitive", "Strong", "Moderate", "Supportive"}
GENCC_EXCLUDED_CLASSIFICATIONS = {"Limited", "Disputed", "Refuted", "No Known"}

DEFAULT_SOURCE_URLS = {
    "panels": "https://panelapp.genomicsengland.co.uk/panels/",
    "hpo": "https://hpo.jax.org/data/annotations",
    "gencc": "https://search.thegencc.org/download/action/submissions-export-tsv",
    "clinvar": "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/",
    "gwas": "https://www.ebi.ac.uk/gwas/docs/file-downloads",
    "phewas": "https://phewascatalog.org/downloads",
    "finngen": "https://www.finngen.fi/en/access_results",
    "omim": "https://omim.org/downloads",
    "orphanet": "https://www.orphadata.com/",
}


@dataclass(frozen=True)
class Catalog:
    """In-memory normalized catalog."""

    gene_sets: pd.DataFrame
    members: pd.DataFrame
    manifest: Dict[str, Any]


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_source_name(source: str) -> str:
    source = source.strip().lower()
    if source == "panel":
        return "panels"
    return source


def parse_sources(raw: str | Sequence[str]) -> List[str]:
    """Parse and normalize comma-separated source names."""
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = list(raw)
    return [_normalize_source_name(part) for part in parts if str(part).strip()]


def _slug(text: str, max_len: int = 96) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(text).strip()).strip("_").lower()
    return (text or "set")[:max_len]


def _stable_set_id(source: str, *parts: object) -> str:
    raw = "::".join(_clean_text(part) for part in parts if _clean_text(part))
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{source}::{_slug(raw, 80)}::{digest}"


def _clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def _candidate_symbol(raw: object, gene_to_idx: Dict[str, int]) -> Tuple[str, bool]:
    symbol = _clean_text(raw)
    if not symbol:
        return "", False
    if symbol in gene_to_idx:
        return symbol, True
    upper = symbol.upper()
    if upper in gene_to_idx:
        return upper, True
    return symbol, False


def _split_gene_field(raw: object) -> List[str]:
    text = _clean_text(raw)
    if not text:
        return []
    text = text.replace("///", ",").replace("|", ",").replace(";", ",")
    text = re.sub(r"\s+(?:x|X)\s+", ",", text)
    text = re.sub(r"\s+-\s+", ",", text)
    out: List[str] = []
    for token in text.split(","):
        token = token.strip().strip('"').strip("'")
        if not token:
            continue
        token = re.sub(r"\s*\([^)]*\)\s*$", "", token).strip()
        if not token or token.upper() in {"NR", "N/A", "NA", "NONE", "INTERGENIC"}:
            continue
        out.append(token)
    return out


def _source_version(path: Optional[Path]) -> str:
    if path is None:
        return ""
    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        return f"{path.name}@{mtime.date().isoformat()}"
    except OSError:
        return path.name


def _table_sep(name: str) -> Optional[str]:
    lower = name.lower()
    if lower.endswith((".tsv", ".tab", ".txt")):
        return "\t"
    if lower.endswith(".csv"):
        return ","
    return None


def _read_table(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a local delimited source table.

    Some official downloads are ZIP archives even when the local filename was
    saved as ``.tsv``. Detect ZIP by magic bytes so users do not have to rename
    or decompress large files by hand.
    """
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = [name for name in zf.namelist() if not name.endswith("/")]
            if not names:
                raise ValueError(f"No files found inside ZIP archive: {path}")
            inner = names[0]
            sep = _table_sep(inner)
            with zf.open(inner) as fh:
                if sep is not None:
                    return pd.read_csv(fh, sep=sep, **kwargs)
                return pd.read_csv(fh, sep=None, engine="python", **kwargs)

    name = path.name
    if path.suffix.lower() == ".gz":
        name = path.with_suffix("").name
    sep = _table_sep(name)
    if sep is not None:
        return pd.read_csv(path, sep=sep, compression="infer", **kwargs)
    return pd.read_csv(path, sep=None, engine="python", compression="infer", **kwargs)


def _column_lookup(df: pd.DataFrame) -> Dict[str, str]:
    return {
        re.sub(r"[^a-z0-9]+", "", str(col).lower()): str(col)
        for col in df.columns
    }


def _pick_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    lookup = _column_lookup(df)
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]+", "", cand.lower())
        if key in lookup:
            return lookup[key]
    return None


def _split_group_key(keys: object) -> Tuple[object, object]:
    if isinstance(keys, tuple):
        if len(keys) >= 2:
            return keys[0], keys[1]
        if len(keys) == 1:
            return "", keys[0]
    return "", keys


def _add_set(
    set_rows: List[dict],
    member_rows: List[dict],
    *,
    set_id: str,
    source: str,
    name: str,
    disease_id: str,
    evidence_type: str,
    genes: Iterable[Tuple[object, str]],
    gene_to_idx: Dict[str, int],
    source_version: str,
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> bool:
    seen_raw: set[str] = set()
    members: List[dict] = []
    in_graph_symbols: set[str] = set()

    for raw_symbol, evidence_level in genes:
        raw = _clean_text(raw_symbol)
        if not raw or raw.upper() in seen_raw:
            continue
        seen_raw.add(raw.upper())
        symbol, in_graph = _candidate_symbol(raw, gene_to_idx)
        if in_graph:
            in_graph_symbols.add(symbol)
        members.append(
            {
                "set_id": set_id,
                "gene_symbol": symbol,
                "raw_symbol": raw,
                "in_graph": bool(in_graph),
                "evidence_level": _clean_text(evidence_level),
            }
        )

    n_raw = len(seen_raw)
    n_in_graph = len(in_graph_symbols)
    if n_in_graph < min_genes_in_graph:
        return False
    if max_genes_in_graph is not None and n_in_graph > max_genes_in_graph:
        return False

    set_rows.append(
        {
            "set_id": set_id,
            "source": source,
            "name": name,
            "disease_id": disease_id,
            "evidence_type": evidence_type,
            "n_genes_raw": int(n_raw),
            "n_genes_in_graph": int(n_in_graph),
            "source_version": source_version,
        }
    )
    member_rows.extend(members)
    return True


def _mark_source(
    manifest: Dict[str, Any],
    source: str,
    *,
    status: str,
    path: Optional[Path] = None,
    note: str = "",
    n_gene_sets: int = 0,
) -> None:
    manifest.setdefault("sources", {})[source] = {
        "status": status,
        "url": DEFAULT_SOURCE_URLS.get(source, ""),
        "path": str(path) if path is not None else "",
        "source_version": _source_version(path),
        "n_gene_sets": int(n_gene_sets),
        "note": note,
    }


def _load_panels_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    panel_dir: Path,
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if not panel_dir.exists():
        _mark_source(manifest, "panels", status="skipped_missing_file", path=panel_dir)
        return
    before = len(set_rows)
    for name, symbols in load_panels(panel_dir).items():
        _add_set(
            set_rows,
            member_rows,
            set_id=f"panels::{_slug(name)}",
            source="panels",
            name=name,
            disease_id="",
            evidence_type="curated_panel",
            genes=((symbol, "panel_member") for symbol in symbols),
            gene_to_idx=gene_to_idx,
            source_version=_source_version(panel_dir),
            min_genes_in_graph=min_genes_in_graph,
            max_genes_in_graph=max_genes_in_graph,
        )
    _mark_source(manifest, "panels", status="loaded", path=panel_dir, n_gene_sets=len(set_rows) - before)


def _load_hpo_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    hpo_path: Path,
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if not hpo_path.exists():
        _mark_source(manifest, "hpo", status="skipped_missing_file", path=hpo_path)
        return
    before = len(set_rows)
    phenotypes = load_hpo_phenotypes(str(hpo_path), gene_to_idx, min_genes=min_genes_in_graph)
    for hpo_id, (hpo_name, symbols) in phenotypes.items():
        _add_set(
            set_rows,
            member_rows,
            set_id=f"hpo::{hpo_id}::{_slug(hpo_name)}",
            source="hpo",
            name=hpo_name,
            disease_id=hpo_id,
            evidence_type="hpo_phenotype_gene",
            genes=((symbol, "hpo_annotation") for symbol in symbols),
            gene_to_idx=gene_to_idx,
            source_version=_source_version(hpo_path),
            min_genes_in_graph=min_genes_in_graph,
            max_genes_in_graph=max_genes_in_graph,
        )
    _mark_source(manifest, "hpo", status="loaded", path=hpo_path, n_gene_sets=len(set_rows) - before)




def _is_clinvar_pathogenic(value: object) -> bool:
    text = _clean_text(value).lower()
    if not text:
        return False
    if any(token in text for token in ("benign", "uncertain", "conflicting")):
        return False
    labels = re.split(r"[;,/|]+", text)
    labels = {label.strip() for label in labels if label.strip()}
    return "pathogenic" in labels or "likely pathogenic" in labels


def _split_clinvar_conditions(name_raw: object, id_raw: object = "") -> List[Tuple[str, str]]:
    names = [_clean_text(x) for x in _clean_text(name_raw).split("|")]
    ids = [_clean_text(x) for x in _clean_text(id_raw).split("|")] if _clean_text(id_raw) else []
    out: List[Tuple[str, str]] = []
    bad_names = {"", "not provided", "not specified", "na", "n/a", "none"}
    for i, name in enumerate(names):
        if name.lower() in bad_names:
            continue
        disease_id = ids[i] if i < len(ids) else ""
        out.append((disease_id, name))
    return out

def _load_gencc_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    gencc_path: Optional[Path],
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if gencc_path is None or not gencc_path.exists():
        _mark_source(manifest, "gencc", status="skipped_missing_file", path=gencc_path)
        return

    df = _read_table(gencc_path)
    gene_col = _pick_col(df, ["gene_symbol", "gene symbol", "symbol"])
    disease_col = _pick_col(df, ["disease_title", "disease title", "condition", "disease"])
    disease_id_col = _pick_col(df, ["disease_curie", "disease id", "condition id"])
    class_col = _pick_col(df, ["classification_title", "classification", "classification title"])
    if gene_col is None or disease_col is None:
        _mark_source(manifest, "gencc", status="skipped_unrecognized_schema", path=gencc_path)
        return

    if class_col is not None:
        class_values = df[class_col].astype(str).str.strip()
        allowed = class_values.isin(GENCC_ALLOWED_CLASSIFICATIONS)
        excluded = class_values.isin(GENCC_EXCLUDED_CLASSIFICATIONS)
        df = df[allowed & ~excluded].copy()

    before = len(set_rows)
    group_cols = [disease_id_col, disease_col] if disease_id_col else [disease_col]
    for keys, group in df.groupby(group_cols, dropna=False):
        disease_id, disease_name = _split_group_key(keys)
        disease_name_s = _clean_text(disease_name)
        disease_id_s = _clean_text(disease_id)
        genes = [
            (row[gene_col], row[class_col] if class_col is not None else "GenCC")
            for _, row in group.iterrows()
        ]
        set_key = disease_id_s or disease_name_s
        _add_set(
            set_rows,
            member_rows,
            set_id=f"gencc::{_slug(set_key)}",
            source="gencc",
            name=disease_name_s,
            disease_id=disease_id_s,
            evidence_type="gene_disease_validity",
            genes=genes,
            gene_to_idx=gene_to_idx,
            source_version=_source_version(gencc_path),
            min_genes_in_graph=min_genes_in_graph,
            max_genes_in_graph=max_genes_in_graph,
        )
    _mark_source(manifest, "gencc", status="loaded", path=gencc_path, n_gene_sets=len(set_rows) - before)


def _load_clinvar_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    clinvar_path: Optional[Path],
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if clinvar_path is None or not clinvar_path.exists():
        _mark_source(manifest, "clinvar", status="skipped_missing_file", path=clinvar_path)
        return

    header = _read_table(clinvar_path, nrows=0)
    gene_col = _pick_col(header, ["gene_symbol", "gene symbol", "genesymbol", "GeneSymbol", "gene(s)", "gene"])
    condition_col = _pick_col(header, ["condition", "condition(s)", "name", "disease", "trait", "PhenotypeList", "phenotype list"])
    condition_id_col = _pick_col(header, ["condition id", "medgencui", "disease id", "PhenotypeIDS", "phenotype ids"])
    sig_col = _pick_col(header, ["clinical significance", "clinicalsignificance", "ClinicalSignificance", "significance"])
    origin_col = _pick_col(header, ["OriginSimple", "origin simple", "origin"])
    if gene_col is None or condition_col is None:
        _mark_source(manifest, "clinvar", status="skipped_unrecognized_schema", path=clinvar_path)
        return

    usecols = [col for col in [gene_col, condition_col, condition_id_col, sig_col, origin_col] if col is not None]
    df = _read_table(clinvar_path, usecols=usecols, dtype=str)

    if sig_col is not None:
        df = df[df[sig_col].map(_is_clinvar_pathogenic)].copy()
    if origin_col is not None:
        origin = df[origin_col].fillna("").astype(str).str.lower()
        df = df[origin.str.contains("germline|unknown", regex=True, na=False)].copy()

    grouped: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for _, row in df.iterrows():
        genes = _split_gene_field(row[gene_col])
        if not genes:
            continue
        conditions = _split_clinvar_conditions(
            row[condition_col], row[condition_id_col] if condition_id_col is not None else ""
        )
        if not conditions:
            continue
        evidence = row[sig_col] if sig_col is not None else "ClinVar"
        for disease_id_s, name_s in conditions:
            bucket = grouped.setdefault((disease_id_s, name_s), [])
            for symbol in genes:
                bucket.append((symbol, evidence))

    before = len(set_rows)
    for (disease_id_s, name_s), genes in grouped.items():
        _add_set(
            set_rows,
            member_rows,
            set_id=_stable_set_id("clinvar", disease_id_s, name_s),
            source="clinvar",
            name=name_s,
            disease_id=disease_id_s,
            evidence_type="clinical_variant_gene_condition",
            genes=genes,
            gene_to_idx=gene_to_idx,
            source_version=_source_version(clinvar_path),
            min_genes_in_graph=min_genes_in_graph,
            max_genes_in_graph=max_genes_in_graph,
        )
    _mark_source(manifest, "clinvar", status="loaded", path=clinvar_path, n_gene_sets=len(set_rows) - before)


def _load_gwas_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    gwas_path: Optional[Path],
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
    gwas_min_genes: int,
    gwas_max_genes: int,
    gwas_pvalue: float,
) -> None:
    if gwas_path is None or not gwas_path.exists():
        _mark_source(manifest, "gwas", status="skipped_missing_file", path=gwas_path)
        return

    header = _read_table(gwas_path, nrows=0)
    gene_col = _pick_col(header, ["MAPPED_GENE", "mapped_gene", "mapped gene", "gene"])
    trait_col = _pick_col(header, ["MAPPED_TRAIT", "mapped trait", "DISEASE/TRAIT", "disease trait", "trait"])
    trait_id_col = _pick_col(header, ["MAPPED_TRAIT_URI", "mapped trait uri", "efo id", "efo"])
    p_col = _pick_col(header, ["P-VALUE", "pvalue", "p-value", "p_value"])
    if gene_col is None or trait_col is None:
        _mark_source(manifest, "gwas", status="skipped_unrecognized_schema", path=gwas_path)
        return

    usecols = [col for col in [gene_col, trait_col, trait_id_col, p_col] if col is not None]
    df = _read_table(gwas_path, usecols=usecols, dtype=str)
    if p_col is not None:
        pvals = pd.to_numeric(df[p_col], errors="coerce")
        df = df[pvals <= gwas_pvalue].copy()

    before = len(set_rows)
    group_cols = [trait_id_col, trait_col] if trait_id_col else [trait_col]
    for keys, group in df.groupby(group_cols, dropna=False):
        disease_id, name = _split_group_key(keys)
        genes: List[Tuple[str, str]] = []
        for _, row in group.iterrows():
            for symbol in _split_gene_field(row[gene_col]):
                genes.append((symbol, "genome_wide_significant"))
        name_s = _clean_text(name)
        disease_id_s = _clean_text(disease_id)
        _add_set(
            set_rows,
            member_rows,
            set_id=_stable_set_id("gwas", disease_id_s, name_s),
            source="gwas",
            name=name_s,
            disease_id=disease_id_s,
            evidence_type="gwas_mapped_gene",
            genes=genes,
            gene_to_idx=gene_to_idx,
            source_version=_source_version(gwas_path),
            min_genes_in_graph=max(min_genes_in_graph, gwas_min_genes),
            max_genes_in_graph=min(max_genes_in_graph or gwas_max_genes, gwas_max_genes),
        )
    _mark_source(manifest, "gwas", status="loaded", path=gwas_path, n_gene_sets=len(set_rows) - before)


def _load_phewas_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    phewas_path: Optional[Path],
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if phewas_path is None or not phewas_path.exists():
        _mark_source(manifest, "phewas", status="skipped_missing_file", path=phewas_path)
        return

    df = _read_table(phewas_path)
    gene_col = _pick_col(df, ["gene", "gene_name", "gene symbol", "nearest_gene", "mapped_gene"])
    pheno_col = _pick_col(df, ["phenotype", "phewas phenotype", "description", "trait"])
    code_col = _pick_col(df, ["phewas code", "phecode", "phenotype code"])
    if gene_col is None or pheno_col is None:
        _mark_source(manifest, "phewas", status="skipped_unrecognized_schema", path=phewas_path)
        return

    before = len(set_rows)
    group_cols = [code_col, pheno_col] if code_col else [pheno_col]
    for keys, group in df.groupby(group_cols, dropna=False):
        disease_id, name = _split_group_key(keys)
        genes: List[Tuple[str, str]] = []
        for _, row in group.iterrows():
            for symbol in _split_gene_field(row[gene_col]):
                genes.append((symbol, "phewas_association"))
        name_s = _clean_text(name)
        disease_id_s = _clean_text(disease_id)
        _add_set(
            set_rows,
            member_rows,
            set_id=_stable_set_id("phewas", disease_id_s, name_s),
            source="phewas",
            name=name_s,
            disease_id=disease_id_s,
            evidence_type="phewas_gene_association",
            genes=genes,
            gene_to_idx=gene_to_idx,
            source_version=_source_version(phewas_path),
            min_genes_in_graph=min_genes_in_graph,
            max_genes_in_graph=max_genes_in_graph,
        )
    _mark_source(manifest, "phewas", status="loaded", path=phewas_path, n_gene_sets=len(set_rows) - before)


def _load_finngen_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    finngen_path: Optional[Path],
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if finngen_path is None or not finngen_path.exists():
        _mark_source(manifest, "finngen", status="skipped_missing_file", path=finngen_path)
        return

    df = _read_table(finngen_path)
    gene_col = _pick_col(df, ["gene", "gene_symbol", "symbol"])
    trait_col = _pick_col(df, ["phenotype", "trait", "endpoint", "phenocode"])
    if gene_col is None or trait_col is None:
        _mark_source(
            manifest,
            "finngen",
            status="skipped_unrecognized_schema",
            path=finngen_path,
            note="v1 only accepts gene-level or LoF burden tables with explicit genes",
        )
        return

    before = len(set_rows)
    for name, group in df.groupby(trait_col, dropna=False):
        genes = [(row[gene_col], "finngen_gene_level") for _, row in group.iterrows()]
        name_s = _clean_text(name)
        _add_set(
            set_rows,
            member_rows,
            set_id=f"finngen::{_slug(name_s)}",
            source="finngen",
            name=name_s,
            disease_id=name_s,
            evidence_type="finngen_gene_level",
            genes=genes,
            gene_to_idx=gene_to_idx,
            source_version=_source_version(finngen_path),
            min_genes_in_graph=min_genes_in_graph,
            max_genes_in_graph=max_genes_in_graph,
        )
    _mark_source(manifest, "finngen", status="loaded", path=finngen_path, n_gene_sets=len(set_rows) - before)




def _xml_text(elem: ET.Element, path: str) -> str:
    found = elem.find(path)
    if found is None or found.text is None:
        return ""
    return found.text.strip()


def _load_orphanet_source(
    set_rows: List[dict],
    member_rows: List[dict],
    manifest: Dict[str, Any],
    *,
    orphanet_path: Optional[Path],
    gene_to_idx: Dict[str, int],
    min_genes_in_graph: int,
    max_genes_in_graph: Optional[int],
) -> None:
    if orphanet_path is None or not orphanet_path.exists():
        _mark_source(manifest, "orphanet", status="skipped_missing_file", path=orphanet_path)
        return

    before = len(set_rows)
    try:
        context = ET.iterparse(orphanet_path, events=("end",))
        for _, elem in context:
            if elem.tag != "Disorder":
                continue

            code = _xml_text(elem, "OrphaCode")
            name = _xml_text(elem, "Name")
            disease_id = f"ORPHA:{code}" if code else ""
            genes: List[Tuple[str, str]] = []
            for assoc in elem.findall("./DisorderGeneAssociationList/DisorderGeneAssociation"):
                symbol = _xml_text(assoc, "./Gene/Symbol")
                assoc_type = _xml_text(assoc, "./DisorderGeneAssociationType/Name")
                status = _xml_text(assoc, "./DisorderGeneAssociationStatus/Name")
                evidence = "; ".join(part for part in [assoc_type, status] if part) or "Orphanet"
                if symbol:
                    genes.append((symbol, evidence))

            if genes:
                _add_set(
                    set_rows,
                    member_rows,
                    set_id=_stable_set_id("orphanet", disease_id, name),
                    source="orphanet",
                    name=name,
                    disease_id=disease_id,
                    evidence_type="orphanet_gene_disorder_association",
                    genes=genes,
                    gene_to_idx=gene_to_idx,
                    source_version=_source_version(orphanet_path),
                    min_genes_in_graph=min_genes_in_graph,
                    max_genes_in_graph=max_genes_in_graph,
                )
            elem.clear()
    except ET.ParseError as exc:
        _mark_source(
            manifest,
            "orphanet",
            status="skipped_unrecognized_schema",
            path=orphanet_path,
            note=str(exc),
        )
        return

    _mark_source(manifest, "orphanet", status="loaded", path=orphanet_path, n_gene_sets=len(set_rows) - before)


def _mark_optional_unimplemented(
    manifest: Dict[str, Any],
    source: str,
    *,
    local_path: Optional[Path],
    credential_env: Optional[str] = None,
) -> None:
    if local_path is not None and local_path.exists():
        _mark_source(
            manifest,
            source,
            status="skipped_unimplemented_local_parser",
            path=local_path,
            note="local file support can be added once a concrete schema is chosen",
        )
        return
    if credential_env and not os.environ.get(credential_env):
        _mark_source(
            manifest,
            source,
            status="skipped_credentials_missing",
            path=local_path,
            note=f"{credential_env} not set and no local parser input provided",
        )
        return
    _mark_source(manifest, source, status="skipped_missing_file", path=local_path)


def build_catalog(
    data: HeteroData,
    *,
    sources: Sequence[str],
    panels_dir: Path,
    hpo_path: Path,
    gencc_path: Optional[Path] = None,
    clinvar_path: Optional[Path] = None,
    gwas_path: Optional[Path] = None,
    phewas_path: Optional[Path] = None,
    finngen_path: Optional[Path] = None,
    omim_path: Optional[Path] = None,
    orphanet_path: Optional[Path] = None,
    min_genes_in_graph: int = 5,
    max_genes_in_graph: Optional[int] = 500,
    gwas_min_genes: int = 10,
    gwas_max_genes: int = 200,
    gwas_pvalue: float = 5e-8,
    max_gene_sets: Optional[int] = None,
) -> Catalog:
    """Build a normalized catalog from local source files."""
    gene_to_idx = {str(k): int(v) for k, v in data.gene_to_idx.items()}
    set_rows: List[dict] = []
    member_rows: List[dict] = []
    manifest: Dict[str, Any] = {
        "created_at": _now_utc(),
        "format_version": 1,
        "filters": {
            "min_genes_in_graph": min_genes_in_graph,
            "max_genes_in_graph": max_genes_in_graph,
            "gwas_min_genes": gwas_min_genes,
            "gwas_max_genes": gwas_max_genes,
            "gwas_pvalue": gwas_pvalue,
        },
        "sources": {},
    }

    for source in parse_sources(sources):
        if source == "panels":
            _load_panels_source(
                set_rows,
                member_rows,
                manifest,
                panel_dir=panels_dir,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        elif source == "hpo":
            _load_hpo_source(
                set_rows,
                member_rows,
                manifest,
                hpo_path=hpo_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        elif source == "gencc":
            _load_gencc_source(
                set_rows,
                member_rows,
                manifest,
                gencc_path=gencc_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        elif source == "clinvar":
            _load_clinvar_source(
                set_rows,
                member_rows,
                manifest,
                clinvar_path=clinvar_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        elif source == "gwas":
            _load_gwas_source(
                set_rows,
                member_rows,
                manifest,
                gwas_path=gwas_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
                gwas_min_genes=gwas_min_genes,
                gwas_max_genes=gwas_max_genes,
                gwas_pvalue=gwas_pvalue,
            )
        elif source == "phewas":
            _load_phewas_source(
                set_rows,
                member_rows,
                manifest,
                phewas_path=phewas_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        elif source == "finngen":
            _load_finngen_source(
                set_rows,
                member_rows,
                manifest,
                finngen_path=finngen_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        elif source == "omim":
            _mark_optional_unimplemented(manifest, "omim", local_path=omim_path, credential_env="OMIM_API_KEY")
        elif source == "orphanet":
            _load_orphanet_source(
                set_rows,
                member_rows,
                manifest,
                orphanet_path=orphanet_path,
                gene_to_idx=gene_to_idx,
                min_genes_in_graph=min_genes_in_graph,
                max_genes_in_graph=max_genes_in_graph,
            )
        else:
            _mark_source(manifest, source, status="skipped_unknown_source")

    set_df = pd.DataFrame(set_rows, columns=CATALOG_SET_COLUMNS)
    member_df = pd.DataFrame(member_rows, columns=CATALOG_MEMBER_COLUMNS)
    if not set_df.empty:
        set_df = set_df.drop_duplicates("set_id").sort_values(["source", "set_id"]).reset_index(drop=True)
        if max_gene_sets is not None:
            set_df = set_df.head(max_gene_sets).copy()
            keep = set(set_df["set_id"].astype(str))
            member_df = member_df[member_df["set_id"].astype(str).isin(keep)].copy()

    if not set_df.empty:
        source_counts = set_df.groupby("source")["set_id"].count().to_dict()
    else:
        source_counts = {}
    for source, item in manifest.get("sources", {}).items():
        if item.get("status") == "loaded":
            item["n_gene_sets"] = int(source_counts.get(source, 0))

    manifest["n_gene_sets"] = int(len(set_df))
    manifest["n_members"] = int(len(member_df))
    return Catalog(gene_sets=set_df, members=member_df.reset_index(drop=True), manifest=manifest)


def write_catalog(catalog: Catalog, output_dir: Path) -> None:
    """Write a catalog to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog.gene_sets.to_csv(output_dir / "gene_sets.csv", index=False)
    catalog.members.to_csv(output_dir / "gene_set_members.csv", index=False)
    (output_dir / "source_manifest.json").write_text(
        json.dumps(catalog.manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_catalog(
    path: str | Path,
    *,
    max_gene_sets: Optional[int] = None,
    max_per_source: Optional[int] = None,
    sample_seed: int = 0,
) -> Catalog:
    """Load a normalized catalog from a directory or ``gene_sets.csv`` path."""
    path = Path(path)
    base = path.parent if path.name == "gene_sets.csv" else path
    set_path = base / "gene_sets.csv"
    member_path = base / "gene_set_members.csv"
    manifest_path = base / "source_manifest.json"
    if not set_path.exists() or not member_path.exists():
        raise FileNotFoundError(f"Expected gene_sets.csv and gene_set_members.csv under {base}")
    set_df = pd.read_csv(set_path)
    member_df = pd.read_csv(member_path)
    if max_gene_sets is not None and max_per_source is not None:
        raise ValueError("Use either max_gene_sets or max_per_source, not both")
    if max_per_source is not None:
        if max_per_source < 1:
            raise ValueError("max_per_source must be positive")
        set_df = pd.concat(
            [
                group.sample(n=min(max_per_source, len(group)), random_state=sample_seed)
                for _, group in set_df.groupby("source", sort=True)
            ],
            ignore_index=True,
        ).sort_values(["source", "set_id"])
    if max_gene_sets is not None:
        set_df = set_df.head(max_gene_sets).copy()
    if max_gene_sets is not None or max_per_source is not None:
        keep = set(set_df["set_id"].astype(str))
        member_df = member_df[member_df["set_id"].astype(str).isin(keep)].copy()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return Catalog(gene_sets=set_df, members=member_df, manifest=manifest)


def catalog_to_gene_sets(catalog: Catalog) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Convert a normalized catalog into evaluator inputs."""
    gene_sets: Dict[str, List[str]] = {}
    metadata: Dict[str, Dict[str, Any]] = {}
    members = catalog.members.copy()
    if "in_graph" in members.columns:
        in_graph = members["in_graph"]
        if in_graph.dtype == object:
            in_graph = in_graph.astype(str).str.lower().isin({"true", "1", "yes"})
        members = members[in_graph.astype(bool)]

    for _, row in catalog.gene_sets.iterrows():
        set_id = str(row["set_id"])
        sub = members[members["set_id"].astype(str) == set_id]
        genes = sorted(set(sub["gene_symbol"].dropna().astype(str)))
        if not genes:
            continue
        gene_sets[set_id] = genes
        metadata[set_id] = {
            "source": str(row.get("source", "unknown")),
            "name": str(row.get("name", set_id)),
            "disease_id": str(row.get("disease_id", "")),
            "evidence_type": str(row.get("evidence_type", "")),
            "n_genes_raw": int(row.get("n_genes_raw", len(genes))),
            "n_genes_in_graph": int(row.get("n_genes_in_graph", len(genes))),
            "source_version": str(row.get("source_version", "")),
        }
    return gene_sets, metadata


def legacy_sources_to_gene_sets(
    *,
    sources: Sequence[str],
    data: HeteroData,
    panels_dir: Path,
    hpo_path: Optional[Path],
    hpo_n: int,
    hpo_min_genes: int,
    hpo_seed: int = 42,
    max_gene_sets: Optional[int] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """Build evaluator inputs from the historical panel/HPO source flags."""
    from .hpo_evaluation import select_diverse_phenotypes

    gene_sets: Dict[str, List[str]] = {}
    metadata: Dict[str, Dict[str, Any]] = {}
    parsed = parse_sources(sources)

    if "panels" in parsed:
        for name, genes in load_panels(str(panels_dir)).items():
            set_id = name
            gene_sets[set_id] = genes
            metadata[set_id] = {"source": "panels", "name": name, "disease_id": "", "evidence_type": "curated_panel"}

    if "hpo" in parsed and hpo_path is not None:
        phenotypes = load_hpo_phenotypes(str(hpo_path), data.gene_to_idx, min_genes=hpo_min_genes)
        selected = select_diverse_phenotypes(phenotypes, n=hpo_n, seed=hpo_seed)
        for hpo_id, (hpo_name, genes) in selected.items():
            set_id = f"hpo::{hpo_id}::{hpo_name}"
            gene_sets[set_id] = genes
            metadata[set_id] = {
                "source": "hpo",
                "name": hpo_name,
                "disease_id": hpo_id,
                "evidence_type": "hpo_phenotype_gene",
            }

    if max_gene_sets is not None:
        items = list(gene_sets.items())[:max_gene_sets]
        gene_sets = dict(items)
        keep = set(gene_sets)
        metadata = {k: v for k, v in metadata.items() if k in keep}

    return gene_sets, metadata
