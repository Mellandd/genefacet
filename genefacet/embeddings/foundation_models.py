"""Exported gene embedding tables of external models, aligned to the graph genes.

Each model is saved as a ``[N_gene, d]`` float tensor in ``data/processed/embeddings``
(zero rows for genes a model does not cover):

* ``gene2vec``   published 200-dim Gene2Vec vectors (Du et al., 2019; 984 GEO datasets).
* ``esm2``       mean-pooled ESM-2 ``t6_8M`` embeddings of the canonical UniProt protein.
* ``geneformer`` static input-token embeddings of Geneformer (symbols mapped to Ensembl via MyGene.info).
* ``scgpt``      static gene-token embeddings of the whole-human scGPT checkpoint
                 (download manually from the scGPT Google Drive into ``data/external/scgpt_whole_human``).

    python -m genefacet.embeddings.foundation_models --models gene2vec,esm2,geneformer,scgpt
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from genefacet import paths

_GENE2VEC_PRETRAINED_URL = (
    "https://raw.githubusercontent.com/jingcheng-du/Gene2vec/master/"
    "pre_trained_emb/gene2vec_dim_200_iter_9.txt"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save(emb: np.ndarray, path: Path, n_found: int, n_total: int) -> None:
    t = torch.from_numpy(emb.astype(np.float32))
    torch.save(t, path)
    print(
        f"  [save] {path}  shape={list(t.shape)}"
        f"  genes_covered={n_found}/{n_total} ({100*n_found/n_total:.1f}%)"
    )


# ---------------------------------------------------------------------------
# 1. Gene2Vec — published 200-dim vectors (984 GEO datasets)
# ---------------------------------------------------------------------------


def compute_gene2vec_pretrained(
    gene_to_idx: Dict[str, int],
    cache_path: Optional[Path] = None,
) -> Tuple[np.ndarray, int]:
    """Download and parse the pre-trained 200-dim Gene2Vec embeddings.

    The embeddings are from Du et al., BMC Genomics 2019, trained on 984
    GEO datasets.  Format: one gene per line, ``GENE_NAME\\tf1 f2 ... f200``.
    Downloaded from the official GitHub repo and cached locally.

    Returns ``[N_gene, 200]`` float32 array aligned to ``gene_to_idx``
    ordering (zeros for genes absent from the pre-trained vocabulary).
    """
    import requests

    dim = 200
    txt_path = cache_path or paths.GENE2VEC_TXT

    if not txt_path.exists():
        print(f"  [gene2vec] downloading pre-trained embeddings -> {txt_path}")
        r = requests.get(_GENE2VEC_PRETRAINED_URL, timeout=120, stream=True)
        r.raise_for_status()
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(txt_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    else:
        print(f"  [gene2vec] using cached pre-trained embeddings: {txt_path}")

    print(f"  [gene2vec] parsing {txt_path.name} ...")
    gene_vec: Dict[str, np.ndarray] = {}
    with open(txt_path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            symbol, vec_str = parts
            try:
                vec = np.fromstring(vec_str, sep=" ", dtype=np.float32)
            except ValueError:
                continue
            if len(vec) != dim:
                continue
            gene_vec[symbol] = vec

    n_in_vocab = len(gene_vec)
    print(f"  [gene2vec] {n_in_vocab} genes in pre-trained vocabulary")

    n_genes = len(gene_to_idx)
    emb = np.zeros((n_genes, dim), dtype=np.float32)
    found = 0
    for sym, idx in gene_to_idx.items():
        if sym in gene_vec:
            emb[idx] = gene_vec[sym]
            found += 1

    return emb, found


# ---------------------------------------------------------------------------
# 2. ESM-2 — protein sequence embeddings
# ---------------------------------------------------------------------------

_UNIPROT_FASTA_URL = (
    "https://rest.uniprot.org/uniprotkb/stream"
    "?compressed=false&format=fasta&query=(reviewed:true)%20AND%20(organism_id:9606)"
)


def _fetch_uniprot_fasta(cache_path: Path) -> Dict[str, str]:
    """Download UniProt reviewed human proteome FASTA; cache locally.

    Returns ``{uniprot_id: sequence}`` for all canonical entries.
    """
    if cache_path.exists():
        print(f"  [esm2] loading cached FASTA: {cache_path}")
    else:
        import requests

        print(f"  [esm2] downloading UniProt reviewed human proteome -> {cache_path}")
        r = requests.get(_UNIPROT_FASTA_URL, timeout=120, stream=True)
        r.raise_for_status()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        print(f"  [esm2] downloaded {cache_path.stat().st_size / 1e6:.1f} MB")

    seqs: Dict[str, str] = {}
    cur_id: Optional[str] = None
    cur_seq: List[str] = []
    with open(cache_path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if cur_id is not None:
                    seqs[cur_id] = "".join(cur_seq)
                # Header: >sp|P12345|GENE_HUMAN ...
                parts = line[1:].split("|")
                cur_id = parts[1] if len(parts) >= 2 else parts[0].split()[0]
                cur_seq = []
            else:
                cur_seq.append(line)
    if cur_id is not None:
        seqs[cur_id] = "".join(cur_seq)
    return seqs


def _build_gene_to_uniprot(
    uniprotkb_path: Path,
    gene_to_idx: Dict[str, int],
) -> Dict[str, str]:
    """Map HGNC symbol → UniProt canonical entry ID from the uniprotkb TSV.

    Uses the first (primary) gene symbol in the 'Gene Names' column.
    """
    import pandas as pd

    df = pd.read_csv(uniprotkb_path, sep="\t", usecols=["Entry", "Gene Names"])
    df = df.dropna(subset=["Gene Names"])
    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        # 'Gene Names' may be space-separated; first token is primary name.
        primary = str(row["Gene Names"]).split()[0].strip()
        if primary in gene_to_idx and primary not in mapping:
            mapping[primary] = str(row["Entry"])
    return mapping


def compute_esm2(
    gene_to_idx: Dict[str, int],
    uniprotkb_tsv: Path,
    model_name: str = "facebook/esm2_t6_8M_UR50D",
    uniprot_fasta: Optional[Path] = None,
    fasta_cache: Optional[Path] = None,
    device: str = "cpu",
    batch_size: int = 16,
    max_length: int = 1024,
) -> Tuple[np.ndarray, int]:
    """ESM-2 embeddings: mean pool last hidden state over residues.

    Returns ``[N_gene, d_model]`` float32 and count of genes found.
    """
    from transformers import AutoModel, AutoTokenizer

    print(f"  [esm2] loading model {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    d_model = model.config.hidden_size

    # Load protein sequences.
    fasta_src = uniprot_fasta or fasta_cache or paths.UNIPROT_FASTA
    seqs = _fetch_uniprot_fasta(fasta_src)

    # Map gene → sequence.
    gene_to_up = _build_gene_to_uniprot(uniprotkb_tsv, gene_to_idx)
    gene_to_seq: Dict[str, str] = {
        g: seqs[up] for g, up in gene_to_up.items() if up in seqs
    }
    n_genes = len(gene_to_idx)
    print(f"  [esm2] {len(gene_to_seq)}/{n_genes} genes have a protein sequence")

    emb = np.zeros((n_genes, d_model), dtype=np.float32)

    genes_list = list(gene_to_seq.keys())
    t0 = time.time()
    for batch_start in range(0, len(genes_list), batch_size):
        batch_genes = genes_list[batch_start : batch_start + batch_size]
        batch_seqs = [gene_to_seq[g][:max_length] for g in batch_genes]

        enc = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length + 2,  # +2 for [CLS]/[EOS]
        ).to(device)

        with torch.no_grad():
            out = model(**enc)

        # Mean pool over sequence positions (exclude [CLS] and [EOS]).
        hidden = out.last_hidden_state  # [B, L, d]
        attention_mask = enc["attention_mask"].float().unsqueeze(-1)  # [B, L, 1]
        # Exclude first (BOS) and last real token (EOS).
        pooled = (hidden * attention_mask).sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)

        for i, gene in enumerate(batch_genes):
            emb[gene_to_idx[gene]] = pooled[i].cpu().float().numpy()

        if (batch_start // batch_size + 1) % 50 == 0:
            elapsed = time.time() - t0
            done = batch_start + len(batch_genes)
            print(f"    {done}/{len(genes_list)}  ({elapsed:.0f}s)")

    return emb, len(gene_to_seq)


# ---------------------------------------------------------------------------
# 3. Geneformer — gene token embeddings
# ---------------------------------------------------------------------------

_GENEFORMER_HF = "ctheodoris/Geneformer"
_MYGENE_URL = "https://mygene.info/v3/query"


def _symbol_to_ensembl(
    symbols: List[str],
    cache_path: Path,
) -> Dict[str, str]:
    """Map HGNC symbols to Ensembl gene IDs via MyGene.info (result cached).

    Uses POST /v3/query with form-encoded body.  Response: {"hits": [...]}.
    """
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    import requests

    print(f"  [geneformer] fetching symbol→Ensembl map from MyGene.info ({len(symbols)} genes)")
    mapping: Dict[str, str] = {}
    chunk_size = 500
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i : i + chunk_size]
        payload = {
            "q": ",".join(chunk),
            "scopes": "symbol",
            "fields": "ensembl.gene",
            "species": "human",
        }
        resp = requests.post(_MYGENE_URL, data=payload, timeout=60)
        resp.raise_for_status()
        body = resp.json()
        # POST /v3/query returns the list directly for batch requests.
        hits = body if isinstance(body, list) else body.get("hits", [])
        for hit in hits:
            sym = hit.get("query", "")
            ensembl = hit.get("ensembl", {})
            if isinstance(ensembl, list):
                ensembl = ensembl[0]
            eid = ensembl.get("gene", "") if isinstance(ensembl, dict) else ""
            if sym and eid:
                mapping[sym] = eid
        print(f"    {min(i + chunk_size, len(symbols))}/{len(symbols)}", end="\r")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(mapping, f)
    print(f"  [geneformer] symbol→Ensembl cached: {cache_path}")
    return mapping


def _find_geneformer_token_dict(model_name: str) -> str:
    """Discover and download the gene token dictionary from the Geneformer repo.

    The Geneformer v2 repo reorganised its files. We list all repo files and
    search for the token dictionary pkl rather than hard-coding the path.
    """
    from huggingface_hub import hf_hub_download, list_repo_files

    # Explicit candidates in order of preference.
    # v2 repo (ctheodoris/Geneformer) uses gc-suffixed filenames; the root
    # model.safetensors corresponds to the 104M corpus checkpoint.
    _CANDIDATES = [
        "geneformer/token_dictionary_gc104M.pkl",  # v2 104M (root model)
        "geneformer/token_dictionary_gc95M.pkl",   # alternate v2 naming
        "geneformer/token_dictionary.pkl",          # v1 style
        "token_dictionary.pkl",                     # root level
        "gene_token_dictionary.pkl",
    ]
    try:
        all_files = list(list_repo_files(model_name))
    except Exception as exc:
        raise RuntimeError(f"Could not list files in {model_name}: {exc}") from exc

    for cand in _CANDIDATES:
        if cand in all_files:
            print(f"  [geneformer] token dict found at: {cand}")
            return hf_hub_download(repo_id=model_name, filename=cand)

    # Fallback: any .pkl whose name contains "token".
    token_pkls = [f for f in all_files if f.endswith(".pkl") and "token" in f.lower()]
    if token_pkls:
        chosen = token_pkls[0]
        print(f"  [geneformer] using token dict (discovered): {chosen}")
        return hf_hub_download(repo_id=model_name, filename=chosen)

    all_pkls = [f for f in all_files if f.endswith(".pkl")]
    raise RuntimeError(
        f"Could not find token dictionary in {model_name}. "
        f"All .pkl files in repo: {all_pkls}"
    )


def compute_geneformer(
    gene_to_idx: Dict[str, int],
    model_name: str = _GENEFORMER_HF,
    ensembl_cache: Optional[Path] = None,
) -> Tuple[np.ndarray, int]:
    """Extract static gene token embeddings from the Geneformer BERT model.

    The token dictionary maps Ensembl gene IDs to token indices; the word
    embedding table provides one vector per token.  No inference is needed.

    Returns ``[N_gene, d_model]`` float32 and count of genes found.
    """
    from transformers import AutoModel

    print(f"  [geneformer] loading model {model_name}")
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    model.eval()

    # Extract word embedding table.
    try:
        word_emb = model.bert.embeddings.word_embeddings.weight.detach().cpu()
    except AttributeError:
        # Some Geneformer versions wrap differently.
        word_emb = model.embeddings.word_embeddings.weight.detach().cpu()
    d_model = word_emb.shape[1]
    print(f"  [geneformer] embedding table: {list(word_emb.shape)}")

    # Load token dictionary {ensembl_id: token_idx}.
    # The Geneformer v2 repo reorganised files; discover the path dynamically.
    tok_dict_path = _find_geneformer_token_dict(model_name)

    with open(tok_dict_path, "rb") as f:
        token_dict: Dict[str, int] = pickle.load(f)
    # token_dict: {ensembl_id: token_idx}
    print(f"  [geneformer] token dict: {len(token_dict)} entries")

    # Map gene symbols → Ensembl IDs.
    symbols = list(gene_to_idx.keys())
    ec = ensembl_cache or paths.SYMBOL_TO_ENSEMBL_CACHE
    sym_to_ens = _symbol_to_ensembl(symbols, ec)

    n_genes = len(gene_to_idx)
    emb = np.zeros((n_genes, d_model), dtype=np.float32)
    found = 0
    for sym, idx in gene_to_idx.items():
        ens = sym_to_ens.get(sym)
        if ens and ens in token_dict:
            tok_idx = token_dict[ens]
            emb[idx] = word_emb[tok_idx].float().numpy()
            found += 1

    return emb, found


# ---------------------------------------------------------------------------
# 4. scGPT — gene vocabulary embeddings
# ---------------------------------------------------------------------------

_SCGPT_GDRIVE = (
    "https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y"
)


def compute_scgpt(
    gene_to_idx: Dict[str, int],
    local_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, int]:
    """Extract gene embedding layer from a locally downloaded scGPT checkpoint.

    scGPT checkpoints are distributed via Google Drive (not HuggingFace):
      https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y

    Download the "whole-human" checkpoint folder and pass the path via
    ``--scgpt-local-dir``.  The folder must contain:
      - ``vocab.json``    — gene name → token ID mapping
      - ``best_model.pt`` — pretrained model weights

    Looks for ``gene_encoder.weight`` in the state dict (``nn.Embedding``
    layer); falls back to ``encoder.embedding.weight`` if needed.

    Returns ``[N_gene, d_model]`` float32 and count of genes found.
    """
    import json

    if local_dir is None:
        raise RuntimeError(
            "scGPT checkpoints are distributed via Google Drive, not HuggingFace.\n"
            f"  Download the checkpoint folder from:\n    {_SCGPT_GDRIVE}\n"
            f"  and place it at {paths.SCGPT_DIR} (vocab.json, best_model.pt)."
        )

    vocab_path = local_dir / "vocab.json"
    ckpt_path = local_dir / "best_model.pt"
    missing = [p for p in (vocab_path, ckpt_path) if not p.exists()]
    if missing:
        raise RuntimeError(
            f"--scgpt-local-dir={local_dir} is missing: {[str(p.name) for p in missing]}\n"
            "  Expected: vocab.json and best_model.pt"
        )
    print(f"  [scgpt] loading from local directory: {local_dir}")

    with open(vocab_path) as f:
        vocab: Dict[str, int] = json.load(f)  # {gene_symbol: token_idx}
    print(f"  [scgpt] vocab size: {len(vocab)}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    # Find the gene embedding weight in the state dict.
    gene_emb_weight: Optional[torch.Tensor] = None
    _CANDIDATE_KEYS = [
        "gene_encoder.weight",
        "encoder.embedding.weight",
        "gene_embedding.weight",
        "model.gene_encoder.weight",
    ]
    for key in _CANDIDATE_KEYS:
        if key in state:
            gene_emb_weight = state[key]
            print(f"  [scgpt] found embedding at key '{key}'  shape={list(gene_emb_weight.shape)}")
            break

    if gene_emb_weight is None:
        # Last resort: pick the largest embedding-shaped tensor.
        candidates = {
            k: v for k, v in state.items()
            if v.ndim == 2 and v.shape[0] > 5000 and v.shape[1] in (128, 256, 512, 768)
        }
        if candidates:
            key, gene_emb_weight = max(candidates.items(), key=lambda x: x[1].shape[0])
            print(f"  [scgpt] using fallback key '{key}'  shape={list(gene_emb_weight.shape)}")
        else:
            raise RuntimeError(
                "Could not locate gene embedding weight in scGPT checkpoint. "
                f"Available keys (sample): {list(state.keys())[:20]}"
            )

    d_model = int(gene_emb_weight.shape[1])
    n_genes = len(gene_to_idx)
    emb = np.zeros((n_genes, d_model), dtype=np.float32)
    found = 0
    for sym, graph_idx in gene_to_idx.items():
        if sym in vocab:
            tok_idx = vocab[sym]
            if tok_idx < gene_emb_weight.shape[0]:
                emb[graph_idx] = gene_emb_weight[tok_idx].float().numpy()
                found += 1

    return emb, found


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Export external gene embeddings aligned to the graph genes.")
    p.add_argument("--models", default="gene2vec,esm2,geneformer,scgpt")
    p.add_argument("--data", default=str(paths.GRAPH), help="Graph providing gene_to_idx.")
    p.add_argument("--esm2-model", default="facebook/esm2_t6_8M_UR50D")
    p.add_argument("--esm2-batch-size", type=int, default=16)
    p.add_argument("--geneformer-model", default=_GENEFORMER_HF)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = p.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    gene_to_idx = torch.load(args.data, map_location="cpu", weights_only=False).gene_to_idx
    n_genes = len(gene_to_idx)
    paths.EMBEDDINGS.mkdir(parents=True, exist_ok=True)

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n=== {model} ===", flush=True)
        t0 = time.time()
        if model == "gene2vec":
            emb, found = compute_gene2vec_pretrained(gene_to_idx)
        elif model == "esm2":
            emb, found = compute_esm2(
                gene_to_idx, paths.UNIPROT_TSV, model_name=args.esm2_model,
                fasta_cache=paths.UNIPROT_FASTA, device=device, batch_size=args.esm2_batch_size,
            )
        elif model == "geneformer":
            emb, found = compute_geneformer(gene_to_idx, model_name=args.geneformer_model)
        elif model == "scgpt":
            emb, found = compute_scgpt(gene_to_idx, local_dir=paths.SCGPT_DIR)
        else:
            raise ValueError(f"Unknown model {model!r}")
        _save(emb, paths.EXTERNAL_EMBEDDINGS[model], found, n_genes)
        print(f"  [done] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
