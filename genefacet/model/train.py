"""Train GeneFacet in two phases: python -m genefacet.model.train.

Phase 1 trains the heterogeneous backbone with edge-wise InfoNCE. Phase 2
freezes the backbone, caches its embeddings and trains the cross-attention head
with the contextual contrastive, mismatch and similarity losses.

    python -m genefacet.model.train --save-dir data/processed/checkpoints/primary

Replicates use ``--seed``; loss ablations retrain phase 2 only, e.g.
``--skip-phase1 --phase1-checkpoint <dir>/phase1.pt --lambda-ctx-contrastive 0``.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import torch
from torch import Tensor
from torch_geometric.data import HeteroData

from genefacet import paths

from .config import ModelConfig
from .full_model import ContextualHeteroGNN
from .losses import (
    context_negative_contrastive_loss,
    context_similarity_loss,
    contextual_contrastive_loss,
    info_nce_loss,
    multi_edge_info_nce,
)
from .sampler import ContextSampler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pick_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def _checkpoint_state(payload):
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    return payload


def _load_model_state(
    model: ContextualHeteroGNN,
    path: Path,
    device: torch.device,
    strict: bool = True,
) -> None:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = _checkpoint_state(payload)
    incompatible = model.load_state_dict(state, strict=strict)
    if not strict and (incompatible.missing_keys or incompatible.unexpected_keys):
        print(
            f"[load] non-strict checkpoint: missing={len(incompatible.missing_keys)} "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )


def _save_checkpoint(
    model: ContextualHeteroGNN,
    cfg: ModelConfig,
    path: Path,
    phase: str,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(cfg),
            "phase": phase,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Phase 1: Backbone training with InfoNCE
# ---------------------------------------------------------------------------


def train_phase1(
    model: ContextualHeteroGNN,
    data: HeteroData,
    cfg: ModelConfig,
    device: torch.device,
) -> None:
    """Train the backbone with InfoNCE on all edge types."""
    print("\n" + "=" * 60)
    print("PHASE 1 — Backbone (InfoNCE)")
    print("=" * 60)

    model.train()
    optimizer = torch.optim.AdamW(
        model.backbone.parameters(), lr=cfg.lr_backbone, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs_phase1
    )

    # Prepare collapsed graph once
    x_dict, edge_index_dict, edge_attr_dict = model.prepare_graph(data)
    x_dict = {k: v.to(device) for k, v in x_dict.items()}
    edge_index_dict = {k: v.to(device) for k, v in edge_index_dict.items()}
    edge_attr_dict = {k: v.to(device) for k, v in edge_attr_dict.items()}

    # Build edge sampler on the collapsed graph
    sampler_edge_types = list(edge_index_dict.keys())

    batch_size = 4096

    for epoch in range(1, cfg.epochs_phase1 + 1):
        t0 = time.time()

        # Full-graph forward
        h_dict = model.backbone(x_dict, edge_index_dict, edge_attr_dict)

        # Compute InfoNCE per edge type
        losses: List[Tensor] = []
        for et in sampler_edge_types:
            src_type, _, dst_type = et
            ei = edge_index_dict[et]
            num_edges = ei.size(1)
            num_dst = h_dict[dst_type].size(0)

            # Sample edges
            perm = torch.randperm(num_edges, device=device)[:batch_size]
            src_idx = ei[0, perm]
            dst_idx = ei[1, perm]
            neg_idx = torch.randint(
                0, num_dst, (perm.size(0), cfg.num_negatives), device=device
            )

            z_src = h_dict[src_type][src_idx]
            z_dst = h_dict[dst_type][dst_idx]
            z_neg = h_dict[dst_type][neg_idx]

            losses.append(info_nce_loss(z_src, z_dst, z_neg, cfg.temperature))

        loss = multi_edge_info_nce(losses)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        elapsed = time.time() - t0
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  [P1] epoch={epoch}/{cfg.epochs_phase1}  "
                f"loss={loss.item():.4f}  lr={scheduler.get_last_lr()[0]:.2e}  "
                f"time={elapsed:.1f}s"
            )


# ---------------------------------------------------------------------------
# Phase 2: Contextual head training (backbone frozen)
# ---------------------------------------------------------------------------


def _apply_head(
    model: ContextualHeteroGNN,
    h_dict: dict,
    tis: Tensor,
    terms: Tensor,
    gene_idx: Optional[Tensor] = None,
    celltypes: Optional[Tensor] = None,
) -> Tensor:
    """Apply the contextual head using cached backbone embeddings."""
    h_tissue = h_dict["tissue"][tis] if tis.numel() > 0 else None
    h_celltype = (
        h_dict["cell_type"][celltypes]
        if celltypes is not None and celltypes.numel() > 0
        else None
    )
    h_term = h_dict["term"][terms] if terms.numel() > 0 else None
    h_gene = h_dict["gene"]
    if gene_idx is not None:
        h_gene = h_gene[gene_idx]
    return model.contextual_head.contextualize(
        h_gene, h_tissue=h_tissue, h_celltype=h_celltype, h_term=h_term
    )


def train_phase2(
    model: ContextualHeteroGNN,
    data: HeteroData,
    cfg: ModelConfig,
    device: torch.device,
) -> None:
    """Train the contextual head with backbone frozen."""
    print("\n" + "=" * 60)
    print("PHASE 2 — Contextual Head (backbone frozen)")
    print("=" * 60)

    model.freeze_backbone()
    model.contextual_head.train()
    optimizer = torch.optim.AdamW(
        model.get_phase2_params(), lr=cfg.lr_context, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs_phase2
    )

    ctx_sampler = ContextSampler(
        data,
        tissues_range=tuple(cfg.context_tissues_range),
        celltypes_range=tuple(cfg.context_celltypes_range),
        terms_range=tuple(cfg.context_terms_range),
    )

    data_device = data.to(device)

    # Pre-compute backbone embeddings once — frozen, so they never change.
    with torch.no_grad():
        h_dict = model.encode_global(data_device)
        h_dict = {k: v.detach() for k, v in h_dict.items()}

    n_ctx = cfg.n_contexts_per_epoch
    print(
        f"  contexts/epoch={n_ctx}  epochs={cfg.epochs_phase2}  "
        f"total_updates={n_ctx * cfg.epochs_phase2}"
    )

    for epoch in range(1, cfg.epochs_phase2 + 1):
        t0 = time.time()
        epoch_loss = 0.0

        contexts = ctx_sampler.sample_batch(
            n_ctx, num_negatives=cfg.num_negatives
        )

        for ctx_batch in contexts:
            tis_idx = ctx_batch.tissue_idx.to(device)
            ct_idx = ctx_batch.celltype_idx.to(device)
            term_idx = ctx_batch.term_idx.to(device)
            pos_idx = ctx_batch.positive_gene_idx.to(device)
            neg_idx = ctx_batch.negative_gene_idx.to(device)

            # Negative embeddings are only needed by the contextual
            # contrastive objective.
            all_genes = (
                torch.cat([pos_idx, neg_idx])
                if cfg.lambda_ctx_contrastive != 0
                else pos_idx
            )
            h_ctx_genes = _apply_head(
                model, h_dict, tis_idx, term_idx, gene_idx=all_genes, celltypes=ct_idx
            )

            n_pos = pos_idx.size(0)
            h_pos = h_ctx_genes[:n_pos]
            h_neg = h_ctx_genes[n_pos:]

            # --- Contextual contrastive loss ---
            if cfg.lambda_ctx_contrastive != 0 and n_pos >= 2:
                perm = torch.randperm(n_pos)
                anchor = h_pos
                positive = h_pos[perm]
                k = min(cfg.num_negatives, h_neg.size(0))
                neg_perm = torch.randperm(h_neg.size(0))[:k]
                neg_expanded = h_neg[neg_perm].unsqueeze(0).expand(n_pos, -1, -1)

                l_contrastive = contextual_contrastive_loss(
                    anchor, positive, neg_expanded, cfg.temperature
                )
            else:
                l_contrastive = torch.tensor(0.0, device=device)

            # --- Context negative contrastive loss ---
            if cfg.lambda_ctx_discrimination != 0 and n_pos >= 2:
                try:
                    wrong_ctx = ctx_sampler.sample(num_negatives=0)
                    wrong_tis = wrong_ctx.tissue_idx.to(device)
                    wrong_ct = wrong_ctx.celltype_idx.to(device)
                    wrong_terms = wrong_ctx.term_idx.to(device)
                    z_ctx_wrong = _apply_head(
                        model, h_dict, wrong_tis, wrong_terms,
                        gene_idx=pos_idx, celltypes=wrong_ct
                    )
                    l_discrimination = context_negative_contrastive_loss(
                        h_pos, z_ctx_wrong, margin=cfg.discrimination_margin
                    )
                except RuntimeError:
                    l_discrimination = torch.tensor(0.0, device=device)
            else:
                l_discrimination = torch.tensor(0.0, device=device)

            # --- Context similarity loss ---
            # Perturb by dropping one tissue or one cell_type
            if cfg.lambda_ctx_similarity != 0 and n_pos >= 2:
                if tis_idx.size(0) > 1:
                    perturbed_tis = tis_idx[:-1]
                    perturbed_ct = ct_idx
                elif ct_idx.size(0) > 1:
                    perturbed_tis = tis_idx
                    perturbed_ct = ct_idx[:-1]
                else:
                    perturbed_tis = tis_idx
                    perturbed_ct = ct_idx
                h_similar = _apply_head(
                    model, h_dict, perturbed_tis, term_idx,
                    gene_idx=pos_idx, celltypes=perturbed_ct
                )
                l_similarity = context_similarity_loss(
                    h_pos, h_similar, cfg.temperature
                )
            else:
                l_similarity = torch.tensor(0.0, device=device)

            loss = (
                cfg.lambda_ctx_contrastive * l_contrastive
                + cfg.lambda_ctx_discrimination * l_discrimination
                + cfg.lambda_ctx_similarity * l_similarity
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        elapsed = time.time() - t0
        avg_loss = epoch_loss / max(len(contexts), 1)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  [P2] epoch={epoch}/{cfg.epochs_phase2}  "
                f"loss={avg_loss:.4f}  "
                f"lr={scheduler.get_last_lr()[0]:.2e}  "
                f"time={elapsed:.1f}s"
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train GeneFacet (phase 1 backbone, phase 2 contextual head).")
    p.add_argument("--data", type=str, default=str(paths.GRAPH))
    p.add_argument("--save-dir", type=str, default=str(paths.PRIMARY_DIR))
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=None, help="Training seed (default 42).")
    p.add_argument("--skip-phase1", action="store_true", help="Load the backbone from --phase1-checkpoint.")
    p.add_argument("--phase1-checkpoint", type=str, default=None)
    p.add_argument("--skip-phase2", action="store_true")
    p.add_argument("--epochs-phase1", type=int, default=None)
    p.add_argument("--epochs-phase2", type=int, default=None)
    p.add_argument("--lambda-ctx-contrastive", type=float, default=None)
    p.add_argument("--lambda-ctx-discrimination", type=float, default=None)
    p.add_argument("--lambda-ctx-similarity", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = _pick_device(args.device)

    cfg = ModelConfig()
    for field_name in [
        "seed", "epochs_phase1", "epochs_phase2",
        "lambda_ctx_contrastive", "lambda_ctx_discrimination", "lambda_ctx_similarity",
    ]:
        cli_val = getattr(args, field_name)
        if cli_val is not None:
            setattr(cfg, field_name, cli_val)

    torch.manual_seed(cfg.seed)
    print(f"[seed] {cfg.seed}")

    data_path = Path(args.data)
    print(f"[load] {data_path}")
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    print(
        f"[graph] node_types={data.node_types} edge_types={len(data.edge_types)} "
        f"genes={data['gene'].num_nodes} terms={data['term'].num_nodes} "
        f"tissues={data['tissue'].num_nodes} cell_types={data['cell_type'].num_nodes}"
    )
    gene_x = data["gene"].x
    if torch.isnan(gene_x).any():
        print("[warn] NaN in gene features, replacing with 0")
        data["gene"].x = torch.nan_to_num(gene_x, nan=0.0)

    model = ContextualHeteroGNN(cfg).to(device)
    print(f"[model] total params={sum(p.numel() for p in model.parameters()):,}  d_model={cfg.d_model}")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_phase1:
        train_phase1(model, data, cfg, device)
        _save_checkpoint(model, cfg, save_dir / "phase1.pt", phase="phase1")
        print(f"[save] phase 1 checkpoint -> {save_dir / 'phase1.pt'}")
    else:
        p1_path = Path(args.phase1_checkpoint) if args.phase1_checkpoint else save_dir / "phase1.pt"
        if not p1_path.exists():
            raise FileNotFoundError(f"--skip-phase1 requires a phase 1 checkpoint at {p1_path}")
        _load_model_state(model, p1_path, device, strict=False)
        print(f"[load] phase 1 checkpoint <- {p1_path}")

    if not args.skip_phase2:
        train_phase2(model, data, cfg, device)
        _save_checkpoint(model, cfg, save_dir / "phase2.pt", phase="phase2")
        print(f"[save] phase 2 checkpoint -> {save_dir / 'phase2.pt'}")

    print("\n[done]")


if __name__ == "__main__":
    main()
