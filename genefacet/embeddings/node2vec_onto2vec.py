"""Node2Vec and Onto2Vec reference embeddings trained on the GeneFacet graph.

    python -m genefacet.embeddings.node2vec_onto2vec

* Node2Vec: 128 dimensions, walks of length 20, five walks per node, p = q = 1,
  on the homogeneous version of the graph -> ``data/processed/embeddings/node2vec.pt``.
* Onto2Vec: skip-gram (128 dimensions, window 5) over random walks of length 12
  whose sentences interleave node and relation tokens -> ``.../onto2vec.model``.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from gensim.models import Word2Vec
from torch_geometric.nn import Node2Vec


from genefacet import paths


def invert_index(mapping: Dict[str, int]) -> Dict[int, str]:
    return {int(idx): str(name) for name, idx in mapping.items()}


def get_type_local_names(data, node_type: str) -> Dict[int, str]:
    if node_type == "term":
        mapping = getattr(data, "name_to_idx", None)
        if isinstance(mapping, dict):
            return invert_index(mapping)
        return {}

    if node_type == "gene":
        mapping = getattr(data, "gene_to_idx", None)
        if isinstance(mapping, dict):
            return invert_index(mapping)
        return {}

    if node_type == "tissue":
        tissue_store = data["tissue"]
        mapping = getattr(tissue_store, "node_names", None)
        if isinstance(mapping, dict):
            return invert_index(mapping)
        return {}

    if node_type == "cell_type":
        ct_store = data["cell_type"]
        mapping = getattr(ct_store, "node_names", None)
        if isinstance(mapping, dict):
            return invert_index(mapping)
        return {}

    return {}


def build_homogeneous_node_tokens(data) -> List[str]:
    total_nodes = sum(int(data[node_type].num_nodes) for node_type in data.node_types)
    tokens = [""] * total_nodes
    offset = 0
    for node_type in data.node_types:
        num_nodes = int(data[node_type].num_nodes)
        local_names = get_type_local_names(data, node_type)
        for local_idx in range(num_nodes):
            token = local_names.get(local_idx, f"{node_type}:{local_idx}")
            tokens[offset + local_idx] = token
        offset += num_nodes
    return tokens


def train_node2vec(
    *,
    homo,
    dim: int,
    walk_length: int,
    context_size: int,
    walks_per_node: int,
    negatives: int,
    p: float,
    q: float,
    lr: float,
    epochs: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> torch.Tensor:
    edge_index = homo.edge_index.cpu()
    model = Node2Vec(
        edge_index=edge_index,
        embedding_dim=dim,
        walk_length=walk_length,
        context_size=context_size,
        walks_per_node=walks_per_node,
        num_negative_samples=negatives,
        p=p,
        q=q,
        sparse=True,
    ).to(device)

    loader = model.loader(batch_size=batch_size, shuffle=True, num_workers=num_workers)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        n_steps = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_steps += 1
        mean_loss = total_loss / max(n_steps, 1)
        elapsed = time.time() - t0
        print(f"[node2vec] epoch={epoch}/{epochs} loss={mean_loss:.6f} time={elapsed:.1f}s")

    model.eval()
    with torch.no_grad():
        embeddings = model().detach().cpu().float()
    return embeddings


def build_onto2vec_sentences(
    *,
    homo,
    node_tokens: List[str],
    edge_type_tokens: List[str],
    walks_per_node: int,
    walk_length: int,
    seed: int,
) -> List[List[str]]:
    edge_index = homo.edge_index.cpu().numpy()
    edge_type = homo.edge_type.cpu().numpy()
    num_nodes = int(homo.num_nodes)

    neighbors: List[List[int]] = [[] for _ in range(num_nodes)]
    relations: List[List[int]] = [[] for _ in range(num_nodes)]

    for src, dst, rel in zip(edge_index[0], edge_index[1], edge_type):
        s = int(src)
        neighbors[s].append(int(dst))
        relations[s].append(int(rel))

    start_nodes = np.repeat(np.arange(num_nodes, dtype=np.int64), walks_per_node)
    rng = np.random.default_rng(seed)
    rng.shuffle(start_nodes)

    sentences: List[List[str]] = []
    for step_idx, start in enumerate(start_nodes, start=1):
        current = int(start)
        sentence: List[str] = [node_tokens[current]]
        for _ in range(walk_length):
            nbs = neighbors[current]
            if not nbs:
                break
            choice = int(rng.integers(0, len(nbs)))
            rel_id = relations[current][choice]
            nxt = nbs[choice]
            sentence.append(edge_type_tokens[rel_id])
            sentence.append(node_tokens[nxt])
            current = nxt
        if len(sentence) > 1:
            sentences.append(sentence)
        if step_idx % 50000 == 0:
            print(f"[onto2vec] generated_walks={step_idx}/{len(start_nodes)}")

    return sentences


def train_onto2vec(
    *,
    sentences: List[List[str]],
    dim: int,
    window: int,
    epochs: int,
    negative: int,
    workers: int,
    seed: int,
) -> Word2Vec:
    return Word2Vec(
        sentences=sentences,
        vector_size=dim,
        window=window,
        min_count=1,
        workers=workers,
        sg=1,
        hs=0,
        negative=negative,
        epochs=epochs,
        seed=seed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Node2Vec and Onto2Vec baseline embeddings.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(paths.GRAPH),
        help="Input hetero graph (.pt).",
    )
    parser.add_argument(
        "--node2vec-out",
        type=str,
        default=str(paths.NODE2VEC),
        help="Output tensor path for Node2Vec.",
    )
    parser.add_argument(
        "--onto2vec-out",
        type=str,
        default=str(paths.ONTO2VEC),
        help="Output gensim model path for Onto2Vec.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--skip-node2vec", action="store_true")
    parser.add_argument("--skip-onto2vec", action="store_true")

    parser.add_argument("--n2v-dim", type=int, default=128)
    parser.add_argument("--n2v-walk-length", type=int, default=20)
    parser.add_argument("--n2v-context-size", type=int, default=10)
    parser.add_argument("--n2v-walks-per-node", type=int, default=5)
    parser.add_argument("--n2v-negatives", type=int, default=1)
    parser.add_argument("--n2v-p", type=float, default=1.0)
    parser.add_argument("--n2v-q", type=float, default=1.0)
    parser.add_argument("--n2v-lr", type=float, default=0.01)
    parser.add_argument("--n2v-epochs", type=int, default=4)
    parser.add_argument("--n2v-batch-size", type=int, default=1024)
    parser.add_argument("--n2v-num-workers", type=int, default=0)

    parser.add_argument("--onto-dim", type=int, default=128)
    parser.add_argument("--onto-walk-length", type=int, default=12)
    parser.add_argument("--onto-walks-per-node", type=int, default=2)
    parser.add_argument("--onto-window", type=int, default=5)
    parser.add_argument("--onto-epochs", type=int, default=10)
    parser.add_argument("--onto-negative", type=int, default=10)
    parser.add_argument("--onto-workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.skip_node2vec and args.skip_onto2vec:
        raise ValueError("Nothing to do: both --skip-node2vec and --skip-onto2vec are set.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Graph file not found: {data_path}")

    node2vec_out = Path(args.node2vec_out)
    onto2vec_out = Path(args.onto2vec_out)
    node2vec_out.parent.mkdir(parents=True, exist_ok=True)
    onto2vec_out.parent.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"[load] {data_path}")
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    homo = data.to_homogeneous(node_attrs=[], edge_attrs=[])
    print(f"[graph] num_nodes={homo.num_nodes} num_edges={homo.num_edges} node_types={data.node_types}")

    if not args.skip_node2vec:
        node2vec_emb = train_node2vec(
            homo=homo,
            dim=args.n2v_dim,
            walk_length=args.n2v_walk_length,
            context_size=args.n2v_context_size,
            walks_per_node=args.n2v_walks_per_node,
            negatives=args.n2v_negatives,
            p=args.n2v_p,
            q=args.n2v_q,
            lr=args.n2v_lr,
            epochs=args.n2v_epochs,
            batch_size=args.n2v_batch_size,
            num_workers=args.n2v_num_workers,
            device=device,
        )
        torch.save(node2vec_emb, node2vec_out)
        print(f"[ok] node2vec saved -> {node2vec_out} shape={tuple(node2vec_emb.shape)}")

    if not args.skip_onto2vec:
        node_tokens = build_homogeneous_node_tokens(data)
        edge_type_tokens = [
            f"REL::{src}::{rel}::{dst}" for (src, rel, dst) in data.edge_types
        ]
        sentences = build_onto2vec_sentences(
            homo=homo,
            node_tokens=node_tokens,
            edge_type_tokens=edge_type_tokens,
            walks_per_node=args.onto_walks_per_node,
            walk_length=args.onto_walk_length,
            seed=args.seed,
        )
        print(f"[onto2vec] sentences={len(sentences)}")
        model = train_onto2vec(
            sentences=sentences,
            dim=args.onto_dim,
            window=args.onto_window,
            epochs=args.onto_epochs,
            negative=args.onto_negative,
            workers=args.onto_workers,
            seed=args.seed,
        )
        model.save(str(onto2vec_out))
        gene_vocab = sum(1 for gene in data.gene_to_idx if gene in model.wv)
        print(
            f"[ok] onto2vec saved -> {onto2vec_out} "
            f"vocab={len(model.wv)} gene_coverage={gene_vocab}/{len(data.gene_to_idx)}"
        )


if __name__ == "__main__":
    main()
