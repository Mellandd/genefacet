#!/usr/bin/env bash
# Reference gene embeddings (data/processed/embeddings).
#
#   bash pipeline/03_embeddings.sh                  # node2vec_onto2vec and foundation models
#   bash pipeline/03_embeddings.sh foundation       # one step
source "$(dirname "$0")/common.sh"
E=data/processed/embeddings

node2vec_onto2vec() {  # trained on the same graph
    run_unless "$E/onto2vec.model" "${PY[@]}" -m genefacet.embeddings.node2vec_onto2vec
}

foundation() {  # Gene2Vec, ESM-2, Geneformer, scGPT token tables
    for model in gene2vec esm2 geneformer scgpt; do
        run_unless "$E/$model.pt" "${PY[@]}" -m genefacet.embeddings.foundation_models --models "$model"
    done
}

dispatch node2vec_onto2vec foundation -- "$@"
