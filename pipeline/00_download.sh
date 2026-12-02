#!/usr/bin/env bash
# Download the public inputs at the versions used in the paper into data/external/.
#
#   bash pipeline/00_download.sh              # everything below
#   bash pipeline/00_download.sh evaluation   # only what the evaluations read (with the archived data)
#
# Not downloadable here (see README): the scGPT whole-human checkpoint (Google
# Drive), the UniProt mapping table queried on 2024-12-16, and the dated releases
# of ClinVar, GenCC, GWAS Catalog, PheWAS Catalog and Orphanet behind the gene-set
# catalog. The archive distributed with the paper contains the files derived from them.
source "$(dirname "$0")/common.sh"
EXT=data/external
mkdir -p "$EXT"

fetch() {  # fetch <url> <destination>
    local url="$1" dest="$2"
    if [[ "$FORCE" != 1 && -s "$dest" ]]; then log "skip $dest"; return; fi
    log "download $url"
    curl -fL --retry 3 -o "$dest.part" "$url" && mv "$dest.part" "$dest"
}

evaluation() {  # read by the evaluations (enough when using the archived data/processed)
    fetch https://release.geneontology.org/2024-11-03/annotations/goa_human.gaf.gz "$EXT/goa_human.gaf.gz"
    [[ -s "$EXT/goa_human.gaf" && "$FORCE" != 1 ]] || gunzip -kf "$EXT/goa_human.gaf.gz"
    # GO release used by the Resnik/Lin references (go3).
    fetch https://release.geneontology.org/2025-02-06/ontology/go-basic.obo "$EXT/go-basic.obo"
    fetch https://github.com/obophenotype/human-phenotype-ontology/releases/download/v2026-02-16/phenotype_to_genes.txt \
        "$EXT/phenotype_to_genes.txt"
    fetch https://ftp.ensembl.org/pub/release-115/gtf/homo_sapiens/Homo_sapiens.GRCh38.115.gtf.gz \
        "$EXT/Homo_sapiens.GRCh38.115.gtf.gz"
}

build() {  # additionally needed to rebuild the graph and the reference embeddings
    fetch https://release.geneontology.org/2024-11-03/ontology/go.obo "$EXT/go.obo"
    fetch http://purl.obolibrary.org/obo/cl/releases/2026-03-26/cl.obo "$EXT/cl.obo"
    fetch https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv \
        "$EXT/gnomad.v4.1.constraint_metrics.tsv"
    fetch https://storage.googleapis.com/adult-gtex/bulk-gex/v11/rna-seq/GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_median_tpm.gct.gz \
        "$EXT/GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_median_tpm.gct.gz"
    fetch https://storage.googleapis.com/adult-gtex/bulk-gex/v10/rna-seq/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz \
        "$EXT/GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz"
    fetch https://raw.githubusercontent.com/jingcheng-du/Gene2vec/master/pre_trained_emb/gene2vec_dim_200_iter_9.txt \
        "$EXT/gene2vec_dim_200_iter_9.txt"
    # Tabula Sapiens (CELLxGENE, ~45 GB)
    fetch https://datasets.cellxgene.cziscience.com/5a495302-b7cd-4bf9-853e-95627b00bb03.h5ad "$EXT/tabula_sapiens.h5ad"
}

dispatch evaluation build -- "$@"
