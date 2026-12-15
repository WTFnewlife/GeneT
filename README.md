# Genetic Transformer: An Innovative Large Language Model-Driven Approach for Rapid and Accurate Identification of Causative Variants in Rare Genetic Diseases

## Model

- **GeneT-qwen0.5b-public-mode.tar.gz**: The GeneT model trained on public data, with Qwen1.5-0.5B as the base LLM. (Stored via Git LFS.)

## Reference Predictions

- **GeneT.gz**: Prediction results of GeneT for all possible non-synonymous single-nucleotide variants in dbNSFP. (Stored via Git LFS.)

## Scripts

- **train-GeneT.sh**: Example script for training the GeneT model.
- **infer-GeneT.sh**: Example script for inference using the GeneT model.

## Data

- **data/case600/**: A synthetic benchmark cohort of 600 cases. `sample_info.json` contains 600 records grouped into `omim`, `gpcards`, and `hgmd` (200 cases each); each record includes a case ID, phenotype description, HPO terms, and pathogenic variants. The cohort VCF files are grouped by data source:
  - `GPCards_200/` — 200 synthetic cases derived from GPCards
  - `HGMD_200/` — 200 synthetic cases derived from HGMD
  - `OMIM_200/` — 200 synthetic cases derived from OMIM
- **data/case1000.json**: A benchmark set of 1000 cases, where each entry contains a case ID, its source, and the associated phenotype description.
