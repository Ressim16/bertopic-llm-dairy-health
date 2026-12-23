# BERTopic-LLM Pipeline for Dairy Cattle Health Literature

> Code of the article *"Thematic Mapping of Large-Scale Dairy Cattle Health Literature: A LLM-Enhanced Topic Modeling Approach"*.
> A reproducible pipeline for thematic mapping of veterinary research abstracts (PubMed + Scopus, 2000-2025), combining S-BioBERT embeddings, BERTopic (UMAP + HDBSCAN) and LLaMA 3.1 8B Instruct for topic labeling and summarization.

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![BERTopic](https://img.shields.io/badge/BERTopic-0.17.3-orange)
![LLaMA](https://img.shields.io/badge/LLaMA-3.1--8B--Instruct-purple)
![SLURM](https://img.shields.io/badge/HPC-SLURM-green)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

---

## Table of contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Pipeline steps and expected values](#pipeline-steps-and-expected-values)
- [Figures of the article](#figures-of-the-article)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the pipeline](#running-the-pipeline)
- [Data](#data)
- [Reproducibility](#reproducibility)
- [Tests](#tests)
- [Citation](#citation)
- [License](#license)

---

## Overview

74,003 abstracts retrieved from PubMed and Scopus were deduplicated, harmonized and filtered into an analytical corpus of 12,077 abstracts. They were clustered with BERTopic in two phases:

- **Phase 2A, initial topic discovery:** 175 topics. 72 off-topic clusters were then removed by manual curation, assisted by LLM labels.
- **Phase 2B, refined clustering:** 128 topics on 9,180 abstracts, labeled and summarized by LLaMA 3.1 8B Instruct.

After the outliers and 18 off-domain topics identified by expert review are removed, the final dataset contains **5,309 abstracts in 110 topics**.

| Stage | Model | Source |
|---|---|---|
| Embeddings (steps 03, 08) | `pritamdeka/S-BioBert-snli-multinli-stsb` | [Hugging Face](https://huggingface.co/pritamdeka/S-BioBert-snli-multinli-stsb) |
| Topic modeling (steps 04, 05, 09) | BERTopic (UMAP + HDBSCAN + c-TF-IDF) | [BERTopic](https://maartengr.github.io/BERTopic/) |
| Topic labeling (steps 06, 10) | `meta-llama/Meta-Llama-3.1-8B-Instruct` | [Hugging Face](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct) |

---

## Repository structure

```
config.yml                     every parameter of the pipeline, + SLURM / Hugging Face settings (empty)
analysis/                      pipeline steps: NN_<step>.py (00_01 ... 14)
  bash/                        one SLURM script per step: NN_<step>.sh
    run_pipeline.sh            submits the steps as a chain of SLURM jobs
visualization/                 figures of the article (see "Figures of the article")
  make_figures.sh              one SLURM job running the four figure scripts
tests/pytest/                  test harness
requirements.txt               Python packages (pip)
data/                          inputs, local only (not versioned, see "Data")
generated_data/                outputs of every step and figure, local only
manuscript/                    manuscript material, local only
```

No data table or figure is versioned: they are all produced by the pipeline in `generated_data/`.

---

## Pipeline steps and expected values

| Step | Script | What it does | Main output |
|---|---|---|---|
| 00_01 | `pairwise_comparison` | merges PubMed + Scopus, exact deduplication, TF-IDF candidate pairs | 74,003 → 67,512 |
| 00_02 | `threshold_selection` | similarity threshold selected on the annotated pairs (lowest threshold with precision ≥ 0.99, τ* = 0.905), year filter (−1,585 records before 2000), similarity-based deduplication | 47,327 |
| 00_03 | `harmonization_qc` | common structure, text normalization (ASCII), removal of non-articles, editorial notices, length outliers (30-1,000 words), non-English and residual duplicates (DOI / PMID / text) | 44,826 + crosswalk + QC logs |
| 01 | `filter` | inclusion (epidemiological / risk-factor terms) and exclusion (non-dairy) filters | 12,664 fitted documents |
| 02 | `truncate` | 512-token truncation (`Abstract_trunc512`) | |
| 03 | `embed` | S-BioBERT embeddings of the truncated abstracts (GPU) | 768 dimensions |
| 04 | `grid_search` | 324 UMAP / HDBSCAN / vectorizer configurations on a 5,000-document subset (seed 42), lowest average rank of 4 metrics; u_mass reported | n_neighbors 5, n_components 10, min_cluster_size 15, min_samples 10, min_df 0.003, max_df 0.8 |
| 05 | `bertopic_full` | Phase 2A model | 175 topics |
| 06 | `llm_labeling` | LLM labels and summaries of the Phase 2A topics (frozen published labels by default) | |
| 07 | `cluster_filtering` | manual Keep / Remove curation of the Phase 2A topics (72 topics removed; decisions written in the script) | 9,570 fitted documents |
| 08 | `re_embed` | re-embedding; abstracts > 512 tokens: 512-token windows, stride 409, mean pooling (GPU) | |
| 09 | `train_rerun_model` | Phase 2B model, same configuration | 128 topics |
| 10 | `label_topics` | LLM labels and summaries of the Phase 2B topics (frozen published labels by default) | |
| 11 | `apply_qc` | applies the harmonization / QC of 00_03 to the fitted models (see [Reproducibility](#reproducibility)) | 12,077 / 9,180 |
| 12 | `evaluate_runs` | silhouette, c_NPMI, u_mass, diversity, coverage (as fitted and after QC) + `manuscript_numbers.csv` | |
| 13 | `final_dataset` | removes the outliers (Topic −1, HDBSCAN decision) and the 18 off-domain topics of the expert review (Supplementary Methods S5; `data/frozen/13_topics_to_remove.csv`) | 5,309 documents, 110 topics |
| 14 | `doi_export` | files of the open-access dataset, without abstract text, + `MANIFEST_md5.csv` | see [Data](#data) |

Model metrics after QC (values of the article):

| | Phase 2A | Phase 2B |
|---|---|---|
| Documents | 12,077 | 9,180 |
| Topics | 175 | 128 |
| Outliers | 3,481 (28.8%) | 2,093 (22.8%) |
| Silhouette | 0.570 | 0.533 |
| c_NPMI | 0.148 | 0.132 |
| u_mass | −3.331 | −3.351 |
| Diversity | 0.706 | 0.726 |
| Coverage | 0.712 | 0.772 |

No metric is computed on the final dataset: it is the published subset of the Phase 2B model.

---

## Figures of the article

Outputs are written to `generated_data/visualization/<script>/`.

| Figure | Script (`visualization/`) | Output file |
|---|---|---|
| Figure 1: pipeline overview | drawn by hand (no script) | |
| Figure 2: publications per year | `corpus_statistics.py` | `fig_publication_timeline.png` |
| Figure 3: hyperparameter × metric correlations | `grid_search.py` | `fig_grid_search_correlation.png` |
| Figure 4: UMAP projection of the final clustering | `umap_final_clustering.py` | `fig_umap_with_labels.png` |
| Table 1: grid-search statistics | `grid_search.py` | `grid_search_summary_stats.csv` |
| Supplementary Figure S1: threshold metrics | `threshold_metrics.py` | `fig_00_02_threshold_metrics.png` |
| Supplementary Figure S2: abstract length | `corpus_statistics.py` | `fig_abstract_length.png` |
| Supplementary Figure S3: hyperparameter marginal effects | `grid_search.py` | `fig_grid_search_marginal_effects.png` |

---

## Installation

```bash
git clone https://github.com/Ressim16/bertopic-llm-dairy-health.git
cd bertopic-llm-dairy-health
conda create -n bertopic_gpu python=3.10.19
conda activate bertopic_gpu
pip install -r requirements.txt
```

**Hardware**
- A GPU is needed for steps 03 and 08 (embeddings), and for steps 06 and 10 only when the labels are regenerated (NVIDIA H100 used).
- Memory: up to 96 GB for 00_01 / 00_02 (dense TF-IDF matrix), and 48 GB for the BERTopic steps.

---

## Configuration

All settings are in `config.yml`, one section per step, with the values used for the article. The BERTopic hyperparameters are not set there: step 04 selects them by grid search, and steps 05 and 09 read them from its output.

The personal settings stay **empty** in the repository. Fill them in your local copy only and never commit them; the tests fail if a value is written there.

```yaml
slurm:
  account: ""      # sbatch --account
  mail_user: ""    # sbatch --mail-user
huggingface:
  token: ""        # only to regenerate the LLM labels (steps 06 / 10)
```

- **Hugging Face token:** only needed to regenerate the LLM labels (gated model). Request access to [Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct). If `huggingface.token` is empty, the `HF_TOKEN` environment variable or the `huggingface-cli login` cache is used.
- **Cluster modules:** the scripts run `module load Anaconda3` (and `GCC/11.2.0` for the GPU steps) and activate the conda environment `bertopic_gpu`. These module names are UBELIX-specific; adapt them to your cluster.

---

## Running the pipeline

```bash
bash analysis/bash/run_pipeline.sh all        # 00_01 -> 14 + figures
# or by part:
bash analysis/bash/run_pipeline.sh dedup      # 00_01 -> 00_03
bash analysis/bash/run_pipeline.sh phase1     # 01 -> 06
bash analysis/bash/run_pipeline.sh phase2     # 07 -> 14
bash analysis/bash/run_pipeline.sh figures    # figures of the article
# or one step, from the repository root:
sbatch analysis/bash/05_bertopic_full.sh
```

- Job ids are appended to `logs/pipeline_jobids.txt`, and SLURM logs go to `logs/`.
- The CPU steps carry `#SBATCH --exclude=cnode01`: the UMAP / HDBSCAN fits are bit-reproducible only on the bnode* (AMD EPYC2) nodes of UBELIX.

**Labels: frozen or regenerated**
- By default, steps 06 and 10 reuse the published labels (`data/frozen/*_llm_labels_published.csv`), on CPU. The step stops if the keywords of any topic differ from those the labels were generated from.
- To regenerate the labels with LLaMA, set `reuse_published_labels: false` in `config.yml` and submit the step with `--partition=gpu --gres=gpu:h100:1`. Generated text varies slightly with the hardware.

**Manual curation (step 07):** the Keep / Remove decisions are specific to the step-05 topic ids and are written in `analysis/07_cluster_filtering.py`. A new corpus needs a new curation.

---

## Data

The abstracts are subject to the PubMed and Scopus copyright terms and are **not** distributed in this repository.

**Open-access dataset:** [https://doi.org/10.48620/97138](https://doi.org/10.48620/97138). The deposited files are produced by step 14 (`generated_data/14_doi_export/`) and contain no abstract text. Every record keeps its bibliographic metadata (doc_id, PMID, DOI, Scopus EID, first author, title, year, journal), which is enough to retrieve the original abstract. The deposit contains:
- the harmonized corpus (44,826 records);
- the analytical corpus (12,077 abstracts);
- the Phase 2A / 2B topic outputs with their LLM labels;
- the final dataset (5,309 abstracts, 110 topics);
- the evaluation metrics.

**Local layout expected by the scripts** (folders not versioned):

```
data/raw/                                            raw exports and annotated pairs (retrieve them with the
  pubmed_abstracts_luis_string_2000_2025_cleaned.csv    search queries of Supplementary Text S1)
  scopus_abstracts_articles_luis_2000_2025_cleaned.csv
  duplicates_review_70_for_labeling.csv              candidate pairs annotated as duplicate / not duplicate
data/frozen/                                         frozen published inputs (see Reproducibility)
  00_02_threshold/                                   published 00_02 output (47,327 records) + md5
  06_llm_labels_published.csv, 10_llm_labels_published.csv
  13_topics_to_remove.csv                            the 18 topics excluded after expert review (Supplementary Methods S5)
generated_data/<step>/                               outputs of every step
generated_data/visualization/<script>/               figures of the article
```

---

## Reproducibility

- **Steps 00_03 → 13 reproduce the published outputs bit for bit.**
  - The md5 checks covered the 03 / 08 embeddings (GPU), the 05 / 09 UMAP embeddings and topic assignments, and the outputs of 07 and 11.
  - The 04 outputs are identical on every published column, with the same selected configuration.
  - The 06 / 10 outputs are identical except for the LLM confidence score, which is no longer written.
  - The 12 values are identical to 6 decimals.
- **Run the CPU steps on the bnode* (EPYC2) nodes of UBELIX.** On another node type (cnode01), only 31.6% of the published UMAP fit was recovered.
- **Why the frozen 00_02 output.** The 00_02 step is not bit-reproducible across machines, so the steps after it read the published 00_02 output (`data/frozen/00_02_threshold/`), and `00_02` remains in the repository for transparency.
  - A rerun on UBELIX keeps 47,338 records instead of 47,327. The 47,327 published records are identical and in the same order.
  - The 11 extra records are Scopus copies of a PubMed record with the same DOI (TF-IDF similarity 1.0).
  - The neighbour loop skips rank 0, assuming it is the query itself. With identical vectors, Faiss may return the duplicate at rank 0, and the order of ties depends on the machine.
  - The local annotation file holds 277 annotated pairs. The published run read a 270-pair version (170 duplicates / 100 non-duplicates); the selected threshold is the same (0.905).
- **Why quality control is applied after the models (step 11).**
  - The manual curation of step 07 is defined on the topic ids of the step-05 model. Refitting on the harmonized text would produce different topics (seed-only refits give an ARI of 0.2-0.4 with the published model) and invalidate the curation and the labels.
  - The models are therefore kept as fitted, and the quality control of 00_03 is applied to their outputs: documents removed by 00_03, or no longer passing the filter of step 01 once harmonized, are dropped; topic sizes are recounted.

---

## Tests

The tests use only `pytest`, `pandas` and `PyYAML`. `pytest` is not part of `requirements.txt`; for example, the base Anaconda module of the cluster provides all three:

```bash
python -m pytest tests/pytest -v
```

- **Repository tests:** check that no versioned file contains personal paths, user names, e-mail addresses or tokens, that the personal settings of `config.yml` are empty, that no data table, figure or document is versioned, and that `data/`, `generated_data/` and `manuscript/` only contribute their `.gitkeep`.
- **Data tests:** check the frozen inputs (md5, the 18 excluded topics), the final dataset (5,309 documents, 110 topics, excluded topics absent) and the DOI export (no abstract text, row counts, manifest md5). They are skipped when the local data are absent.

---

## Citation

If you use this pipeline, please cite the article (reference to be completed upon publication) and the dataset ([https://doi.org/10.48620/97138](https://doi.org/10.48620/97138)).

---

## License

MIT License, see [LICENSE](LICENSE).
