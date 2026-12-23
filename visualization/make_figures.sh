#!/bin/bash

#SBATCH --exclude=cnode01   # keep all CPU steps on bnode* (epyc2) nodes (UMAP reproducibility)
#SBATCH --job-name=make_figures
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/make_figures_%j.out
#SBATCH --error=logs/make_figures_%j.err

# ============================================================
# Figures of the manuscript and the supplement, from the pipeline outputs
# ------------------------------------------------------------
#   threshold_metrics.py      -> Supplementary Figure S1   (frozen 00_02 output)
#   corpus_statistics.py      -> Figure 2, Supplementary Figure S2   (step 00_03)
#   grid_search.py            -> Figure 3, Supplementary Figure S3, Table 1 statistics   (step 04)
#   umap_final_clustering.py  -> Figure 4   (steps 08 and 11)
# Figure 1 (pipeline overview) is drawn by hand and has no script.
# Outputs (PNG + data behind each figure): generated_data/visualization/<script>/ (local, git-ignored)
#
# Run from the repository root:  sbatch visualization/make_figures.sh
# (or bash analysis/bash/run_pipeline.sh figures)
# ============================================================
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
if [ ! -f "${REPO_ROOT}/config.yml" ]; then
    echo "ERROR: REPO_ROOT=${REPO_ROOT} is not the repository root (submit from the repository root)." >&2
    exit 1
fi
FROZEN_DIR="${REPO_ROOT}/data/frozen"
OUTPUT_BASE="${REPO_ROOT}/generated_data"
FIGURE_DIR="${OUTPUT_BASE}/visualization"
SCRIPT_DIR="${REPO_ROOT}/visualization"

module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate bertopic_gpu
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH

cfg() {  # print one value of config.yml; fails if the key is missing
    python -c 'import sys, yaml; v = yaml.safe_load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]]; print(str(v).lower() if isinstance(v, bool) else v)' \
        "${REPO_ROOT}/config.yml" "$1" "$2" || { echo "ERROR: config.yml has no value for $1.$2" >&2; return 1; }
}
UMAP_SEED=$(cfg visualization umap_seed) || exit 1
N_LABELS=$(cfg visualization n_labels) || exit 1

FAILED=0
run() {  # run <name> <python arguments...>
    local name="$1"; shift
    echo "=== ${name}"
    if python "${SCRIPT_DIR}/${name}.py" "$@" --output-dir "${FIGURE_DIR}/${name}"; then
        echo "SUCCESS: ${name}"
    else
        echo "FAILED: ${name}"; FAILED=1
    fi
}

run threshold_metrics \
    --metrics "${FROZEN_DIR}/00_02_threshold/threshold_metrics.csv" \
    --stats "${FROZEN_DIR}/00_02_threshold/threshold_statistics.json"

run corpus_statistics \
    --input "${OUTPUT_BASE}/00_03_harmonization_qc/merged_harmonized.csv" \
    --text-column Abstract --year-column Year

run grid_search \
    --input "${OUTPUT_BASE}/04_grid_search/grid_search_results_ranked.csv"

run umap_final_clustering \
    --embeddings-final "${OUTPUT_BASE}/08_re_embed/embeddings_rerun.npy" \
    --doc-info-final "${OUTPUT_BASE}/11_apply_qc/09_train_rerun/document_info_rerun.csv" \
    --topic-info-final "${OUTPUT_BASE}/11_apply_qc/09_train_rerun/topic_info_rerun.csv" \
    --seed "${UMAP_SEED}" --n-labels "${N_LABELS}"

conda deactivate
exit ${FAILED}
