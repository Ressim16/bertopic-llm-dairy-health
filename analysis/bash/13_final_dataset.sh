#!/bin/bash

#SBATCH --exclude=cnode01   # keep all CPU steps on bnode* (epyc2) nodes
#SBATCH --job-name=13_final_dataset
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/13_final_dataset_%j.out
#SBATCH --error=logs/13_final_dataset_%j.err

# ============================================================
# REPOSITORY ROOT, ENVIRONMENT AND CONFIGURATION
# ============================================================
# Submit from the repository root (sbatch analysis/bash/<step>.sh) or with
# analysis/bash/run_pipeline.sh, which exports REPO_ROOT.
# Parameters are read from config.yml (repository root) with cfg <section> <key>.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
if [ ! -d "${REPO_ROOT}/analysis/bash" ]; then
    echo "ERROR: REPO_ROOT=${REPO_ROOT} is not the repository root (submit from the repository root)." >&2
    exit 1
fi
RAW_DIR="${REPO_ROOT}/data/raw"         # raw PubMed / Scopus exports and annotated duplicate pairs
FROZEN_DIR="${REPO_ROOT}/data/frozen"   # frozen published inputs (00_02 output, LLM labels)

module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate bertopic_gpu

cfg() {  # print one value of config.yml; fails if the key is missing
    python -c 'import sys, yaml; v = yaml.safe_load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]]; print(str(v).lower() if isinstance(v, bool) else v)' \
        "${REPO_ROOT}/config.yml" "$1" "$2" || { echo "ERROR: config.yml has no value for $1.$2" >&2; return 1; }
}

# ============================================================
# Step 13: final dataset = Phase 2B documents after QC,
# minus outliers (Topic -1, not assigned to any topic by HDBSCAN: model decision) and minus the topics
# listed in data/frozen/13_topics_to_remove.csv (one row per topic: Topic,reason).
# The list (18 off-domain topics) comes from the expert review of every Phase 2B topic by the authors
# (review sheet Review_Clusters_AV_Round_2_v2.xlsx, 2026-12-22: 17 topics "Exclude" + Topic 23 "Exclude?").
# ============================================================
OUTPUT_BASE="${REPO_ROOT}/generated_data"
SCRIPT_DIR="${REPO_ROOT}/analysis"
QC_DIR="${OUTPUT_BASE}/11_apply_qc"
TOPICS_TO_REMOVE="${FROZEN_DIR}/13_topics_to_remove.csv"   # the 18 topics of Supplementary Methods S5 (local, see README)
OUTPUT_DIR="${OUTPUT_BASE}/13_final_dataset"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH

python "${SCRIPT_DIR}/13_final_dataset.py" \
    --qc-dir "${QC_DIR}" \
    --topics-to-remove "${TOPICS_TO_REMOVE}" \
    --output-dir "${OUTPUT_DIR}"
EXIT_CODE=$?
if [ ${EXIT_CODE} -eq 0 ]; then echo "SUCCESS: Step 13 completed -> ${OUTPUT_DIR}"; else echo "FAILED: Step 13 (exit ${EXIT_CODE})"; fi
conda deactivate
exit ${EXIT_CODE}
