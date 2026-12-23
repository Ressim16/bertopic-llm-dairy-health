#!/bin/bash

#SBATCH --exclude=cnode01   # keep all CPU steps on bnode* (epyc2) nodes
#SBATCH --job-name=11_apply_qc
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/11_apply_qc_%j.out
#SBATCH --error=logs/11_apply_qc_%j.err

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
# Step 11: apply harmonization and quality control (00_03)
# to the fitted topic models of steps 05 and 09 (no refit, no re-assignment).
# Inputs: 00_02, 00_03, 01, 03, 05, 06, 07, 08, 09, 10 outputs. See 11_apply_qc.py docstring.
# ============================================================
OUTPUT_BASE="${REPO_ROOT}/generated_data"
SCRIPT_DIR="${REPO_ROOT}/analysis"
OUTPUT_DIR="${OUTPUT_BASE}/11_apply_qc"
MODEL_NAME=$(cfg 11_apply_qc tokenizer) || exit 1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
mkdir -p "${OUTPUT_DIR}"

echo "STEP 11: APPLY QC | $(date) | host $(hostname) | job ${SLURM_JOB_ID:-N/A}"
python "${SCRIPT_DIR}/11_apply_qc.py" \
    --output-base "${OUTPUT_BASE}" \
    --script-dir "${SCRIPT_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --frozen-00-02-dir "${FROZEN_DIR}/00_02_threshold" \
    --model-name "${MODEL_NAME}"
EXIT_CODE=$?
if [ ${EXIT_CODE} -eq 0 ]; then echo "SUCCESS: Step 11 completed -> ${OUTPUT_DIR}"; else echo "FAILED: Step 11 (exit ${EXIT_CODE})"; fi
conda deactivate
exit ${EXIT_CODE}
