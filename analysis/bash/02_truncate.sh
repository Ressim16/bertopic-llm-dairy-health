#!/bin/bash

#SBATCH --exclude=cnode01   # UMAP/HDBSCAN fits are reproducible only on bnode* (epyc2) nodes
#SBATCH --job-name=02_truncate
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/02_truncate_%j.out
#SBATCH --error=logs/02_truncate_%j.err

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
# Step 02: Truncate Abstracts
# ============================================================

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================

# Base output directory
OUTPUT_BASE="${REPO_ROOT}/generated_data"

# Script directory
SCRIPT_DIR="${REPO_ROOT}/analysis"

# Input from Step 01
INPUT_FILE="${OUTPUT_BASE}/01_filter/filtered_abstracts.csv"

# Output directory for this step
OUTPUT_DIR="${OUTPUT_BASE}/02_truncate"

# Model and parameters
EMBEDDING_MODEL=$(cfg 02_truncate embedding_model) || exit 1
MAX_TOKENS=$(cfg 02_truncate max_tokens) || exit 1

# ============================================================
# EXECUTION
# ============================================================


# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Log environment
echo "=========================================="
echo "STEP 02: TRUNCATE ABSTRACTS"
echo "=========================================="
echo "Date:         $(date)"
echo "Host:         $(hostname)"
echo "Job ID:       ${SLURM_JOB_ID:-N/A}"
echo "Input:        ${INPUT_FILE}"
echo "Output:       ${OUTPUT_DIR}"
echo "Model:        ${EMBEDDING_MODEL}"
echo "Max tokens:   ${MAX_TOKENS}"
echo "=========================================="
echo ""

# Check if input file exists
if [ ! -f "${INPUT_FILE}" ]; then
    echo "ERROR: Input file not found: ${INPUT_FILE}"
    echo "Make sure Step 01 completed successfully."
    exit 1
fi

# Execute Python script
python "${SCRIPT_DIR}/02_truncate.py" \
    --input-file "${INPUT_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --model-name "${EMBEDDING_MODEL}" \
    --max-tokens ${MAX_TOKENS} \
    --text-column "Abstract"

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 02 completed"
    echo "=========================================="
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/abstracts_with_truncation.csv"
    echo "  - ${OUTPUT_DIR}/truncation_statistics.json"
    echo "  - ${OUTPUT_DIR}/truncation_summary.txt"
    echo "  - ${OUTPUT_DIR}/step_02_truncate.log"
    echo ""
    echo "Next step: Run 03_embed.sh"
else
    echo "FAILED: Step 02 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${OUTPUT_DIR}/step_02_truncate.log"
    echo "  - ${REPO_ROOT}/logs/02_truncate_${SLURM_JOB_ID}.err"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}