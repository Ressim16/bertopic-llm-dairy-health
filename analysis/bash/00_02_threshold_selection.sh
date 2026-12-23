#!/bin/bash

#SBATCH --exclude=cnode01   # UMAP/HDBSCAN fits are reproducible only on bnode* (epyc2) nodes
#SBATCH --job-name=00_02_threshold
#SBATCH --nodes=1
#SBATCH --mem=96G   # margin for the dense TF-IDF matrix (no effect on results)
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00   # on Ubelix the exact Faiss search runs on 1 core (00_01 took 3.4 h); the published run used another machine (34 min)
#SBATCH --output=logs/00_02_threshold_%j.out
#SBATCH --error=logs/00_02_threshold_%j.err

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
# Step 002: Threshold Selection and Auto-Deduplication
# ============================================================

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================

# Input directory
INPUT_DIR="${RAW_DIR}"

# Base output directory
OUTPUT_BASE="${REPO_ROOT}/generated_data"

# Script directory
SCRIPT_DIR="${REPO_ROOT}/analysis"

# Output directory for this step
OUTPUT_DIR="${OUTPUT_BASE}/00_02_threshold"

# Input files
# Labeled pairs (manually labeled from Step 00_01 output)
LABELED_FILE="${INPUT_DIR}/duplicates_review_70_for_labeling.csv"

# Raw inputs (Step 00_02 rebuilds the merged+exact-dedup dataset in-memory)
PUBMED_FILE="${INPUT_DIR}/pubmed_abstracts_luis_string_2000_2025_cleaned.csv"
SCOPUS_FILE="${INPUT_DIR}/scopus_abstracts_articles_luis_2000_2025_cleaned.csv"

# ============================================================
# PARAMETERS
# ============================================================

# Threshold evaluation range
T_MIN=$(cfg 00_02_threshold_selection t_min) || exit 1
T_MAX=$(cfg 00_02_threshold_selection t_max) || exit 1
T_STEP=$(cfg 00_02_threshold_selection t_step) || exit 1

# Target precision for auto-drop threshold selection
TARGET_PRECISION=$(cfg 00_02_threshold_selection target_precision) || exit 1

# Beta for F-beta score (< 1 favors precision)
BETA=$(cfg 00_02_threshold_selection beta) || exit 1

# FAISS search parameters
TOP_K=$(cfg 00_02_threshold_selection top_k) || exit 1

# TF-IDF parameters
TFIDF_MAX_DF=$(cfg 00_02_threshold_selection tfidf_max_df) || exit 1
TFIDF_MIN_DF=$(cfg 00_02_threshold_selection tfidf_min_df) || exit 1

# Year filtering parameters (discard documents outside this range)
MIN_YEAR=$(cfg 00_02_threshold_selection min_year) || exit 1
MAX_YEAR=$(cfg 00_02_threshold_selection max_year) || exit 1

# ============================================================
# EXECUTION
# ============================================================


# Create log directory
mkdir -p "${REPO_ROOT}/logs"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Log environment
echo "=========================================="
echo "STEP 002: THRESHOLD SELECTION"
echo "=========================================="
echo "Date:             $(date)"
echo "Host:             $(hostname)"
echo "Job ID:           ${SLURM_JOB_ID:-N/A}"
echo "Labeled file:     ${LABELED_FILE}"
echo "PubMed input:     ${PUBMED_FILE}"
echo "Scopus input:     ${SCOPUS_FILE}"
echo "Output:           ${OUTPUT_DIR}"
echo "Threshold range:  ${T_MIN} - ${T_MAX} (step: ${T_STEP})"
echo "Target precision: ${TARGET_PRECISION}"
echo "Beta:             ${BETA}"
echo "Year range:       ${MIN_YEAR} - ${MAX_YEAR}"
echo "=========================================="
echo ""

# Check if input files exist
if [ ! -f "${LABELED_FILE}" ]; then
    echo "ERROR: Labeled file not found: ${LABELED_FILE}"
    echo ""
    echo "Please ensure you have:"
    echo "  1. Run 00_01_pairwise_comparison.sh"
    echo "  2. Manually labeled the 'is_duplicate' column in candidate_pairs_for_labeling.csv"
    echo "  3. Saved it as: ${LABELED_FILE}"
    exit 1
fi


if [ ! -f "${PUBMED_FILE}" ]; then
    echo "ERROR: PubMed file not found: ${PUBMED_FILE}"
    exit 1
fi

if [ ! -f "${SCOPUS_FILE}" ]; then
    echo "ERROR: Scopus file not found: ${SCOPUS_FILE}"
    exit 1
fi

# ------------------------------------------------------------
# Lightweight runtime estimate + wall-clock timer
# ------------------------------------------------------------
PUBMED_N=$(( $(wc -l < "${PUBMED_FILE}") - 1 ))
SCOPUS_N=$(( $(wc -l < "${SCOPUS_FILE}") - 1 ))
TOTAL_N=$(( PUBMED_N + SCOPUS_N ))

# Empirical baseline (adjust if you have better numbers)
BASE_DOCS=74000
BASE_MIN=50  # Step 002 includes threshold sweep + one FAISS pass

# Linear scaling estimate (good enough for logging)
EST_MIN=$(( (TOTAL_N * BASE_MIN) / BASE_DOCS ))
EST_MAX=$(( (TOTAL_N * (BASE_MIN + 40)) / BASE_DOCS ))

echo "Doc counts (raw): PubMed=${PUBMED_N}, Scopus=${SCOPUS_N}, Total=${TOTAL_N}"
echo "Estimated wall time: ~${EST_MIN}-${EST_MAX} minutes (baseline: ${BASE_MIN} min @ ${BASE_DOCS} docs)"
echo ""

# Start timer
START_TS=$(date +%s)

# Execute Python script
python "${SCRIPT_DIR}/00_02_threshold_selection.py" \
    --labeled-file "${LABELED_FILE}" \
    --pubmed-file "${PUBMED_FILE}" \
    --scopus-file "${SCOPUS_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --t-min "${T_MIN}" \
    --t-max "${T_MAX}" \
    --t-step "${T_STEP}" \
    --target-precision "${TARGET_PRECISION}" \
    --beta "${BETA}" \
    --top-k "${TOP_K}" \
    --tfidf-max-df "${TFIDF_MAX_DF}" \
    --tfidf-min-df "${TFIDF_MIN_DF}" \
    --min-year "${MIN_YEAR}" \
    --max-year "${MAX_YEAR}"

EXIT_CODE=$?

# Stop timer
END_TS=$(date +%s)
ELAPSED_SEC=$((END_TS - START_TS))
ELAPSED_MIN=$((ELAPSED_SEC / 60))
ELAPSED_REM=$((ELAPSED_SEC % 60))

echo ""
echo "Elapsed time: ${ELAPSED_MIN} min ${ELAPSED_REM} sec (${ELAPSED_SEC} seconds total)"

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 00_02 completed"
    echo "=========================================="
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/threshold_metrics.csv"
    echo "  - ${OUTPUT_DIR}/merged_cleaned_auto_dedup.csv"
    echo "  - ${OUTPUT_DIR}/auto_drop_log.csv"
    echo "  - ${OUTPUT_DIR}/similarity_edges.csv"
    echo "  - ${OUTPUT_DIR}/threshold_statistics.json"
    echo "  - ${OUTPUT_DIR}/threshold_summary.txt"
    echo "  - ${OUTPUT_DIR}/step_00_02_threshold.log"
    echo ""
    echo "Next step:"
    echo "  1. Copy the deduplicated dataset to input directory:"
    echo "     cp ${OUTPUT_DIR}/merged_cleaned_auto_dedup.csv ${INPUT_DIR}/"
    echo "  2. Run 01_filter.sh"
else
    echo "FAILED: Step 00_02 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${OUTPUT_DIR}/step_00_02_threshold.log"
    echo "  - ${REPO_ROOT}/logs/00_02_threshold_${SLURM_JOB_ID}.err"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}