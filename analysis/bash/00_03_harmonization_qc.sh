#!/bin/bash

#SBATCH --exclude=cnode01   # keep all CPU steps on bnode* (epyc2) nodes
#SBATCH --job-name=00_03_harmonization_qc
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=logs/00_03_harmonization_qc_%j.out
#SBATCH --error=logs/00_03_harmonization_qc_%j.err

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
# Step 00_03: Data Preprocessing & Source Harmonization
# ============================================================
# Harmonizes PubMed / Scopus records from the Step 00_02 output
# (text artefacts, metadata formats, residual cross-source
# duplicates) and writes a full before/after EDA + audit trail.

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================


# Raw exports (READ-ONLY inputs)
INPUT_DIR="${RAW_DIR}"


# Base output directory
OUTPUT_BASE="${REPO_ROOT}/generated_data"

# Script directory
SCRIPT_DIR="${REPO_ROOT}/analysis"

# Output directory for this step
OUTPUT_DIR="${OUTPUT_BASE}/00_03_harmonization_qc"

# Log / audit directory for this step (one sub-folder per run)
RUN_ID="${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}"
# Fixed path: removed_records.csv, duplicate_pairs.csv, text_changes_log.csv, ...
# are read by steps 11 and 12. The SLURM .out/.err logs go to ${REPO_ROOT}/logs/.
LOG_DIR="${OUTPUT_DIR}/qc_logs"

# Input files
INPUT_FILE="${FROZEN_DIR}/00_02_threshold/merged_cleaned_auto_dedup_af_2000.csv"
PUBMED_RAW="${INPUT_DIR}/pubmed_abstracts_luis_string_2000_2025_cleaned.csv"
SCOPUS_RAW="${INPUT_DIR}/scopus_abstracts_articles_luis_2000_2025_cleaned.csv"

# ============================================================
# PARAMETERS
# ============================================================

# Abstract length bounds (words, after cleaning)
#   < 30   : stubs, corrections, news items (see removed_records.csv)
#   > 1000 : not abstracts (reports, monographs, full plain-language summaries)
MIN_WORDS=$(cfg 00_03_harmonization_qc min_words) || exit 1
MAX_WORDS=$(cfg 00_03_harmonization_qc max_words) || exit 1

# Non-English heuristic: English stopword ratio below this AND below foreign ratio
MIN_ENGLISH_RATIO=$(cfg 00_03_harmonization_qc min_english_ratio) || exit 1

# Scopus document types removed as notices (subtypeDescription values)
EXCLUDE_SCOPUS_SUBTYPES=$(cfg 00_03_harmonization_qc exclude_scopus_subtypes) || exit 1

# Scopus document types removed as non-articles (+ PubMed NCBI Bookshelf entries)
NON_ARTICLE_SCOPUS_SUBTYPES=$(cfg 00_03_harmonization_qc non_article_scopus_subtypes) || exit 1

# Step 00_02 settings (only used to report the cosine 00_02 gave to residual duplicates)
THRESHOLD_00_02=$(cfg 00_03_harmonization_qc threshold_00_02) || exit 1
TFIDF_MAX_DF=$(cfg 00_03_harmonization_qc tfidf_max_df) || exit 1

# Year range sanity check (already applied in 00_02)
MIN_YEAR=$(cfg 00_03_harmonization_qc min_year) || exit 1
MAX_YEAR=$(cfg 00_03_harmonization_qc max_year) || exit 1

# ============================================================
# EXECUTION
# ============================================================


mkdir -p "${REPO_ROOT}/logs" "${LOG_DIR}" "${OUTPUT_DIR}"

echo "=========================================="
echo "STEP 00_03: DATA PREPROCESSING"
echo "=========================================="
echo "Date:       $(date)"
echo "Host:       $(hostname)"
echo "Job ID:     ${SLURM_JOB_ID:-N/A}"
echo "Input:      ${INPUT_FILE}"
echo "PubMed raw: ${PUBMED_RAW}"
echo "Scopus raw: ${SCOPUS_RAW}"
echo "Output:     ${OUTPUT_DIR}"
echo "Logs:       ${LOG_DIR}"
echo "=========================================="
echo ""

for f in "${INPUT_FILE}" "${PUBMED_RAW}" "${SCOPUS_RAW}"; do
    if [ ! -f "${f}" ]; then
        echo "ERROR: Input file not found: ${f}"
        exit 1
    fi
done

START_TS=$(date +%s)

python "${SCRIPT_DIR}/00_03_harmonization_qc.py" \
    --input-file "${INPUT_FILE}" \
    --pubmed-raw "${PUBMED_RAW}" \
    --scopus-raw "${SCOPUS_RAW}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-dir "${LOG_DIR}" \
    --min-words "${MIN_WORDS}" \
    --max-words "${MAX_WORDS}" \
    --min-english-ratio "${MIN_ENGLISH_RATIO}" \
    --exclude-scopus-subtypes "${EXCLUDE_SCOPUS_SUBTYPES}" \
    --non-article-scopus-subtypes "${NON_ARTICLE_SCOPUS_SUBTYPES}" \
    --threshold-00-02 "${THRESHOLD_00_02}" \
    --tfidf-max-df "${TFIDF_MAX_DF}" \
    --min-year "${MIN_YEAR}" \
    --max-year "${MAX_YEAR}"

EXIT_CODE=$?

END_TS=$(date +%s)
ELAPSED_SEC=$((END_TS - START_TS))
echo ""
echo "Elapsed time: $((ELAPSED_SEC / 60)) min $((ELAPSED_SEC % 60)) sec"

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 00_03 completed"
    echo "=========================================="
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/merged_harmonized.csv"
    echo "  - ${OUTPUT_DIR}/preprocessing_statistics.json"
    echo "Logs / audit:"
    echo "  - ${LOG_DIR}/00_03_preprocessing.log"
    echo "  - ${LOG_DIR}/eda_report.txt"
    echo "  - ${LOG_DIR}/eda_source_comparison.csv"
    echo "  - ${LOG_DIR}/removed_records.csv"
    echo "  - ${LOG_DIR}/text_changes_log.csv"
    echo "  - ${LOG_DIR}/duplicate_pairs.csv"
    echo "  - ${LOG_DIR}/char_mapping_log.csv"
    echo ""
    echo "Next step: Run 01_filter.sh with INPUT_FILE=${OUTPUT_DIR}/merged_harmonized.csv"
else
    echo "FAILED: Step 00_03 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${LOG_DIR}/00_03_preprocessing.log"
    echo "  - ${REPO_ROOT}/logs/00_03_preprocessing_${SLURM_JOB_ID}.err"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}
