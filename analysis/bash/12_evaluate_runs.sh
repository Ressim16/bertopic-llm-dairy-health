#!/bin/bash

#SBATCH --exclude=cnode01   # UMAP/HDBSCAN fits are reproducible only on bnode* (epyc2) nodes
#SBATCH --job-name=12_evaluate_runs
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/12_evaluate_runs_%j.out
#SBATCH --error=logs/12_evaluate_runs_%j.err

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
# Step 12: Evaluate BERTopic models (as fitted / after QC) + manuscript numbers
# ============================================================
# Computes silhouette, coherence (c_npmi), diversity, and coverage
# for both trained models:
#   - Step 05: full corpus, before manual topic curation
#   - Step 09: filtered corpus, after manual topic curation (re-run)
#
# Topic assignments are read from frozen CSVs produced by Steps 05/09
# rather than recomputed, so manual curation decisions are preserved.
# ============================================================

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================

OUTPUT_BASE="${REPO_ROOT}/generated_data"
SCRIPT_DIR="${REPO_ROOT}/analysis"
OUTPUT_DIR="${OUTPUT_BASE}/12_evaluate_runs"
QC_DIR="${OUTPUT_BASE}/11_apply_qc"

TEXT_COLUMN=$(cfg 12_evaluate_runs text_column) || exit 1
TOP_N_WORDS=$(cfg 12_evaluate_runs top_n_words) || exit 1

# ============================================================
# EXECUTION
# ============================================================


export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONNOUSERSITE=1
unset PYTHONPATH

mkdir -p "${OUTPUT_DIR}"

echo "=========================================="
echo "STEP 5b: EVALUATE BERTOPIC RUNS"
echo "=========================================="
echo "Date:         $(date)"
echo "Host:         $(hostname)"
echo "Job ID:       ${SLURM_JOB_ID:-N/A}"
echo "CPUs:         ${SLURM_CPUS_PER_TASK:-8}"
echo "Output base:  ${OUTPUT_BASE}"
echo "Output dir:   ${OUTPUT_DIR}"
echo ""
echo "Paths resolved from output base:"
echo "  Step 05 model:       ${OUTPUT_BASE}/05_bertopic_full/bertopic_model/"
echo "  Step 05 corpus:      ${OUTPUT_BASE}/02_truncate/abstracts_with_truncation.csv"
echo "  Step 05 embeddings:  ${OUTPUT_BASE}/03_embeddings/embeddings.npy"
echo "  Step 05 assignments: ${OUTPUT_BASE}/05_bertopic_full/topic_assignments_frozen.csv"
echo "  Step 09 model:       ${OUTPUT_BASE}/09_train_rerun/bertopic_model_rerun/"
echo "  Step 09 corpus:      ${OUTPUT_BASE}/07_filtered/abstracts_topic_filtered.csv"
echo "  Step 09 embeddings:  ${OUTPUT_BASE}/08_re_embed/embeddings_rerun.npy"
echo "  Step 09 assignments: ${OUTPUT_BASE}/09_train_rerun/topic_assignments_frozen_rerun.csv"
echo "=========================================="
echo ""

python "${SCRIPT_DIR}/12_evaluate_runs.py" \
    --output-base "${OUTPUT_BASE}" \
    --qc-dir "${QC_DIR}" \
    --frozen-00-02-dir "${FROZEN_DIR}/00_02_threshold" \
    --output-dir  "${OUTPUT_DIR}" \
    --text-column "${TEXT_COLUMN}" \
    --top-n-words ${TOP_N_WORDS}

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 12 completed"
    echo "=========================================="
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/evaluation_results.json"
    echo "  - ${OUTPUT_DIR}/evaluation_results.csv"
    echo "  - ${OUTPUT_DIR}/manuscript_numbers.csv"
    echo "  - ${OUTPUT_DIR}/step_12_evaluate_runs.log"
    echo ""
    echo "Results summary:"
    python - <<PYSUM
import json
with open("${OUTPUT_DIR}/evaluation_results.json") as f:
    results = json.load(f)
print(f"  {'Metric':<25} {'Initial run (05)':>18} {'Re-run (09)':>18}")
print(f"  {'-'*63}")
metrics = [
    ("n_documents",      "Documents"),
    ("n_topics",         "Topics"),
    ("n_outliers",       "Outliers"),
    ("coverage",         "Coverage"),
    ("silhouette",       "Silhouette"),
    ("coherence_c_npmi", "Coherence (c_npmi)"),
    ("coherence_u_mass", "Coherence (u_mass)"),
    ("diversity",        "Diversity"),
]
print("  (after QC = values reported in the manuscript)")
r05 = [r for r in results if r["run_label"] == "initial_run" and r["version"] == "after_qc"][0]
r09 = [r for r in results if r["run_label"] == "rerun_after_curation" and r["version"] == "after_qc"][0]
for key, label in metrics:
    v05 = r05.get(key)
    v09 = r09.get(key)
    fmt05 = f"{v05:>18}" if isinstance(v05, int) else (f"{v05:>18.4f}" if v05 is not None else f"{'N/A':>18}")
    fmt09 = f"{v09:>18}" if isinstance(v09, int) else (f"{v09:>18.4f}" if v09 is not None else f"{'N/A':>18}")
    print(f"  {label:<25} {fmt05} {fmt09}")
PYSUM
else
    echo "FAILED: Step 12 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${OUTPUT_DIR}/step_12_evaluate_runs.log"
    echo "  - ${REPO_ROOT}/logs/12_evaluate_runs_${SLURM_JOB_ID}.err"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}