#!/bin/bash

#SBATCH --exclude=cnode01   # keep all CPU steps on bnode* (epyc2) nodes
#SBATCH --job-name=14_doi_export
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/14_doi_export_%j.out
#SBATCH --error=logs/14_doi_export_%j.err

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
# Step 14: files deposited in the open-access dataset (DOI 10.48620/97138), without abstract text,
# with a manifest (rows, columns, md5). See analysis/14_doi_export.py.
# ============================================================
OUTPUT_BASE="${REPO_ROOT}/generated_data"
SCRIPT_DIR="${REPO_ROOT}/analysis"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH

OUTPUT_DIR="${OUTPUT_BASE}/14_doi_export"
python "${SCRIPT_DIR}/14_doi_export.py" \
    --output-base "${OUTPUT_BASE}" \
    --output-dir "${OUTPUT_DIR}"
EXIT_CODE=$?
if [ ${EXIT_CODE} -eq 0 ]; then echo "SUCCESS: 14_doi_export completed"; else echo "FAILED: 14_doi_export (exit ${EXIT_CODE})"; fi
conda deactivate
exit ${EXIT_CODE}
