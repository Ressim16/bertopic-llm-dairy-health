#!/bin/bash
# ============================================================
# Pipeline runner: submits the steps as SLURM jobs chained with --dependency=afterok
# ------------------------------------------------------------
# Usage (from anywhere):  bash analysis/bash/run_pipeline.sh <part>
#   dedup    00_01 -> 00_02 -> 00_03        deduplication and harmonization (raw exports in data/raw/)
#   phase1   01 -> 06                       Phase 2A: first topic model
#   phase2   07 -> 14                       Phase 2B: curated corpus, final model, evaluation, DOI export
#   figures  visualization/make_figures.sh  figures of the manuscript and the supplement
#   all      dedup + phase1 + phase2 + figures
#
# NOTE: 00_02 is not bit-reproducible across machines (see README). 00_03 and the following steps
# therefore read the FROZEN published 00_02 output (data/frozen/00_02_threshold/), not the rerun
# written to generated_data/00_02_threshold/.
# Steps 06 and 10 reuse the published LLM labels (data/frozen/) unless
# reuse_published_labels: false is set in config.yml (then submit them on a GPU node, see their .sh).
#
# SLURM account and e-mail: slurm.account and slurm.mail_user in config.yml (added only if not empty).
# Job ids are appended to logs/pipeline_jobids.txt.
# ============================================================
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT
BASH_DIR="${REPO_ROOT}/analysis/bash"
RAW_DIR="${REPO_ROOT}/data/raw"
FROZEN_DIR="${REPO_ROOT}/data/frozen"
OUTPUT_BASE="${REPO_ROOT}/generated_data"
LOG_DIR="${REPO_ROOT}/logs"
RUN_LOG="${LOG_DIR}/pipeline_jobids.txt"
mkdir -p "${LOG_DIR}"

PART="$1"
case "${PART}" in
    dedup|phase1|phase2|figures|all) ;;
    *) echo "Usage: bash analysis/bash/run_pipeline.sh dedup|phase1|phase2|figures|all" >&2; exit 1 ;;
esac

# SLURM account and e-mail from config.yml
module load Anaconda3
eval "$(conda shell.bash hook)"
conda activate bertopic_gpu
cfg() {  # print one value of config.yml; fails if the key is missing
    python -c 'import sys, yaml; v = yaml.safe_load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]]; print(str(v).lower() if isinstance(v, bool) else v)' \
        "${REPO_ROOT}/config.yml" "$1" "$2" || { echo "ERROR: config.yml has no value for $1.$2" >&2; return 1; }
}
SLURM_ACCOUNT=$(cfg slurm account) || exit 1
SLURM_MAIL_USER=$(cfg slurm mail_user) || exit 1
conda deactivate

# submit <label> <script path from the repository root> [dependency job id]  -> prints the job id
submit() {
    local label="$1" script="$2" dep="$3" out jid
    local opts=(--parsable --export=ALL,REPO_ROOT="${REPO_ROOT}")
    [ -f "${REPO_ROOT}/${script}" ] || { echo "ERROR: missing ${script}" >&2; exit 1; }
    [ -n "${SLURM_ACCOUNT}" ] && opts+=(--account="${SLURM_ACCOUNT}")
    [ -n "${SLURM_MAIL_USER}" ] && opts+=(--mail-user="${SLURM_MAIL_USER}" --mail-type=fail,end)
    [ -n "${dep}" ] && opts+=(--dependency=afterok:${dep})
    # Submitted from the repository root: the relative '#SBATCH --output=logs/...' paths resolve to logs/
    out=$(cd "${REPO_ROOT}" && sbatch "${opts[@]}" "${script}") || exit 1
    jid="${out%%;*}"
    echo "$(date '+%F %T') ${label} ${script} job=${jid} after=${dep:-none}" >> "${RUN_LOG}"
    echo "  ${label}: job ${jid}${dep:+ (after ${dep})}" >&2
    echo "${jid}"
}

chain() {  # chain <label> <script>: submit after the previous job (DEP) and stop the runner on failure
    DEP=$(submit "$1" "$2" "${DEP}") || exit 1
}

require() {  # require <file> <message>
    [ -f "$1" ] || { echo "ERROR: $1 not found. $2" >&2; exit 1; }
}

DEP=""
if [ "${PART}" = "dedup" ] || [ "${PART}" = "all" ]; then
    for f in pubmed_abstracts_luis_string_2000_2025_cleaned.csv scopus_abstracts_articles_luis_2000_2025_cleaned.csv \
             duplicates_review_70_for_labeling.csv; do
        require "${RAW_DIR}/${f}" "See README, Data."
    done
    chain 00_01 analysis/bash/00_01_pairwise_comparison.sh
    chain 00_02 analysis/bash/00_02_threshold_selection.sh
    chain 00_03 analysis/bash/00_03_harmonization_qc.sh
fi

if [ "${PART}" = "phase1" ] || [ "${PART}" = "all" ]; then
    require "${FROZEN_DIR}/00_02_threshold/merged_cleaned_auto_dedup_af_2000.csv" "See README, Data."
    [ -n "${DEP}" ] || require "${OUTPUT_BASE}/00_03_harmonization_qc/merged_harmonized.csv" "Run the 'dedup' part first."
    for step in 01_filter 02_truncate 03_embed 04_grid_search 05_bertopic_full 06_llm_labeling; do
        chain "${step}" "analysis/bash/${step}.sh"
    done
fi

if [ "${PART}" = "phase2" ] || [ "${PART}" = "all" ]; then
    [ -n "${DEP}" ] || require "${OUTPUT_BASE}/06_llm_labels/topic_info_with_llm.csv" "Run the 'phase1' part first."
    require "${FROZEN_DIR}/13_topics_to_remove.csv" "See README, Data."
    for step in 07_cluster_filtering 08_re_embed 09_train_rerun_model 10_label_topics \
                11_apply_qc 12_evaluate_runs 13_final_dataset 14_doi_export; do
        chain "${step}" "analysis/bash/${step}.sh"
    done
fi

if [ "${PART}" = "figures" ] || [ "${PART}" = "all" ]; then
    chain figures visualization/make_figures.sh
fi

echo "Submitted '${PART}'; last job: ${DEP}. Job ids: ${RUN_LOG}"
