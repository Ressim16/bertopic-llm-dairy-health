#!/bin/bash

#SBATCH --exclude=cnode01
# Default = REUSE the published (frozen) labels -> CPU only.
# To REGENERATE labels with LLaMA 3.1 8B: set reuse_published_labels: false in config.yml and submit with
#   sbatch --partition=gpu --gres=gpu:h100:1 <this script>
#   (generated labels vary slightly with hardware; the LLM confidence score is never written to the outputs)
#SBATCH --job-name=06_llm_label
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/06_llm_labeling_%j.out
#SBATCH --error=logs/06_llm_labeling_%j.err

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
# Step 06: Label Topics with LLM for Manual Review
# ============================================================
# This script uses a local Llama model to automatically label
# and summarize topics, with enhanced focus on dairy cattle
# health relevance. The output helps with manual review in
# deciding which topics to keep/remove in Step 07.
# ============================================================

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================

# Base output directory
OUTPUT_BASE="${REPO_ROOT}/generated_data"

# Script directory
SCRIPT_DIR="${REPO_ROOT}/analysis"

# Input from Step 05
TOPIC_INFO="${OUTPUT_BASE}/05_bertopic_full/topic_info_full.csv"
DOCUMENT_INFO="${OUTPUT_BASE}/05_bertopic_full/document_info_full.csv"

# Input from Step 03
EMBEDDINGS="${OUTPUT_BASE}/03_embeddings/embeddings.npy"

# Output directory for this step
OUTPUT_DIR="${OUTPUT_BASE}/06_llm_labels"

# Frozen published labels (LLM_Confidence column removed), unless reuse_published_labels: false in config.yml
REUSE_LABELS=""
if [ "$(cfg 06_llm_labeling reuse_published_labels)" = "true" ]; then
    REUSE_LABELS="${FROZEN_DIR}/06_llm_labels_published.csv"
fi

# ============================================================
# HUGGINGFACE TOKEN (REQUIRED FOR LLAMA MODEL)
# ============================================================
# Only needed to REGENERATE the labels (reuse_published_labels: false). Order of precedence:
# huggingface.token in config.yml (never commit it), then the HF_TOKEN environment variable,
# then ~/.cache/huggingface/token (`huggingface-cli login`). Token: https://huggingface.co/settings/tokens
HF_TOKEN_CFG=$(cfg huggingface token) || exit 1
[ -n "${HF_TOKEN_CFG}" ] && export HF_TOKEN="${HF_TOKEN_CFG}"
if [ -z "${HF_TOKEN:-}" ] && [ -f ~/.cache/huggingface/token ]; then
    export HF_TOKEN=$(cat ~/.cache/huggingface/token)
fi
if [ -z "${REUSE_LABELS}" ] && [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN is not set; it is required to regenerate the labels with LLaMA." >&2
    exit 1
fi
export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN:-}"

# ============================================================
# MODEL CONFIGURATION
# ============================================================
# Model to use (default: Llama 3.1 8B Instruct)
export LLAMA_MODEL=$(cfg 06_llm_labeling model_name) || exit 1

# Use 4-bit quantization (0=no, 1=yes)
# Set to 1 if running on GPU with limited memory
export LLAMA_4BIT=$(cfg 06_llm_labeling use_4bit) || exit 1

# ============================================================
# EXECUTION
# ============================================================

# Load modules
module load GCC/11.2.0  # For CUDA support

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Log environment
echo "=========================================="
echo "STEP 06: LLM TOPIC LABELING"
echo "=========================================="
echo "Date:          $(date)"
echo "Host:          $(hostname)"
echo "Job ID:        ${SLURM_JOB_ID:-N/A}"
echo "GPU:           ${SLURM_GRES:-N/A}"
echo "CPUs:          ${SLURM_CPUS_PER_TASK:-8}"
echo "Topic info:    ${TOPIC_INFO}"
echo "Doc info:      ${DOCUMENT_INFO}"
echo "Embeddings:    ${EMBEDDINGS}"
echo "Output:        ${OUTPUT_DIR}"
echo "Model:         ${LLAMA_MODEL}"
echo "4-bit quant:   ${LLAMA_4BIT}"
echo "=========================================="
echo ""

# Check GPU availability
echo "Checking GPU..."
nvidia-smi || echo "Warning: nvidia-smi not available"
echo ""

# Verify PyTorch can see GPU
echo "Verifying PyTorch GPU access..."
python - <<'PYCHECK'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"GPU count: {torch.cuda.device_count()}")
else:
    print("WARNING: CUDA not available to PyTorch!")
PYCHECK
echo ""

# Check if input files exist
if [ ! -f "${TOPIC_INFO}" ]; then
    echo "ERROR: Topic info not found: ${TOPIC_INFO}"
    echo "Make sure Step 05 completed successfully."
    exit 1
fi

if [ ! -f "${DOCUMENT_INFO}" ]; then
    echo "ERROR: Document info not found: ${DOCUMENT_INFO}"
    echo "Make sure Step 05 completed successfully."
    exit 1
fi

if [ ! -f "${EMBEDDINGS}" ]; then
    echo "ERROR: Embeddings not found: ${EMBEDDINGS}"
    echo "Make sure Step 03 completed successfully."
    exit 1
fi

echo "LLM Labeling Configuration:"
echo "  - Uses local Llama model (no API calls)"
echo "  - Analyzes top-10 representative documents per topic"
echo "  - Generates structured labels with dairy health focus"
echo "  - Identifies potential non-dairy aspects"
echo "  - Provides dairy specificity score (1-5)"
echo ""
echo "This will help you decide which topics to Keep/Remove in Step 07"
echo ""
echo "Starting LLM labeling..."
echo "This may take 4-8 hours depending on GPU and number of topics..."
echo ""

# Execute Python script
python "${SCRIPT_DIR}/06_llm_labeling.py" \
    --topic-info "${TOPIC_INFO}" \
    --document-info "${DOCUMENT_INFO}" \
    --embeddings "${EMBEDDINGS}" \
    --output-dir "${OUTPUT_DIR}" \
    ${REUSE_LABELS:+--reuse-labels "${REUSE_LABELS}"}

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 06 completed"
    echo "=========================================="
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/topic_labels_llm.csv"
    echo "  - ${OUTPUT_DIR}/topic_info_with_llm.csv"
    echo "  - ${OUTPUT_DIR}/step_06_summary.json"
    echo "  - ${OUTPUT_DIR}/step_06_llm_labeling.log"
    echo ""
    
    # Show dairy specificity distribution
    if [ -f "${OUTPUT_DIR}/step_06_summary.json" ]; then
        echo "Dairy Specificity Distribution:"
        python - <<PYSUM
import json
try:
    with open("${OUTPUT_DIR}/step_06_summary.json") as f:
        summary = json.load(f)
    dist = summary.get("dairy_specificity_distribution", {})
    for score in range(5, 0, -1):
        count = dist.get(f"score_{score}", 0)
        print(f"  Score {score}: {count} topics")
except Exception as e:
    print(f"  Could not read summary: {e}")
PYSUM
        echo ""
    fi
    
    echo "Next steps:"
    echo "  1. Review ${OUTPUT_DIR}/topic_info_with_llm.csv"
    echo "  2. For each topic, check:"
    echo "     - LLM_DairySpecificityScore (1-5)"
    echo "     - LLM_PotentialNonDairyFocus"
    echo "     - LLM_LinkToDairyCattleHealth"
    echo "  3. Decide which topics to Keep/Remove"
    echo "  4. Update TOPIC_CLASSIFICATION in 07_cluster_filtering.py"
    echo "  5. Run Step 07 to filter dataset"
    echo ""
else
    echo "FAILED: Step 06 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${OUTPUT_DIR}/step_06_llm_labeling.log"
    echo "  - ${REPO_ROOT}/logs/06_llm_labeling_${SLURM_JOB_ID}.err"
    echo ""
    echo "Common issues:"
    echo "  - HuggingFace token not set or invalid"
    echo "  - Model not accessible (need Llama access approval)"
    echo "  - GPU not available or CUDA issues"
    echo "  - Out of memory (try setting LLAMA_4BIT=1)"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}