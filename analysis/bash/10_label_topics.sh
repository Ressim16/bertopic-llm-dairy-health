#!/bin/bash

#SBATCH --exclude=cnode01
# Default = REUSE the published (frozen) labels -> CPU only.
# To REGENERATE labels with LLaMA 3.1 8B: set reuse_published_labels: false in config.yml and submit with
#   sbatch --partition=gpu --gres=gpu:h100:1 <this script>
#   (generated labels vary slightly with hardware; the LLM confidence score is never written to the outputs)
#SBATCH --job-name=10_label_topics
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/10_label_topics_%j.out
#SBATCH --error=logs/10_label_topics_%j.err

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
# Step 10: Label Topics with LLM
# ============================================================

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================

# Base output directory
OUTPUT_BASE="${REPO_ROOT}/generated_data"

# Script directory
SCRIPT_DIR="${REPO_ROOT}/analysis"

# Inputs from previous steps
TOPIC_INFO="${OUTPUT_BASE}/09_train_rerun/topic_info_rerun.csv"
DOC_INFO="${OUTPUT_BASE}/09_train_rerun/document_info_rerun.csv"
EMBEDDINGS="${OUTPUT_BASE}/08_re_embed/embeddings_rerun.npy"

# Output directory for this step
OUTPUT_DIR="${OUTPUT_BASE}/10_label_topics"

# Frozen published labels (LLM_Confidence column removed), unless reuse_published_labels: false in config.yml
REUSE_LABELS=""
if [ "$(cfg 10_label_topics reuse_published_labels)" = "true" ]; then
    REUSE_LABELS="${FROZEN_DIR}/10_llm_labels_published.csv"
fi

# LLM settings
MODEL_NAME=$(cfg 10_label_topics model_name) || exit 1
USE_4BIT=$(cfg 10_label_topics use_4bit) || exit 1

# Labeling parameters
N_WORDS=$(cfg 10_label_topics n_words) || exit 1
TOP_K_DOCS=$(cfg 10_label_topics top_k_docs) || exit 1
MAX_ABSTRACT_LENGTH=$(cfg 10_label_topics max_abstract_length) || exit 1

# ============================================================
# EXECUTION
# ============================================================

module load GCC/11.2.0

# HuggingFace token, only needed to regenerate the labels. Order of precedence:
# huggingface.token in config.yml (never commit it), then the HF_TOKEN environment variable,
# then ~/.tokens/huggingface or ~/.cache/huggingface/token
HF_TOKEN_CFG=$(cfg huggingface token) || exit 1
[ -n "${HF_TOKEN_CFG}" ] && export HF_TOKEN="${HF_TOKEN_CFG}"
if [ -z "$HF_TOKEN" ]; then
    if [ -f ~/.tokens/huggingface ]; then
        export HF_TOKEN=$(cat ~/.tokens/huggingface)
        echo "Loaded HF_TOKEN from ~/.tokens/huggingface"
    elif [ -f ~/.cache/huggingface/token ]; then
        export HF_TOKEN=$(cat ~/.cache/huggingface/token)
        echo "Loaded HF_TOKEN from HuggingFace CLI cache"
    else
        echo "WARNING: HF_TOKEN not found. LLM download may fail."
        echo "Please run: huggingface-cli login"
    fi
fi

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Log environment
echo "=========================================="
echo "STEP 10: LABEL TOPICS WITH LLM"
echo "=========================================="
echo "Date:           $(date)"
echo "Host:           $(hostname)"
echo "Job ID:         ${SLURM_JOB_ID:-N/A}"
echo "Topic info:     ${TOPIC_INFO}"
echo "Document info:  ${DOC_INFO}"
echo "Embeddings:     ${EMBEDDINGS}"
echo "Output:         ${OUTPUT_DIR}"
echo "Model:          ${MODEL_NAME}"
echo "4-bit quant:    ${USE_4BIT}"
echo "N words:        ${N_WORDS}"
echo "Top-K docs:     ${TOP_K_DOCS}"
echo "=========================================="
echo ""

# Check GPU
echo "GPU Information:"
nvidia-smi || echo "WARNING: nvidia-smi not available"
echo ""

# Verify PyTorch GPU access
echo "Verifying PyTorch GPU access:"
python - <<'PYCHECK'
import torch
print(f"  PyTorch version: {torch.__version__}")
print(f"  CUDA available:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA version:    {torch.version.cuda}")
    print(f"  GPU device:      {torch.cuda.get_device_name(0)}")
    print(f"  GPU count:       {torch.cuda.device_count()}")
PYCHECK
echo ""

# Check if input files exist
if [ ! -f "${TOPIC_INFO}" ]; then
    echo "ERROR: Topic info not found: ${TOPIC_INFO}"
    echo "Make sure Step 09 completed successfully."
    exit 1
fi

if [ ! -f "${DOC_INFO}" ]; then
    echo "ERROR: Document info not found: ${DOC_INFO}"
    echo "Make sure Step 09 completed successfully."
    exit 1
fi

if [ ! -f "${EMBEDDINGS}" ]; then
    echo "ERROR: Embeddings not found: ${EMBEDDINGS}"
    echo "Make sure Step 08 completed successfully."
    exit 1
fi

# Show input statistics
echo "Input statistics:"
python - <<PYSTATS
import pandas as pd
import numpy as np

topic_df = pd.read_csv("${TOPIC_INFO}")
doc_df = pd.read_csv("${DOC_INFO}")
emb = np.load("${EMBEDDINGS}")

n_topics = (topic_df['Topic'] != -1).sum()
print(f"  Topics to label:  {n_topics}")
print(f"  Total documents:  {len(doc_df):,}")
print(f"  Embedding shape:  {emb.shape}")
PYSTATS
echo ""

# Build command arguments
CMD_ARGS="--topic-info ${TOPIC_INFO}"
CMD_ARGS="${CMD_ARGS} --document-info ${DOC_INFO}"
CMD_ARGS="${CMD_ARGS} --embeddings ${EMBEDDINGS}"
CMD_ARGS="${CMD_ARGS} --output-dir ${OUTPUT_DIR}"
CMD_ARGS="${CMD_ARGS} --model-name ${MODEL_NAME}"
CMD_ARGS="${CMD_ARGS} --n-words ${N_WORDS}"
CMD_ARGS="${CMD_ARGS} --top-k-docs ${TOP_K_DOCS}"
CMD_ARGS="${CMD_ARGS} --max-abstract-length ${MAX_ABSTRACT_LENGTH}"
if [ -n "${REUSE_LABELS}" ]; then
    CMD_ARGS="${CMD_ARGS} --reuse-labels ${REUSE_LABELS}"
fi

if [ ${USE_4BIT} -eq 1 ]; then
    CMD_ARGS="${CMD_ARGS} --use-4bit"
fi

# Execute Python script
echo "Starting topic labeling..."
echo ""
python "${SCRIPT_DIR}/10_label_topics.py" ${CMD_ARGS}

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 10 completed"
    echo "=========================================="
    echo ""
    echo "✅ All topics labeled successfully!"
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/topic_labels_llm_rerun.csv"
    echo "  - ${OUTPUT_DIR}/topic_info_with_llm_rerun.csv"
    echo "  - ${OUTPUT_DIR}/step_10_label_topics.log"
    echo ""
    echo "Summary:"
    python - <<PYSUM
import pandas as pd
df = pd.read_csv("${OUTPUT_DIR}/topic_labels_llm_rerun.csv")
print(f"  Topics labeled:     {len(df)}")
print(f"  Avg confidence:     {df['LLM_Confidence'].mean():.2f}")
print(f"  High confidence:    {(df['LLM_Confidence'] >= 4).sum()} topics")
PYSUM
    echo ""
    echo "=========================================="
    echo "🎉 PIPELINE COMPLETE! 🎉"
    echo "=========================================="
    echo ""
    echo "All 10 steps completed successfully!"
    echo ""
    echo "Final outputs:"
    echo "  1. Filtered abstracts:   ${OUTPUT_BASE}/01_filter/"
    echo "  2. Truncated abstracts:  ${OUTPUT_BASE}/02_truncate/"
    echo "  3. Initial embeddings:   ${OUTPUT_BASE}/03_embeddings/"
    echo "  4. Grid search results:  ${OUTPUT_BASE}/04_grid_search/"
    echo "  5. Initial clustering:   ${OUTPUT_BASE}/05_clustering/"
    echo "  6. Filtered topics:      ${OUTPUT_BASE}/06_filter_topics/"
    echo "  7. Initial labels:       ${OUTPUT_BASE}/07_label_topics/"
    echo "  8. Re-embeddings:        ${OUTPUT_BASE}/08_re_embed/"
    echo "  9. Final clustering:     ${OUTPUT_BASE}/09_train_rerun/"
    echo " 10. Final labels:         ${OUTPUT_BASE}/10_label_topics/"
    echo ""
else
    echo "FAILED: Step 10 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${OUTPUT_DIR}/step_10_label_topics.log"
    echo "  - ${REPO_ROOT}/logs/10_label_topics_${SLURM_JOB_ID}.err"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}