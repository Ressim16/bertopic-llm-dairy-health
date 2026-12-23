#!/bin/bash

#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --job-name=08_re_embed
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/08_re_embed_%j.out
#SBATCH --error=logs/08_re_embed_%j.err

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
# Step 08: Re-embed Filtered Abstracts
# ============================================================

# ============================================================
# PATHS - EDIT THESE FOR YOUR ENVIRONMENT
# ============================================================

# Base output directory
OUTPUT_BASE="${REPO_ROOT}/generated_data"

# Script directory
SCRIPT_DIR="${REPO_ROOT}/analysis"

# Input from Step 07 (filtered abstracts after topic filtering)
INPUT_FILE="${OUTPUT_BASE}/07_filtered/abstracts_topic_filtered.csv"

# Output directory for this step
OUTPUT_DIR="${OUTPUT_BASE}/08_re_embed"

# Model and parameters (same as Step 03)
EMBEDDING_MODEL=$(cfg 08_re_embed embedding_model) || exit 1
TEXT_COLUMN=$(cfg 08_re_embed text_column) || exit 1
CHUNK_LENGTH=$(cfg 08_re_embed chunk_length) || exit 1
STRIDE=$(cfg 08_re_embed stride) || exit 1
BATCH_SIZE=$(cfg 08_re_embed batch_size) || exit 1
SEED=$(cfg 08_re_embed seed) || exit 1

# ============================================================
# EXECUTION
# ============================================================

module load GCC/11.2.0

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Log environment
echo "=========================================="
echo "STEP 08: RE-EMBED FILTERED ABSTRACTS"
echo "=========================================="
echo "Date:         $(date)"
echo "Host:         $(hostname)"
echo "Job ID:       ${SLURM_JOB_ID:-N/A}"
echo "Input:        ${INPUT_FILE}"
echo "Output:       ${OUTPUT_DIR}"
echo "Model:        ${EMBEDDING_MODEL}"
echo "Text column:  ${TEXT_COLUMN}"
echo "Chunk length: ${CHUNK_LENGTH}"
echo "Stride:       ${STRIDE}"
echo "Batch size:   ${BATCH_SIZE}"
echo "Seed:         ${SEED}"
echo "=========================================="
echo ""
echo "NOTE: This re-embeds only the FILTERED abstracts"
echo "      from Step 06 (kept topics only)."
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

# Check if input file exists
if [ ! -f "${INPUT_FILE}" ]; then
    echo "ERROR: Input file not found: ${INPUT_FILE}"
    echo "Make sure Step 06 completed successfully."
    exit 1
fi

# Show input file stats
echo "Input file statistics:"
python - <<PYSTATS
import pandas as pd
df = pd.read_csv("${INPUT_FILE}")
print(f"  Total abstracts: {len(df):,}")
if 'Topic' in df.columns:
    kept = (df['Topic'] != -1).sum()
    print(f"  Kept topics:     {kept:,}")
    print(f"  Outliers:        {(df['Topic'] == -1).sum():,}")
PYSTATS
echo ""

# Execute Python script
python "${SCRIPT_DIR}/08_re_embed.py" \
    --input-file "${INPUT_FILE}" \
    --output-dir "${OUTPUT_DIR}" \
    --model-name "${EMBEDDING_MODEL}" \
    --text-column "${TEXT_COLUMN}" \
    --chunk-length ${CHUNK_LENGTH} \
    --stride ${STRIDE} \
    --batch-size ${BATCH_SIZE} \
    --seed ${SEED} \
    --fp16

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ ${EXIT_CODE} -eq 0 ]; then
    echo "SUCCESS: Step 08 completed"
    echo "=========================================="
    echo ""
    echo "Output files:"
    echo "  - ${OUTPUT_DIR}/embeddings_rerun.npy"
    echo "  - ${OUTPUT_DIR}/embedding_metadata_rerun.json"
    echo "  - ${OUTPUT_DIR}/embedding_summary_rerun.txt"
    echo "  - ${OUTPUT_DIR}/step_08_re_embed.log"
    echo ""
    echo "Embeddings info:"
    python - <<PYINFO
import numpy as np
emb = np.load("${OUTPUT_DIR}/embeddings_rerun.npy")
print(f"  Shape: {emb.shape}")
print(f"  Dtype: {emb.dtype}")
print(f"  Size:  {emb.nbytes / (1024**2):.2f} MB")
PYINFO
    echo ""
    echo "Next step: Run 09_train_rerun_model.sh"
else
    echo "FAILED: Step 08 failed with exit code ${EXIT_CODE}"
    echo "=========================================="
    echo ""
    echo "Check logs:"
    echo "  - ${OUTPUT_DIR}/step_08_re_embed.log"
    echo "  - ${REPO_ROOT}/logs/08_re_embed_${SLURM_JOB_ID}.err"
fi
echo ""

conda deactivate
exit ${EXIT_CODE}