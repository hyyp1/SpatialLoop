#!/usr/bin/env bash
# ==============================================================================
# Portable Two-Stage Launcher for 2-Loop Coarse-to-Fine (14x14 Pre-Merger)
# Reproduces:
#   Stage 1 (Warmup): 3 epochs (15,390 steps), effective_batch=32, lr=5e-5
#   Stage 2 (Full)  : 3 epochs (15,390 steps), effective_batch=32,
#                     backbone_lr=3e-6, head_lr=1.5e-5, starting from Warmup/best
#
# Supports:
#   - 2-node x 8-GPU (16 GPUs total, grad_accum=2)  [our exact setup]
#   - 1-node x 8-GPU ( 8 GPUs total, grad_accum=4)  [exact same effective_batch=32!]
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CODE_DIR="${CODE_DIR_OVERRIDE:-$REPO_ROOT/source}"

# ---- User-configurable paths & distributed topology (override via env vars) ----
DATA_SQLITE_DIR="${DATA_SQLITE_DIR:-/data/gui_grounding/data_highres/sqlite}"
SSPRO_DIR="${SSPRO_DIR:-/data/gui_grounding/data/screenspot_pro}"
INIT_WARMUP_CKPT="${INIT_WARMUP_CKPT:-/data/gui_grounding/ckpt/Query1-B16-Warmup-step89451}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/gui_grounding/output}"

WARMUP_OUT="${WARMUP_OUT:-$OUTPUT_ROOT/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup}"
FULL_OUT="${FULL_OUT:-$OUTPUT_ROOT/Query1-Loop2-14x14-HighRes-B32-16GPU-Full}"

TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT_WARMUP="${MASTER_PORT_WARMUP:-29642}"
MASTER_PORT_FULL="${MASTER_PORT_FULL:-29643}"

EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-32}"
EPOCHS="${EPOCHS:-3}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
EVAL_EVERY="${EVAL_EVERY:-2000}"

# Set SWANLAB_PROJECT="" to disable SwanLab, or export SWANLAB_MODE=offline for offline logging
SWANLAB_PROJECT="${SWANLAB_PROJECT:-GUI-Grounding}"
STAGE_FILTER="${STAGE_FILTER:-all}"  # all | warmup | full | smoke

export TOKENIZERS_PARALLELISM=false

# ---- Pre-flight verification ----
echo "[Pre-flight] Verifying code, checkpoint, SQLite training set, and ScreenSpot-Pro ..."
[ -f "$CODE_DIR/third_party/gui_actor_reference/COMMIT" ] || { echo "ERROR: Missing third_party/gui_actor_reference/COMMIT"; exit 1; }
[ -f "$DATA_SQLITE_DIR/COMPLETE" ] || { echo "ERROR: Missing $DATA_SQLITE_DIR/COMPLETE"; exit 1; }
[ -f "$DATA_SQLITE_DIR/train.sqlite" ] || { echo "ERROR: Missing $DATA_SQLITE_DIR/train.sqlite"; exit 1; }

ARCHIVE_ROOT="$(python3 -c "import json; print(json.load(open('$DATA_SQLITE_DIR/metadata.json'))['source_root'])")"
[ -d "$ARCHIVE_ROOT" ] || {
    echo "ERROR: metadata.json source_root '$ARCHIVE_ROOT' does not exist on this machine!"
    echo "       Run: python3 scripts/relocate_data_root.py --sqlite-dir '$DATA_SQLITE_DIR' --packed-raw-dir /path/to/packed_raw"
    exit 1
}

if [ -n "$SSPRO_DIR" ]; then
    [ -f "$SSPRO_DIR/READY" ] || { echo "ERROR: Missing $SSPRO_DIR/READY (run scripts/prepare_datasets.py --only eval)"; exit 1; }
    [ -f "$SSPRO_DIR/REVISION" ] || { echo "ERROR: Missing $SSPRO_DIR/REVISION"; exit 1; }
    [ -f "$SSPRO_DIR/annotations/all.json" ] || { echo "ERROR: Missing $SSPRO_DIR/annotations/all.json"; exit 1; }
fi

mkdir -p "$OUTPUT_ROOT"
# IMPORTANT: must run inside $CODE_DIR because eval_screenspot_pro_gui_actor.py reads relative third_party/.../COMMIT
cd "$CODE_DIR"

# ---- Optional 4-step Smoke Test ----
if [ "$STAGE_FILTER" = "smoke" ]; then
    [ -d "$INIT_WARMUP_CKPT" ] || { echo "ERROR: Missing INIT_WARMUP_CKPT=$INIT_WARMUP_CKPT"; exit 1; }
    echo "=== Running 4-step Smoke Test ==="
    "$TORCHRUN_BIN" \
        --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" \
        --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT_WARMUP" \
        train_highres_ddp16.py \
        --stage warmup \
        --model "$INIT_WARMUP_CKPT" \
        --data "$DATA_SQLITE_DIR" \
        --output "$OUTPUT_ROOT/_smoke_test" \
        --effective-batch "$EFFECTIVE_BATCH" \
        --epochs 1 \
        --lr 5e-5 \
        --smoke-updates 4 \
        --swanlab-project "" \
        --swanlab-exp-name smoke
    exit 0
fi

# ---- Stage 1: 3-Epoch Warmup (15,390 steps, lr=5e-5) ----
if [ "$STAGE_FILTER" = "all" ] || [ "$STAGE_FILTER" = "warmup" ]; then
    if [ ! -f "$WARMUP_OUT/COMPLETE" ]; then
        [ -d "$INIT_WARMUP_CKPT" ] || { echo "ERROR: Missing INIT_WARMUP_CKPT=$INIT_WARMUP_CKPT"; exit 1; }
        echo "=== Stage 1: Loop-2 14x14 Warmup (effective_batch=$EFFECTIVE_BATCH, epochs=$EPOCHS, lr=5e-5) ==="
        "$TORCHRUN_BIN" \
            --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" \
            --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT_WARMUP" \
            train_highres_ddp16.py \
            --stage warmup \
            --model "$INIT_WARMUP_CKPT" \
            --data "$DATA_SQLITE_DIR" \
            --output "$WARMUP_OUT" \
            --effective-batch "$EFFECTIVE_BATCH" \
            --epochs "$EPOCHS" \
            --lr 5e-5 \
            --save-every "$SAVE_EVERY" \
            --eval-every "$EVAL_EVERY" \
            --screenspot-pro-root "$SSPRO_DIR" \
            --swanlab-project "$SWANLAB_PROJECT" \
            --swanlab-exp-name "Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep"
    else
        echo "[Skip] Stage 1 Warmup already COMPLETE at $WARMUP_OUT"
    fi
fi

# ---- Stage 2: 3-Epoch Full Fine-Tuning (15,390 steps, lr=3e-6, head_lr=1.5e-5) ----
if [ "$STAGE_FILTER" = "all" ] || [ "$STAGE_FILTER" = "full" ]; then
    if [ ! -d "$WARMUP_OUT/best" ]; then
        echo "ERROR: '$WARMUP_OUT/best' not found on this node!"
        echo "       If using non-shared local storage across multiple nodes, rsync '$WARMUP_OUT/best/' from rank-0 node to all worker nodes before Stage 2."
        exit 1
    fi
    if [ ! -f "$FULL_OUT/COMPLETE" ]; then
        echo "=== Stage 2: Loop-2 14x14 Full Fine-Tuning (backbone_lr=3e-6, head_lr=1.5e-5) ==="
        "$TORCHRUN_BIN" \
            --nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" \
            --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT_FULL" \
            train_highres_ddp16.py \
            --stage full \
            --model "$WARMUP_OUT/best" \
            --data "$DATA_SQLITE_DIR" \
            --output "$FULL_OUT" \
            --effective-batch "$EFFECTIVE_BATCH" \
            --epochs "$EPOCHS" \
            --lr 3e-6 \
            --head-lr 1.5e-5 \
            --save-every "$SAVE_EVERY" \
            --eval-every "$EVAL_EVERY" \
            --screenspot-pro-root "$SSPRO_DIR" \
            --swanlab-project "$SWANLAB_PROJECT" \
            --swanlab-exp-name "Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep"
    else
        echo "[Skip] Stage 2 Full already COMPLETE at $FULL_OUT"
    fi
fi
