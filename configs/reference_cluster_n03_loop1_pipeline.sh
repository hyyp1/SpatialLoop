#!/usr/bin/env bash
# ==============================================================================
# Multi-Epoch 16-GPU (node-0 + node-3) B32 High-Res Desktop Pipeline:
#   Stage 1: 3-Epoch Warmup (15,390 total steps, B=32, resuming cleanly from step 2,000!)
#   Stage 2: 3-Epoch Full Fine-Tuning from Warmup/best (15,390 total steps, B=32,
#            differential LR: backbone=3e-6, JointQueryHead=1.5e-5 to aim for 57%!)
#   Cleanup: Backs up Stage-1 best & Stage-2 best/final + ScreenSpot-Pro summaries to
#            $cosmos_data_path and independently resumes GPU_stable on node-0 & node-3.
# ==============================================================================
set -euo pipefail

source /home/aiscuser/azureml_job_env.sh
export GLOO_SOCKET_IFNAME=eth0
export NCCL_SOCKET_IFNAME="=eth0"
export NCCL_IB_PCI_RELAXED_ORDERING=1
export NCCL_NET_GDR_LEVEL=5

CODE_DIR="/scratch/gui_grounding/code_highres_q1"
DATA_DIR="/scratch/gui_grounding/data_highres/sqlite"
SSPRO_DIR="/scratch/gui_grounding/data/screenspot_pro"
INIT_WARMUP_CKPT="/scratch/gui_grounding/ckpt/Query1-B16-Warmup-step89451"
WARMUP_OUT="/scratch/gui_grounding/output/Query1-HighRes-B32-16GPU-Warmup"
FULL_OUT="/scratch/gui_grounding/output/Query1-HighRes-B32-16GPU-Full"
COSMOS_OUT="$cosmos_data_path/local/User/yupenghuo/GUI-Grounding"
PIPE_LOG="/scratch/gui_grounding/logs/pipeline_highres_ddp16.log"

log() {
    printf '[%s UTC] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$PIPE_LOG"
}

cleanup_and_keepalive() {
    log "Pipeline exiting -> ensuring independent node-local GPU_stable keepalive on node-0 and node-3 ..."
    bash /scratch/tmax-v1.1/gpu_stable_ctl.sh resume || true
    ssh -o BatchMode=yes node-3 'bash /scratch/tmax-v1.1/gpu_stable_ctl.sh resume' || true
}
trap cleanup_and_keepalive EXIT

bash /scratch/tmax-v1.1/gpu_stable_ctl.sh pause
ssh -o BatchMode=yes node-3 'bash /scratch/tmax-v1.1/gpu_stable_ctl.sh pause'

# ------------------------------------------------------------------------------
# Stage 1: 3-Epoch 16-GPU High-Res Warmup (15,390 steps, resuming from step 2,000!)
# ------------------------------------------------------------------------------
if [ ! -f "$WARMUP_OUT/COMPLETE" ]; then
    WARMUP_MODEL="$INIT_WARMUP_CKPT"
    RESUME_STEP=0
    if [ -f "$WARMUP_OUT/best/model.safetensors" ]; then
        WARMUP_MODEL="$WARMUP_OUT/best"
        RESUME_STEP=2000
        rsync -a "$WARMUP_OUT/best/" "node-3:$WARMUP_OUT/best/"
    fi
    log "=== Launching Stage 1: 3-Epoch 16-GPU High-Res Warmup (15,390 steps, resume_step=$RESUME_STEP, model=$WARMUP_MODEL) ==="
    ssh -o BatchMode=yes node-3 "
        source /home/aiscuser/azureml_job_env.sh
        export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME='=eth0' NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_NET_GDR_LEVEL=5
        cd '$CODE_DIR'
        exec /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=node-0 --master_port=29632 \
          train_highres_ddp16.py \
          --stage warmup \
          --model '$WARMUP_MODEL' \
          --data '$DATA_DIR' \
          --output '$WARMUP_OUT' \
          --effective-batch 32 \
          --epochs 3 \
          --resume-step '$RESUME_STEP' \
          --lr 5e-5 \
          --save-every 1000 \
          --eval-every 2000 \
          --screenspot-pro-root '$SSPRO_DIR' \
          --swanlab-project GUI-Grounding \
          --swanlab-exp-name Query1-HighRes-B32-16GPU-Warmup-3Ep
    " > /scratch/gui_grounding/logs/highres_warmup_3ep_node3.log 2>&1 &
    N3_PID=$!

    (
        cd "$CODE_DIR"
        /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=node-0 --master_port=29632 \
          train_highres_ddp16.py \
          --stage warmup \
          --model "$WARMUP_MODEL" \
          --data "$DATA_DIR" \
          --output "$WARMUP_OUT" \
          --effective-batch 32 \
          --epochs 3 \
          --resume-step "$RESUME_STEP" \
          --lr 5e-5 \
          --save-every 1000 \
          --eval-every 2000 \
          --screenspot-pro-root "$SSPRO_DIR" \
          --swanlab-project GUI-Grounding \
          --swanlab-exp-name Query1-HighRes-B32-16GPU-Warmup-3Ep
    ) > /scratch/gui_grounding/logs/highres_warmup_3ep_node0.log 2>&1
    wait "$N3_PID"
    log "Stage 1 (3-Epoch Warmup) finished! Syncing Warmup/best to node-3 & cosmos ..."
    rsync -a "$WARMUP_OUT/best/" "node-3:$WARMUP_OUT/best/"
    mkdir -p "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Warmup-3Ep-best"
    cp -rf "$WARMUP_OUT/best/"* "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Warmup-3Ep-best/" || true
else
    log "Stage 1 Warmup already COMPLETE, syncing Warmup/best to node-3 ..."
    rsync -a "$WARMUP_OUT/best/" "node-3:$WARMUP_OUT/best/"
fi

# ------------------------------------------------------------------------------
# Stage 2: 3-Epoch 16-GPU High-Res Full Fine-Tuning (15,390 steps, differential LR!)
# ------------------------------------------------------------------------------
if [ ! -f "$FULL_OUT/COMPLETE" ]; then
    log "=== Launching Stage 2: 3-Epoch 16-GPU High-Res Full Fine-Tuning (15,390 steps, backbone_lr=3e-6, head_lr=1.5e-5) ==="
    ssh -o BatchMode=yes node-3 "
        source /home/aiscuser/azureml_job_env.sh
        export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME='=eth0' NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_NET_GDR_LEVEL=5
        cd '$CODE_DIR'
        exec /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=node-0 --master_port=29633 \
          train_highres_ddp16.py \
          --stage full \
          --model '$WARMUP_OUT/best' \
          --data '$DATA_DIR' \
          --output '$FULL_OUT' \
          --effective-batch 32 \
          --epochs 3 \
          --lr 3e-6 \
          --head-lr 1.5e-5 \
          --save-every 1000 \
          --eval-every 2000 \
          --screenspot-pro-root '$SSPRO_DIR' \
          --swanlab-project GUI-Grounding \
          --swanlab-exp-name Query1-HighRes-B32-16GPU-Full-3Ep
    " > /scratch/gui_grounding/logs/highres_full_3ep_node3.log 2>&1 &
    N3_FULL_PID=$!

    (
        cd "$CODE_DIR"
        /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=node-0 --master_port=29633 \
          train_highres_ddp16.py \
          --stage full \
          --model "$WARMUP_OUT/best" \
          --data "$DATA_DIR" \
          --output "$FULL_OUT" \
          --effective-batch 32 \
          --epochs 3 \
          --lr 3e-6 \
          --head-lr 1.5e-5 \
          --save-every 1000 \
          --eval-every 2000 \
          --screenspot-pro-root "$SSPRO_DIR" \
          --swanlab-project GUI-Grounding \
          --swanlab-exp-name Query1-HighRes-B32-16GPU-Full-3Ep
    ) > /scratch/gui_grounding/logs/highres_full_3ep_node0.log 2>&1
    wait "$N3_FULL_PID"
    log "Stage 2 (3-Epoch Full) finished! Backing up best & final checkpoints + ScreenSpot-Pro results to cosmos ..."
    mkdir -p "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Full-3Ep-best" "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Full-3Ep-final"
    cp -rf "$FULL_OUT/best/"* "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Full-3Ep-best/" || true
    cp -rf "$FULL_OUT/last/"* "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Full-3Ep-final/" || true
    tar -czf "$FULL_OUT/highres_3ep_eval_and_metrics.tar.gz" -C "$FULL_OUT" metrics.jsonl run_config.json screenspot_pro || true
    cp -f "$FULL_OUT/highres_3ep_eval_and_metrics.tar.gz" "$COSMOS_OUT/Query1-HighRes-B32-16GPU-Full-3Ep-eval-and-metrics.tar.gz" || true
fi

log "=== ALL 3-EPOCH STAGES (WARMUP + FULL) COMPLETED AND BACKED UP TO COSMOS! ==="
