#!/usr/bin/env bash
# ==============================================================================
# 2-Loop Coarse-to-Fine (28x28 -> Top-3+Halo 14x14 Pre-Merger) 16-GPU Pipeline
# Running on node-1 (rank 0) + node-2 (rank 1) ONLY (node-0 + node-3 untouched!):
#   Stage 1: 3-Epoch Warmup (15,390 steps, B=32, lr=5e-5, starting from Query1-B16-Warmup-step89451)
#   Stage 2: 3-Epoch Full Fine-Tuning from Warmup/best (15,390 steps, B=32,
#            backbone_lr=3e-6, head_lr=1.5e-5)
#   Cleanup: Syncs best/final checkpoints + ScreenSpot-Pro metrics to $cosmos_data_path
#            and independently resumes GPU_stable on node-1 and node-2 ONLY.
# ==============================================================================
set -euo pipefail

source /home/aiscuser/azureml_job_env.sh
mkdir -p /scratch/gui_grounding/logs

CODE_DIR="/scratch/gui_grounding/code_loop2_14x14"
DATA_DIR="/scratch/gui_grounding/data_highres/sqlite"
SSPRO_DIR="/scratch/gui_grounding/data/screenspot_pro"
INIT_WARMUP_CKPT="/scratch/gui_grounding/ckpt/Query1-B16-Warmup-step89451"
WARMUP_OUT="/scratch/gui_grounding/output/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup"
FULL_OUT="/scratch/gui_grounding/output/Query1-Loop2-14x14-HighRes-B32-16GPU-Full"
COSMOS_OUT="$cosmos_data_path/local/User/yupenghuo/GUI-Grounding"
PIPE_LOG="/scratch/gui_grounding/logs/pipeline_loop2_14x14_n12.log"

log() {
    printf '[%s UTC] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$PIPE_LOG"
}

cleanup_and_keepalive() {
    log "Loop-2 Pipeline exiting -> resuming node-local GPU_stable keepalive on node-1 and node-2 ONLY ..."
    ssh -o BatchMode=yes node-1 'bash /scratch/tmax-v1.1/gpu_stable_ctl.sh resume' || true
    ssh -o BatchMode=yes node-2 'bash /scratch/tmax-v1.1/gpu_stable_ctl.sh resume' || true
}
trap cleanup_and_keepalive EXIT

ssh -o BatchMode=yes node-1 'bash /scratch/tmax-v1.1/gpu_stable_ctl.sh pause && mkdir -p /scratch/gui_grounding/output'
ssh -o BatchMode=yes node-2 'bash /scratch/tmax-v1.1/gpu_stable_ctl.sh pause && mkdir -p /scratch/gui_grounding/output'

# ------------------------------------------------------------------------------
# Stage 1: 3-Epoch 16-GPU Loop-2 14x14 High-Res Warmup (15,390 steps)
# ------------------------------------------------------------------------------
if ! ssh -o BatchMode=yes node-1 "[ -f '$WARMUP_OUT/COMPLETE' ]"; then
    log "=== Launching Stage 1 (node-1 + node-2): 3-Epoch Loop-2 14x14 Warmup (15,390 steps, lr=5e-5) ==="
    ssh -o BatchMode=yes node-2 "
        source /home/aiscuser/azureml_job_env.sh
        export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME='=eth0' NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_NET_GDR_LEVEL=5 TOKENIZERS_PARALLELISM=false
        cd '$CODE_DIR'
        exec /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=node-1 --master_port=29642 \
          train_highres_ddp16.py \
          --stage warmup \
          --model '$INIT_WARMUP_CKPT' \
          --data '$DATA_DIR' \
          --output '$WARMUP_OUT' \
          --effective-batch 32 \
          --epochs 3 \
          --lr 5e-5 \
          --save-every 1000 \
          --eval-every 2000 \
          --screenspot-pro-root '$SSPRO_DIR' \
          --swanlab-project GUI-Grounding \
          --swanlab-exp-name Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep
    " > /scratch/gui_grounding/logs/loop2_14x14_warmup_node2.log 2>&1 &
    N2_PID=$!

    ssh -o BatchMode=yes node-1 "
        source /home/aiscuser/azureml_job_env.sh
        export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME='=eth0' NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_NET_GDR_LEVEL=5 TOKENIZERS_PARALLELISM=false
        cd '$CODE_DIR'
        exec /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=node-1 --master_port=29642 \
          train_highres_ddp16.py \
          --stage warmup \
          --model '$INIT_WARMUP_CKPT' \
          --data '$DATA_DIR' \
          --output '$WARMUP_OUT' \
          --effective-batch 32 \
          --epochs 3 \
          --lr 5e-5 \
          --save-every 1000 \
          --eval-every 2000 \
          --screenspot-pro-root '$SSPRO_DIR' \
          --swanlab-project GUI-Grounding \
          --swanlab-exp-name Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep
    " > /scratch/gui_grounding/logs/loop2_14x14_warmup_node1.log 2>&1
    wait "$N2_PID"

    log "Stage 1 (Loop-2 14x14 Warmup) finished! Syncing Warmup/best from node-1 -> node-2 and cosmos ..."
    ssh -o BatchMode=yes node-2 "mkdir -p '$WARMUP_OUT/best'"
    ssh -o BatchMode=yes node-1 "rsync -az '$WARMUP_OUT/best/' 'node-2:$WARMUP_OUT/best/'"
    ssh -o BatchMode=yes node-1 "
        source /home/aiscuser/azureml_job_env.sh
        mkdir -p '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep-best'
        cp -rf '$WARMUP_OUT/best/'* '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep-best/' || true
        cp -rf '$WARMUP_OUT/screenspot_pro_periodic' '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep-best/' || true
    "
else
    log "Stage 1 Warmup already COMPLETE on node-1, ensuring Warmup/best is synced to node-2 ..."
    ssh -o BatchMode=yes node-2 "mkdir -p '$WARMUP_OUT/best'"
    ssh -o BatchMode=yes node-1 "rsync -az '$WARMUP_OUT/best/' 'node-2:$WARMUP_OUT/best/'"
fi

# ------------------------------------------------------------------------------
# Stage 2: 3-Epoch 16-GPU Loop-2 14x14 Full Fine-Tuning (15,390 steps)
# ------------------------------------------------------------------------------
if ! ssh -o BatchMode=yes node-1 "[ -f '$FULL_OUT/COMPLETE' ]"; then
    log "=== Launching Stage 2 (node-1 + node-2): 3-Epoch Loop-2 14x14 Full (backbone_lr=3e-6, head_lr=1.5e-5) ==="
    ssh -o BatchMode=yes node-2 "
        source /home/aiscuser/azureml_job_env.sh
        export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME='=eth0' NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_NET_GDR_LEVEL=5 TOKENIZERS_PARALLELISM=false
        cd '$CODE_DIR'
        exec /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=node-1 --master_port=29643 \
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
          --swanlab-exp-name Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep
    " > /scratch/gui_grounding/logs/loop2_14x14_full_node2.log 2>&1 &
    N2_FULL_PID=$!

    ssh -o BatchMode=yes node-1 "
        source /home/aiscuser/azureml_job_env.sh
        export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME='=eth0' NCCL_IB_PCI_RELAXED_ORDERING=1 NCCL_NET_GDR_LEVEL=5 TOKENIZERS_PARALLELISM=false
        cd '$CODE_DIR'
        exec /opt/venv/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=node-1 --master_port=29643 \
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
          --swanlab-exp-name Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep
    " > /scratch/gui_grounding/logs/loop2_14x14_full_node1.log 2>&1
    wait "$N2_FULL_PID"

    log "Stage 2 (Loop-2 14x14 Full) finished! Backing up best & final checkpoints + ScreenSpot-Pro metrics to cosmos ..."
    ssh -o BatchMode=yes node-1 "
        source /home/aiscuser/azureml_job_env.sh
        mkdir -p '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-best' '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-final'
        cp -rf '$FULL_OUT/best/'* '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-best/' || true
        cp -rf '$FULL_OUT/last/'* '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-final/' || true
        cp -rf '$FULL_OUT/screenspot_pro_periodic' '$COSMOS_OUT/Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-best/' || true
    "
fi

log "=== ALL STAGES OF LOOP-2 14x14 PIPELINE ON NODE-1 + NODE-2 COMPLETED SUCCESSFULLY! ==="
