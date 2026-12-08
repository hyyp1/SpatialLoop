#!/usr/bin/env bash
set -euo pipefail

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

: "${cosmos_data_path:?Set cosmos_data_path to the Cosmos mount}"
root="$cosmos_data_path/local/User/yupenghuo/GUI-Grounding"
model="${MODEL_CKPT:-$root/Qwen3VL-8B-Query1-Loop2-14x14-HighRes-B32-32GPU-Warmup-3Ep-best}"
repro="${REPRO_DIR:-$root/gui_grounding_repro_20261201}"
code="${CODE_DIR:-$repro/source}"
data="${DATA_SQLITE_DIR:-$root/data_highres_sqlite}"
eval_data="${SSPRO_DIR:-$PWD/data/screenspot_pro}"
run_name="Qwen3VL-8B-Query1-Loop2-14x14-HighRes-B32-Full-3Ep"
resume_step="${RESUME_STEP:-0}"
output="${FULL_OUT:-$root/$run_name-$(date -u +%Y%m%dT%H%M%SZ)}"

mode="${1:-}"
[[ $# -le 1 && ( -z "$mode" || "$mode" == --check || "$mode" == --rebuild-data ) ]] ||
    fail "Usage: bash $0 [--check | --rebuild-data]"
[[ -s "$model/model.safetensors" && -s "$model/config.json" ]] || fail "Missing 8B warmup weights or config: $model"
[[ -f "$code/train_highres_ddp16.py" && -f "$code/third_party/gui_actor_reference/COMMIT" ]] ||
    fail "Incomplete reproducer source: $code"
if [[ "$resume_step" -eq 0 ]]; then
    [[ ! -e "$output" ]] || fail "Full output already exists; choose a new FULL_OUT: $output"
fi

printf 'Warmup checkpoint: %s\nFull output: %s\n' "$model" "$output"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_HIP_ALLOC_CONF=expandable_segments:True NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1
if [[ "$mode" == --rebuild-data ]]; then
    work="${REBUILD_DIR:-$PWD/gui8b_full_data}"
    data="$work/data_highres/sqlite"
    eval_data="$work/data/screenspot_pro"
    mkdir -p -- "$work"
    if [[ ! -f "$data/COMPLETE" || ! -f "$eval_data/READY" ]]; then
        printf 'Preparing pinned training and evaluation datasets in %s\n' "$work"
        HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -u "$repro/scripts/prepare_datasets.py" --data-root "$work"
        if [[ ! -f "$data/COMPLETE" ]]; then
            python -u "$repro/scripts/build_highres_sqlite.py" --data-highres-root "$work/data_highres"
        fi
    fi
fi

python - "$data" "$eval_data" <<'PY'
import json
import sys
from pathlib import Path

data, evaluation = map(Path, sys.argv[1:])
errors = []
for directory, names in (
    (data, ("COMPLETE", "metadata.json", "train.sqlite")),
    (evaluation, ("READY", "REVISION", "annotations/all.json")),
):
    errors.extend(f"missing {directory / name}" for name in names if not (directory / name).is_file())

metadata = data / "metadata.json"
if metadata.is_file():
    packed_raw = Path(json.loads(metadata.read_text())["source_root"])
    for name in ("GroundCUA_images.zip", "GroundGUIRL_images.zip", "MolmoPoint_images.zip"):
        archive = packed_raw / name
        if not archive.is_file() or not archive.stat().st_size:
            errors.append(f"missing or empty {archive}")

if errors:
    sys.exit("Data preflight failed:\n  " + "\n  ".join(errors))
PY

nproc="${NPROC_PER_NODE:-8}"
[[ "$nproc" =~ ^(1|2|4|8|16|32)$ ]] || fail "NPROC_PER_NODE must divide effective batch 32"
python - "$nproc" <<'PY'
import sys
import torch

available = torch.cuda.device_count()
if available < int(sys.argv[1]):
    sys.exit(f"GPU preflight failed: requested {sys.argv[1]}, found {available}")
PY

printf 'Full: step %s, %s GPUs, effective batch 32, 3 epochs, LR 3e-6 / 1.5e-5\n' "$resume_step" "$nproc"
[[ "$mode" != --check ]] || exit 0

cd "$code"
mkdir -p -- "$output"
exec torchrun --standalone --nnodes=1 --nproc-per-node="$nproc" \
    train_highres_ddp16.py \
    --stage full --resume-step "$resume_step" --model "$model" --data "$data" --output "$output" \
    --effective-batch 32 --epochs 3 --lr 3e-6 --head-lr 1.5e-5 \
    --save-every 1000 --eval-every 2000 --screenspot-pro-root "$eval_data" \
    --zero-opt --skip-step0-eval \
    --swanlab-project "" --swanlab-exp-name "$run_name"
