# GUI-Grounding 2-Loop Coarse-to-Fine (`28×28 → Top-3+Halo 14×14`) 训练与数据复现指南

本代码包用于在另一台单机或多机 GPU 服务器上**完整复现当前的 2-Loop 细粒度 GUI Grounding 两阶段训练**：
- **Stage 1 (`warmup`)**：冻结多模态主干，仅训练 `JointQueryLoop2Head` 与新增特殊标记词嵌入（`effective_batch=32`，`3 Epochs = 15,390 steps`，`lr=5e-5`）
- **Stage 2 (`full`)**：从 `Warmup/best` 加载最优权重，全量解冻微调（`effective_batch=32`，`3 Epochs = 15,390 steps`，`backbone_lr=3e-6`，`head_lr=1.5e-5`）

> **包内容说明**：本包仅包含冻结源码、实跑配置快照、数据下载/打包与通用启动脚本，**不包含模型权重、数据集或任何凭据**。`source/` 目录下的所有代码文件与当前正在运行的节点（`node-1 / node-2`）字节级一致，逐文件哈希见 [source_manifest.json](./source_manifest.json)。

---

## 1. 目录结构

```text
gui_grounding_loop2_14x14_repro/
├── README.md                          # 本文档：端到端复现手册（含 2-Loop 主实验与 1-Loop 基线）
├── README_QKV_EXPERIMENT.md           # 附：小实验任务书（最后一层 Q / K / Value vs Hidden 训练曲线消融指南）
├── requirements.txt                   # Python 依赖清单
├── source_manifest.json               # 包内全部文件的 SHA-256 校验清单
├── configs/                           # 1-Loop 与 2-Loop 实跑配置快照及数据元数据
├── scripts/                           # 数据下载、打包、重定位与通用两阶段启动脚本
├── source/                            # 2-Loop (28x28 -> 14x14 Pre-Merger) 冻结训练与评测源码
└── source_loop1/                      # 1-Loop (28x28 Post-Merger 基线) 冻结训练与评测源码
```

### 模型机制简述
1. **Loop-1（全局粗定位）**：从因果语言主干最后一层取出 `<action_query>`（`latent_tokens=1`）隐藏状态投影为 1024 维查询，与 `2×2` Spatial Merger 输出的全局粗粒度视觉特征一起通过 2 层 `JointQueryBlock`，输出粗网格响应分数图 `coarse_logits`、更新后查询 `q1` 及粗块上下文特征 `p1`。
2. **候选筛选 + 1-Patch Halo 膨胀**：在粗网格概率图上解码 Top-3 连通域（并保底并入 Top-8 最高分父块），经 `3×3 max_pool2d` 向外膨胀 1 圈相邻父块（防止跨网格边界的小图标被截断；训练时额外并入膨胀后的 GT 父块，上限 128 个父块）。
3. **Loop-2（局部细粒度精修）**：将选中父块对应的 `4×` 原生 Pre-Merger 细粒度视觉块（1024 维）经 `fine_proj(fine_norm(x)) + tanh(parent_ctx_gate) * p1` 融合后，**复用同一组 2 层 `JointQueryBlock`** 与整点二维视觉 RoPE 进行二次交互，输出最终细网格分数 `fine_sub_logits + 0.5 * coarse_parent_logits`。
4. **训练损失**：$\mathcal{L}_{\text{pointer}} = \mathcal{L}_{\text{KL, coarse}} + \mathcal{L}_{\text{KL, fine}}$（两项直接相加；`warmup` 阶段 `lm_loss_weight=0`，`full` 阶段 `lm_loss_weight=1`）。
*(注：代码注释与命名中的 `28x28 / 14x14` 沿用了 Qwen2.5-VL 时代的粗/细网格习惯叫法；Qwen3-VL-2B 底层实际 `patch_size=16, spatial_merge_size=2`，代码全部通过 `config.vision_config.spatial_merge_size` 动态读取，无硬编码尺寸。)*

---

## 2. 环境准备

### 硬件建议
- **实跑配置**：2 机 × 8 卡（共 16 卡，`batch_per_gpu=1`，`gradient_accumulation_steps=2`，`effective_batch=32`）。
- **单机等价配置**：1 机 × 8 卡（`batch_per_gpu=1`，`gradient_accumulation_steps=4`，`effective_batch=32`）——优化器总步数同样严格为 `5,130 steps/epoch × 3 = 15,390 steps`。
- **显存与磁盘**：高分辨率桌面截图上限 `max_pixels=5,720,064`（最长序列 `24,576`），启用了 BF16 混合精度与 Activation Checkpointing，建议每卡显存 **≥ 80 GB**（如 A100/H100 80G 或 MI300X）。若从零下载原始 Parquet 并打包，建议预留 **~120 GB** 磁盘空间（若只拷成品 `packed_raw` + `sqlite` + `screenspot_pro` + 模型权重，约需 **~55 GB**）。

### 软件依赖
实跑环境版本：`Python 3.12.3`、`PyTorch 2.8.0`、`transformers 5.10.4`、`accelerate 1.11.0`、`pyarrow 24.0.0`、`Pillow 11.3.0`、`swanlab 0.10.6`（使用 PyTorch 原生 `attn_implementation="sdpa"`，**不依赖** `flash-attn` 或 `liger-kernel`，NVIDIA CUDA 与 AMD ROCm 均可直接运行）。

```bash
# 1. 先按目标机器 CUDA / ROCm 驱动安装 PyTorch >= 2.6
# 2. 安装其余依赖（注意 transformers 需 >= 5.3.0 以原生支持 Qwen3-VL）
pip install -r requirements.txt
```

以下文档统一假设新机器上的数据与输出根目录为 `/data/gui_grounding`（可按实际挂载盘任意修改）：

```text
/data/gui_grounding/
├── ckpt/
│   └── Query1-B16-Warmup-step89451/   # 起点模型目录
├── data_highres/
│   ├── packed_raw/                    # 3 个无压缩图像 ZIP（共 ~38 GB）
│   └── sqlite/                        # train.sqlite (~643 MB) + metadata.json + COMPLETE
├── data/
│   └── screenspot_pro/                # 周期评测集（含 annotations/all.json, images/, READY, REVISION）
└── output/                            # 训练输出目录
```

---

## 3. 准备起点模型权重（Initial Checkpoint）

`train_highres_ddp16.py` 强制启用了 `local_files_only=True`，因此 `--model` 必须指向**本地已存在的模型目录**。

### 方案 A（强烈推荐，100% 精确复现当前实验）：迁移 `Query1-B16-Warmup-step89451`
当前实验的 Stage-1 Warmup 起点是在官方 125.5 万条 GUI-Actor 混合数据上预热过 1 个 Epoch（89,451 步，`latent_tokens=1`）的 1-Loop 权重目录 `Query1-B16-Warmup-step89451`（总大小约 **8.6 GB**）。

- **原集群获取路径**：
  - 节点本地：`/scratch/gui_grounding/ckpt/Query1-B16-Warmup-step89451`
  - 持久化存储：`$cosmos_data_path/local/User/yupenghuo/GUI-Grounding/Query1-B16-Warmup-step89451`
- **传输后完整性校验（`sha256sum`）**：
  - `model.safetensors` (`8,627,762,648` bytes): `118b9889cbfc05ac56287b89e525472d675378fbd3864fe923e0f3f164d380d6`
  - `config.json`: `c1411bb2efbfaa6f1726b8904627e2d7eae8f5422e78b6f73d1cf26c9bf3e501`
  - `tokenizer_config.json`: `b5643d133c436f22c4e1e5aaef95934a2647bc0d788fb2ad467a7287c5643505`
  - `checkpoint_metadata.json`: `5466b761e3fbb309cb477bcf9b58caf3d03cc0193a75dccf1059f5c14c85f4d8`

### 方案 B（备选冷启动）：从公开 `Qwen/Qwen3-VL-2B-Instruct` 初始化
如果目标环境无法拷贝 `Query1-B16-Warmup-step89451`，可用内置脚本从官方 `Qwen/Qwen3-VL-2B-Instruct` 添加 5 个特殊标记并拷贝最后两层 ViT Block 构建冷启动目录（注意：冷启动缺少 Stage-0 预热，前期收敛速度与最终精度可能略低于方案 A）：

```bash
python3 scripts/init_from_qwen3vl_base.py \
  --base-model Qwen/Qwen3-VL-2B-Instruct \
  --output /data/gui_grounding/ckpt/Query1-ColdInit
```

---

## 4. 准备训练数据与周期评测数据（二选一）

请严格区分两套数据：
1. **高分混合训练集**（`data_highres/sqlite` + `data_highres/packed_raw`）：共 **`164,154` 条多轮对话样本**、**`1,994,688` 个点击框**（每张截图打包最多 `MAX_ACTIONS=16` 个目标点击，单次前向同时监督最多 16 个 UI 元素）。
2. **周期评测集**（`data/screenspot_pro`）：**`1,581` 条**高分专业软件评测样本，仅用于每 `2,000` 步评测挑选 `best` 权重，**绝不参与训练**。

---

### 方式一（最快）：直接从原服务器 `rsync` 现成打包数据

如果两台服务器之间可以传文件，直接拷走已经打包好的目录即可省去下载和构建时间：
1. 原机 `/scratch/gui_grounding/data_highres/packed_raw/` → 新机 `/data/gui_grounding/data_highres/packed_raw/`（包含 `GroundCUA_images.zip` 20G、`MolmoPoint_images.zip` 14G、`GroundGUIRL_images.zip` 4.8G，共 38 GB）
2. 原机 `/scratch/gui_grounding/data_highres/sqlite/` → 新机 `/data/gui_grounding/data_highres/sqlite/`（643 MB，`train.sqlite` 的 SHA-256 为 `37c4d68070866e0cad76b9da96fe5b722a0acc7576a60f35bf28e862bcc1cd7b`）
3. 原机 `/scratch/gui_grounding/data/screenspot_pro/` → 新机 `/data/gui_grounding/data/screenspot_pro/`

**迁移后必做一步**：更新 `sqlite/metadata.json` 中的 `source_root` 字段指向新机实际的 `packed_raw` 绝对路径（脚本会自动打开 3 个 ZIP 抽检图像字节流）：

```bash
python3 scripts/relocate_data_root.py \
  --sqlite-dir /data/gui_grounding/data_highres/sqlite \
  --packed-raw-dir /data/gui_grounding/data_highres/packed_raw
```

---

### 方式二（从零构建）：从 HuggingFace 固定 Commit 下载并本地打包

所有公开源数据集的精确仓库与 Commit SHA-1 均已锁定在 `scripts/prepare_datasets.py` 中：

| 用途 | HuggingFace 数据集 ID | 锁定 Commit Revision | 数据配比与处理规则 (`build_highres_sqlite.py`) | 产出对话行数 | 产出目标框数 |
|---|---|---|---|---:|---:|
| 训练 | `likaixin/GroundCUA-train` | `ec731b2225ec08db63aabb18a95137f4046a67b4` | 过滤 `<64px` 异常图；优先保留 `func/desc` 指令；每图最多保留 `2×16=32` 个动作，按 16 切分 | `87,027` | `1,176,340` |
| 训练 | `PrentisAI/GroundGUI_RL` | `6ecc90819dca07dc92d69d6ec8df4a951c9715d2` | 12,600 条高难功能图标样本，**2× 过采样**强化小图标定位 | `25,200` | `25,200` |
| 训练 | `allenai/MolmoPoint-GUISyn` | `24bb3e990bb1e48796d80ade9dbc858dda695e75` | 优先保留 `<48×48` 小目标；每图对话上限 `desktop: 2`、`web: 1`、`mobile: 1`（每条 16 动作） | `51,927` | `793,148` |
| **训练合计** | — | 固定随机种子 `random.Random(42)` | 写入 `train.sqlite` + 3 个 `ZIP_STORED` 归档 | **`164,154`** | **`1,994,688`** |
| 周期评测 | `likaixin/ScreenSpot-Pro` | `210e78d3844251110bff86c95835ebd37a6930fa` | 按文件名升序合并 26 个子 JSON 生成 `annotations/all.json`，写入 `READY` 与 `REVISION` | `1,581` | `1,581` |

在新机器上依次执行以下两条命令即可完成下载、校验与打包：

```bash
# 1. 下载 3 个高分训练集 Parquet 与 ScreenSpot-Pro，并自动生成/校验 annotations/all.json, READY, REVISION
python3 scripts/prepare_datasets.py --data-root /data/gui_grounding --max-workers 8

# 2. 构建确定性的 packed_raw/*.zip 与 sqlite/{train.sqlite, metadata.json, COMPLETE}
python3 scripts/build_highres_sqlite.py --data-highres-root /data/gui_grounding/data_highres
```

> **防坑提示（关于 ScreenSpot-Pro 的 3 个标记文件）**：
> HuggingFace 原始 `likaixin/ScreenSpot-Pro` 仓库中只有按应用拆分的 26 个 JSON，没有 `annotations/all.json`、`READY` 和 `REVISION`。
> - 若缺少 `READY`，`train_highres_ddp16.py` 会**静默跳过**所有 ScreenSpot-Pro 评测；
> - 若缺少 `REVISION`，评测汇总函数 `aggregate()` 会直接抛出 `FileNotFoundError`。
> 使用上面的 `scripts/prepare_datasets.py --only eval --data-root /data/gui_grounding` 会自动合成并校验 `annotations/all.json`（SHA-256 精确为 `7980c4ed7f662b9bee19b3f16e47966bcbe83fbc9962a6001f3034e85a726153`），同时自动写入 `READY` 和 `REVISION`。

---

## 5. 启动训练

> **关键注意事项**：
> 1. 若直接使用 `torchrun` 调用 `train_highres_ddp16.py`，当前工作目录**必须 `cd` 到 `source/` 目录**（因为评测汇总读取相对路径 `third_party/gui_actor_reference/COMMIT`）。推荐使用 `scripts/run_loop2_pipeline.sh`，脚本内部已自动处理目录切换与前置自检。
> 2. **SwanLab 日志**：若新服务器已执行 `swanlab login`（或设置了 `export SWANLAB_API_KEY=...`），默认上报到 `GUI-Grounding` 项目；若新机无外网，可设置 `export SWANLAB_MODE=offline` 仅落盘本地日志，或设置 `export SWANLAB_PROJECT=""` 完全关闭 SwanLab（不影响本地 `metrics.jsonl` 记录）。

### 5.1 第一步：运行 4 步冒烟自检（约 1 分钟，强烈建议先跑）

验证权重加载、冻结参数 SHA-256 不变性、双粒度标签构造及多卡梯度归约是否全部正常（测试后不污染正式输出目录）：

```bash
DATA_SQLITE_DIR=/data/gui_grounding/data_highres/sqlite \
SSPRO_DIR=/data/gui_grounding/data/screenspot_pro \
INIT_WARMUP_CKPT=/data/gui_grounding/ckpt/Query1-B16-Warmup-step89451 \
OUTPUT_ROOT=/data/gui_grounding/output \
NNODES=1 NPROC_PER_NODE=8 \
STAGE_FILTER=smoke \
bash scripts/run_loop2_pipeline.sh
```
看到终端输出 `SMOKE_16GPU_PASSED 4 updates!` 即代表整条训练链路 100% 正常。

---

### 5.2 正式启动方式 A：双机 16 卡 DDP（与当前实跑完全一致，`grad_accum=2`）

假设两台机器为 `node-0`（主节点，IP 或主机名 `10.0.0.1`）和 `node-1`，网卡为 `eth0`（按新集群实际高速网卡调整 `NCCL_SOCKET_IFNAME`）：

- **如果 `/data/gui_grounding/output` 是两机共享文件系统（如 NFS / Lustre / JuiceFS）**：
  直接在两台机器上同时执行（仅 `NODE_RANK=0` 与 `NODE_RANK=1` 不同），Stage 1 跑完会自动无缝进入 Stage 2：

  ```bash
  # 在主节点 (NODE_RANK=0) 与从节点 (NODE_RANK=1) 分别运行：
  export GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME=eth0 NCCL_IB_PCI_RELAXED_ORDERING=1
  DATA_SQLITE_DIR=/data/gui_grounding/data_highres/sqlite \
  SSPRO_DIR=/data/gui_grounding/data/screenspot_pro \
  INIT_WARMUP_CKPT=/data/gui_grounding/ckpt/Query1-B16-Warmup-step89451 \
  OUTPUT_ROOT=/data/gui_grounding/output \
  NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=10.0.0.1 \
  bash scripts/run_loop2_pipeline.sh
  ```

- **如果两机使用的是各自独立的本地 NVMe 盘（非共享目录）**：
  由于只有全局 `Rank 0` 进程会在主节点写出 `Warmup/best`，请分两步执行：
  1. 两机设置 `STAGE_FILTER=warmup` 跑完 Stage 1；
  2. 将主节点的 `$OUTPUT_ROOT/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup/best/` 用 `rsync -az` 同步到从节点相同路径；
  3. 两机设置 `STAGE_FILTER=full` 启动 Stage 2。

---

### 5.3 正式启动方式 B：单机 8 卡 DDP（数学等价 `effective_batch=32`，`grad_accum=4`）

若新服务器是单台 8 卡机器，只需把 `NNODES=1`，代码会自动将 `gradient_accumulation_steps` 调整为 `32 / 8 = 4`，总步数（`15,390`）、学习率曲线与评测间隔与 16 卡完全一致：

```bash
DATA_SQLITE_DIR=/data/gui_grounding/data_highres/sqlite \
SSPRO_DIR=/data/gui_grounding/data/screenspot_pro \
INIT_WARMUP_CKPT=/data/gui_grounding/ckpt/Query1-B16-Warmup-step89451 \
OUTPUT_ROOT=/data/gui_grounding/output \
NNODES=1 NPROC_PER_NODE=8 MASTER_ADDR=127.0.0.1 \
bash scripts/run_loop2_pipeline.sh
```

---

### 5.4 中断续训说明
每 `1,000` 步会自动覆盖保存 `<output>/last`（其中 `checkpoint_metadata.json` 记录了精确 `training_step`），每 `2,000` 步跑完 ScreenSpot-Pro 若刷新最高分会自动覆盖 `<output>/best`（并写入 `best/best_score.json`）。
若某阶段中途意外中断（例如停在 `step=6000`），可将该阶段 `--model` 指向 `<output>/last` 并传入 `--resume-step 6000` 继续跑完剩余步数（确定性多 Epoch 采样流会自动跳过前 `6000 × 32` 条样本并快进 Cosine LR Scheduler）。

---

## 6. 监控进度、独立评测与对齐基准

### 6.1 查看实时训练进度与评测简表
```bash
python3 scripts/check_progress.py \
  /data/gui_grounding/output/Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup \
  /data/gui_grounding/output/Query1-Loop2-14x14-HighRes-B32-16GPU-Full
```

### 6.2 对任意保存的 Checkpoint 独立运行 ScreenSpot-Pro 评测
```bash
cd source
torchrun --nnodes=1 --nproc_per_node=8 eval_screenspot_pro_gui_actor.py \
  --checkpoint /data/gui_grounding/output/Query1-Loop2-14x14-HighRes-B32-16GPU-Full/best \
  --data-root /data/gui_grounding/data/screenspot_pro \
  --output /data/gui_grounding/output/eval_standalone \
  --protocol official_resize \
  --shards 8

python3 eval_screenspot_pro_gui_actor.py \
  --checkpoint /data/gui_grounding/output/Query1-Loop2-14x14-HighRes-B32-16GPU-Full/best \
  --data-root /data/gui_grounding/data/screenspot_pro \
  --output /data/gui_grounding/output/eval_standalone \
  --protocol official_resize \
  --shards 8 \
  --aggregate
```

### 6.3 当前实跑指标参考表（用于新机复现对齐核验）

使用 `Query1-B16-Warmup-step89451` 作为起点时，新机在 **Warmup Step 0 应精确复现 `32.70% (517/1581)`**，后续参考轨迹如下：

| 阶段 | Step | Overall Accuracy | Hits / 1581 | Text Accuracy | Icon Accuracy | 备注 |
|---|---:|---:|---:|---:|---:|---|
| **Stage 1: Warmup** (`lr=5e-5`) | `0` | `32.70%` | `517` | `42.48%` | `16.89%` | 零初始化 Loop-2 适配器起点对齐值 |
| Stage 1: Warmup | `2,000` | `42.25%` | `668` | `50.87%` | `28.31%` | |
| Stage 1: Warmup | `4,000` | `45.67%` | `722` | `53.94%` | `32.28%` | |
| Stage 1: Warmup | `8,000` | `45.10%` | `713` | `50.77%` | `35.93%` | |
| **Stage 1: Warmup** | **`10,000`** | **`45.92%`** | **`726`** | **`51.89%`** | **`36.26%`** | **Warmup Best（自动选作 Full 起点）** |
| Stage 1: Warmup | `15,390` | `44.97%` | `711` | `50.67%` | `35.76%` | Warmup 3 Epochs 结束 |
| **Stage 2: Full** (`lr=3e-6, head_lr=1.5e-5`) | `0` | `45.92%` | `726` | `51.89%` | `36.26%` | 加载 `Warmup/best` 对齐验证 |
| Stage 2: Full | `2,000` | `50.35%` | `796` | `56.40%` | `40.56%` | |
| Stage 2: Full | `4,000` | `52.56%` | `831` | `58.75%` | `42.55%` | |
| Stage 2: Full | `6,000` | `55.60%` | `879` | `60.08%` | `48.34%` | |
| Stage 2: Full | `8,000` | `56.61%` | `895` | `62.64%` | `46.85%` | |
| Stage 2: Full | `10,000` | `57.94%` | `916` | `62.74%` | `50.17%` | |
| Stage 2: Full | `12,000` | `59.52%` | `941` | `63.77%` | `52.65%` | |
| Stage 2: Full | `14,000` | `59.58%` | `942` | `64.07%` | `52.32%` | |
| **Stage 2: Full** | **`15,390`** | **`60.40%`** | **`955`** | **`64.89%`** | **`53.15%`** | **3 Epochs 完结终评兼最高分（last = best）** |

#### 附：1-Loop (`source_loop1/`) 对照基线指标与启动说明
若需复现 1-Loop 基线，只需在执行 `scripts/run_loop2_pipeline.sh` 时传入 `CODE_DIR_OVERRIDE=/path/to/gui_grounding_loop2_14x14_repro/source_loop1`（或在 `source_loop1/` 下直接运行相同 `torchrun` 命令，超参数完全一致）：
- **1-Loop Warmup Best**：`44.97%` (`711/1581`，Text `51.69%`，Icon `34.11%`)
- **1-Loop Full 完整轨迹**：Step `2000` `47.38%` → Step `4000` `51.23%` → Step `6000` `53.70%` → Step `8000` `56.67%` → Step `10000` `56.42%` → Step `12000` `57.43%` → Step `14000` `57.81%` → **Step `15390` `57.87%` (`915/1581`, Text `63.77%`, Icon `48.34%`, last = best)**。

### 6.4 Cosmos 持久化归档清单 (`$cosmos_data_path/local/User/yupenghuo/GUI-Grounding/`)
- `gui_grounding_loop2_14x14_repro.zip` & `gui_grounding_repro_20261201/`：本完整复现包（含 1-Loop / 2-Loop 源码、脚本与说明文档）
- `data_highres_sqlite/`：已构建好的 `train.sqlite` (`164,154` 条样本) + `metadata.json` + `COMPLETE`
- `Query1-B16-Warmup-step89451/`：两套实验共用的 Stage-0 起点模型权重
- `Query1-HighRes-B32-16GPU-Warmup-3Ep-best/`：1-Loop Warmup 最优权重 (`44.97%`)
- `Query1-HighRes-B32-16GPU-Full-3Ep-final/`（及 `Query1-HighRes-B32-16GPU-Full-3Ep-best/`）：1-Loop Full 完结 `last` 兼 `best` 权重（`step 15390`, **`57.87%`**, `model.safetensors` SHA-256 `df619becbdbd2f8cac5a1f8f9b296622449d193506d5877bffb8fd5953740072`）
- `Query1-Loop2-14x14-HighRes-B32-16GPU-Warmup-3Ep-best/`：2-Loop Warmup 最优权重 (`45.92%`)
- `Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-final/`（及 `Query1-Loop2-14x14-HighRes-B32-16GPU-Full-3Ep-best/`）：2-Loop Full 完结 `last` 兼 `best` 权重（`step 15390`, **`60.40%`**, `model.safetensors` SHA-256 `07a58eac8bd0f04087af3d34a1f42a8147cb761c19afc4f695b576331a10cd34`）

