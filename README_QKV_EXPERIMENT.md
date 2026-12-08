# 小实验任务书：语言主干最后一层 `Q / K / Value` vs `Hidden State` 训练曲线对比

本任务书基于包内的 2-Loop GUI Grounding 训练框架（见主文档 [README.md](./README.md)），设计了一组**严格控制变量的探针消融实验（Ablation Study）**：将传入下游视觉定位头的语言侧 `<action_query>` 特征，从默认的 `last_hidden_state` 替换为 Qwen3-VL-2B 语言主干**最后一层（Layer 27）Attention 模块内部的 `Q`、`K`、`Value` 多头拼接向量**，对比各分支的训练 Loss 收敛曲线与 ScreenSpot-Pro 准确率曲线。

---

## 一、实验背景与动机

在当前默认实现中，模型从因果语言主干（28 层，索引 `0..27`）跑完最终 `RMSNorm` 后的 `outputs.last_hidden_state`（残差流末端，2048 维）中取出 `<action_query>` 位置的向量，送入下游 `JointQueryLoop2Head` 与视觉 Patch 做跨模态定位。

这里存在一个值得验证的机理假设：
1. 在自回归训练模板 `pyautogui.click(<|pointer_start|><action_query><|pointer_end|>)` 中，残差流末端的 `last_hidden_state` 在全量微调时还要承担预测下一个固定语法符号 `<|pointer_end|>` 的任务，部分表征容量可能被“下一词语法预测方向”占用；
2. 近期多模态表征分析工作指出，Attention 层内部的 **Value（尤其是注意力聚合后的 Value Context）** 或 **Query** 往往比末端残差隐藏态保留了更纯粹的跨模态语义或检索探针特征，但脱离跨层残差流也可能损失中浅层写入的细粒度几何（Icon）信息。

因此，我们希望在**冻结整个 Qwen3-VL-2B 主干（Stage-1 `warmup`）** 的公平条件下，固定所有数据顺序、随机种子和超参数，拉出 **`Hidden State` vs `Q` vs `K` vs `Value`** 的完整训练 Loss 与评测曲线。

---

## 二、Qwen3-VL-2B 最后一层的多头维度与拼接方式（为什么拼起来正好是 2048）

在 `Qwen3-VL-2B-Instruct` 的语言主干最后一层 `model.language_model.layers[-1].self_attn`（即 `Qwen3VLTextAttention`，`layer_idx = 27`）中，维度配置如下：
- 隐藏层维度：`hidden_size = 2048`
- Query 注意力头数：`num_attention_heads = 16`，每头维度 `head_dim = 128` $\implies 16 \times 128 = \mathbf{2048}$
- Key / Value 头数（**GQA 分组查询注意力**）：`num_key_value_heads = 8`，每头维度 `head_dim = 128`（原始投影输出为 $8 \times 128 = 1024$ 维；在算 Attention 时，每个 KV 头会被同组的 `num_key_value_groups = 2` 个 Query 头共享复制，展开后同样是 $8 \times 2 \times 128 = \mathbf{2048}$ 维！）

`Qwen3VLTextAttention.forward` 的真实内部数据流如下：

```python
# hidden_states: [B, L, 2048]
query_states = self.q_norm(self.q_proj(hidden_states).view(B, L, 16, 128)).transpose(1, 2)
key_states   = self.k_norm(self.k_proj(hidden_states).view(B, L,  8, 128)).transpose(1, 2)
value_states = self.v_proj(hidden_states).view(B, L, 8, 128).transpose(1, 2)

# 注意：下面一步会混入文本 1D/mRoPE 绝对序列位置旋转角！提取 Q / K 时必须在 RoPE 之前截取！
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

# SDPA 注意力计算（内部将 8 个 KV 头 repeat_kv 2 倍对齐 16 个 Q 头）：
attn_output, _ = attention_interface(self, query_states, key_states, value_states, ...)
attn_output = attn_output.reshape(B, L, 2048).contiguous()  # <--- 16 头聚合后的 Value Context，正好 2048 维！
attn_output = self.o_proj(attn_output)
```

据此，我们统一把所有对比分支的多头向量拼接对齐为 **`[B, L, 2048]`**，使得下游定位头结构与参数量 **100% 完全一致（零额外参数差异）**：

| 实验组标识 (`--actor-source`) | Hook 挂载点 (`layers[-1].self_attn`) | 原始张量形状 | 多头拼接为 `2048` 维的方式 | 物理含义与关键防坑说明 |
|---|---|---|---|---|
| `hidden`（基线） | 不挂额外 Hook，直接取 `outputs.last_hidden_state` | `[B, L, 2048]` | 原生即为 `2048` | 28 层完整残差流 + 最终 RMSNorm（Baseline） |
| `q`（Query） | `self_attn.q_norm` 的 `forward_hook` 输出 | `[B, L, 16, 128]` | `.reshape(B, L, 2048)` | **必须在 `apply_rotary_pos_emb` 之前取！** 否则提示词长度越长，RoPE 旋转角越大，会把不带文本 RoPE 的下游视觉头转晕 |
| `k`（Key） | `self_attn.k_norm` 的 `forward_hook` 输出 | `[B, L, 8, 128]` | `.repeat_interleave(2, dim=-2).reshape(B, L, 2048)` | 同样在文本 RoPE 之前取；按 GQA 头组复制 2 份拼满 `16×128=2048` |
| `v_attn`（聚合 Value，**主测**） | `self_attn.o_proj` 的 `forward_pre_hook` 输入 `args[0]` | `[B, L, 2048]` | 16 头天然已拼好为 `2048` | 即 $\text{Softmax}(QK^\top/\sqrt{128})V$：`<action_query>` 从**全图视觉块 + 用户指令**中加权提取的多头 Value 聚合向量（此前探索过的主方案） |
| `v_proj`（单点 Value，选做对照） | `self_attn.v_proj` 的 `forward_hook` 输出 | `[B, L, 1024]` | `.view(B, L, 8, 128).repeat_interleave(2, dim=-2).reshape(B, L, 2048)` | `<action_query>` 仅对自身第 26 层残差做线性 $W_V$ 投影（尚未与第 27 层图像交互），可与 `v_attn` 对照验证“最后一层跨模态交互”的作用 |

> **如果算力有限**：优先跑最核心的四条曲线 **`hidden`、`q`、`k`、`v_attn`**；算力充裕再补跑第 5 条 **`v_proj`**。

---

## 三、代码修改步骤（仅改 3 处，共约 45 行）

请先复制一份干净代码目录（保留原 `source/` 不动，方便随时对照）：

```bash
cp -r source source_qkv
```

然后在 `source_qkv/` 中按下面 3 步修改：

### 第 1 步：在 `source_qkv/modeling_gui_actor.py` 中挂载最后一层 Q / K / V Hook

1. 在 `Qwen3VLGUIActor.__init__` 末尾（`self._actor_hook = ...` 之后）新增 Hook 注册逻辑：

```python
        self._actor_qkv_features = []
        config.actor_source = getattr(config, 'actor_source', 'hidden')
        config.actor_source_layer = getattr(config, 'actor_source_layer', -1)
        self._actor_qkv_hook = None
        if config.actor_source != 'hidden':
            attn = self.model.language_model.layers[config.actor_source_layer].self_attn
            kv_groups = attn.num_key_value_groups  # Qwen3-VL-2B: 16 // 8 == 2
            head_dim = attn.head_dim               # 128
            if config.actor_source == 'q':
                self._actor_qkv_hook = attn.q_norm.register_forward_hook(self._capture_q)
            elif config.actor_source == 'k':
                self._actor_qkv_hook = attn.k_norm.register_forward_hook(
                    lambda m, inp, out, g=kv_groups: self._save_qkv(
                        out.repeat_interleave(g, dim=-2).reshape(out.shape[0], out.shape[1], -1)
                    )
                )
            elif config.actor_source == 'v_proj':
                self._actor_qkv_hook = attn.v_proj.register_forward_hook(
                    lambda m, inp, out, g=kv_groups, hd=head_dim: self._save_qkv(
                        out.view(out.shape[0], out.shape[1], -1, hd)
                        .repeat_interleave(g, dim=-2)
                        .reshape(out.shape[0], out.shape[1], -1)
                    )
                )
            elif config.actor_source == 'v_attn':
                self._actor_qkv_hook = attn.o_proj.register_forward_pre_hook(
                    lambda m, args: self._save_qkv(args[0])
                )
            else:
                raise ValueError(f"Unsupported actor_source: {config.actor_source}")
```

2. 在 `Qwen3VLGUIActor` 类中添加两个辅助方法（注意 `if not self._actor_qkv_features` 是为了兼容非重入 `gradient_checkpointing` 反向重算时不重复压栈）：

```python
    def _save_qkv(self, tensor):
        if not self._actor_qkv_features:
            self._actor_qkv_features.append(tensor)

    def _capture_q(self, module, args, output):
        self._save_qkv(output.reshape(output.shape[0], output.shape[1], -1))
```

3. 在 `Qwen3VLGUIActor.forward` 中：
   - 开头清空缓存处（紧跟 `self._actor_pre_merger_features.clear()`）加上 `self._actor_qkv_features.clear()`（包括早期 `return result` 分支里也加上）；
   - 取 `hidden = outputs.last_hidden_state` 之后，将切片来源从 `hidden` 改为 `actor_states`：

```python
        hidden = outputs.last_hidden_state
        if getattr(self.config, 'actor_source', 'hidden') == 'hidden':
            actor_states = hidden
        else:
            assert len(self._actor_qkv_features) == 1
            actor_states = self._actor_qkv_features.pop()
            assert actor_states.shape == hidden.shape, (actor_states.shape, hidden.shape)

        pointer_logits, losses = [], []
        for i, (patches, pre_patches) in enumerate(zip(visual.split(counts.tolist()), pre_visual.split(pre_counts))):
            actors = actor_states[i, positions[i]]   # <--- 原来是 hidden[i, positions[i]]
```

---

### 第 2 步：在 `source_qkv/modeling_joint_query.py` 中对语言输入统一做 `LayerNorm(2048)`

**为什么要加这一行？**
`outputs.last_hidden_state` 已经过完主干末尾的 `RMSNorm(2048)`（均方根尺度约为 1），而 `v_proj` 和 `v_attn`（`o_proj` 输入）尚未经过最终 `RMSNorm`，原始模长偏小。在进入线性层 `condition_proj` 前统一加一层 `actor_norm = nn.LayerNorm(2048, eps=1e-6)`，能消除不同分支的数值尺度偏差，保证对比纯反映各子空间的信息量差异！

在 `JointQueryLoop2Head` 中：
1. `__init__` 里增加一行：
   ```python
   self.actor_norm = nn.LayerNorm(config.text_config.hidden_size, eps=1e-6)
   ```
2. `forward_loop1` 第一行改为先过 `self.actor_norm`：
   ```python
   def forward_loop1(self, patches, actor, cos_coarse, sin_coarse):
       assert actor.shape[0] == self.latent_tokens
       actor = self.actor_norm(actor)
       queries = self.condition_proj(actor.reshape(1, -1)).reshape(self.latent_tokens, -1)
   ```

---

### 第 3 步：在 `source_qkv/train_highres_ddp16.py` 中暴露 `--actor-source` 参数

1. 在 `argparse` 参数列表中新增：
   ```python
   parser.add_argument(
       "--actor-source",
       choices=["hidden", "q", "k", "v_attn", "v_proj"],
       default="hidden",
       help="Language-side <action_query> feature source at Layer 27",
   )
   ```
2. 在模型加载处（`from transformers import AutoConfig, AutoProcessor, ...`），将 `args.actor_source` 注入 `config`（这样保存 checkpoint 时会自动写进 `config.json`，后续评测无需额外传参）：
   ```python
   cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
   cfg.actor_source = args.actor_source
   model = Qwen3VLJointQuery.from_pretrained(
       args.model, config=cfg, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
   )
   ```
3. 在 `config = dict(...)` 日志字典中补上一行 `actor_source=raw.config.actor_source,`，方便在 SwanLab 面板直接按列筛选对比。

---

## 四、控制变量实验规范与启动命令

### 1. 极其重要的公平性前提：统一使用冷启动起点模型！
**千万不要**直接拿 `Query1-B16-Warmup-step89451` 作为这组对比的起点！
原因：`Query1-B16-Warmup-step89451` 里的定位头已经在 `hidden`（`last_hidden_state`）特征上训练了 89,451 步，其权重分布天然偏向 `hidden`，直接喂 `Q / K / V` 会造成起跑线不公平（且缺新增的 `actor_norm` 权重）。

请先用包内脚本从官方 `Qwen/Qwen3-VL-2B-Instruct` 生成一个干净的公共起点（只需生成一次，5 组实验共用同一个目录）：

```bash
# 注意：为了让生成的起点包含新增的 actor_norm 初始权重，可把 init_from_qwen3vl_base.py 里的 "source" 指向 "source_qkv"，
# 或直接用原脚本生成（from_pretrained 会自动将缺失的 actor_norm 初始化为单位 LayerNorm: weight=1, bias=0）
python3 scripts/init_from_qwen3vl_base.py \
  --base-model /path/to/Qwen3-VL-2B-Instruct \
  --output /data/gui_grounding/ckpt/Query1-QKV-CleanInit
```

### 2. 先跑 4 步冒烟测试（确认每个分支维度、梯度与主干冻结校验全绿）

```bash
cd source_qkv
for SRC in hidden q k v_attn v_proj; do
  echo "=== Smoke testing actor_source=$SRC ==="
  torchrun --nnodes=1 --nproc_per_node=8 train_highres_ddp16.py \
    --stage warmup \
    --actor-source "$SRC" \
    --model /data/gui_grounding/ckpt/Query1-QKV-CleanInit \
    --data /data/gui_grounding/data_highres/sqlite \
    --output "/data/gui_grounding/output/_smoke_${SRC}" \
    --effective-batch 32 \
    --epochs 1 \
    --lr 5e-5 \
    --smoke-updates 4 \
    --swanlab-project "" \
    --swanlab-exp-name "smoke_${SRC}"
done
```
确认每组都打印出 `SMOKE_16GPU_PASSED 4 updates!`（代表形状 `[B, L, 2048]` 严格对齐、梯度有限且冻结的 Qwen3-VL 主干参数 SHA-256 逐比特未变）。

### 3. 正式跑训练曲线（固定超参，接入 SwanLab 同面板对比）

- **推荐预算**：跑 **Stage-1 `warmup`（冻结主干）`1 Epoch = 5,130 steps`**（单机 8 卡约 10 小时/组，双机 16 卡约 5.5 小时/组；若卡时充裕可设 `--epochs 2` 即 `10,260 steps`）。
- **评测密度**：设 `--save-every 1000 --eval-every 1000`，这样 1 个 Epoch 内每组都有 **`Step 0, 1000, 2000, 3000, 4000, 5000, 5130` 共 7 个 ScreenSpot-Pro 准确率数据点**，折线图非常清晰。

单机 8 卡顺序跑完四组核心实验的参考脚本（双机 16 卡只需改 `--nnodes=2 --node_rank=... --master_addr=...`）：

```bash
cd source_qkv
export TOKENIZERS_PARALLELISM=false

for SRC in hidden q k v_attn; do
  torchrun --nnodes=1 --nproc_per_node=8 --master_port=29650 \
    train_highres_ddp16.py \
    --stage warmup \
    --actor-source "$SRC" \
    --model /data/gui_grounding/ckpt/Query1-QKV-CleanInit \
    --data /data/gui_grounding/data_highres/sqlite \
    --output "/data/gui_grounding/output/Ablation-Layer27-${SRC}-Warmup-1Ep" \
    --effective-batch 32 \
    --epochs 1 \
    --lr 5e-5 \
    --save-every 1000 \
    --eval-every 1000 \
    --screenspot-pro-root /data/gui_grounding/data/screenspot_pro \
    --swanlab-project GUI-Grounding-QKV-Ablation \
    --swanlab-exp-name "Layer27-${SRC}-Warmup-B32-1Ep"
done
```
*(若想补齐单点线性 Value 与聚合 Value 的对比，在循环列表末尾加上 `v_proj` 即可。)*

---

## 五、实验结果整理与交付清单

跑完后可以用包内脚本一键汇总所有实验组曲线数据：

```bash
python3 scripts/check_progress.py /data/gui_grounding/output/Ablation-Layer27-*-Warmup-1Ep
```

请整理以下三项结果反馈：
1. **SwanLab 曲线截图 / 链接**：同一张图上叠加 `hidden`、`q`、`k`、`v_attn`（及 `v_proj`）的：
   - `train/loss` 收敛曲线（建议开启 EMA 平滑观察稳态差距）；
   - `screenspot_pro/click_accuracy`（Overall）、`screenspot_pro/text_click_accuracy`（Text）、`screenspot_pro/icon_click_accuracy`（Icon）随步数的变化曲线。
2. **最高分汇总表**：

   | 分支 (`actor_source`) | 末步均值 Loss | Best Step | ScreenSpot-Pro Overall | Text Acc | Icon Acc |
   |---|---:|---:|---:|---:|---:|
   | `hidden` (Baseline) | | | | | |
   | `q` (Pre-RoPE Query) | | | | | |
   | `k` (Pre-RoPE Key, GQA×2) | | | | | |
   | `v_attn` (16-Head Attn Value) | | | | | |
   | `v_proj` (Single-Token Value, GQA×2) | | | | | |

3. **简要现象分析**：
   - 在 `Q / K / Value` 内部，哪一路收敛最快、上限最高？（重点关注 `v_attn` 聚合 Value 与 `q` 的对比，以及 `k` 是否明显最弱）；
   - 对比 `hidden`（完整跨层残差流）与单层提取的 `v_attn / q`：**Text 子项**和 **Icon 小目标子项** 哪个掉点/涨点更显著？思考跨层残差流（尤其是中层 DeepStack 视觉特征注入）与最后一层 Attention 子空间各自承担的作用。
