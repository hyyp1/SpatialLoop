# SpatialLoop

**SpatialLoop** 是一个面向高分辨率桌面界面的 **Coarse-to-Fine（由粗到细）双循环 GUI Grounding 模型**。

给定一张屏幕截图和自然语言指令，模型通过两轮空间循环定位目标 UI 元素的精确点击位置：

1. **Loop 1 — 全局粗定位**：在经 Spatial Merger 压缩后的全局粗粒度视觉特征上，使用 `<action_query>` 进行联合注意力交互，预测目标所在的粗网格区域。
2. **候选筛选与邻域扩展**：选取高响应的 Top-K 候选区域，并通过 Halo 膨胀向外扩展一圈相邻网格，防止跨边界的小图标被截断。
3. **Loop 2 — 局部细精修**：提取候选区域对应的原生细粒度（Pre-Merger）视觉特征，与粗层上下文融合后复用同一组 `JointQueryBlock` 进行二次交互，输出最终的细粒度定位结果。

## 核心模型实现

- [`source/modeling_joint_query.py`](./source/modeling_joint_query.py)：2-Loop 核心模型实现，包含 `JointQueryBlock`、`JointQueryLoop2Head` 与 `Qwen3VLJointQuery`（继承自 [`source/modeling_gui_actor.py`](./source/modeling_gui_actor.py) 中的 `Qwen3VLGUIActor`）。

## 目录结构

- `source/`：2-Loop（Coarse-to-Fine）模型、训练与评测源码
- `source_loop1/`：1-Loop 基线模型源码
- `configs/`：模型与训练配置文件
- `scripts/`：数据准备、训练启动与监控脚本
