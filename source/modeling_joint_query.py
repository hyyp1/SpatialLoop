"""Two-Loop Coarse-to-Fine JointQueryHead (28x28 Global Loop-1 -> Top-3 + Halo 14x14 Pre-Merger Loop-2).

- Loop 1 (Global 28x28 Post-Merger):
  Identical to standard `JointQueryHead`: projects `actor` -> `queries`, `patches` (2048) -> 1024,
  runs the 2-layer `JointQueryBlock` with 28x28 merged-cell center RoPE `(2*r + 0.5, 2*c + 0.5)`,
  producing coarse 28x28 scores (`mh * mw`), refined queries `q1`, and contextualized coarse patch states `p1`.
- Candidate Selection + 1-Patch Halo Dilation:
  Extracts Top-3 connected regions on the 28x28 probability map (plus Top-8 highest-scoring parent cells
  as safety floor) and dilates by 1 parent cell (`3x3 max_pool2d`) so boundary-straddling small icons are
  never clipped! During training, unions with dilated GT parent cells.
- Loop 2 (Local 14x14 Pre-Merger Refinement, reusing the SAME shared 2-layer `JointQueryBlock`!):
  Unpacks the `4 * M` native 14x14 pre-merger tokens (`1024`-dim) belonging to the `M` selected parent cells,
  projects via `fine_proj(LayerNorm(1024) -> Linear(1024, 1024))` + gated broadcast of Loop-1 parent context `p1`,
  feeds `[q1, fine_tokens]` back through the **same** 2-layer `JointQueryBlock` with exact integer 14x14 RoPE `(r, c)`,
  and outputs a full `(gh * gw)` 14x14 score map!
"""
import copy
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock, apply_rotary_pos_emb_vision
from modeling_gui_actor import Qwen3VLGUIActor
from gui_actor_decode import decode_regions


class JointQueryBlock(nn.Module):
    def __init__(self, config, chunk_rows=128, latent_tokens=3):
        super().__init__()
        self.block = Qwen3VLVisionBlock(copy.deepcopy(config))
        self.chunk_rows = chunk_rows
        self.latent_tokens = latent_tokens

    def forward(self, hidden, cos, sin):
        attn = self.block.attn
        latent_tokens = self.latent_tokens
        q, k, v = attn.qkv(self.block.norm1(hidden)).reshape(len(hidden), 3, attn.num_heads, -1).permute(1, 2, 0, 3).unbind(0)
        qp, kp = apply_rotary_pos_emb_vision(q.transpose(0, 1)[latent_tokens:], k.transpose(0, 1)[latent_tokens:], cos, sin)
        qp, kp = qp.transpose(0, 1), kp.transpose(0, 1)

        def attend(q, k, v, qp, kp, start, end):
            with torch.autocast(device_type=q.device.type, enabled=False):
                if start == 0:
                    scores = q[:, :latent_tokens].float() @ k.float().transpose(-1, -2)
                else:
                    query_col = q[:, start:end].float() @ k[:, :latent_tokens].float().transpose(-1, -2)
                    patch_cols = qp[:, start - latent_tokens : end - latent_tokens].float() @ kp.float().transpose(-1, -2)
                    scores = torch.cat((query_col, patch_cols), -1)
                probabilities = (scores * attn.scaling).softmax(-1).to(v.dtype)
            return probabilities @ v

        chunks = []
        spans = [(0, latent_tokens)] + [(i, min(i + self.chunk_rows, len(hidden))) for i in range(latent_tokens, len(hidden), self.chunk_rows)]
        for start, end in spans:
            fn = partial(attend, start=start, end=end)
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(fn, q, k, v, qp, kp, use_reentrant=False))
            else:
                chunks.append(fn(q, k, v, qp, kp))
        attended = torch.cat(chunks, 1).transpose(0, 1).reshape_as(hidden)
        hidden = hidden + attn.proj(attended)
        return hidden + self.block.mlp(self.block.norm2(hidden))


def select_top3_dilated_parents(coarse_scores: torch.Tensor, mh: int, mw: int, gt_coarse_mask: torch.Tensor | None = None, max_parents: int = 128) -> torch.Tensor:
    device = coarse_scores.device
    regions = decode_regions(coarse_scores.detach(), mh, mw, activation_threshold=0.3)
    mask_flat = torch.zeros(mh * mw, dtype=torch.float32, device=device)
    for reg in regions[:3]:
        if reg["patches"]:
            idx_t = torch.tensor(reg["patches"], dtype=torch.long, device=device)
            mask_flat[idx_t] = 1.0
    topk = min(8, mh * mw)
    mask_flat[coarse_scores.detach().topk(topk).indices] = 1.0

    mask_2d = mask_flat.view(1, 1, mh, mw)
    dilated = F.max_pool2d(mask_2d, kernel_size=3, stride=1, padding=1).view(-1) > 0.5

    if int(dilated.sum().item()) > max_parents:
        top_idx = coarse_scores.detach().topk(max_parents).indices
        capped = torch.zeros_like(dilated)
        capped[top_idx] = True
        dilated = capped

    if gt_coarse_mask is not None:
        gt_2d = (gt_coarse_mask.detach() > 0).float().view(1, 1, mh, mw)
        gt_dilated = F.max_pool2d(gt_2d, kernel_size=3, stride=1, padding=1).view(-1) > 0.5
        dilated = dilated | gt_dilated

    return dilated.nonzero(as_tuple=False).flatten()


class JointQueryLoop2Head(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.latent_tokens = getattr(config, "latent_tokens", 1)
        d_vis = config.vision_config.hidden_size  # 1024
        self.visual_proj = nn.Linear(config.vision_config.out_hidden_size, d_vis, bias=False)
        self.condition_proj = nn.Linear(self.latent_tokens * config.text_config.hidden_size, self.latent_tokens * d_vis, bias=False)
        self.decoder = nn.ModuleList([JointQueryBlock(config.vision_config, latent_tokens=self.latent_tokens) for _ in range(2)])
        self.scoring_head = nn.LayerNorm(d_vis, eps=1e-6)

        # Loop-2 14x14 pre-merger adapter + zero-init parent context gate
        self.fine_norm = nn.LayerNorm(d_vis, eps=1e-6)
        self.fine_proj = nn.Linear(d_vis, d_vis, bias=False)
        nn.init.eye_(self.fine_proj.weight)
        self.parent_ctx_gate = nn.Parameter(torch.zeros(1))
        self.fine_query_norm = nn.LayerNorm(d_vis, eps=1e-6)
        self.fine_scoring_head = nn.LayerNorm(d_vis, eps=1e-6)

    def forward_loop1(self, patches, actor, cos_coarse, sin_coarse):
        assert actor.shape[0] == self.latent_tokens
        queries = self.condition_proj(actor.reshape(1, -1)).reshape(self.latent_tokens, -1)
        hidden = torch.cat((queries, self.visual_proj(patches)), 0)
        for block in self.decoder:
            hidden = checkpoint(block, hidden, cos_coarse, sin_coarse, use_reentrant=False) if self.training and torch.is_grad_enabled() else block(hidden, cos_coarse, sin_coarse)
        normed = self.scoring_head(hidden)
        q1 = hidden[: self.latent_tokens]
        p1 = hidden[self.latent_tokens :]
        with torch.autocast(device_type=normed.device.type, enabled=False):
            coarse_logits = (normed[self.latent_tokens :].float() @ normed[: self.latent_tokens].float().T).mean(-1) / (normed.shape[-1] ** 0.5)
        return coarse_logits, q1, p1

    def forward_loop2(self, sub_pre_patches, q1, sub_p1, cos_fine_sub, sin_fine_sub):
        fine_vis = self.fine_proj(self.fine_norm(sub_pre_patches)) + torch.tanh(self.parent_ctx_gate) * sub_p1.unsqueeze(1)
        fine_vis = fine_vis.reshape(-1, fine_vis.shape[-1])
        q_in = self.fine_query_norm(q1)
        hidden2 = torch.cat((q_in, fine_vis), 0)
        for block in self.decoder:
            hidden2 = checkpoint(block, hidden2, cos_fine_sub, sin_fine_sub, use_reentrant=False) if self.training and torch.is_grad_enabled() else block(hidden2, cos_fine_sub, sin_fine_sub)
        normed2 = self.fine_scoring_head(hidden2)
        with torch.autocast(device_type=normed2.device.type, enabled=False):
            fine_sub_logits = (normed2[self.latent_tokens :].float() @ normed2[: self.latent_tokens].float().T).mean(-1) / (normed2.shape[-1] ** 0.5)
        return fine_sub_logits


class Qwen3VLJointQuery(Qwen3VLGUIActor):
    def __init__(self, config):
        super().__init__(config)
        self.multi_patch_pointer_head = JointQueryLoop2Head(config)
        self.post_init()
        latent_tokens = self.multi_patch_pointer_head.latent_tokens
        config.latent_tokens = latent_tokens
        config.decoder_type = "joint_query_v2_loop2_14x14"
        config.pointer_grid_stride = 1
        config.query_aggregation = "mean_patch_logits"
        config.feature = "loop1: 28x28 post-merger; loop2: top3+halo 14x14 pre-merger shared decoder"
        config.actor_implementation = f"joint_query_loop2_14x14_query{latent_tokens}"
        config.lm_loss_weight = getattr(config, "lm_loss_weight", 0.0)

    def _init_weights(self, module):
        super()._init_weights(module)
        # Ensure newly initialized Loop-2 adapter parameters start at exact identity / zero-gate
        # instead of random normal_(0, 0.02) when loading from a Loop-1 checkpoint!
        if hasattr(self, "multi_patch_pointer_head"):
            head = self.multi_patch_pointer_head
            if module is getattr(head, "fine_proj", None):
                nn.init.eye_(module.weight)
            elif module is head and hasattr(head, "parent_ctx_gate"):
                nn.init.zeros_(head.parent_ctx_gate)

    @classmethod
    def from_qwen_pretrained(cls, path, processor, **kwargs):
        model = super().from_qwen_pretrained(path, processor, **kwargs)
        for target, source in zip(model.multi_patch_pointer_head.decoder, model.model.visual.blocks[-2:]):
            target.block.load_state_dict(source.state_dict(), strict=True)
        return model

    def _pointer_counts(self, grid):
        return grid.prod(-1) // self.config.vision_config.spatial_merge_size**2

    def _score_pointer(self, patches, pre_patches, actor, coarse_targets, fine_targets, grid):
        _, gh, gw = grid[0].tolist()
        merge = self.config.vision_config.spatial_merge_size
        assert gh % merge == 0 and gw % merge == 0
        mh, mw = gh // merge, gw // merge
        assert len(patches) == mh * mw and len(pre_patches) == gh * gw

        inv = self.model.visual.rotary_pos_emb.inv_freq
        c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
        c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
        c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing="ij")
        c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
        c_rot = torch.cat((c_rot, c_rot), -1)
        cos_c, sin_c = c_rot.cos(), c_rot.sin()

        f_rows = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
        f_rows = f_rows.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
        f_cols = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
        f_cols = f_cols.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)

        pre_grouped = pre_patches.view(mh * mw, merge * merge, -1)

        lt = self.multi_patch_pointer_head.latent_tokens
        assert len(actor) % lt == 0
        actor_groups = actor.reshape(-1, lt, actor.shape[-1])

        full_fine_scores = []
        action_losses = []

        for a_idx, query in enumerate(actor_groups):
            coarse_logits, q1, p1 = self.multi_patch_pointer_head.forward_loop1(patches, query, cos_c, sin_c)

            gt_c = coarse_targets[a_idx] if coarse_targets is not None else None
            sel_parents = select_top3_dilated_parents(coarse_logits, mh, mw, gt_coarse_mask=gt_c)

            sub_pre = pre_grouped[sel_parents]
            sub_p1 = p1[sel_parents]
            sub_coords = torch.stack((f_rows[sel_parents].flatten(), f_cols[sel_parents].flatten()), -1)
            f_rot = (sub_coords.unsqueeze(-1) * inv).flatten(1)
            f_rot = torch.cat((f_rot, f_rot), -1)

            fine_sub_logits = self.multi_patch_pointer_head.forward_loop2(sub_pre, q1, sub_p1, f_rot.cos(), f_rot.sin())

            # Combine Loop-1 coarse log-prior + Loop-2 fine residual log-prob on the 14x14 grid so at step 0
            # (when Loop-2 fine_scoring_head is fresh), predictions start smoothly near Loop-1's 38.14% quality!
            coarse_parent_sub = coarse_logits[sel_parents].unsqueeze(1)  # [M, 1]
            combined_sub = fine_sub_logits.view(-1, merge * merge) + 0.5 * coarse_parent_sub.to(fine_sub_logits.dtype)

            canvas_blocks = fine_sub_logits.new_full((mh * mw, merge * merge), -1e4)
            canvas_blocks[sel_parents] = combined_sub
            fine_row_major = canvas_blocks.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)
            full_fine_scores.append(fine_row_major)

            if coarse_targets is not None and fine_targets is not None:
                c_dist = gt_c.float() / gt_c.float().sum().clamp_min(1e-8)
                loss_c = F.kl_div(coarse_logits.log_softmax(-1), c_dist, reduction="sum")

                gt_f_blocks = (
                    fine_targets[a_idx]
                    .view(mh, merge, mw, merge)
                    .transpose(1, 2)
                    .reshape(mh * mw, merge * merge)[sel_parents]
                    .flatten()
                    .float()
                )
                f_dist = gt_f_blocks / gt_f_blocks.sum().clamp_min(1e-8)
                loss_f = F.kl_div(combined_sub.flatten().float().log_softmax(-1), f_dist, reduction="sum")
                action_losses.append(loss_c + loss_f)

        scores_out = torch.stack(full_fine_scores)
        total_loss = torch.stack(action_losses).mean() if action_losses else None
        return scores_out, total_loss
