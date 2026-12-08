"""Trainable Qwen3-VL patch grounding; targets transformers==5.3.0.

One screenshot per sample. Native merge-block patch order is used throughout.
No generation head or language-modeling loss is allocated.
"""

import copy
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock, apply_rotary_pos_emb_vision


GROUND_TOKEN = "<GROUND>"


class QueryPatchBlock(nn.Module):
    """Joint attention: rotate only the patch-to-patch score submatrix."""
    def __init__(self, visual_block):
        super().__init__()
        self.block = copy.deepcopy(visual_block)

    def attention_scores(self, hidden, cos, sin):
        attention = self.block.attn
        q, k, v = attention.qkv(hidden).reshape(len(hidden), 3, attention.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        qp, kp = apply_rotary_pos_emb_vision(q[1:], k[1:], cos, sin)
        # Scores are FP32 even under BF16 autocast. Query gets no artificial position.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            q, k, qp, kp = q.float().transpose(0, 1), k.float().transpose(0, 1), qp.float().transpose(0, 1), kp.float().transpose(0, 1)
            query_row = q[:, :1] @ k.transpose(-1, -2)
            patch_query = q[:, 1:] @ k[:, :1].transpose(-1, -2)
            patch_patch = qp @ kp.transpose(-1, -2)
            scores = torch.cat((query_row, torch.cat((patch_query, patch_patch), dim=-1)), dim=-2) * attention.scaling
        return scores, v.transpose(0, 1)

    def forward(self, hidden, cos, sin):
        scores, values = self.attention_scores(self.block.norm1(hidden), cos, sin)
        probabilities = scores.softmax(-1).to(values.dtype)
        attended = (probabilities @ values).transpose(0, 1).reshape_as(hidden)
        hidden = hidden + self.block.attn.proj(attended)
        return hidden + self.block.mlp(self.block.norm2(hidden))


class GroundingBackbone(Qwen3VLModel):
    """Expose pre-merger output from the same forward used by the language model.

    The transient reference retains autograd and is consumed by the wrapper.
    This implementation is for ordinary sequential forward/backward execution,
    not concurrent forwards on one model instance or torch.compile.
    """

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        output = super().get_image_features(pixel_values, image_grid_thw, **kwargs)
        self.grounding_features = output.last_hidden_state
        return output


class Qwen3VLPatchGroundingModel(nn.Module):
    def __init__(self, backbone, ground_token_id, decoder_init="pretrained", decoder_type="joint_query_v1"):
        super().__init__()
        self.backbone = backbone
        self.ground_token_id = ground_token_id
        self.decoder_init = decoder_init
        self.decoder_type = decoder_type
        vision = backbone.config.vision_config
        language = backbone.config.text_config
        self.condition_proj = nn.Linear(language.hidden_size, vision.hidden_size, bias=False)
        if decoder_type == 'joint_query_v1':
            assert len(backbone.visual.blocks) >= 2
            blocks = list(backbone.visual.blocks[-2:]) if decoder_init == 'pretrained' else [Qwen3VLVisionBlock(copy.deepcopy(vision)) for _ in range(2)]
            if decoder_init != 'pretrained':
                for block in blocks:
                    block.apply(backbone._init_weights)
            self.decoder = nn.ModuleList([QueryPatchBlock(block) for block in blocks])
            self.scoring_head = nn.LayerNorm(vision.hidden_size, eps=1e-6)
        else:
            assert decoder_type == 'broadcast_add_v1'
            if decoder_init == "pretrained":
                self.decoder = copy.deepcopy(backbone.visual.blocks[-1])
            else:
                self.decoder = Qwen3VLVisionBlock(copy.deepcopy(vision))
                self.decoder.apply(backbone._init_weights)
            self.scoring_head = nn.Linear(vision.hidden_size, 1)
        self.condition_proj.apply(backbone._init_weights)
        self.scoring_head.apply(backbone._init_weights)
        self.condition_proj.to(dtype=backbone.dtype, device=backbone.device)
        self.decoder.to(dtype=backbone.dtype, device=backbone.device)
        self.scoring_head.to(dtype=backbone.dtype, device=backbone.device)

    @classmethod
    def from_qwen_pretrained(cls, model_path, processor, decoder_init="pretrained", **kwargs):
        backbone = GroundingBackbone.from_pretrained(model_path, **kwargs)
        tokenizer = processor.tokenizer
        added = tokenizer.add_special_tokens(
            {"extra_special_tokens": [GROUND_TOKEN]},
            replace_extra_special_tokens=False,
        )
        token_id = tokenizer.convert_tokens_to_ids(GROUND_TOKEN)
        # Some checkpoints pad their embedding table beyond tokenizer length.
        # Never shrink that table, and initialize the new token even if it fits.
        if added:
            with torch.no_grad():
                mean_embedding = backbone.get_input_embeddings().weight.mean(0).clone()
            old_size = backbone.get_input_embeddings().num_embeddings
            backbone.resize_token_embeddings(max(old_size, len(tokenizer)), mean_resizing=False)
            with torch.no_grad():
                backbone.get_input_embeddings().weight[token_id].copy_(mean_embedding)
        backbone.config.text_config.use_cache = False
        return cls(backbone, token_id, decoder_init)

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw,
                mm_token_type_ids=None, labels=None):
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
            return_dict=True,
        )
        patches = self.backbone.grounding_features
        del self.backbone.grounding_features
        # Collator guarantees exactly one GROUND token per sample.
        ground_positions = (input_ids == self.ground_token_id).long().argmax(-1)
        batch_indices = torch.arange(input_ids.shape[0], device=input_ids.device)
        query = output.last_hidden_state[batch_indices, ground_positions]
        counts = image_grid_thw.prod(-1)
        queries = self.condition_proj(query)

        rotary = self.backbone.visual.rot_pos_emb(image_grid_thw)
        rotary = torch.cat((rotary, rotary), dim=-1)
        if self.decoder_type == 'joint_query_v1':
            chunks = []
            for q, patch, angle in zip(queries, patches.split(counts.tolist()), rotary.split(counts.tolist())):
                hidden = torch.cat((q.unsqueeze(0), patch), dim=0)
                for block in self.decoder:
                    hidden = block(hidden, angle.cos(), angle.sin())
                hidden = self.scoring_head(hidden)
                with torch.autocast(device_type=hidden.device.type, enabled=False):
                    chunks.append((hidden[1:].float() @ hidden[0].float()) / hidden.shape[-1]**0.5)
        else:
            cu_seqlens = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
            decoded = self.decoder(patches + queries.repeat_interleave(counts, dim=0), cu_seqlens=cu_seqlens,
                                   position_embeddings=(rotary.cos(), rotary.sin()))
            chunks = self.scoring_head(decoded).squeeze(-1).float().split(counts.tolist())
        # Never normalize over another image or over padded patches.
        logits = nn.utils.rnn.pad_sequence(chunks, batch_first=True, padding_value=-torch.inf)
        result = {"logits": logits, "patch_counts": counts}
        if labels is not None:
            result["loss"] = F.cross_entropy(logits, labels)
        return result

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(directory / "backbone")
        head = {
            name: value.detach().cpu().contiguous()
            for name, value in self.state_dict().items()
            if not name.startswith("backbone.")
        }
        save_file(head, str(directory / "grounding_head.safetensors"))
        config = {
            "ground_token_id": self.ground_token_id,
            "decoder_init": self.decoder_init,
            "decoder_type": self.decoder_type,
            "transformers_version": "5.3.0",
            "patch_order": "merge_block",
        }
        (directory / "grounding_config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )

    @classmethod
    def from_pretrained(cls, directory, **kwargs):
        directory = Path(directory)
        config = json.loads((directory / "grounding_config.json").read_text())
        backbone = GroundingBackbone.from_pretrained(directory / "backbone", **kwargs)
        model = cls(backbone, config["ground_token_id"], config["decoder_init"], config.get('decoder_type', 'broadcast_add_v1'))
        state = load_file(str(directory / "grounding_head.safetensors"))
        for name in ("condition_proj", "decoder", "scoring_head"):
            prefix = name + "."
            getattr(model, name).load_state_dict(
                {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            )
        return model
