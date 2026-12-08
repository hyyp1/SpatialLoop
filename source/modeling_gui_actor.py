"""GUI-Actor action head adapted to Qwen3-VL / transformers 5.3.0.

Derived from Microsoft GUI-Actor (MIT), commit recorded in
third_party/gui_actor_reference/COMMIT. Copyright (c) 2025 Microsoft.
See third_party/gui_actor_reference/LICENSE. One screenshot and actor per sample.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast

ACTION_TOKENS = ('<action_query>',)
ACTION_TOKEN = ACTION_TOKENS[0]
ACTION_SEQUENCE = (ACTION_TOKENS[0],) * 3
ACTION = 'pyautogui.click(<|pointer_start|>' + ''.join(ACTION_SEQUENCE) + '<|pointer_end|>)'


class GUIActorHead(nn.Module):
    """Official visual-only attention, two MLPs, and scaled dot-product KL head."""
    def __init__(self, d_model, num_attention_heads=8, dropout_rate=0.0):
        super().__init__()
        self.d_model = d_model
        self.projection_enc = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.projection_dec = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.self_attention = nn.MultiheadAttention(d_model, num_attention_heads, dropout=dropout_rate, batch_first=True)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, visual_features, actor_hidden, labels=None):
        enc = visual_features.unsqueeze(0)
        attended, _ = self.self_attention(enc, enc, enc, need_weights=False)
        features = self.layer_norm(enc + self.dropout(attended)).squeeze(0)
        keys = self.projection_enc(features)
        queries = self.projection_dec(actor_hidden)
        # FP32 scoring/loss is the only numerical change to the official head.
        with torch.autocast(device_type=keys.device.type, enabled=False):
            logits = queries.float() @ keys.float().T / self.d_model**0.5
            loss = None
            if labels is not None:
                assert labels.shape == logits.shape
                assert ((labels == 0) | (labels == 1)).all()
                assert (labels.sum(-1) > 0).all()
                target = labels.float() / (labels.float().sum(-1, keepdim=True) + 1e-8)
                loss = F.kl_div(logits.log_softmax(-1), target, reduction='batchmean')
        return logits, loss


@dataclass
class GUIActorOutput(Qwen3VLCausalLMOutputWithPast):
    lm_loss: torch.Tensor | None = None
    pointer_loss: torch.Tensor | None = None
    pointer_logits: list[torch.Tensor] | None = None
    patch_counts: torch.Tensor | None = None


class Qwen3VLGUIActor(Qwen3VLForConditionalGeneration):
    """Retains LM generation; explicit compute_pointer=True uses a full screenshot.

    Grounding uses post-merger visual INPUT embeddings, not LLM image hidden
    states, and does not consume DeepStack's intermediate feature branches.
    Those branches remain active in the ordinary Qwen3-VL backbone.
    """
    def __init__(self, config):
        super().__init__(config)
        config.actor_num_heads = getattr(config, 'actor_num_heads', 8)
        config.actor_dropout = getattr(config, 'actor_dropout', 0.0)
        config.pointer_loss_weight = getattr(config, 'pointer_loss_weight', 1.0)
        config.lm_loss_weight = getattr(config, 'lm_loss_weight', 1.0)
        self.multi_patch_pointer_head = GUIActorHead(config.text_config.hidden_size, config.actor_num_heads, config.actor_dropout)
        self.post_init()
        self._actor_visual_features = []
        self._actor_pre_merger_features = []
        self._actor_hook = self.model.visual.merger.register_forward_hook(self._capture_merged)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.MultiheadAttention):
            # HF must initialize missing MHA packed parameters on pretrained load.
            module._reset_parameters()

    def _capture_merged(self, module, args, output):
        # args[0] is the exact 14x14 pre-merger tensor [4*N, 1024] in (mh, mw, 2, 2) order;
        # output is the 28x28 post-merger tensor [N, 2048]!
        if not self._actor_visual_features:
            self._actor_pre_merger_features.append(args[0])
            self._actor_visual_features.append(output)

    def _pointer_counts(self, image_grid_thw):
        return image_grid_thw.prod(-1) // self.config.vision_config.spatial_merge_size**2

    def _score_pointer(self, patches, actor, targets, grid):
        return self.multi_patch_pointer_head(patches, actor, targets)

    @classmethod
    def from_qwen_pretrained(cls, path, processor, **kwargs):
        model = cls.from_pretrained(path, **kwargs)
        tokenizer = processor.tokenizer
        special_tokens = ['<|recipient|>', '<|fim_suffix|>', '<|pointer_start|>', '<|pointer_end|>', '<action_query>']
        original_vocab = tokenizer.get_vocab()
        new_tokens = [token for token in special_tokens if token not in original_vocab]
        with torch.no_grad():
            initial_input = model.get_input_embeddings().weight[:len(tokenizer)].mean(0).clone()
            initial_output = model.get_output_embeddings().weight[:len(tokenizer)].mean(0).clone()
        old_table = model.get_input_embeddings().num_embeddings
        tokenizer.add_special_tokens({'extra_special_tokens': special_tokens}, replace_extra_special_tokens=False)
        model.resize_token_embeddings(max(old_table, len(tokenizer)), mean_resizing=False)
        ids = [tokenizer.convert_tokens_to_ids(token) for token in special_tokens]
        assert len(set(ids)) == len(ids)
        with torch.no_grad():
            for token in new_tokens:
                token_id = tokenizer.convert_tokens_to_ids(token)
                model.get_input_embeddings().weight[token_id].copy_(initial_input)
                model.get_output_embeddings().weight[token_id].copy_(initial_output)
        query_id = tokenizer.convert_tokens_to_ids('<action_query>')
        assert tokenizer.encode('<action_query>', add_special_tokens=False) == [query_id]
        model.config.action_token_ids = [query_id]
        model.config.action_tokens = ['<action_query>']
        model.config.latent_token_sequence = ['<action_query>'] * 3
        model.config.latent_token_ids = [query_id] * 3
        model.config.action_token_id = query_id
        model.config.action_token = '<action_query>'
        model.config.pointer_start_token_id = tokenizer.convert_tokens_to_ids('<|pointer_start|>')
        model.config.pointer_end_token_id = tokenizer.convert_tokens_to_ids('<|pointer_end|>')
        model.config.new_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in new_tokens]
        model.config.action_token_initialization = 'mean original tokenizer vocabulary embedding; only added rows train during warmup'
        model.config.actor_implementation = 'joint_query_v1_postmerge_query3_concat_mean_logits'
        return model

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None,
                image_grid_thw=None, mm_token_type_ids=None, labels=None,
                multi_patch_labels=None, fine_multi_patch_labels=None, compute_pointer=False, loss_only=False,
                logits_to_keep=0, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, pixel_values_videos=None,
                video_grid_thw=None, **kwargs):
        self._actor_visual_features.clear()
        self._actor_pre_merger_features.clear()
        if not compute_pointer and multi_patch_labels is None:
            result = super().forward(input_ids=input_ids, attention_mask=attention_mask,
                pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids, labels=labels,
                logits_to_keep=logits_to_keep, position_ids=position_ids,
                past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                cache_position=cache_position, pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw, **kwargs)
            self._actor_visual_features.clear()
            self._actor_pre_merger_features.clear()
            return result

        assert input_ids is not None and pixel_values is not None
        assert pixel_values_videos is None and inputs_embeds is None and past_key_values is None
        assert image_grid_thw.shape[0] == input_ids.shape[0]
        assert (image_grid_thw[:, 0] == 1).all()
        actor_mask = input_ids == self.config.action_token_id
        latent_tokens = getattr(self.config, 'latent_tokens', 3)
        positions = []
        for mask in actor_mask:
            selected = mask.nonzero(as_tuple=False).flatten()
            assert len(selected) > 0 and len(selected) % latent_tokens == 0
            grouped = selected.reshape(-1, latent_tokens)
            assert ((grouped[:, 1:] - grouped[:, :-1]) == 1).all()
            positions.append(selected)
        if attention_mask is not None:
            assert (attention_mask[actor_mask] == 1).all()
        kwargs.pop('return_dict', None)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
            pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids, position_ids=position_ids,
            cache_position=cache_position, return_dict=True, **kwargs)
        assert len(self._actor_visual_features) == 1
        visual = self._actor_visual_features.pop()
        pre_visual = self._actor_pre_merger_features.pop()
        merged_counts = image_grid_thw.prod(-1) // self.config.vision_config.spatial_merge_size**2
        assert torch.equal((input_ids == self.config.image_token_id).sum(-1), merged_counts)
        counts = self._pointer_counts(image_grid_thw)
        assert len(visual) == int(counts.sum())
        pre_counts = (counts * (self.config.vision_config.spatial_merge_size**2)).tolist()
        assert len(pre_visual) == sum(pre_counts)
        hidden = outputs.last_hidden_state
        pointer_logits, losses = [], []
        for i, (patches, pre_patches) in enumerate(zip(visual.split(counts.tolist()), pre_visual.split(pre_counts))):
            actors = hidden[i, positions[i]]
            n_actions = len(positions[i]) // latent_tokens
            targets = None if multi_patch_labels is None else multi_patch_labels[i].reshape(n_actions, -1)
            fine_targets = None if fine_multi_patch_labels is None else fine_multi_patch_labels[i].reshape(n_actions, -1)
            scores, loss = self._score_pointer(patches, pre_patches, actors, targets, fine_targets, image_grid_thw[i:i+1])
            pointer_logits.append(scores.squeeze(0) if n_actions == 1 else scores)
            if loss is not None:
                losses.append(loss)
        pointer_loss = torch.stack(losses).mean() if losses else None
        lm_loss = None
        if labels is not None and self.config.lm_loss_weight > 0:
            assert labels.shape == input_ids.shape
            shifted = labels[:, 1:]
            valid = shifted != -100
            assert valid.any()
            # Same masked next-token CE, without allocating prompt vocabulary logits.
            supervised = hidden[:, :-1][valid]
            liger_ce = getattr(self, '_gui_actor_liger_ce', None)
            if liger_ce is not None and self.training and torch.is_grad_enabled():
                lm_loss = liger_ce(self.lm_head.weight, supervised, shifted[valid], self.lm_head.bias)
            else:
                lm_loss = F.cross_entropy(self.lm_head(supervised).float(), shifted[valid])
        total = None
        if pointer_loss is not None:
            total = self.config.pointer_loss_weight * pointer_loss
        if lm_loss is not None:
            total = self.config.lm_loss_weight * lm_loss if total is None else total + self.config.lm_loss_weight * lm_loss
        logits = None
        if not loss_only:
            indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden[:, indices])
        return GUIActorOutput(loss=total, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions, rope_deltas=outputs.rope_deltas,
            lm_loss=lm_loss, pointer_loss=pointer_loss, pointer_logits=pointer_logits, patch_counts=counts)
