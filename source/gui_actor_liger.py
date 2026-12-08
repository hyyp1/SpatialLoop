"""Opt-in Liger kernels without replacing GUI-Actor's forward or checkpoint layout."""
from importlib.metadata import version
from types import MethodType

import torch


def _rms_forward(module, hidden):
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    # HF multiplies the normalized input (cast back to its original dtype) by
    # the original weight. FP32 master weights can promote BF16 q/k to FP32.
    # Liger's ordinary affine kernel always returns the input dtype, so retain
    # that promotion with a separate multiplication when the dtypes differ.
    weight = module.weight if hidden.dtype == module.weight.dtype else None
    normalized = LigerRMSNormFunction.apply(
        hidden, weight, module.variance_epsilon, 0.0, 'llama', False, None)
    return normalized if weight is not None else module.weight * normalized


def enable_gui_actor_liger(model, mode):
    assert mode in {'swiglu', 'rms_swiglu', 'backbone', 'backbone_fused_ce'}
    assert torch.cuda.is_available()
    assert not getattr(model, '_gui_actor_liger_enabled', False)
    assert version('liger-kernel') == '0.7.0'
    assert version('transformers') == '5.3.0'
    from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen
    from liger_kernel.transformers.rope import liger_rotary_pos_emb, liger_rotary_pos_emb_vision
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

    original_forward = model.forward.__func__
    state_keys = tuple(model.state_dict())
    parameter_ids = tuple(id(parameter) for parameter in model.parameters())
    norms, mlps = 0, 0
    for module in model.model.language_model.modules():
        if isinstance(module, qwen.Qwen3VLTextRMSNorm) and mode != 'swiglu':
            module.forward = MethodType(_rms_forward, module)
            norms += 1
        elif isinstance(module, qwen.Qwen3VLTextMLP):
            assert module.config.hidden_act in {'silu', 'swish'}
            module.forward = MethodType(LigerSwiGLUMLP.forward, module)
            mlps += 1
    assert mlps > 0 and (norms > 0 or mode == 'swiglu')
    rope = mode in {'backbone', 'backbone_fused_ce'}
    if rope:
        qwen.apply_rotary_pos_emb = liger_rotary_pos_emb
        qwen.apply_rotary_pos_emb_vision = liger_rotary_pos_emb_vision
    if mode == 'backbone_fused_ce':
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        model._gui_actor_liger_ce = LigerFusedLinearCrossEntropyLoss(reduction='mean', accum_dtype=torch.float32)
    assert model.forward.__func__ is original_forward
    assert tuple(model.state_dict()) == state_keys
    assert tuple(id(parameter) for parameter in model.parameters()) == parameter_ids
    model._gui_actor_liger_enabled = True
    return dict(mode=mode, liger_kernel=version('liger-kernel'), transformers=version('transformers'),
                rms_norm_modules=norms, swiglu_modules=mlps, text_rope=rope, vision_rope=rope,
                fused_supervised_token_ce=mode == 'backbone_fused_ce', rms_backward_in_place=False,
                rms_dtype_promotion_preserved=True, custom_pointer_forward_preserved=True,
                checkpoint_parameter_layout_preserved=True)
