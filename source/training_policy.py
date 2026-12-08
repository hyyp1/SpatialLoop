import hashlib
import torch


def configure_stage(model, stage):
    if stage == 'warmup':
        model.requires_grad_(False)
        model.multi_patch_pointer_head.requires_grad_(True)
        embedding = model.get_input_embeddings().weight
        embedding.requires_grad_(True)
        mask = torch.zeros(embedding.shape[0], device=embedding.device, dtype=torch.bool)
        mask[model.config.new_token_ids] = True
        embedding.register_hook(lambda grad: grad.mul_(mask.to(device=grad.device)[:, None]))
        model.config.lm_loss_weight = 0.
    else:
        assert stage == 'full'
        model.requires_grad_(True)
        model.config.lm_loss_weight = 1.
    model.config.pointer_loss_weight = 1.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    return [p for p in model.parameters() if p.requires_grad]


def frozen_sha256(model):
    digest = hashlib.sha256()
    new_ids = set(model.config.new_token_ids)
    for name, parameter in model.named_parameters():
        if name == 'model.language_model.embed_tokens.weight':
            old = torch.ones(parameter.shape[0], device=parameter.device, dtype=torch.bool)
            old[list(new_ids)] = False
            value = parameter.detach()[old].cpu().contiguous()
        elif not parameter.requires_grad:
            value = parameter.detach().cpu().contiguous()
        else:
            continue
        digest.update(name.encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
