"""Qwen3-VL GUI-Actor adaptation on the existing split; does not auto-launch.

Defaults align data/pixel budget/LR with our experiment, not the paper recipe.
Use --stage head for optional backbone-frozen head warmup, then --checkpoint.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed
from torch.utils.data import DataLoader, Subset
from transformers import AutoConfig, AutoProcessor
from grounding_data import GroundingDataset
from archive_data import ArchiveGroundingDataset
from modeling_gui_actor import Qwen3VLGUIActor
from gui_actor_data import GUIActorCollator
from gui_actor_decode import prediction_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='/models/Qwen3-VL-2B-Instruct')
    p.add_argument('--checkpoint', help='GUI-Actor weights for a new stage; not optimizer resume')
    p.add_argument('--resume-in-place', action='store_true')
    p.add_argument('--resume-weights')
    p.add_argument('--completed-steps', type=int, default=0)
    p.add_argument('--previous-best', type=float, default=-1.)
    p.add_argument('--stage', choices=['head', 'full'], default='full')
    p.add_argument('--actor-dropout', type=float, default=0.0)
    p.add_argument('--liger', choices=['none', 'swiglu', 'rms_swiglu', 'backbone', 'backbone_fused_ce'], default='none')
    p.add_argument('--train', default='data/full_grounding_v1/train.jsonl')
    p.add_argument('--val', default='data/full_grounding_v1/val_monitor.jsonl')
    p.add_argument('--final-val', default='data/full_grounding_v1/val.jsonl')
    p.add_argument('--output', required=True)
    p.add_argument('--experiment-name', help='Short SwanLab display name; defaults to output directory name')
    p.add_argument('--max-pixels', type=int, default=5720064)
    p.add_argument('--min-pixels', type=int, default=1024)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--warmup-steps', type=int, default=500)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--train-limit', type=int, default=0)
    p.add_argument('--val-limit', type=int, default=0)
    p.add_argument('--swanlab-mode', choices=['cloud', 'offline', 'disabled'], default='cloud')
    p.add_argument('--smoke-check', action='store_true', help='Bounded check with stdout only; no logs, checkpoints or output directory')
    p.add_argument('--screenspot-pro-root', help='Verified ScreenSpot-Pro directory; enables periodic click evaluation')
    p.add_argument('--screenspot-pro-every', type=int, default=500)
    p.add_argument('--screenspot-pro-protocol', choices=['native_capped'], default='native_capped')
    args = p.parse_args()
    assert args.epochs > 0 and args.grad_accum > 0 and args.warmup_steps > 0 and args.batch_size > 0
    assert args.eval_every > 0 and args.save_every > 0 and args.learning_rate > 0
    assert 0 <= args.actor_dropout < 1
    assert 0 < args.min_pixels <= args.max_pixels
    assert args.screenspot_pro_every > 0
    assert args.max_pixels == 5720064 and args.min_pixels == 1024
    if args.screenspot_pro_root:
        assert not args.smoke_check
        assert (Path(args.screenspot_pro_root)/'READY').is_file()
    if args.smoke_check:
        assert args.max_steps > 0 and args.swanlab_mode == 'disabled'
    torch.set_num_threads(4)
    for key in ['http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']:
        os.environ.pop(key, None)
    a = Accelerator(mixed_precision='bf16', gradient_accumulation_steps=args.grad_accum,
                    kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(hours=2))])
    set_seed(42)
    out = Path(args.output)
    tracker = None
    config = dict(vars(args), world_size=a.num_processes, batch_per_gpu=args.batch_size,
        effective_batch=a.num_processes * args.grad_accum * args.batch_size,
        image_policy='native_capped; no target-area upscaling; max_pixels=5720064; processor patch-grid alignment only',
        protocol='single <action> query; Qwen3 native chat template; CE on action and assistant termination',
        feature='post-merger visual input embeddings', inference='official connected regions; no verifier',
        upstream_commit=Path('third_party/gui_actor_reference/COMMIT').read_text().strip(),
        dataset_sha256={})
    for key in ['train', 'val', 'final_val']:
        with Path(getattr(args, key)).open('rb') as handle:
            config['dataset_sha256'][key] = hashlib.file_digest(handle, 'sha256').hexdigest()
    if a.is_main_process and not args.smoke_check:
        out.mkdir(parents=True, exist_ok=args.resume_in_place)
        if args.swanlab_mode != 'disabled':
            import swanlab
            tracker = swanlab.init(project='GUI-Grounding', experiment_name=args.experiment_name or out.name,
                config=config, logdir=str(out/'swanlog'), mode=args.swanlab_mode)
            (out/'swanlab_run.json').write_text(json.dumps(dict(id=tracker.id)))
    a.wait_for_everyone()
    processor = AutoProcessor.from_pretrained(args.checkpoint or args.model)
    processor.image_processor.size = {'shortest_edge': args.min_pixels, 'longest_edge': args.max_pixels}
    model_config = AutoConfig.from_pretrained(args.checkpoint or args.model)
    model_config.actor_dropout = args.actor_dropout
    model = Qwen3VLGUIActor.from_qwen_pretrained(args.checkpoint or args.model, processor,
        config=model_config, dtype=torch.float32, attn_implementation='sdpa')
    if args.resume_weights:
        from safetensors.torch import load_model
        rng_before = torch.get_rng_state().clone()
        load_model(model, str(Path(args.resume_weights)/'model.safetensors'), strict=True)
        assert torch.equal(rng_before, torch.get_rng_state())
        config.update(resumed_from=args.resume_weights, optimizer_reinitialized=True, completed_steps=args.completed_steps)
    config.update(action_token=model.config.action_token, action_token_id=model.config.action_token_id,
                  action_token_initialization=model.config.action_token_initialization)
    assert model.multi_patch_pointer_head.self_attention.dropout == args.actor_dropout
    assert model.multi_patch_pointer_head.dropout.p == args.actor_dropout
    if args.stage == 'head':
        model.requires_grad_(False)
        model.multi_patch_pointer_head.requires_grad_(True)
        model.config.lm_loss_weight = 0.
    else:
        model.requires_grad_(True)
        model.config.lm_loss_weight = 1.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.pointer_loss_weight = 1.
    if args.liger != 'none':
        from gui_actor_liger import enable_gui_actor_liger
        config['liger_kernels'] = enable_gui_actor_liger(model, args.liger)
    if a.is_main_process:
        config.update(total_parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            pointer_head_parameters=sum(p.numel() for p in model.multi_patch_pointer_head.parameters()))
        if not args.smoke_check:
            (out/'run_config.json').write_text(json.dumps(config, indent=2))
    def dataset(path):
        return ArchiveGroundingDataset(path) if Path(path).suffix == '.sqlite' else GroundingDataset(path)
    train_ds, val_ds = dataset(args.train), dataset(args.val)
    if args.train_limit:
        train_ds = Subset(train_ds, range(min(args.train_limit, len(train_ds))))
    if args.val_limit:
        generator = torch.Generator().manual_seed(42)
        val_ds = Subset(val_ds, torch.randperm(len(val_ds), generator=generator)[:args.val_limit].tolist())
    collator = GUIActorCollator(processor)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collator)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate / args.warmup_steps, weight_decay=.01, foreach=False)
    model, optimizer, train_loader, val_loader = a.prepare(model, optimizer, train_loader, val_loader)

    def log(values, step):
        if a.is_main_process:
            record = dict(step=step, **values)
            print(json.dumps(record), flush=True)
            if not args.smoke_check:
                with (out/'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(record) + '\n')
            if tracker:
                tracker.log(values, step=step)

    def train_mode():
        model.train()
        if args.stage == 'head':
            a.unwrap_model(model).model.eval()

    @torch.no_grad()
    def evaluate(loader, step, prefix='val'):
        model.eval()
        totals = torch.zeros(7, device=a.device)
        for item in loader:
            with a.autocast():
                r = model(**item['batch'], loss_only=True, use_cache=False)
            metrics = prediction_metrics(r.pointer_logits, item['batch']['image_grid_thw'],
                item['boxes'], item['batch']['multi_patch_labels'], processor.image_processor.merge_size)
            values = torch.stack([r.loss, r.pointer_loss, r.lm_loss if r.lm_loss is not None else r.loss.new_zeros(()),
                metrics['point_in_bbox'][0], metrics['top1_patch_center_in_bbox'][0],
                metrics['top1_positive_patch'][0], r.loss.new_ones(())]).unsqueeze(0)
            totals += a.gather_for_metrics(values).sum(0)
        assert int(totals[-1]) == len(loader.dataset)
        keys = ['loss', 'pointer_kl', 'lm_ce', 'point_in_bbox', 'top1_patch_center_in_bbox', 'top1_positive_patch']
        values = {prefix+'/'+k: v for k, v in zip(keys, (totals[:-1] / totals[-1]).tolist())}
        if args.stage == 'head':
            values.pop(prefix+'/lm_ce')
        values[prefix+'/examples'] = int(totals[-1])
        log(values, step)
        train_mode()
        return values

    def save(name):
        if args.smoke_check:
            return
        a.wait_for_everyone()

        if a.is_main_process:
            saved_model = a.unwrap_model(model)
            saved_model.save_pretrained(out/name)
            processor.save_pretrained(out/name)
            (out/name/'checkpoint_metadata.json').write_text(json.dumps(dict(
                training_step=step, initialization=args.checkpoint or args.model,
                optimizer_state_saved=False, dataset_sha256=config['dataset_sha256'],
                action_token=saved_model.config.action_token, action_token_id=saved_model.config.action_token_id,
                liger_kernels=config.get('liger_kernels', {'mode': 'none'})), indent=2))
        a.wait_for_everyone()
        if name == 'last':
            a.save_state(str(out/'training_state'), safe_serialization=True)
            if a.is_main_process:
                (out/'training_state'/'resume_metadata.json').write_text(json.dumps(dict(training_step=step, epoch=epoch, consumed_microbatches=step * args.grad_accum, best=best, optimizer_state_saved=True), indent=2))
            a.wait_for_everyone()

    def evaluate_clicks(step):
        from periodic_screenspot_pro import evaluate_screenspot_pro
        started = time.monotonic()
        if a.is_main_process:
            print(f'SCREENSPOT_PRO_STARTED step={step}', flush=True)
        values = evaluate_screenspot_pro(a, model, processor, args.screenspot_pro_root,
            out/'screenspot_pro'/f'step_{step:06d}', out/'last', step,
            protocol=args.screenspot_pro_protocol)
        if a.is_main_process:
            values['screenspot_pro/duration_seconds'] = time.monotonic() - started
        log(values, step)
        if a.is_main_process and tracker:
            (out/'screenspot_pro'/f'step_{step:06d}'/'swanlab_log.json').write_text(
                json.dumps(dict(run_id=tracker.id, step=step, values=values), indent=2))
        a.wait_for_everyone()
        train_mode()
        if a.is_main_process:
            print(f'SCREENSPOT_PRO_FINISHED_TRAINING_RESUMED step={step}', flush=True)

    step, best = args.completed_steps, args.previous_best
    running = torch.zeros(4, device=a.device)
    train_mode()
    if args.resume_in_place and args.screenspot_pro_root and not (out/'screenspot_pro'/f'step_{step:06d}'/'COMPLETE').exists():
        evaluate_clicks(step)
    for epoch in range(args.epochs):
        epoch_loader = a.skip_first_batches(train_loader, args.completed_steps * args.grad_accum) if epoch == 0 and args.completed_steps else train_loader
        if a.is_main_process:
            print(f'RESUME_READY completed_steps={step} remaining_microbatches={len(epoch_loader)} optimizer_reinitialized={bool(args.resume_weights)}', flush=True)
        for item in epoch_loader:
            with a.accumulate(model):
                with a.autocast():
                    r = model(**item['batch'], loss_only=True, use_cache=False)
                assert torch.isfinite(r.loss)
                running += torch.stack([r.loss.detach(), r.pointer_loss.detach(),
                    r.lm_loss.detach() if r.lm_loss is not None else r.loss.new_zeros(()), r.loss.new_ones(())])
                a.backward(r.loss)
                if a.sync_gradients:
                    norm = a.clip_grad_norm_(model.parameters(), 1.)
                    assert torch.isfinite(norm)
                lr = args.learning_rate * min(1., (step + 1) / args.warmup_steps)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                optimizer.step()
                optimizer.zero_grad()
            if a.sync_gradients:
                step += 1
                sums = a.reduce(running, reduction='sum')
                values = {'train/loss': (sums[0]/sums[3]).item(), 'train/pointer_kl': (sums[1]/sums[3]).item(),
                    'train/learning_rate': lr, 'train/grad_norm': norm.item()}
                if args.stage == 'full':
                    values['train/lm_ce'] = (sums[2]/sums[3]).item()
                log(values, step)
                running.zero_()
                if step % args.eval_every == 0:
                    values = evaluate(val_loader, step)
                    if values['val/point_in_bbox'] > best:
                        best = values['val/point_in_bbox']
                        save('best')
                if step % args.save_every == 0:
                    save('last')
                if args.screenspot_pro_root and step % args.screenspot_pro_every == 0:
                    if step % args.save_every != 0:
                        save('last')
                    evaluate_clicks(step)
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break
    values = evaluate(val_loader, step)
    if values['val/point_in_bbox'] > best:
        save('best')
    save('last')
    if args.screenspot_pro_root and step % args.screenspot_pro_every != 0:
        evaluate_clicks(step)
    # A deliberately limited trial does not silently start a full final evaluation.
    if not args.max_steps and not args.train_limit and not args.val_limit:
        final_loader = a.prepare(DataLoader(dataset(args.final_val), batch_size=1, shuffle=False, collate_fn=collator))
        final = evaluate(final_loader, step, 'final_val')
        if a.is_main_process:
            (out/'final_validation.json').write_text(json.dumps(final, indent=2))
    if a.is_main_process:
        if tracker:
            tracker.finish()
        if args.smoke_check:
            print(f'SMOKE_CHECK_PASSED: {step} optimizer updates; no artifacts saved.', flush=True)
        else:
            (out/'COMPLETE').write_text(f'Finished at optimizer step {step}.\n')
    a.wait_for_everyone()
    a.end_training()


if __name__ == '__main__':
    main()
