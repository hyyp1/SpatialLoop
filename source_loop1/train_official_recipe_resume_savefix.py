import argparse
import gc
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from transformers import AutoProcessor, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import LengthGroupedSampler
from modeling_joint_query import Qwen3VLJointQuery
from official_conversation_data import OfficialConversations, OfficialConversationCollator
from training_policy import configure_stage, frozen_sha256
from resume_runtime import restore_rng, restore_optimizer_scheduler, check_sampler_order, metrics_from_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['warmup', 'full'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cloud-id', required=True)
    parser.add_argument('--smoke-updates', type=int, default=0)
    parser.add_argument('--capacity', action='store_true')
    parser.add_argument('--resume-state')
    args = parser.parse_args()
    a = Accelerator(mixed_precision='bf16', dataloader_config=DataLoaderConfiguration(even_batches=True))
    assert a.num_processes == 16
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(42)
    out = Path(args.output)
    resume_step = 0
    reconstruction = None
    if args.resume_state:
        assert args.stage == 'warmup' and not args.capacity and not args.smoke_updates
        resume_path = Path(args.resume_state)
        metadata = json.loads((resume_path / 'resume_metadata.json').read_text())
        assert metadata['training_step'] == 32000 and metadata['stage'] == args.stage and metadata['optimizer_state_saved']
        resume_step = metadata['training_step']
        reconstruction = json.loads((Path(os.environ['RECIPE_QUEUE']) / 'resume32000_sampler_reconstruction.json').read_text())
        assert reconstruction['passed'] and reconstruction['checkpoint_cpu_rng_matches']
    processor = AutoProcessor.from_pretrained(str(resume_path.parent / 'last') if args.resume_state else args.model, local_files_only=True)
    processor.image_processor.size = dict(shortest_edge=3136, longest_edge=5720064)
    if args.resume_state:
        model = Qwen3VLJointQuery.from_pretrained(str(resume_path.parent / 'last'), dtype=torch.float32, attn_implementation='sdpa', local_files_only=True)
    elif args.stage == 'warmup':
        model = Qwen3VLJointQuery.from_qwen_pretrained(args.model, processor, dtype=torch.float32, attn_implementation='sdpa')
    else:
        model = Qwen3VLJointQuery.from_pretrained(args.model, dtype=torch.float32, attn_implementation='sdpa', local_files_only=True)
    processor.tokenizer.eos_token = '<|fim_suffix|>'
    model.config.eos_token_id = [processor.tokenizer.eos_token_id]
    model.generation_config.eos_token_id = [processor.tokenizer.eos_token_id]
    params = configure_stage(model, args.stage)
    dataset = OfficialConversations(args.data)
    total_examples = len(dataset)
    formal_updates = math.ceil(total_examples / 16)
    warmup_steps = math.ceil(formal_updates * .03)
    peak = 1e-4 if args.stage == 'warmup' else 5e-6
    lengths = dataset.lengths
    if args.capacity:
        import sqlite3
        with sqlite3.connect('file:' + str(Path(args.data) / 'train.sqlite') + '?mode=ro', uri=True) as db:
            index = db.execute('SELECT id FROM samples ORDER BY actions DESC, length DESC LIMIT 1').fetchone()[0] - 1
        dataset = Subset(dataset, [index] * 16)
        lengths = [lengths[index]] * 16
    elif args.smoke_updates:
        indices = list(range(args.smoke_updates * 16))
        dataset = Subset(dataset, indices)
        lengths = [lengths[i] for i in indices]
    sampler = LengthGroupedSampler(batch_size=1, lengths=lengths, generator=torch.Generator().manual_seed(reconstruction['sampler_seed']) if reconstruction else None)
    if reconstruction:
        order_sha = check_sampler_order(sampler, reconstruction)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, collate_fn=OfficialConversationCollator(processor), num_workers=0 if args.capacity else 8, pin_memory=True)
    optimizer = torch.optim.AdamW(params, lr=peak, betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)
    model, optimizer, loader = a.prepare(model, optimizer, loader)
    raw = a.unwrap_model(model)
    if args.resume_state:
        optimizer_state = torch.load(resume_path / 'optimizer.bin', map_location='cpu', mmap=False, weights_only=False)
        restore_optimizer_scheduler(optimizer, scheduler, optimizer_state, resume_step)
        del optimizer_state
        loader = a.skip_first_batches(loader, resume_step)
        sampler_state = sampler.generator.get_state()
        first_indices = next(iter(loader.batch_sampler))
        sampler.generator.set_state(sampler_state)
        assert first_indices == [reconstruction['next16_indices'][a.process_index]], first_indices
        saved_rng = torch.load(resume_path / f'random_states_{a.process_index}.pkl', map_location='cpu', weights_only=False)
    frozen_versions = {name: p._version for name, p in raw.named_parameters() if not p.requires_grad}
    config = dict(stage=args.stage, initialization=args.model, data=args.data, original_conversation_examples=total_examples, full_epoch_optimizer_steps=formal_updates, world_size=16, batch_per_gpu=1, gradient_accumulation_steps=1, effective_batch=16, epochs=1, learning_rate=peak, lr_scheduler='cosine', warmup_ratio=.03, warmup_steps=warmup_steps, weight_decay=0., adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-8, max_grad_norm=1., seed=42, train_image_policy='original images; native processor min3136/max5720064; no target-area enlargement', model_max_length=24576, group_by_modality_length=True, dataloader_workers=8, pointer_loss_weight=1., lm_loss_weight=raw.config.lm_loss_weight, action_token_ids=raw.config.action_token_ids, latent_token_ids=raw.config.latent_token_ids, latent_token_sequence=raw.config.latent_token_sequence, new_token_ids=raw.config.new_token_ids, trainable_parameters_including_masked_table=sum(p.numel() for p in raw.parameters() if p.requires_grad), effective_trainable_parameters=sum(p.numel() for p in raw.multi_patch_pointer_head.parameters()) + len(raw.config.new_token_ids) * raw.config.text_config.hidden_size if args.stage=='warmup' else sum(p.numel() for p in raw.parameters()), backbone='Qwen3-VL-2B-Instruct', pointer_head='our two joint query-patch blocks; post_merger; 6144-to3072; three identical query positions; mean_patch_logits', official_recipe_source='microsoft/GUI-Actor d98d1bbd01862f9112114b83b032f492c365a173 scripts/warmup.sh and scripts/train.sh', runtime_difference='two-node DDP16, FP32 optimizer/master weights with BF16 autocast and SDPA; official scripts use DeepSpeed ZeRO3/FlashAttention2', cloud_id=args.cloud_id, save_every=2000, validation='no training-data heldout selection; full ScreenSpot-Pro monitoring at checkpoint intervals')
    if a.is_main_process and not args.smoke_updates and not args.capacity:
        if args.resume_state:
            previous_config = json.loads((out / 'run_config.json').read_text())
            for key in ['stage', 'data', 'original_conversation_examples', 'full_epoch_optimizer_steps', 'world_size', 'effective_batch', 'epochs', 'learning_rate', 'lr_scheduler', 'warmup_steps', 'cloud_id', 'latent_token_ids']:
                assert previous_config[key] == config[key], key
            assert not (out / 'COMPLETE').exists()
        else:
            out.mkdir(exist_ok=False)
            (out / 'run_config.json').write_text(json.dumps(config, indent=2))
    a.wait_for_everyone()
    before = frozen_sha256(raw) if args.capacity and args.stage == 'warmup' else None
    head_before = raw.multi_patch_pointer_head.condition_proj.weight.detach().clone() if args.capacity else None
    embedding_before = raw.get_input_embeddings().weight[raw.config.action_token_id].detach().clone() if args.capacity else None
    step = resume_step
    model.train()

    def log(values):
        if a.is_main_process:
            record = dict(step=step, **values)
            print(json.dumps(record), flush=True)
            if not args.smoke_updates and not args.capacity:
                # Replay 32001..34000 without sending decreasing steps to the existing uploader.
                metric_path = out / ('replay_savefix_metrics.jsonl' if args.resume_state and step <= 34000 and 'train/loss' in record else 'metrics.jsonl')
                with metric_path.open('a') as handle: handle.write(json.dumps(record) + '\n')

    def save():
        a.wait_for_everyone()
        if a.is_main_process:
            raw.save_pretrained(out / 'last'); processor.save_pretrained(out / 'last')
            (out / 'last/checkpoint_metadata.json').write_text(json.dumps(dict(training_step=step, stage=args.stage, original_conversations=True)))
        a.wait_for_everyone()
        a.save_state(str(out / 'training_state'), safe_serialization=True)
        if a.is_main_process:
            (out / 'training_state/resume_metadata.json').write_text(json.dumps(dict(training_step=step, stage=args.stage, epoch=0, optimizer_state_saved=True)))
        a.wait_for_everyone()

    if args.resume_state:
        evaluation = out / 'screenspot_pro' / f'step_{step:06d}'
        assert (evaluation / 'COMPLETE').exists()
        summary = json.loads((evaluation / 'summary.json').read_text())
        assert summary['training_step'] == step
        if not (evaluation / 'swanlab_online_log.json').exists():
            log(metrics_from_summary(summary))
        a.wait_for_everyone()
    first_resumed_batch = bool(args.resume_state)
    for item in loader:
        if first_resumed_batch:
            restore_rng(saved_rng)
            report = dict(rank=a.process_index, step=step, model_loaded_from=str(resume_path.parent / 'last'), optimizer_loaded=True, optimizer_mmap=False, resume_state_path=str(resume_path), scheduler_lr=optimizer.param_groups[0]['lr'], rng_restored=True, skipped_batches=resume_step, original_sampler_order_sha256=order_sha, next_sample_index=first_indices[0], world_size=a.num_processes, effective_batch=16)
            Path(os.environ['RECIPE_QUEUE'], f'resume32000_savefix_rank_{a.process_index}.json').write_text(json.dumps(report, indent=2))
            first_resumed_batch = False

        optimizer.zero_grad(set_to_none=True)
        with a.autocast(): result = model(**item['batch'], loss_only=True, use_cache=False)
        assert torch.isfinite(result.loss)
        loss, pointer = result.loss.detach(), result.pointer_loss.detach()
        lm = result.lm_loss.detach() if result.lm_loss is not None else loss.new_zeros(())
        a.backward(result.loss)
        del result
        assert all(p.grad is None and p._version == frozen_versions[n] for n, p in raw.named_parameters() if not p.requires_grad)
        if args.capacity:
            assert raw.get_input_embeddings().weight.grad[raw.config.action_token_id].abs().sum() > 0
            # This isolated capacity update verifies update plumbing at the recipe peak LR; discarded afterwards.
            for group in optimizer.param_groups: group['lr'] = peak
        norm = a.clip_grad_norm_(params, 1.)
        assert torch.isfinite(norm)
        lr = optimizer.param_groups[0]['lr']
        optimizer.step(); scheduler.step(); step += 1
        values = a.reduce(torch.stack([loss, pointer, lm]), reduction='mean')
        log({'train/loss': values[0].item(), 'train/pointer_kl': values[1].item(), 'train/lm_ce': values[2].item(), 'train/learning_rate': lr, 'train/grad_norm': norm.item()})
        if args.capacity:
            after = frozen_sha256(raw) if args.stage == 'warmup' else None
            assert before == after
            assert not torch.equal(head_before, raw.multi_patch_pointer_head.condition_proj.weight)
            assert not torch.equal(embedding_before, raw.get_input_embeddings().weight[raw.config.action_token_id])
            report = dict(rank=a.process_index, passed=True, stage=args.stage, frozen_sha256_before=before, frozen_sha256_after=after, original_embedding_rows_unchanged=args.stage == 'warmup', new_query_embedding_updated=True, head_updated=True, loss=values[0].item(), max_allocated_gib=torch.cuda.max_memory_allocated()/2**30, image_grid=item['batch']['image_grid_thw'].tolist(), actions_per_image=[len(x) for x in item['boxes']], token_ids=raw.config.latent_token_ids)
            Path(os.environ['RECIPE_QUEUE'], f'{args.stage}_capacity_rank_{a.process_index}.json').write_text(json.dumps(report, indent=2))
            break
        if args.smoke_updates and step == args.smoke_updates: break
        if not args.smoke_updates and step % 2000 == 0:
            save()
            from periodic_screenspot_pro import evaluate_screenspot_pro
            metrics = evaluate_screenspot_pro(a, model, processor, '/home/huoyupeng/n04/huoyupeng/GUI_grounding/data/screenspot_pro', out/'screenspot_pro'/f'step_{step:06d}', out/'last', step, protocol='official_resize')
            log(metrics); model.train()
    if args.capacity or args.smoke_updates:
        if a.is_main_process: print('CAPACITY_PASSED' if args.capacity else f'SMOKE_PASSED {step} real conversation updates; weights discarded', flush=True)
    else:
        assert step == formal_updates, (step, formal_updates)
        save()
        if a.is_main_process: (out/'COMPLETE').write_text(f'One full original-conversation epoch complete at step{step}\n')
    a.wait_for_everyone(); a.end_training()


if __name__ == '__main__': main()
