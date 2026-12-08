import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed
from transformers import AutoProcessor, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import LengthGroupedSampler

from modeling_joint_query import Qwen3VLJointQuery
from official_conversation_data import OfficialConversations, OfficialConversationCollator
from training_policy import configure_stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["warmup", "full"], default="full")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume-step", type=int, default=36000)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--screenspot-pro-root", default="")
    args = parser.parse_args()

    # Determine gradient accumulation steps to match effective_batch=16 across 8 GPUs.
    import os
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert args.effective_batch % world_size == 0, (args.effective_batch, world_size)
    grad_accum = args.effective_batch // world_size

    a = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=grad_accum,
        dataloader_config=DataLoaderConfiguration(even_batches=True),
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(42)

    out = Path(args.output)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = dict(shortest_edge=3136, longest_edge=5720064)
    model = Qwen3VLJointQuery.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    processor.tokenizer.eos_token = "<|fim_suffix|>"
    model.config.eos_token_id = [processor.tokenizer.eos_token_id]
    model.generation_config.eos_token_id = [processor.tokenizer.eos_token_id]

    params = configure_stage(model, args.stage)
    dataset = OfficialConversations(args.data)
    total_examples = len(dataset)
    formal_updates = math.ceil(total_examples / args.effective_batch)
    warmup_steps = math.ceil(formal_updates * 0.03)
    peak = 1e-4 if args.stage == "warmup" else 5e-6
    lengths = dataset.lengths

    if args.smoke_updates:
        indices = list(range(args.smoke_updates * args.effective_batch))
        dataset = Subset(dataset, indices)
        lengths = [lengths[i] for i in indices]

    sampler = LengthGroupedSampler(batch_size=1, lengths=lengths, generator=torch.Generator().manual_seed(42))
    sampler_indices = list(sampler)
    if args.resume_step > 0 and not args.smoke_updates:
        skip_samples = args.resume_step * args.effective_batch
        sampler_indices = sampler_indices[skip_samples:]
    collator = OfficialConversationCollator(processor, latent_tokens=model.config.latent_tokens)
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler_indices,
        collate_fn=collator,
        num_workers=4 if args.smoke_updates else 8,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(params, lr=peak, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)

    model, optimizer, loader = a.prepare(model, optimizer, loader)
    raw = a.unwrap_model(model)

    step = 0
    if args.resume_step > 0 and not args.smoke_updates:
        for _ in range(args.resume_step):
            scheduler.step()
        step = args.resume_step
        if a.is_main_process:
            print(
                f"Resumed weights from {args.model} at step={step}, "
                f"lr={optimizer.param_groups[0]['lr']:.3e}, remaining_samples={len(sampler_indices)}",
                flush=True,
            )

    config = dict(
        stage=args.stage,
        initialization=args.model,
        data=args.data,
        original_conversation_examples=total_examples,
        full_epoch_optimizer_steps=formal_updates,
        world_size=a.num_processes,
        batch_per_gpu=1,
        gradient_accumulation_steps=grad_accum,
        effective_batch=args.effective_batch,
        resume_step=step,
        learning_rate=peak,
        lr_scheduler="cosine",
        warmup_steps=warmup_steps,
        latent_tokens=raw.config.latent_tokens,
        actor_implementation=raw.config.actor_implementation,
    )
    if a.is_main_process and not args.smoke_updates:
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_config.json").write_text(json.dumps(config, indent=2))
    a.wait_for_everyone()

    def log(values):
        if a.is_main_process:
            record = dict(step=step, **values)
            print(json.dumps(record), flush=True)
            if not args.smoke_updates:
                with (out / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")

    def save():
        a.wait_for_everyone()
        if a.is_main_process:
            ckpt_dir = out / "last"
            raw.save_pretrained(ckpt_dir)
            processor.save_pretrained(ckpt_dir)
            (ckpt_dir / "checkpoint_metadata.json").write_text(
                json.dumps(dict(training_step=step, stage=args.stage, original_conversations=True))
            )
        a.wait_for_everyone()
        a.save_state(str(out / "training_state"), safe_serialization=True)
        if a.is_main_process:
            (out / "training_state/resume_metadata.json").write_text(
                json.dumps(dict(training_step=step, stage=args.stage, epoch=0, optimizer_state_saved=True))
            )
        a.wait_for_everyone()

    model.train()
    acc_loss = []
    acc_ptr = []
    acc_lm = []

    for item in loader:
        with a.accumulate(model):
            optimizer.zero_grad(set_to_none=True)
            with a.autocast():
                result = model(**item["batch"], loss_only=True, use_cache=False)
            assert torch.isfinite(result.loss), f"Non-finite loss at step {step}"
            loss = result.loss.detach()
            pointer = result.pointer_loss.detach()
            lm = result.lm_loss.detach() if result.lm_loss is not None else loss.new_zeros(())
            acc_loss.append(loss)
            acc_ptr.append(pointer)
            acc_lm.append(lm)
            a.backward(result.loss)
            del result
            norm = None
            if a.sync_gradients:
                norm = a.clip_grad_norm_(params, 1.0)
                assert torch.isfinite(norm), f"Non-finite grad norm at step {step}"
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if a.sync_gradients:
                scheduler.step()
                step += 1
                mean_loss = torch.stack(acc_loss).mean()
                mean_ptr = torch.stack(acc_ptr).mean()
                mean_lm = torch.stack(acc_lm).mean()
                acc_loss.clear()
                acc_ptr.clear()
                acc_lm.clear()
                values = a.reduce(torch.stack([mean_loss, mean_ptr, mean_lm]), reduction="mean")
                log({
                    "train/loss": values[0].item(),
                    "train/pointer_kl": values[1].item(),
                    "train/lm_ce": values[2].item(),
                    "train/learning_rate": lr,
                    "train/grad_norm": norm.item(),
                })
                if args.smoke_updates and step >= args.smoke_updates:
                    break
                if not args.smoke_updates and step % args.save_every == 0:
                    save()
                    if args.screenspot_pro_root and (Path(args.screenspot_pro_root) / "READY").is_file():
                        from periodic_screenspot_pro import evaluate_screenspot_pro
                        metrics = evaluate_screenspot_pro(
                            a, model, processor, args.screenspot_pro_root,
                            out / "screenspot_pro" / f"step_{step:06d}", out / "last", step,
                            protocol="official_resize",
                        )
                        log(metrics)
                        model.train()

    if args.smoke_updates:
        if a.is_main_process:
            print(f"SMOKE_PASSED {args.smoke_updates} updates", flush=True)
    else:
        save()
        if a.is_main_process:
            (out / "COMPLETE").write_text(f"Full stage epoch complete at step {step}\n")
    a.wait_for_everyone()
    a.end_training()


if __name__ == "__main__":
    main()
