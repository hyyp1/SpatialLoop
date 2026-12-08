"""16-GPU (2-node DDP) B32 High-Res Desktop Trainer (Warmup / Full) with SwanLab & ScreenSpot-Pro.

- Starts from an initialized Query1/Query3 checkpoint (`from_pretrained` preserving pre-warmed
  `JointQueryHead` + `<action_query>` special token embeddings).
- Supports `effective_batch=32` across 16 GPUs (`world_size=16`, `gradient_accumulation_steps=2`).
- Evaluates full 1,581-sample ScreenSpot-Pro (`official_resize`) across all 16 ranks (~2.5 min!)
  every `--eval-every` steps + at epoch end, preserving `<output>/best` automatically.
- Reports live `train/loss`, `train/pointer_kl`, `train/lm_ce`, `train/learning_rate`, `train/grad_norm`,
  and all `screenspot_pro/*` metrics to SwanLab from global rank 0.
"""
import argparse
import json
import math
import os
import queue
import shutil
import threading
from datetime import timedelta
from pathlib import Path

import torch
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator, DataLoaderConfiguration, InitProcessGroupKwargs
from accelerate.utils import set_seed
from transformers import AutoProcessor, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import LengthGroupedSampler

from modeling_joint_query import Qwen3VLJointQuery
from official_conversation_data import OfficialConversations, OfficialConversationCollator
from training_policy import configure_stage, frozen_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["warmup", "full"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0, help="Override peak LR (0 uses default: 5e-5 warmup, 5e-6 full)")
    parser.add_argument("--head-lr", type=float, default=0.0, help="Optional separate higher LR for JointQueryHead during Full stage (e.g. 2e-5)")
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--screenspot-pro-root", default="")
    parser.add_argument("--swanlab-project", default="GUI-Grounding")
    parser.add_argument("--swanlab-exp-name", required=True)
    parser.add_argument("--zero-opt", action="store_true", help="Shard AdamW optimizer states across ranks via ZeroRedundancyOptimizer")
    parser.add_argument("--skip-step0-eval", action="store_true", help="Skip Step-0 baseline save & ScreenSpot-Pro evaluation")
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert args.effective_batch % world_size == 0, (args.effective_batch, world_size)
    grad_accum = args.effective_batch // world_size

    a = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=grad_accum,
        dataloader_config=DataLoaderConfiguration(even_batches=True),
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=3600))],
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
    # If initializing from a 1-Loop checkpoint (where fine_scoring_head wasn't saved yet),
    # copy scoring_head weights into fine_scoring_head so step-0 starts cleanly calibrated!
    ckpt_index = Path(args.model) / "model.safetensors.index.json"
    if ckpt_index.exists():
        idx_text = ckpt_index.read_text()
        if "fine_scoring_head" not in idx_text:
            with torch.no_grad():
                model.multi_patch_pointer_head.fine_scoring_head.load_state_dict(
                    model.multi_patch_pointer_head.scoring_head.state_dict()
                )
    processor.tokenizer.eos_token = "<|fim_suffix|>"
    model.config.eos_token_id = [processor.tokenizer.eos_token_id]
    model.generation_config.eos_token_id = [processor.tokenizer.eos_token_id]

    params = configure_stage(model, args.stage)
    dataset = OfficialConversations(args.data)
    total_examples = len(dataset)
    steps_per_epoch = math.ceil(total_examples / args.effective_batch)
    formal_updates = steps_per_epoch * args.epochs
    warmup_steps = math.ceil(formal_updates * 0.03)
    if args.lr > 0:
        peak = args.lr
    else:
        peak = 5e-5 if args.stage == "warmup" else 5e-6
    lengths = dataset.lengths

    if args.smoke_updates:
        indices = list(range(args.smoke_updates * args.effective_batch))
        dataset = Subset(dataset, indices)
        lengths = [lengths[i] for i in indices]

    collator = OfficialConversationCollator(processor, latent_tokens=model.config.latent_tokens)

    # Build deterministic multi-epoch index stream with fresh per-epoch LengthGroupedSampler seed
    all_epoch_indices = []
    for ep in range(args.epochs):
        ep_sampler = LengthGroupedSampler(batch_size=1, lengths=lengths, generator=torch.Generator().manual_seed(42 + ep))
        all_epoch_indices.extend(list(ep_sampler))

    if args.resume_step > 0 and not args.smoke_updates:
        skip_n = args.resume_step * args.effective_batch
        all_epoch_indices = all_epoch_indices[skip_n:]

    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=all_epoch_indices,
        collate_fn=collator,
        num_workers=2 if args.smoke_updates else 6,
        pin_memory=True,
    )

    use_zero_opt = bool(args.zero_opt and a.num_processes > 1)
    if use_zero_opt:
        model, loader = a.prepare(model, loader)
        raw = a.unwrap_model(model)
        params = [p for p in raw.parameters() if p.requires_grad]
        if args.stage == "full" and args.head_lr > 0:
            head_param_ids = {id(p) for p in raw.multi_patch_pointer_head.parameters()}
            head_params = [p for p in params if id(p) in head_param_ids]
            backbone_params = [p for p in params if id(p) not in head_param_ids]
            param_groups = [
                {"params": backbone_params, "lr": peak},
                {"params": head_params, "lr": args.head_lr},
            ]
        else:
            param_groups = params
        optimizer = ZeroRedundancyOptimizer(
            param_groups,
            optimizer_class=torch.optim.AdamW,
            lr=peak,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            foreach=False,
        )
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)
    else:
        if args.stage == "full" and args.head_lr > 0:
            head_param_ids = {id(p) for p in model.multi_patch_pointer_head.parameters()}
            head_params = [p for p in params if id(p) in head_param_ids]
            backbone_params = [p for p in params if id(p) not in head_param_ids]
            param_groups = [
                {"params": backbone_params, "lr": peak},
                {"params": head_params, "lr": args.head_lr},
            ]
        else:
            param_groups = params

        optimizer = torch.optim.AdamW(param_groups, lr=peak, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)
        model, optimizer, loader = a.prepare(model, optimizer, loader)
        raw = a.unwrap_model(model)
    frozen_versions = {name: p._version for name, p in raw.named_parameters() if not p.requires_grad}
    initial_frozen_sha = frozen_sha256(raw) if args.stage == "warmup" and args.smoke_updates else None

    step = 0
    if args.resume_step > 0 and not args.smoke_updates:
        for _ in range(args.resume_step):
            scheduler.step()
        step = args.resume_step

    config = dict(
        stage=args.stage,
        initialization=args.model,
        data=args.data,
        original_conversation_examples=total_examples,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        full_epoch_optimizer_steps=formal_updates,
        resume_step=step,
        world_size=a.num_processes,
        batch_per_gpu=1,
        gradient_accumulation_steps=grad_accum,
        effective_batch=args.effective_batch,
        learning_rate=peak,
        head_learning_rate=args.head_lr if (args.stage == "full" and args.head_lr > 0) else peak,
        lr_scheduler="cosine",
        warmup_steps=warmup_steps,
        latent_tokens=raw.config.latent_tokens,
        actor_implementation=raw.config.actor_implementation,
    )

    swanlab_run = None
    if a.is_main_process and not args.smoke_updates:
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_config.json").write_text(json.dumps(config, indent=2))
        if args.swanlab_project:
            import swanlab

            swanlab_run = swanlab.init(
                project=args.swanlab_project,
                experiment_name=args.swanlab_exp_name,
                config=config,
                logdir=str(out / "swanlab"),
            )
    a.wait_for_everyone()

    best_acc = -1.0
    if (out / "best/best_score.json").is_file():
        try:
            best_acc = float(json.loads((out / "best/best_score.json").read_text()).get("click_accuracy", -1.0))
        except Exception:
            best_acc = -1.0

    metrics_queue = None
    metrics_thread = None
    if a.is_main_process and not args.smoke_updates:
        metrics_queue = queue.Queue()

        def _metrics_writer():
            metrics_path = out / "metrics.jsonl"
            while True:
                item = metrics_queue.get()
                if item is None:
                    metrics_queue.task_done()
                    break
                batch_lines = [item]
                while True:
                    try:
                        nxt = metrics_queue.get_nowait()
                        if nxt is None:
                            metrics_queue.task_done()
                            if batch_lines:
                                with metrics_path.open("a") as handle:
                                    handle.writelines(batch_lines)
                            return
                        batch_lines.append(nxt)
                    except queue.Empty:
                        break
                try:
                    with metrics_path.open("a") as handle:
                        handle.writelines(batch_lines)
                except Exception as exc:
                    print(f"[metrics_writer] write error: {exc}", flush=True)
                finally:
                    for _ in batch_lines:
                        metrics_queue.task_done()

        metrics_thread = threading.Thread(target=_metrics_writer, daemon=True)
        metrics_thread.start()

    def log(values):
        if a.is_main_process:
            record = dict(step=step, **values)
            line = json.dumps(record) + "\n"
            print(line, end="", flush=True)
            if not args.smoke_updates:
                if metrics_queue is not None:
                    metrics_queue.put(line)
                if swanlab_run is not None:
                    import swanlab

                    swanlab.log(values, step=step)

    def save():
        a.wait_for_everyone()
        if a.is_main_process:
            ckpt_dir = out / "last"
            raw.save_pretrained(ckpt_dir)
            processor.save_pretrained(ckpt_dir)
            (ckpt_dir / "checkpoint_metadata.json").write_text(
                json.dumps(dict(training_step=step, stage=args.stage, highres_desktop_mix=True))
            )
        a.wait_for_everyone()

    # Run Step-0 baseline ScreenSpot-Pro eval before any updates so SwanLab shows the exact starting point!
    if (
        step == 0
        and not args.skip_step0_eval
        and not args.smoke_updates
        and args.screenspot_pro_root
        and (Path(args.screenspot_pro_root) / "READY").is_file()
    ):
        save()
        from periodic_screenspot_pro import evaluate_screenspot_pro

        m0 = evaluate_screenspot_pro(
            a,
            model,
            processor,
            args.screenspot_pro_root,
            out / "screenspot_pro" / "step_000000_init",
            out / "last",
            0,
            protocol="official_resize",
        )
        log(m0)
        best_acc = m0.get("screenspot_pro/click_accuracy", -1.0)
        if a.is_main_process:
            best_dir = out / "best"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(out / "last", best_dir)
        a.wait_for_everyone()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    acc_loss, acc_ptr, acc_lm = [], [], []

    for item in loader:
        with a.accumulate(model):
            if not use_zero_opt:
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
                if args.stage == "warmup":
                    assert all(
                        p.grad is None and p._version == frozen_versions[n]
                        for n, p in raw.named_parameters()
                        if not p.requires_grad
                    )
                norm = a.clip_grad_norm_(params, 1.0)
                assert torch.isfinite(norm), f"Non-finite grad norm at step {step}"
            lr = optimizer.param_groups[0]["lr"]
            if not use_zero_opt or a.sync_gradients:
                optimizer.step()
            if a.sync_gradients:
                if use_zero_opt:
                    optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                mean_loss = torch.stack(acc_loss).mean()
                mean_ptr = torch.stack(acc_ptr).mean()
                mean_lm = torch.stack(acc_lm).mean()
                acc_loss.clear()
                acc_ptr.clear()
                acc_lm.clear()
                values = a.reduce(torch.stack([mean_loss, mean_ptr, mean_lm]), reduction="mean")
                log(
                    {
                        "train/loss": values[0].item(),
                        "train/pointer_kl": values[1].item(),
                        "train/lm_ce": values[2].item(),
                        "train/learning_rate": lr,
                        "train/grad_norm": norm.item(),
                    }
                )
                if args.smoke_updates and step >= args.smoke_updates:
                    if initial_frozen_sha is not None:
                        assert frozen_sha256(raw) == initial_frozen_sha
                    break
                if not args.smoke_updates and step % args.save_every == 0:
                    save()
                    if (
                        args.eval_every > 0
                        and step % args.eval_every == 0
                        and args.screenspot_pro_root
                        and (Path(args.screenspot_pro_root) / "READY").is_file()
                    ):
                        from periodic_screenspot_pro import evaluate_screenspot_pro

                        metrics = evaluate_screenspot_pro(
                            a,
                            model,
                            processor,
                            args.screenspot_pro_root,
                            out / "screenspot_pro" / f"step_{step:06d}",
                            out / "last",
                            step,
                            protocol="official_resize",
                        )
                        log(metrics)
                        cur_acc = metrics.get("screenspot_pro/click_accuracy", -1.0)
                        if cur_acc >= best_acc:
                            best_acc = cur_acc
                            if a.is_main_process:
                                best_dir = out / "best"
                                if best_dir.exists():
                                    shutil.rmtree(best_dir)
                                shutil.copytree(out / "last", best_dir)
                                (best_dir / "best_score.json").write_text(
                                    json.dumps({"step": step, "click_accuracy": best_acc}, indent=2)
                                )
                        a.wait_for_everyone()
                        model.train()

    if args.smoke_updates:
        if a.is_main_process:
            print(f"SMOKE_16GPU_PASSED {args.smoke_updates} updates!", flush=True)
    else:
        save()
        if args.screenspot_pro_root and (Path(args.screenspot_pro_root) / "READY").is_file():
            eval_dir = out / "screenspot_pro" / f"step_{step:06d}_final"
            if not eval_dir.exists():
                from periodic_screenspot_pro import evaluate_screenspot_pro

                metrics = evaluate_screenspot_pro(
                    a, model, processor, args.screenspot_pro_root, eval_dir, out / "last", step, protocol="official_resize"
                )
                log(metrics)
                cur_acc = metrics.get("screenspot_pro/click_accuracy", -1.0)
                if cur_acc >= best_acc and a.is_main_process:
                    best_dir = out / "best"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    shutil.copytree(out / "last", best_dir)
                    (best_dir / "best_score.json").write_text(
                        json.dumps({"step": step, "click_accuracy": best_acc}, indent=2)
                    )
                a.wait_for_everyone()
        if a.is_main_process:
            if metrics_queue is not None:
                metrics_queue.put(None)
                if metrics_thread is not None:
                    metrics_thread.join(timeout=120)
            (out / "COMPLETE").write_text(f"{args.stage} stage complete at step {step}, best_acc={best_acc:.4f}\n")
            if swanlab_run is not None:
                import swanlab

                swanlab.finish()
    a.wait_for_everyone()
    a.end_training()


if __name__ == "__main__":
    main()
