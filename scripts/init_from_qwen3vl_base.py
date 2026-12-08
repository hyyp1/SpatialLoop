#!/usr/bin/env python3
"""(Fallback) Initialize a Query-1 Loop-2 starting checkpoint from base `Qwen/Qwen3-VL-2B-Instruct`.

NOTE: To reproduce our exact run (`Query1-Loop2-14x14-HighRes-B32-16GPU-*`), copy the Stage-0
pre-warmed checkpoint `Query1-B16-Warmup-step89451` instead of using this cold-start script.
Use this script ONLY if you do not have `Query1-B16-Warmup-step89451` and want to initialize
directly from `Qwen/Qwen3-VL-2B-Instruct` (or run Stage-0 official warmup first).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "source"))
from modeling_joint_query import Qwen3VLJointQuery  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3-VL-2B-Instruct", help="Local dir or HF repo ID")
    parser.add_argument("--output", required=True, type=Path, help="Output initialized checkpoint directory")
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.base_model)
    cfg = AutoConfig.from_pretrained(args.base_model)
    cfg.latent_tokens = 1
    model = Qwen3VLJointQuery.from_qwen_pretrained(
        args.base_model, processor, config=cfg, dtype=torch.float32, attn_implementation="sdpa"
    )
    query_id = processor.tokenizer.convert_tokens_to_ids("<action_query>")
    model.config.latent_tokens = 1
    model.config.latent_token_sequence = ["<action_query>"]
    model.config.latent_token_ids = [query_id]
    model.config.query_interface = "one_causal_llm_latent_projected_to_one_query"
    processor.tokenizer.eos_token = "<|fim_suffix|>"
    model.config.eos_token_id = [processor.tokenizer.eos_token_id]
    model.generation_config.eos_token_id = [processor.tokenizer.eos_token_id]

    model.save_pretrained(out)
    processor.save_pretrained(out)
    (out / "checkpoint_metadata.json").write_text(
        json.dumps({"training_step": 0, "stage": "cold_init_from_qwen3vl_2b_instruct", "latent_tokens": 1}, indent=2) + "\n"
    )
    print(f"[OK] Saved cold-start Query-1 Loop-2 checkpoint to {out}")


if __name__ == "__main__":
    main()
