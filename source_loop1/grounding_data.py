"""JSONL data and exact Qwen3-VL merge-block patch coordinate mapping."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from modeling_patch_grounding import GROUND_TOKEN


def xy_to_patch(x, y, width, height, grid_h, grid_w, merge_size):
    """Input click coordinates are original-image pixels, in [0,W) x [0,H)."""
    row = int(y / height * grid_h)
    col = int(x / width * grid_w)
    return ((row // merge_size) * (grid_w // merge_size) + col // merge_size) * merge_size**2 + (row % merge_size) * merge_size + col % merge_size


def patch_to_row_col(index, grid_w, merge_size):
    block, intra = divmod(index, merge_size**2)
    block_row, block_col = divmod(block, grid_w // merge_size)
    return block_row * merge_size + intra // merge_size, block_col * merge_size + intra % merge_size


def patch_center(index, width, height, grid_h, grid_w, merge_size):
    row, col = patch_to_row_col(index, grid_w, merge_size)
    return (col + 0.5) * width / grid_w, (row + 0.5) * height / grid_h


def scores_to_grid(scores, grid_h, grid_w, merge_size):
    return scores.reshape(grid_h // merge_size, grid_w // merge_size, merge_size, merge_size).permute(0, 2, 1, 3).reshape(grid_h, grid_w)


class GroundingDataset(Dataset):
    def __init__(self, jsonl_path):
        self.path = Path(jsonl_path).resolve()
        self.rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = dict(self.rows[index])
        row["image"] = str((self.path.parent / row["image"]).resolve())
        return row


class GroundingCollator:
    def __init__(self, processor, include_eval_metadata=False):
        self.processor = processor
        self.include_eval_metadata = include_eval_metadata
        self.processor.tokenizer.padding_side = "right"

    def __call__(self, rows):
        images, texts = [], []
        for row in rows:
            with Image.open(row["image"]) as image:
                images.append(image.convert("RGB"))
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Locate the target described by this instruction: " + row["instruction"]},
            ]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(text + GROUND_TOKEN)
        encoded = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        token_id = self.processor.tokenizer.convert_tokens_to_ids(GROUND_TOKEN)
        assert ((encoded["input_ids"] == token_id).sum(-1) == 1).all()
        assert (encoded["image_grid_thw"][:, 0] == 1).all()
        if "click" in rows[0]:
            labels = []
            for row, image, (_, grid_h, grid_w) in zip(rows, images, encoded["image_grid_thw"].tolist()):
                x, y = row["click"]
                width, height = image.size
                assert 0 <= x < width and 0 <= y < height
                labels.append(xy_to_patch(x, y, width, height, grid_h, grid_w, self.processor.image_processor.merge_size))
            encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        result = {key: value for key, value in encoded.items() if key in {
            "input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids", "labels"
        }}
        if self.include_eval_metadata:
            metadata = []
            for row, image in zip(rows, images):
                w, h = image.size
                box = row.get('bbox', [float('nan')] * 4)
                metadata.append([box[0]/w, box[1]/h, box[2]/w, box[3]/h, self.processor.image_processor.merge_size])
            result['grounding_eval_metadata'] = torch.tensor(metadata, dtype=torch.float32)
        return result


def point_in_bbox(indices, grid_thw, metadata):
    """Return hit and valid masks using predicted patch centers, not target labels."""
    merge = metadata[:, 4].long()
    block = indices // (merge * merge)
    intra = indices % (merge * merge)
    grid_h, grid_w = grid_thw[:, 1], grid_thw[:, 2]
    row = (block // (grid_w // merge)) * merge + intra // merge
    col = (block % (grid_w // merge)) * merge + intra % merge
    x, y = (col + 0.5) / grid_w, (row + 0.5) / grid_h
    valid = torch.isfinite(metadata[:, :4]).all(-1)
    hit = valid & (x >= metadata[:, 0]) & (x <= metadata[:, 2]) & (y >= metadata[:, 1]) & (y <= metadata[:, 3])
    return hit.float(), valid.float()
