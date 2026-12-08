"""ScreenSpot-Pro, English, first connected-region click, no verifier.

Run independent inference shards with torchrun (no DDP), then --aggregate.
The model input contains only the screenshot, instruction and fixed action.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path


PROTOCOLS = {
    'native_capped': dict(min_pixels=1024, max_pixels=5720064, resize_to_pixels=None),
    'train_budget': dict(min_pixels=4096, max_pixels=262144, resize_to_pixels=None),
    'official_resize': dict(min_pixels=3136, max_pixels=5720064, resize_to_pixels=5760000),
}


def prepare_input(processor, image, instruction, protocol, latent_tokens=3):
    import io
    from official_conversation_data import OfficialConversationCollator
    from experiment_policy import official_resize_image
    assert protocol == 'official_resize'
    processor.image_processor.size = {'shortest_edge': 3136, 'longest_edge': 5720064}
    image = official_resize_image(image)
    stream = io.BytesIO(); image.save(stream, format='PNG')
    conversations = [{'from':'human','value':'<image> ' + instruction}, {'from':'gpt','value':'pyautogui.click(x=0.5, y=0.5)','bbox_gt':[0.,0.,1.,1.],'recipient':'os','end_turn':True}]
    batch = OfficialConversationCollator(processor, latent_tokens=latent_tokens)([dict(image_bytes=stream.getvalue(),conversations=conversations,actions=1)])['batch']
    batch.pop('labels'); batch.pop('multi_patch_labels'); batch.pop('fine_multi_patch_labels', None)
    return batch, list(image.size)


def point_hit(point, bbox):
    x, y = point
    x1, y1, x2, y2 = bbox
    return int(x1 <= x <= x2 and y1 <= y <= y2)


def summarize(records):
    def stats(subset):
        n = len(subset)
        k = sum(r['point_in_bbox'] for r in subset)
        return dict(count=n, hits=k, point_in_bbox=k / n)
    result = dict(overall=stats(records))
    for field in ['ui_type', 'group', 'platform', 'application']:
        result[field] = {value: stats([r for r in records if r[field] == value])
            for value in sorted({r[field] for r in records})}
    result['group_ui_type'] = {f'{group}/{ui}': stats([r for r in records if r['group'] == group and r['ui_type'] == ui])
        for group, ui in sorted({(r['group'], r['ui_type']) for r in records})}
    return result


def aggregate(args, rows, *, defer_complete=False):
    records = []
    for rank in range(args.shards):
        assert (args.output/f'rank_{rank}.COMPLETE').exists()
        records.extend(json.loads(line) for line in (args.output/f'predictions_rank_{rank}.jsonl').read_text().splitlines())
    records.sort(key=lambda row: row['index'])
    assert [r['index'] for r in records] == list(range(len(rows)))
    assert [r['id'] for r in records] == [r['id'] for r in rows]
    report = dict(dataset='ScreenSpot-Pro', dataset_revision=(args.data_root/'REVISION').read_text().strip(),
        annotation_sha256=hashlib.sha256((args.data_root/'annotations/all.json').read_bytes()).hexdigest(),
        checkpoint=str(args.checkpoint.resolve()), checkpoint_config_sha256=hashlib.sha256((args.checkpoint/'config.json').read_bytes()).hexdigest(),
        protocol=args.protocol, resolution=PROTOCOLS[args.protocol], language='English',
        inference='three identical action_query latent positions; concatenated projection; mean patch logits; connected regions; threshold 0.3; no verifier',
        prompt='training grounding_system_message; native Qwen3 chat template', dtype='bfloat16', attention='sdpa',
        upstream_commit=Path('third_party/gui_actor_reference/COMMIT').read_text().strip(),
        architecture='joint_query_v1', note='Two joint Q/K/V blocks over three plan/plan/point action queries and post-merger patches; row-major pointer logits.',
        metrics=summarize(records))
    (args.output/'predictions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records))
    (args.output/'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if not defer_complete:
        (args.output/'COMPLETE').write_text('All 1581 predictions verified and aggregated.\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--protocol', required=True, choices=PROTOCOLS)
    p.add_argument('--aggregate', action='store_true')
    p.add_argument('--shards', type=int, default=8)
    args = p.parse_args()
    assert (args.data_root/'READY').exists()
    rows = json.loads((args.data_root/'annotations/all.json').read_text(encoding='utf-8-sig'))
    assert len(rows) == 1581
    if args.aggregate:
        aggregate(args, rows)
        return
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from modeling_joint_query import Qwen3VLJointQuery as Qwen3VLGUIActor
    from gui_actor_decode import decode_regions
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    assert world == args.shards
    torch.set_num_threads(2)
    torch.manual_seed(42)
    device = f"cuda:{os.environ['LOCAL_RANK']}"
    torch.cuda.set_device(device)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    from modeling_joint_query import Qwen3VLJointQuery
    model = Qwen3VLJointQuery.from_pretrained(args.checkpoint, dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True).to(device).eval()
    merge = processor.image_processor.merge_size
    start = time.monotonic()
    with (args.output/f'predictions_rank_{rank}.jsonl').open('x') as handle, torch.inference_mode():
        for completed, index in enumerate(range(rank, len(rows), world), 1):
            row = rows[index]
            with Image.open(args.data_root/'images'/row['img_filename']) as source:
                image = source.convert('RGB')
            assert list(image.size) == row['img_size']
            width, height = image.size
            batch, resized = prepare_input(processor, image, row['instruction'], args.protocol, latent_tokens=getattr(model.config, 'latent_tokens', 3))
            batch = {k: v.to(device=device, dtype=model.dtype) if k == 'pixel_values' else v.to(device) for k, v in batch.items()}
            result = model(**batch, compute_pointer=True, loss_only=True, use_cache=False)
            _, gh, gw = batch['image_grid_thw'][0].tolist()
            stride = getattr(model.config, 'pointer_grid_stride', merge)
            regions = decode_regions(result.pointer_logits[0], gh // stride, gw // stride)
            point = regions[0]['point']
            pixel_point = [point[0] * width, point[1] * height]
            record = dict(row, index=index, point_normalized=point, point_pixels=pixel_point,
                point_in_bbox=point_hit(pixel_point, row['bbox']), resized_image_size=resized,
                image_grid_thw=[1, gh, gw], post_merge_grid=[gh // stride, gw // stride],
                candidates=[dict(point=r['point'], score=r['score'], patch_count=len(r['patches'])) for r in regions[:3]])
            handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            handle.flush()
            if completed % 10 == 0 or index + world >= len(rows):
                print(json.dumps(dict(rank=rank, completed=completed, seconds=time.monotonic()-start)), flush=True)
            del result, batch
    (args.output/f'rank_{rank}.COMPLETE').write_text(str(completed))


if __name__ == '__main__':
    main()
