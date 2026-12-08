"""Synchronous ScreenSpot-Pro inference with the live training model."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from eval_screenspot_pro_gui_actor import aggregate, point_hit, prepare_input
from gui_actor_decode import decode_regions


def checkpoint_hashes(checkpoint):
    hashes = {}
    for path in sorted(checkpoint.glob('*.safetensors')):
        with path.open('rb') as handle:
            hashes[path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    assert hashes
    return hashes


@torch.no_grad()
def evaluate_screenspot_pro(accelerator, model, processor, data_root, output, checkpoint, step,
                           protocol='native_capped'):
    data_root, output, checkpoint = map(Path, (data_root, output, checkpoint))
    assert (data_root / 'READY').is_file()
    rows = json.loads((data_root / 'annotations/all.json').read_text(encoding='utf-8-sig'))
    assert len(rows) == 1581 and len({row['id'] for row in rows}) == 1581
    if accelerator.is_local_main_process:
        output.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()
    original_size = dict(processor.image_processor.size)
    merge = processor.image_processor.merge_size
    if accelerator.device.type == 'cuda':
        torch.cuda.empty_cache()
    rank, world = accelerator.process_index, accelerator.num_processes
    local_preds = []
    for completed, index in enumerate(range(rank, len(rows), world), 1):
        row = rows[index]
        with Image.open(data_root / 'images' / row['img_filename']) as source:
            image = source.convert('RGB')
        assert list(image.size) == row['img_size']
        width, height = image.size
        batch, resized = prepare_input(processor, image, row['instruction'], protocol, latent_tokens=getattr(unwrapped.config, 'latent_tokens', 3))
        batch = {key: value.to(accelerator.device) for key, value in batch.items()}
        with accelerator.autocast():
            result = unwrapped(**batch, compute_pointer=True, loss_only=True, use_cache=False)
        _, gh, gw = batch['image_grid_thw'][0].tolist()
        stride = getattr(unwrapped.config, 'pointer_grid_stride', merge)
        regions = decode_regions(result.pointer_logits[0], gh // stride, gw // stride)
        point = regions[0]['point']
        pixel_point = [point[0] * width, point[1] * height]
        record = dict(row, index=index, point_normalized=point, point_pixels=pixel_point,
                      point_in_bbox=point_hit(pixel_point, row['bbox']), resized_image_size=resized,
                      processed_image_size=[gw * processor.image_processor.patch_size, gh * processor.image_processor.patch_size],
                      image_grid_thw=[1, gh, gw], post_merge_grid=[gh // stride, gw // stride],
                      candidates=[dict(point=r['point'], score=r['score'], patch_count=len(r['patches']))
                                  for r in regions[:3]])
        local_preds.append(record)
        if completed % 25 == 0:
            print(f'SCREENSPOT_PRO_PROGRESS step={step} rank={rank} completed={completed}', flush=True)
        del result, batch
    processor.image_processor.size = original_size
    import torch.distributed as dist
    gathered = [None for _ in range(world)] if accelerator.is_main_process else None
    dist.gather_object(local_preds, gathered, dst=0)
    values = {}
    if accelerator.is_main_process:
        for r_idx, r_list in enumerate(gathered):
            (output / f'predictions_rank_{r_idx}.jsonl').write_text(
                ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in r_list), encoding='utf-8'
            )
            (output / f'rank_{r_idx}.COMPLETE').write_text(str(len(r_list)))
        aggregate(SimpleNamespace(output=output, shards=world, data_root=data_root,
                                  checkpoint=checkpoint, protocol=protocol), rows, defer_complete=True)
        summary_path = output / 'summary.json'
        summary = json.loads(summary_path.read_text())
        latent_tokens = getattr(accelerator.unwrap_model(model).config, 'latent_tokens', 3)
        query_interface = getattr(accelerator.unwrap_model(model).config, 'query_interface', 'concatenate_three_hidden_states_then_project_to_three_queries')
        summary.update(training_step=step, dtype='float32 training weights; bfloat16 autocast',
                       checkpoint_weights_sha256=checkpoint_hashes(checkpoint),
                       architecture='joint_query_v1', latent_tokens=latent_tokens, action_tokens=['<action_query>'], latent_token_sequence=['<action_query>']*latent_tokens, query_interface=query_interface, query_aggregation='mean_patch_logits', feature='post-merger patches', patch_grid='post-merger row-major', selection='Best ScreenSpot-Pro checkpoint retained alongside last')
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        (output / 'COMPLETE').write_text('All 1581 clicks aggregated; checkpoint hashes and training step recorded.\n')
        metrics = summary['metrics']
        values = {'screenspot_pro/click_accuracy': metrics['overall']['point_in_bbox'],
                  'screenspot_pro/hits': metrics['overall']['hits'],
                  'screenspot_pro/examples': metrics['overall']['count']}
        for ui, result in metrics['ui_type'].items():
            values[f'screenspot_pro/{ui}_click_accuracy'] = result['point_in_bbox']
        for field in ['group', 'platform', 'application', 'group_ui_type']:
            for name, result in metrics[field].items():
                values[f'screenspot_pro/{field}/{name}/click_accuracy'] = result['point_in_bbox']
                values[f'screenspot_pro/{field}/{name}/examples'] = result['count']
    accelerator.wait_for_everyone()
    if accelerator.device.type == 'cuda':
        torch.cuda.empty_cache()
    return values
