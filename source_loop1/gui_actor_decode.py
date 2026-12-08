"""Official GUI-Actor connected-region decoder; no verifier or offset regressor.

Adapted from Microsoft GUI-Actor (MIT), Copyright (c) 2025 Microsoft.
See third_party/gui_actor_reference/LICENSE.
"""
import torch


def decode_regions(scores, grid_h, grid_w, activation_threshold=0.3):
    """Return descending mean-score regions, each with score-weighted patch center."""
    assert scores.numel() == grid_h * grid_w
    assert 0 < activation_threshold < 1
    probs = scores.detach().float().cpu().softmax(-1)
    assert torch.isfinite(probs).all()
    active = set(torch.where(probs > probs.max() * activation_threshold)[0].tolist())
    regions = []
    while active:
        first = min(active)
        active.remove(first)
        queue, members = [first], []
        while queue:
            index = queue.pop(0)
            members.append(index)
            row, col = divmod(index, grid_w)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = row + dr, col + dc
                neighbor = nr * grid_w + nc
                if 0 <= nr < grid_h and 0 <= nc < grid_w and neighbor in active:
                    active.remove(neighbor)
                    queue.append(neighbor)
        indices = torch.tensor(members)
        weights = probs[indices]
        x = ((indices % grid_w + .5) / grid_w * weights).sum() / weights.sum()
        y = ((indices // grid_w + .5) / grid_h * weights).sum() / weights.sum()
        regions.append(dict(point=[x.item(), y.item()], score=weights.mean().item(), patches=members))
    return sorted(regions, key=lambda r: r['score'], reverse=True)


def prediction_metrics(pointer_logits, grid_thw, boxes, multi_patch_labels, merge_size):
    points, top1_positive, centers = [], [], []
    for scores, (_, gh, gw), target in zip(pointer_logits, grid_thw.tolist(), multi_patch_labels):
        gh, gw = gh // merge_size, gw // merge_size
        k = int(scores.argmax())
        points.append(decode_regions(scores, gh, gw)[0]['point'])
        centers.append([(k % gw + .5) / gw, (k // gw + .5) / gh])
        top1_positive.append(float(target[k]))
    points = torch.tensor(points, device=boxes.device)
    centers = torch.tensor(centers, device=boxes.device)
    hit = lambda xy: ((xy >= boxes[:, :2]) & (xy <= boxes[:, 2:])).all(-1).float()
    return dict(point_in_bbox=hit(points), top1_patch_center_in_bbox=hit(centers),
        top1_positive_patch=torch.tensor(top1_positive, device=boxes.device))
