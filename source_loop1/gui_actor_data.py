"""Screenshot and instruction -> three consecutive plan/plan/point queries using two token IDs and bbox patch targets."""
import io
from experiment_policy import official_resize_image
import torch
from PIL import Image
from modeling_gui_actor import ACTION_TOKENS, ACTION
from third_party.gui_actor_reference.constants import grounding_system_message


def bbox_to_multi_patch(box, grid_h, grid_w):
    """Positive-area overlap on the POST-merger, row-major grid (official rule)."""
    x1, y1, x2, y2 = [max(0., min(1., value)) for value in box]
    assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
    cols = torch.arange(grid_w, dtype=torch.float64)
    rows = torch.arange(grid_h, dtype=torch.float64)
    x = ((cols + 1) / grid_w > x1) & (cols / grid_w < x2)
    y = ((rows + 1) / grid_h > y1) & (rows / grid_h < y2)
    labels = (y[:, None] & x[None, :]).flatten().float()
    assert labels.sum() > 0
    return labels


