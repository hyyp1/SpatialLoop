"""Explicit checkpoint continuation; all validation failures stop immediately."""
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch


def restore_rng(states, cuda=True):
    random.setstate(states['random_state'])
    np.random.set_state(states['numpy_random_seed'])
    torch.set_rng_state(states['torch_manual_seed'])
    if cuda:
        torch.cuda.set_rng_state_all(states['torch_cuda_manual_seed'])
        assert all(torch.equal(x, y) for x, y in zip(torch.cuda.get_rng_state_all(), states['torch_cuda_manual_seed']))
    assert torch.equal(torch.get_rng_state(), states['torch_manual_seed'])


def restore_optimizer_scheduler(optimizer, scheduler, state, step):
    assert state['state'] and all(int(v['step']) == step for v in state['state'].values())
    optimizer.load_state_dict(state)
    for group in optimizer.param_groups:
        for parameter in group['params']:
            entry = optimizer.state[parameter]
            assert entry['exp_avg'].shape == entry['exp_avg_sq'].shape == parameter.shape
    actual = [group['lr'] for group in optimizer.param_groups]
    expected = [base * function(step) for base, function in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
    assert all(math.isclose(x, y, rel_tol=1e-12) for x, y in zip(actual, expected))
    scheduler.last_epoch = step
    scheduler._step_count = step + 1
    scheduler._last_lr = actual


def check_sampler_order(sampler, reconstruction):
    state = sampler.generator.get_state()
    indices = list(sampler)
    sampler.generator.set_state(state)
    digest = hashlib.sha256(torch.tensor(indices, dtype=torch.int64).numpy().tobytes()).hexdigest()
    assert digest == reconstruction['original_order_sha256']
    return digest


def metrics_from_summary(summary):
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
    return values
