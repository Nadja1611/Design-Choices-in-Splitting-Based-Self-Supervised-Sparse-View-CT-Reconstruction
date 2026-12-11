"""2DeteCT-compatible held-out checkpoint metrics for LoDoPaB P2P/S2I.

Keeps LoDoPaB's original FBP and projection-domain training objective intact.
"""

from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from utils import sobolev_norm_fourier


def heldout_self_supervised_loss(dataloader, model, loss_variant, s, a):
    """Run the *same* masked projection loss as training, with deterministic masks."""
    old_random, old_grid = model.random, model.grid_size
    was_training = model.net_denoising.training
    model.random = False
    model.grid_size = old_grid[0] if isinstance(old_grid, (list, tuple)) else old_grid
    model.net_denoising.eval()
    total, count = 0.0, 0
    try:
        with torch.no_grad():
            for iteration, (sinos, _) in enumerate(dataloader):
                recos, source_sinos, mask = model.prepare_batch(sinos, iteration)
                _, output_sinos = model.forward(recos.to(model.device), source_sinos)
                mask = mask.float().to(model.device).unsqueeze(1)
                mask = mask.expand(output_sinos.shape[0], -1, -1, -1)
                prediction = output_sinos.float() * mask
                target = source_sinos.float().to(model.device) * mask
                if loss_variant == "Sobolev_data":
                    value = sobolev_norm_fourier(prediction, target, s=s, a=a)
                else:
                    value = F.mse_loss(prediction, target)
                total += float(value.item())
                count += 1
    finally:
        model.random, model.grid_size = old_random, old_grid
        model.net_denoising.train(was_training)
    return total / count if count else float("nan")


def yunker_subreconstruction_scores(dataloader, model, max_partitions=100):
    """Average over every unordered pair of deterministic subreconstruction outputs."""
    old_random, old_grid = model.random, model.grid_size
    was_training = model.net_denoising.training
    grid = old_grid[0] if isinstance(old_grid, (list, tuple)) else old_grid
    model.random, model.grid_size = False, grid
    model.net_denoising.eval()
    totals = {metric: 0.0 for metric in ("absolute_error", "squared_error", "ssim", "psnr")}
    counts = {metric: 0 for metric in totals}
    try:
        with torch.no_grad():
            for sinos, _ in dataloader:
                for single_sino in sinos.split(1, dim=0):
                    predictions = []
                    for phase in range(min(grid * grid, max_partitions)):
                        recos, _, _ = model.prepare_batch(single_sino, phase)
                        predictions.append(model.net_denoising(recos.float().to(model.device))
                                           [0, 0].detach().cpu().numpy())
                    for i, j in combinations(range(len(predictions)), 2):
                        p, q = predictions[i], predictions[j]
                        delta = p - q
                        dynamic_range = max(float(np.ptp(p)), float(np.ptp(q)), 1e-8)
                        values = {
                            "absolute_error": float(np.mean(np.abs(delta))),
                            "squared_error": float(np.mean(delta ** 2)),
                            "ssim": float(structural_similarity(p, q, data_range=dynamic_range)),
                            "psnr": float(peak_signal_noise_ratio(p, q, data_range=dynamic_range)),
                        }
                        for name, value in values.items():
                            if np.isfinite(value):
                                totals[name] += value
                                counts[name] += 1
    finally:
        model.random, model.grid_size = old_random, old_grid
        model.net_denoising.train(was_training)
    return {name: totals[name] / counts[name] if counts[name] else float("nan")
            for name in totals}