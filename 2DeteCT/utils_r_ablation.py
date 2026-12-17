"""Sparse2Inverse-only ablation of dense angular sampling in invariant inference.

R ABLATION CHANGE: This module does NOT edit utils_2detect.py or training.
It replaces its hard-coded 1500-view projection by a configurable ``r``
and uses matched dense-grid indices when r is not divisible by the number
of measured views.
"""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from utils import (Sparse2Inverse_p2p, get_default_geometry,
                           create_circular_mask)
from LION.CTtools.ct_utils import make_operator
from tomosipo.torch_support import to_autograd


def natterer_reference(detector_pixels: int) -> int:
    """Approximate 180-degree angular Nyquist count for detector resolution.

    IMPORTANT: This is a heuristic for 180-degree parallel-beam sampling; the
    existing 2DeteCT forward geometry spans 360 degrees. Its direct application
    here is an ablation reference, not a proof of complete 360-degree sampling.
    """
    return int(round(detector_pixels * np.pi / 2.0))


def measured_angles(count: int):
    # R ABLATION CHANGE: identical angle convention to the original utilities.
    return -np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) + np.pi


def dense_angle_indices(measured_count: int, r: int):
    """Map measured view j onto the nearest angular position on the r-grid.

    Original code used r // measured_count, which silently misregisters angles
    for r values not divisible by measured_count. For divisible r this mapping
    is identical to the original convention (including r=1500, T=100).
    """
    if measured_count < 1 or r < measured_count:
        raise ValueError(f'r must be >= measured angle count ({measured_count}); got r={r}')
    indices = np.rint(np.arange(measured_count, dtype=float) * r / measured_count).astype(np.int64)
    if len(np.unique(indices)) != measured_count:
        raise ValueError('Mapped original views overlap: increase r')
    return indices


class Sparse2InverseRAbation(Sparse2Inverse_p2p):
    """Same Sparse2Inverse network and training weights; configurable dense projector."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.invariant_r = 1500

    def projection_tomosipo(self, img, sino, invariant_inference=False):
        # R ABLATION CHANGE: retain the original forward path when not invariant.
        if not invariant_inference:
            return super().projection_tomosipo(img, sino, invariant_inference=False)
        measured_count = sino if isinstance(sino, int) else sino.shape[-1]
        geo = get_default_geometry()
        geo.angles = measured_angles(self.invariant_r)
        op = to_autograd(make_operator(geo), num_extra_dims=1, is_2d=True)
        projected = op(img[:, 0].to(self.device)).unsqueeze(1)
        return torch.moveaxis(projected, -1, -2), measured_angles(measured_count), geo.angles


# A correctly spelled alias is preferred in new scripts; the initial class
# spelling is retained as an alias for convenient debugging.
Sparse2InverseRAblation = Sparse2InverseRAbation


@torch.no_grad()
def invariant_r_reconstruction(sinos, model, r: int, *, grid_size: int):
    """Reconstruct [B,1,956,956] from measured [B,1,S,T] using dense r views.

    R ABLATION CHANGE: Mirrors original validate_P_invariant(): for each
    deterministic partition, omit its measured angles from the FDK input,
    network-denoise, project onto r dense views, then average ONLY the projected
    angles not assigned to that partition. A final FDK yields the reconstruction.

    The measured-view-to-dense-view mask is corrected for arbitrary r. Unlike
    the original, there is no unnecessary preliminary full FDK for visualization.
    """
    if sinos.ndim != 4 or sinos.shape[1] != 1:
        raise ValueError(f'Expected [B,1,S,T] sinograms; got {tuple(sinos.shape)}')
    if not isinstance(grid_size, int) or grid_size < 1:
        raise ValueError('Use exactly one integer grid_size >=1 for this ablation')
    batch_size, _, detector_count, num_angles = sinos.shape
    if grid_size ** 2 > num_angles:
        raise ValueError('grid_size**2 exceeds measured number of angles')
    mapped = dense_angle_indices(num_angles, r)
    if len(mapped) != num_angles:
        raise RuntimeError('Internal mapped-angle error')

    old_random, old_grid, old_r = model.random, model.grid_size, model.invariant_r
    was_training = model.net_denoising.training
    model.random = False  # R ABLATION CHANGE: deterministic fixed inference partitions
    model.grid_size = grid_size
    model.invariant_r = int(r)
    model.net_denoising.eval()
    accumulated = None
    coverage = None
    try:
        for part in range(grid_size ** 2):
            # Exactly the existing input construction, including interpolation
            # according to the checkpoint's --fill_zeros setting.
            recon_inputs, source_sino, partition_mask = model.prepare_batch(sinos.detach().cpu(), part)
            _, projected, _, _ = model.forward(recon_inputs.to(model.device),
                                                source_sino.to(model.device),
                                                invariant_inference=True)
            if projected.shape != (batch_size, 1, detector_count, r):
                raise ValueError(f'Unexpected dense projection shape {projected.shape}; expected '
                                 f'{(batch_size, 1, detector_count, r)}')
            # The original mask is 1 for withheld measurements and 0 otherwise.
            # At dense views not matching any original angle, all partitions contribute.
            dense_mask = torch.ones((1, 1, detector_count, r), device=projected.device,
                                    dtype=projected.dtype)
            dense_mask[:, :, :, mapped] = partition_mask.to(
                device=projected.device, dtype=projected.dtype).unsqueeze(1)
            if accumulated is None:
                accumulated = torch.zeros_like(projected)
                coverage = torch.zeros_like(dense_mask)
            accumulated.add_(projected * dense_mask)
            coverage.add_(dense_mask)

        if not bool(torch.all(coverage > 0)):
            raise RuntimeError('Some dense-grid angles have zero coverage')
        combined = accumulated / coverage
        dense_angles = measured_angles(r)
        # R ABLATION CHANGE: preserve original FDK per-image execution.
        results = []
        for one_sino in combined.detach().cpu().split(1):
            reco = model.fdk_tomosipo(one_sino.contiguous(),
                                     angle_vector=dense_angles, folds=model.folds)
            results.append(reco.detach().cpu().float())
        result = torch.cat(results, dim=0)
        mask_np = create_circular_mask(result.shape[-2], result.shape[-1],
                                       result.shape[-2] // 2)
        mask = torch.as_tensor(mask_np, dtype=result.dtype)
        return result * mask[None, None]
    finally:
        model.random, model.grid_size, model.invariant_r = old_random, old_grid, old_r
        model.net_denoising.train(was_training)


def score_reconstruction(reconstruction, reference, factor=0.02):
    """Same reference-range PSNR/SSIM definition and fixed factor as inference.py."""
    if reconstruction.ndim == 4:
        reconstruction = reconstruction[:, 0]
    if reference.ndim == 4:
        reference = reference[:, 0]
    if reconstruction.shape != reference.shape:
        raise ValueError(f'Prediction {reconstruction.shape} and GT {reference.shape} differ')
    records = []
    for pred, gt in zip(reconstruction, reference):
        pred_np = (pred.detach().cpu().float() * factor).numpy()
        gt_np = gt.detach().cpu().float().numpy()
        data_range = max(float(np.ptp(gt_np)), 1e-8)
        records.append(dict(psnr=float(peak_signal_noise_ratio(gt_np, pred_np, data_range=data_range)),
                            ssim=float(structural_similarity(gt_np, pred_np, data_range=data_range)),
                            mse=float(np.mean((gt_np - pred_np) ** 2))))
    return records
