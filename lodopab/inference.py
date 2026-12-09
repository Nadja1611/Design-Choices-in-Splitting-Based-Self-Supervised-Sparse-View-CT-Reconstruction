#!/usr/bin/env python3
"""LoDoPaB inference using the revised 2DeteCT output layout.

Run from the LoDoPaB source directory containing models.py, utils.py,
utils_lodopab.py; by default ground truth is loaded from ../gt_pt.

The revision training script uses [400:584] for validation/checkpoint selection,
[584:584+n_train] for training, and [0:400] for independent final testing.

Supported methods: P2P, S2I, S2I_ds (double-split).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from utils import (
    Proj2Proj,
    Sparse2Inverse_p2p,
    create_noisy_sinograms_poisson,
    rescale_images,
    validate_direct,
    validate_average,
    validate_average_ds,
    validate_P_invariant,
    validate_P_invariant_doublesplit,
)
# The old script imported * from both modules; support either definition location.
try:
    from utils import Sparse2Inverse_ds_all_combinations
except ImportError:
    from models import Sparse2Inverse_ds_all_combinations

from utils_lodopab import get_images_from_pt

DEFAULT_CHECKPOINTS = [
    'best_heldout_self_supervised_loss.pth',
    'best_yunker_absolute_error.pth',
    'best_yunker_squared_error.pth',
    'best_yunker_absolute_error_from1000.pth',
    'best_yunker_squared_error_from1000.pth',
    'best_p2p_supervised_ssim.pth',
    'best_s2i_supervised_ssim.pth',
    'best_ii_supervised_ssim.pth',
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights_dir', required=True, help='Exact experiment weights directory')
    p.add_argument('--output_dir', required=True, help='Output directory for this experiment')
    p.add_argument('--method', '-m', choices=['S2I', 'P2P', 'S2I_ds'], default='S2I')
    p.add_argument('--angles', '-angles', type=int, default=32)
    p.add_argument('--noise_intensity', '-noise_intensity', type=float, default=6000.0)
    p.add_argument('--grid_size', '-grid_size', type=int, nargs='+', default=[3])
    p.add_argument('--random_mask', '-r', action='store_true')
    p.add_argument('--fill_zeros', '-i', action='store_true')
    p.add_argument('--correlated_noise', action='store_true')
    p.add_argument('--gaussian_noise_std', type=float, default=0.1)
    p.add_argument('--checkpoint', '--checkpoints', nargs='+', default=DEFAULT_CHECKPOINTS)
    p.add_argument('--inference_types', nargs='+', choices=['p2p', 's2i', 'ii'], default=['p2p', 's2i', 'ii'])
    p.add_argument('--gt_dir', default='../gt_pt')
    p.add_argument('--test_start', type=int, default=0)
    p.add_argument('--test_end', type=int, default=400)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--perceptual_metrics', action='store_true')
    p.add_argument('--perceptual_scale', type=float, default=1.0,
                   help='Common intensity normalization for LPIPS/HaarPSI; LoDoPaB default=1')
    return p.parse_args()


def compute_metrics(recos, references, device, lpips_fn=None, perceptual_scale=1.0):
    """Metrics with the same keys and image shape as revised 2DeteCT inference.

    SSIM/PSNR use each reference image's range; MSE/SSIM/PSNR are not clipped.
    LPIPS/HaarPSI use the same fixed [0, 1] mapping for both images.
    """
    if perceptual_scale <= 0:
        raise ValueError('perceptual_scale must be positive')
    metrics = {key: [] for key in ('ssim', 'psnr', 'mse', 'lpips', 'haarpsi')}
    images = []
    for i in range(len(recos)):
        pred = recos[i, 0].detach().cpu().float().squeeze()
        ref = references[i].detach().cpu().float().squeeze()
        if pred.shape != ref.shape or pred.ndim != 2:
            raise ValueError(f'Mismatched reconstruction/reference shape: {pred.shape} vs {ref.shape}')
        p, g = pred.numpy(), ref.numpy()
        image_range = max(float(np.ptp(g)), 1e-8)
        metrics['ssim'].append(float(structural_similarity(g, p, data_range=image_range)))
        metrics['psnr'].append(float(peak_signal_noise_ratio(g, p, data_range=image_range)))
        metrics['mse'].append(float(np.mean((g - p) ** 2)))
        images.append(pred)
        if lpips_fn is not None:
            from piq import haarpsi
            pred_unit = (pred / perceptual_scale).clamp(0, 1)[None, None].to(device)
            ref_unit = (ref / perceptual_scale).clamp(0, 1)[None, None].to(device)
            with torch.no_grad():
                metrics['lpips'].append(float(lpips_fn(2 * pred_unit - 1, 2 * ref_unit - 1).item()))
                metrics['haarpsi'].append(float(haarpsi(pred_unit, ref_unit, data_range=1.0).item()))
    return torch.stack(images), {k: np.asarray(v) for k, v in metrics.items()}


def main():
    args = parse_args()
    if not (0 <= args.test_start < args.test_end):
        raise ValueError('Require 0 <= test_start < test_end')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    weights_dir = Path(args.weights_dir)
    output_root = Path(args.output_dir)
    if not weights_dir.is_dir():
        raise FileNotFoundError(f'Weights directory does not exist: {weights_dir}')
    output_root.mkdir(parents=True, exist_ok=True)

    print(f'Loading LoDoPaB images from {args.gt_dir} ...', flush=True)
    images = get_images_from_pt(args.gt_dir, amount_of_images='all', scale_number=1)
    images = rescale_images(images, str(device), target_size=(np.shape(images)[0], 336, 336))
    if len(images) < args.test_end:
        raise ValueError(f'Only {len(images)} ground-truth images available')
    images_test = images[args.test_start:args.test_end]

    sinograms_test = torch.as_tensor(create_noisy_sinograms_poisson(
        images_test, args.angles,
        photon_count=args.noise_intensity,
        correlated_noise=args.correlated_noise,
        gaussian_noise_std=args.gaussian_noise_std,
    ))
    loader = DataLoader(TensorDataset(sinograms_test, images_test),
                        batch_size=args.batch_size, shuffle=False)
    print(f'Inference: [{args.test_start}:{args.test_end}] ({len(images_test)} images)', flush=True)

    # Each method must use its corresponding model architecture.
    model_classes = {
        'P2P': Proj2Proj,
        'S2I': Sparse2Inverse_p2p,
        'S2I_ds': Sparse2Inverse_ds_all_combinations,
    }
    model = model_classes[args.method](
        random=args.random_mask, grid_size=args.grid_size, fill_zeros=args.fill_zeros
    )
    model_device = torch.device(model.device)
    if model_device != device:
        raise ValueError(f'Model instantiated on {model_device}, requested {device}; '
                         'the model class controls its own device. Choose a matching --device.')

    lpips_fn = None
    if args.perceptual_metrics:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(device).eval()

    # S2I_ds requires the double-split validation functions for s2i and ii.
    inference_functions = {
        'p2p': validate_direct,
        's2i': validate_average_ds if args.method == 'S2I_ds' else validate_average,
        'ii': (validate_P_invariant_doublesplit
               if args.method == 'S2I_ds' else validate_P_invariant),
    }

    summary = []
    for checkpoint in args.checkpoint:
        if Path(checkpoint).name != checkpoint:
            raise ValueError('Checkpoint must be a simple filename inside --weights_dir')
        checkpoint_path = weights_dir / checkpoint
        if not checkpoint_path.is_file():
            print(f'SKIP missing checkpoint: {checkpoint_path}', flush=True)
            continue
        print(f'Checkpoint: {checkpoint}', flush=True)
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.net_denoising.load_state_dict(state)
        model.net_denoising.eval()

        with torch.no_grad():
            for variant in args.inference_types:
                recos, _, references, _ = inference_functions[variant](loader, model)
                result_images, scores = compute_metrics(
                    recos, references, device, lpips_fn, args.perceptual_scale)
                destination = output_root / checkpoint_path.stem / variant
                destination.mkdir(parents=True, exist_ok=True)
                torch.save(result_images, destination / 'all_reconstructions.pt')
                np.savez(destination / 'metrics.npz', **scores)
                pd.DataFrame({k: v for k, v in scores.items() if len(v)}).assign(
                    test_index=np.arange(args.test_start, args.test_end)
                ).to_csv(destination / 'metrics.csv', index=False)

                row = {
                    'experiment_name': weights_dir.name,
                    'method': args.method,
                    'angles': args.angles,
                    'noise_intensity': args.noise_intensity,
                    'random_mask': args.random_mask,
                    'interpolate': args.fill_zeros,
                    'inference_variant': variant,
                    'checkpoint': checkpoint,
                    'global_factor': 1.0,
                    'test_start': args.test_start,
                    'test_end': args.test_end,
                }
                row.update({k: float(np.mean(v)) for k, v in scores.items() if len(v)})
                summary.append(row)
                print(f"  {variant}: SSIM={row['ssim']:.5f} PSNR={row['psnr']:.4f} "
                      f"MSE={row['mse']:.8g}", flush=True)
                del recos, references, result_images
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    if not summary:
        raise FileNotFoundError(f'None of the requested checkpoint filenames exist in {weights_dir}')
    pd.DataFrame(summary).to_csv(output_root / 'inferences_summary.csv', index=False)
    with open(output_root / 'inference_config.json', 'w') as file:
        json.dump(vars(args), file, indent=2)
    print(f'Done: {output_root / "inferences_summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
