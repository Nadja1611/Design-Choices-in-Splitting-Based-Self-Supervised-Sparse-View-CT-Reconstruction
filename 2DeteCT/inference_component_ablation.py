#!/usr/bin/env python3
"""2DeteCT inference with dual GT-rotation evaluation.

Runs inference once per checkpoint/variant, then evaluates the same predictions
against both unrotated and rotated ground truth, saving results in separate
subfolders. Also creates diagnostic plots showing prediction, GT, rotated GT,
prediction-GT, and prediction-rotated-GT.
"""
import argparse
import importlib
import inspect
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, TensorDataset

import utils_2detect as utils

DEFAULT_CHECKPOINTS = [
    'best_heldout_self_supervised_loss.pth',
    'best_yunker_absolute_error.pth',
    'best_yunker_squared_error.pth',
    'best_p2p_supervised_ssim.pth',
    'best_s2i_supervised_ssim.pth',
    'best_ii_supervised_ssim.pth',
]

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "cmr10"],
    "mathtext.fontset": "cm",
    "mathtext.default": "regular",
    "axes.titlesize": 14,
    "font.size": 12,
    "svg.fonttype": "path",
})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angles', type=int, default=100)
    p.add_argument('--mode', default='mode1')
    p.add_argument('--reference_mode', default='mode2')
    p.add_argument('--method', choices=['S2I', 'P2P', 'S2I_ds', 'Supervised'], default='S2I')
    p.add_argument('--grid_size', type=int, nargs='+', default=[3])
    p.add_argument('--fill_zeros', action='store_true')
    p.add_argument('--random_mask', action='store_true')
    p.add_argument('--weights_dir', required=True, type=Path,
                   help='Exact experiment directory inside outputs_revision/weights_all')
    p.add_argument('--output_dir', required=True, type=Path)
    p.add_argument('--checkpoint', '--checkpoints', nargs='+', default=None)
    p.add_argument('--test_start', type=int)
    p.add_argument('--test_end', type=int)
    p.add_argument('--calibration_json', type=Path)
    p.add_argument('--calibration-checkpoint', choices=['best_s2i_supervised_ssim', 'best_heldout_self_supervised_loss'], default='best_heldout_self_supervised_loss', help='Metadata source for the fixed configuration-specific SEP factor. By default uses the held-out checkpoint JSON; the old GT-SSIM factor is available only by explicit selection.')
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--inference_types', nargs='+', choices=['p2p', 'single_masked', 's2i', 'dense_cycle', 'ii'], default=None)
    p.add_argument('--perceptual_metrics', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--perceptual_scale', type=float, default=0.011)
    p.add_argument('--sinograms_dir', type=Path)
    p.add_argument('--reconstructions_dir', type=Path)
    p.add_argument('--supervised_output_factor', type=float, default=None)
    p.add_argument('--rotation_degrees', type=float, default=-3.8,
                   help='Rotation angle used for the rotated GT comparison.')
    p.add_argument('--plot_slice_ids', type=int, nargs='*', default=[975, 998],
                   help='Absolute slice ids to visualize in diagnostic plots.')
    p.add_argument('--no_plots', action='store_true')
    p.add_argument('--partition_index', type=int, default=0,
                   help='Fixed partition for single masked prediction (zero-based).')
    return p.parse_args()


def resolve_symbol(name, alternatives):
    if name:
        if '.' in name:
            module_name, attribute = name.rsplit('.', 1)
            module = importlib.import_module(module_name)
            if not hasattr(module, attribute):
                raise AttributeError(f'{module_name} has no {attribute}')
            return getattr(module, attribute)
        alternatives = [name]
    for module_name in ('utils_2detect_ds', 'utils_2detect', 'models'):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for attr in alternatives:
            if hasattr(module, attr):
                return getattr(module, attr)
    raise RuntimeError(f'Could not locate {name or alternatives}.')


def instantiate(constructor, kwargs):
    sig = inspect.signature(constructor)
    accepted = {key: val for key, val in kwargs.items() if key in sig.parameters}
    return constructor(**accepted)


def create_model(args):
    common = dict(device=args.device, random=args.random_mask,
                  grid_size=args.grid_size, fill_zeros=args.fill_zeros)
    if args.method == 'S2I':
        return instantiate(utils.Sparse2Inverse_p2p, common), {
            'p2p': utils.validate_direct,
            's2i': utils.validate_average,
            'ii': utils.validate_P_invariant,
        }
    if args.method == 'P2P':
        return instantiate(utils.Proj2Proj, common), {
            'p2p': utils.validate_direct,
            's2i': utils.validate_average,
            'ii': utils.validate_P_invariant,
        }
    if args.method == 'S2I_ds':
        cls = resolve_symbol('Sparse2Inverse_ds_all_combinations', [])
        return instantiate(cls, common), {
            'p2p': resolve_symbol('validate_direct', []),
            's2i': resolve_symbol('validate_average_ds', []),
            'ii': resolve_symbol('validate_P_invariant_doublesplit', []),
        }
    from models_2detect import UNet
    return UNet(in_channels=1, out_channels=1).to(args.device), {}


def choose_checkpoints(args):
    if args.checkpoint:
        names = args.checkpoint
    elif args.method != 'Supervised':
        names = ['best_heldout_self_supervised_loss.pth']
        # Never silently fall back to a different checkpoint.
    else:
        names = ['best_validation_mse.pth']
    for name in names:
        if Path(name).name != name or not (args.weights_dir / name).is_file():
            raise FileNotFoundError(f'Invalid/missing checkpoint {name} inside {args.weights_dir}')
    return names


def test_indices(args):
    calibration_path = args.calibration_json or args.weights_dir / 'calibration.json'
    if calibration_path.is_file():
        with calibration_path.open() as file:
            calibration = json.load(file)
        if int(calibration['angles']) != args.angles:
            raise ValueError('Angle count differs from training calibration')
        if calibration['reference_mode'] != args.reference_mode:
            raise ValueError('Reference mode differs from training calibration')
        start = args.test_start if args.test_start is not None else int(calibration['test_start'])
        sep_end = int(calibration['sep_end'])
    else:
        if args.test_start is None:
            raise FileNotFoundError(f'Missing {calibration_path}; specify --test_start.')
        start, sep_end = args.test_start, 950
    if start < sep_end:
        raise ValueError(f'Test starts at {start} but must be >= training/calibration end {sep_end}')
    if args.test_end is not None and args.test_end <= start:
        raise ValueError('test_end must exceed test_start')
    return start


def rotate_reference_batch(reference, degrees):
    from scipy.ndimage import rotate
    if degrees is None or abs(float(degrees)) < 1e-12:
        return reference.clone()
    out = []
    add_channel = False
    if reference.ndim == 4:
        add_channel = True
        base = reference[:, 0]
    elif reference.ndim == 3:
        base = reference
    else:
        raise ValueError(f'Unexpected reference shape: {tuple(reference.shape)}')
    for img in base:
        arr = img.detach().cpu().numpy()
        rot = rotate(arr, degrees, reshape=False, order=1, mode='constant', cval=0)
        out.append(torch.from_numpy(rot.copy()).float())
    out = torch.stack(out)
    if add_channel:
        out = out.unsqueeze(1)
    return out


def calculate_metrics(recos, references, factor, device, lpips_fn, perceptual_scale):
    metrics = {k: [] for k in ('ssim', 'psnr', 'mse', 'lpips', 'haarpsi')}
    saved = []
    if recos.ndim == 3:
        recos = recos.unsqueeze(1)
    for i in range(len(recos)):
        predicted = (factor * recos[i, 0]).detach().cpu().float()
        reference = references[i].detach().cpu().float().squeeze()
        p, g = predicted.numpy(), reference.numpy()
        rng = max(float(np.ptp(g)), 1e-8)
        metrics['ssim'].append(float(structural_similarity(g, p, data_range=rng)))
        metrics['psnr'].append(float(peak_signal_noise_ratio(g, p, data_range=rng)))
        metrics['mse'].append(float(np.mean((g - p) ** 2)))
        saved.append(predicted)
        if lpips_fn is not None:
            from piq import haarpsi
            pt = (predicted / perceptual_scale).clamp(0, 1)[None, None].to(device)
            gt = (reference / perceptual_scale).clamp(0, 1)[None, None].to(device)
            with torch.no_grad():
                metrics['lpips'].append(float(lpips_fn(2 * pt - 1, 2 * gt - 1).item()))
                metrics['haarpsi'].append(float(haarpsi(pt, gt, data_range=1.0).item()))
    return torch.stack(saved), {key: np.asarray(vals) for key, vals in metrics.items()}


def configuration_sep_factor(weights_dir, calibration_checkpoint):
    """Strictly load the stored factor; never fit on test or silently fall back."""
    path = weights_dir / f'{calibration_checkpoint}.json'
    expected = f'{calibration_checkpoint}.pth'
    if not path.is_file():
        raise FileNotFoundError(f'Calibration metadata missing: {path}. No constant or alternative factor is substituted.')
    with path.open() as f:
        metadata = json.load(f)
    if metadata.get('checkpoint') != expected:
        raise ValueError(f'Unexpected calibration checkpoint in {path}: {metadata.get("checkpoint")!r}; expected {expected!r}')
    if 'sep_network_factor' not in metadata:
        raise KeyError(f'Missing sep_network_factor in {path}. A heldout checkpoint does not necessarily contain SEP calibration metadata.')
    raw_factor = metadata['sep_network_factor']
    if isinstance(raw_factor, bool):
        raise ValueError(f'Invalid SEP factor in {path}: {raw_factor!r}')
    factor = float(raw_factor)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f'Invalid SEP factor in {path}: {factor}')
    return factor, metadata, path


def supervised_target_scale(args, checkpoint):
    candidates = [args.weights_dir / 'config.json',
                  args.weights_dir / f'{Path(checkpoint).stem}.json']
    for candidate in candidates:
        if candidate.is_file():
            metadata = json.loads(candidate.read_text())
            if 'target_scale' in metadata:
                scale = float(metadata['target_scale'])
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f'Invalid target_scale in {candidate}: {scale}')
                print(f'Supervised target_scale={scale:.9g} from {candidate}')
                return scale
    if args.supervised_output_factor is not None:
        scale = args.supervised_output_factor
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Invalid --supervised_output_factor')
        return scale
    raise FileNotFoundError('Supervised target_scale not found; pass --supervised_output_factor if needed.')


def make_base_inputs_and_reference(args, start, device, sinos_dir, recos_dir, model):
    if args.method == 'Supervised':
        from utils_2detect_ds import Proj2Proj, create_circular_mask
        raw = utils.load_sinograms_to_tensor(str(sinos_dir), nr_angles=args.angles).unsqueeze(1)[start:args.test_end]
        reference = utils.load_reconstructions_to_tensor(str(recos_dir))[start:args.test_end].unsqueeze(1)
        if not len(raw) or len(raw) != len(reference):
            raise ValueError('Supervised test sinograms/references must be nonempty and aligned')
        reconstructor = Proj2Proj(device=str(device))
        inputs = []
        with torch.no_grad():
            for i in range(len(raw)):
                fdk = reconstructor.fdk_tomosipo(raw[i:i + 1].float().cpu()).detach().cpu().float()
                scale = fdk.amax().clamp_min(1e-8)
                fdk_norm = fdk[0] / scale
                h, w = fdk_norm.shape[-2:]
                mask = torch.from_numpy(create_circular_mask(h, w, h // 2 - 10)).to(dtype=fdk_norm.dtype)
                inputs.append(fdk_norm * mask.unsqueeze(0))
        inputs = torch.stack(inputs)
        return inputs, reference
    raw = utils.load_sinograms_to_tensor(str(sinos_dir), nr_angles=args.angles).unsqueeze(1)[start:args.test_end]
    reference = utils.load_reconstructions_to_tensor(str(recos_dir))[start:args.test_end]
    if not len(raw) or len(raw) != len(reference):
        raise ValueError('Test sinograms/reconstructions are empty or not aligned')
    sinos = utils.normalize_sinograms_by_fdk(raw, model)
    return sinos, reference


def mask_output(reco):
    h, w = reco.shape[-2:]
    mask = utils.create_circular_mask(h, w, h // 2)
    return reco * torch.as_tensor(mask, device=reco.device, dtype=reco.dtype)


@torch.no_grad()
def single_masked_predictions(loader, model, partition_index):
    """One fixed member of the A-inf ensemble, with identical preprocessing."""
    old_grid, old_random = model.grid_size, model.random
    g = old_grid[0] if isinstance(old_grid, (tuple, list)) else old_grid
    if not 0 <= partition_index < g ** 2:
        raise ValueError(f'partition_index must be in [0, {g**2-1}]')
    parts, refs = [], []
    try:
        model.grid_size = g
        model.random = False
        for sinos, reference in loader:
            recos, masked, _ = model.prepare_batch(sinos.cpu(), partition_index)
            pred, _ = model.forward(recos[:, 0:1].to(model.device),
                                    masked.to(model.device))
            parts.append(mask_output(pred).detach().cpu())
            refs.append(reference.detach().cpu())
    finally:
        model.grid_size, model.random = old_grid, old_random
    return torch.cat(parts), torch.cat(refs)


@torch.no_grad()
def dense_cycle_predictions(average, model, full_size=1500):
    """Apply exactly one dense projection/FDK cycle to the A-inf output."""
    theta = -np.linspace(0.0, 2*np.pi, full_size, endpoint=False) + np.pi
    parts = []
    for image in average:
        image = image.unsqueeze(0).to(model.device).float()
        # The integer argument sets the dense angle count without another U-Net call.
        sino = model.projection_tomosipo(image, full_size)
        if sino.shape[-1] != full_size:
            raise RuntimeError(f'Unexpected dense sinogram shape: {sino.shape}')
        reco = model.fdk_tomosipo(sino.detach().cpu().contiguous(),
                                 angle_vector=theta, folds=model.folds)
        parts.append(mask_output(reco).detach().cpu())
    return torch.cat(parts)


def compute_predictions(args, model, functions, base_inputs, base_reference, variant, average_cache=None):
    loader = DataLoader(TensorDataset(base_inputs, base_reference), batch_size=args.batch_size, shuffle=False)
    with torch.no_grad():
        if args.method == 'Supervised':
            parts, refs = [], []
            for x, y in loader:
                parts.append(model(x.to(args.device)).detach().cpu())
                refs.append(y.detach().cpu())
            recos = torch.cat(parts)
            references = torch.cat(refs)
        elif variant == 'single_masked':
            recos, references = single_masked_predictions(loader, model, args.partition_index)
        elif variant == 'dense_cycle':
            if average_cache is None:
                recos, _, references, _ = functions['s2i'](loader, model)
                average_cache = (recos.detach().cpu(), references.detach().cpu())
            average, references = average_cache
            recos = dense_cycle_predictions(average, model)
        else:
            recos, _, references, _ = functions[variant](loader, model)
    return recos.detach().cpu(), references.detach().cpu()


def save_metrics_bundle(dst, scores, calibrated, start, n_test, gt_rotation_degrees):
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(calibrated, dst / 'all_reconstructions.pt')
    np.savez(dst / 'metrics.npz', **scores)
    pd.DataFrame({k: v for k, v in scores.items() if len(v)}).assign(
        test_index=np.arange(start, start + n_test),
        gt_rotation_degrees=gt_rotation_degrees,
    ).to_csv(dst / 'metrics.csv', index=False)


def plot_differences(out_dir, method, ckpt_stem, variant, calibrated, base_reference, rotated_reference,
                     start, plot_slice_ids, rotation_degrees):
    if calibrated.ndim == 4:
        pred_batch = calibrated[:, 0]
    else:
        pred_batch = calibrated
    if base_reference.ndim == 4:
        gt_batch = base_reference[:, 0]
        gt_rot_batch = rotated_reference[:, 0]
    else:
        gt_batch = base_reference
        gt_rot_batch = rotated_reference

    plot_root = out_dir / 'diagnostic_plots' / ckpt_stem / variant
    plot_root.mkdir(parents=True, exist_ok=True)

    id_to_rel = {start + i: i for i in range(len(pred_batch))}
    for abs_id in plot_slice_ids:
        if abs_id not in id_to_rel:
            continue
        i = id_to_rel[abs_id]
        pred = pred_batch[i].detach().cpu().numpy()
        gt = gt_batch[i].detach().cpu().numpy()
        gt_rot = gt_rot_batch[i].detach().cpu().numpy()
        diff0 = pred - gt
        diff1 = pred - gt_rot
        mse0 = float(np.mean(diff0 ** 2))
        mse1 = float(np.mean(diff1 ** 2))

        img_vmin = min(float(pred.min()), float(gt.min()), float(gt_rot.min()))
        img_vmax = max(float(pred.max()), float(gt.max()), float(gt_rot.max()))
        diff_abs = max(float(np.max(np.abs(diff0))), float(np.max(np.abs(diff1))), 1e-12)

        fig, axes = plt.subplots(1, 5, figsize=(22, 4.8))
        panels = [
            (pred, 'Prediction', 'gray', dict(vmin=img_vmin, vmax=img_vmax)),
            (gt, 'GT', 'gray', dict(vmin=img_vmin, vmax=img_vmax)),
            (gt_rot, f'Rotated GT ({rotation_degrees:g}°)', 'gray', dict(vmin=img_vmin, vmax=img_vmax)),
            (diff0, f'Pred - GT\nMSE={mse0:.2e}', 'coolwarm', dict(vmin=-diff_abs, vmax=diff_abs)),
            (diff1, f'Pred - Rot. GT\nMSE={mse1:.2e}', 'coolwarm', dict(vmin=-diff_abs, vmax=diff_abs)),
        ]
        ims = []
        for ax, (arr, title, cmap, kwargs) in zip(axes, panels):
            im = ax.imshow(arr, cmap=cmap, **kwargs)
            ims.append(im)
            ax.set_title(title)
            ax.axis('off')
        cbar1 = fig.colorbar(ims[0], ax=axes[:3], fraction=0.025, pad=0.02)
        cbar1.set_label('Intensity')
        cbar2 = fig.colorbar(ims[3], ax=axes[3:], fraction=0.025, pad=0.02)
        cbar2.set_label('Difference')
        fig.suptitle(f'{method} | {ckpt_stem} | {variant} | slice {abs_id}', y=0.98)
        plt.tight_layout()
        png = plot_root / f'slice_{abs_id}_pred_gt_vs_rotgt.png'
        svg = plot_root / f'slice_{abs_id}_pred_gt_vs_rotgt.svg'
        fig.savefig(png, dpi=300, bbox_inches='tight')
        fig.savefig(svg, bbox_inches='tight')
        plt.close(fig)


def main():
    args = parse_args()
    args.weights_dir = args.weights_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.weights_dir.is_dir():
        raise FileNotFoundError(args.weights_dir)
    if args.perceptual_scale <= 0:
        raise ValueError('--perceptual_scale must be positive')

    start = test_indices(args)
    device = torch.device(args.device)
    model, functions = create_model(args)
    variants = args.inference_types or (['p2p', 'single_masked', 's2i', 'dense_cycle', 'ii']
                                       if args.method == 'S2I' else ['p2p', 's2i', 'ii'])
    if args.method == 'Supervised':
        variants = ['supervised']
    if {'single_masked', 'dense_cycle'}.intersection(variants):
        if args.method != 'S2I' or args.random_mask or len(args.grid_size) != 1:
            raise ValueError('New controls require regular S2I and one grid size.')
        if 1500 % args.angles:
            raise ValueError('1500 dense angles must be divisible by --angles.')
        if len(choose_checkpoints(args)) != 1 or choose_checkpoints(args)[0] != 'best_heldout_self_supervised_loss.pth':
            raise ValueError('Ablation requires the shared held-out self-supervised checkpoint.')

    # Use the same stored SEP factor as the r-ablation, before loading test references.
    if args.method != 'Supervised':
        sep_factor, _, calibration_source = configuration_sep_factor(
            args.weights_dir, args.calibration_checkpoint)
        print(f'SEP factor={sep_factor:.12g} from {calibration_source}', flush=True)

    sinos_dir = args.sinograms_dir or Path(f'../../all_sinograms_{args.mode}')
    recos_dir = args.reconstructions_dir or Path(f'../../all_reconstructions_{args.reference_mode}')
    if not sinos_dir.is_dir() or not recos_dir.is_dir():
        raise FileNotFoundError(f'Input directories missing: {sinos_dir} / {recos_dir}.')

    print(f'Sinograms: {sinos_dir.resolve()} | Reference: {recos_dir.resolve()}', flush=True)
    base_inputs, base_reference = make_base_inputs_and_reference(args, start, device, sinos_dir, recos_dir, model)
    n_test = len(base_inputs)
    print(f'Method={args.method} | images={n_test} | test_start={start}')

    lpips_fn = None
    if args.perceptual_metrics:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(device).eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rotation_cases = [
        ('gt_unrotated', 0.0),
        (f'gt_rotated_{args.rotation_degrees:+.1f}deg'.replace('+', 'p').replace('-', 'm'), float(args.rotation_degrees)),
    ]
    summaries = {label: [] for label, _ in rotation_cases}

    for ckpt in choose_checkpoints(args):
        path = args.weights_dir / ckpt
        print(f'Loading {path}', flush=True)
        state = torch.load(path, map_location=device, weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        target = model if args.method == 'Supervised' else model.net_denoising
        target.load_state_dict(state, strict=True)
        target.eval()
        factor = supervised_target_scale(args, ckpt) if args.method == 'Supervised' else sep_factor
        print(f'Output factor: {factor}')

        average_cache = None
        for variant in variants:
            recos, references = compute_predictions(args, model, functions, base_inputs, base_reference, variant, average_cache)
            if variant == 's2i' and 'dense_cycle' in variants:
                average_cache = (recos, references)
            calibrated = None
            rotated_reference = rotate_reference_batch(references, args.rotation_degrees)

            for rot_label, rot_deg in rotation_cases:
                refs_case = references if abs(rot_deg) < 1e-12 else rotated_reference
                calibrated, scores = calculate_metrics(recos, refs_case, factor, device, lpips_fn, args.perceptual_scale)
                dst = args.output_dir / rot_label / Path(ckpt).stem / variant
                save_metrics_bundle(dst, scores, calibrated, start, n_test, rot_deg)
                row = dict(
                    method=args.method,
                    checkpoint=ckpt,
                    inference_variant=variant,
                    interpolate=args.fill_zeros,
                    partition_index=args.partition_index if variant == 'single_masked' else None,
                    dense_angles=1500 if variant in ('dense_cycle', 'ii') else None,
                    global_factor=factor,
                    test_start=start,
                    test_end=start + n_test,
                    gt_rotation_degrees=rot_deg,
                    gt_rotation_label=rot_label,
                )
                row.update({k: float(np.mean(v)) for k, v in scores.items() if len(v)})
                row.update({k + '_std': float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')
                            for k, v in scores.items() if len(v)})
                summaries[rot_label].append(row)
                print(f"{rot_label} | {variant}: SSIM={row['ssim']:.5f} PSNR={row['psnr']:.4f} MSE={row['mse']:.8g}")

            if not args.no_plots:
                if calibrated is None:
                    calibrated, _ = calculate_metrics(recos, references, factor, device, None, args.perceptual_scale)
                plot_differences(args.output_dir, args.method, Path(ckpt).stem, variant,
                                 calibrated, references, rotated_reference,
                                 start, args.plot_slice_ids, args.rotation_degrees)

            del recos, references, rotated_reference, calibrated
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for rot_label, rows in summaries.items():
        pd.DataFrame(rows).to_csv(args.output_dir / rot_label / 'inferences_summary.csv', index=False)
    print('Finished:', args.output_dir)


if __name__ == '__main__':
    main()