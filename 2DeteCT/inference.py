#!/usr/bin/env python3
"""2DeteCT inference evaluated only against rotated ground truth.
Uses the checkpoint-specific held-out SEP factor for the held-out checkpoint.
Other splitting checkpoints retain the original configuration-shared A-inf GT-SSIM
SEP factor. All inference variants of a checkpoint share one factor.
Saves metrics and reconstructions without diagnostic plots.
"""
import argparse
import importlib
import hashlib
import inspect
import json
import re
from pathlib import Path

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
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--inference_types', nargs='+', choices=['p2p', 's2i', 'ii'], default=None)
    p.add_argument('--perceptual_metrics', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--perceptual_scale', type=float, default=0.011)
    p.add_argument('--sinograms_dir', type=Path)
    p.add_argument('--reconstructions_dir', type=Path)
    p.add_argument('--supervised_output_factor', type=float, default=None)
    p.add_argument('--rotation_degrees', type=float, default=-3.8,
                   help='Rotation angle used for the rotated GT comparison.')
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
        names = [f for f in DEFAULT_CHECKPOINTS if (args.weights_dir / f).is_file()]
        if not names:
            files = list(args.weights_dir.glob('*.pth'))
            if not files:
                raise FileNotFoundError(f'No .pth checkpoints in {args.weights_dir}')
            def epoch(f):
                match = re.search(r'(?:epoch[_-]?)?(\d+)$', f.stem)
                return int(match.group(1)) if match else -1
            names = [max(files, key=epoch).name]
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


def compute_predictions(args, model, functions, base_inputs, base_reference, variant):
    loader = DataLoader(TensorDataset(base_inputs, base_reference), batch_size=args.batch_size, shuffle=False)
    with torch.no_grad():
        if args.method == 'Supervised':
            parts, refs = [], []
            for x, y in loader:
                parts.append(model(x.to(args.device)).detach().cpu())
                refs.append(y.detach().cpu())
            recos = torch.cat(parts)
            references = torch.cat(refs)
        else:
            recos, _, references, _ = functions[variant](loader, model)
    return recos, references


def save_metrics_bundle(dst, scores, calibrated, start, n_test, gt_rotation_degrees):
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(calibrated, dst / 'all_reconstructions.pt')
    np.savez(dst / 'metrics.npz', **scores)
    pd.DataFrame({k: v for k, v in scores.items() if len(v)}).assign(
        test_index=np.arange(start, start + n_test),
        gt_rotation_degrees=gt_rotation_degrees,
    ).to_csv(dst / 'metrics.csv', index=False)


HELDOUT_CHECKPOINT = 'best_heldout_self_supervised_loss.pth'
LEGACY_CALIBRATION_CHECKPOINT = 'best_s2i_supervised_ssim.pth'


def configuration_sep_factor(args, checkpoint):
    """Strictly load the factor for the selected calibration policy."""
    is_heldout = checkpoint == HELDOUT_CHECKPOINT
    source_checkpoint = (HELDOUT_CHECKPOINT if is_heldout
                         else LEGACY_CALIBRATION_CHECKPOINT)
    path = args.weights_dir / Path(source_checkpoint).with_suffix('.json').name
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing SEP metadata {path}. '
            'Run calibrate_heldout_sep_2detect.py for missing held-out metadata; '
            'no calibration fallback is allowed.')
    with path.open() as f:
        metadata = json.load(f)
    if metadata.get('checkpoint') != source_checkpoint:
        raise ValueError(f'Unexpected calibration checkpoint in {path}')
    factor = float(metadata['sep_network_factor'])
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f'Invalid SEP factor in {path}: {factor}')
    if is_heldout:
        expected = {
            'angles': args.angles, 'mode': args.mode,
            'reference_mode': args.reference_mode, 'method': args.method,
            'grid_size': args.grid_size, 'random_mask': args.random_mask,
            'interpolate': args.fill_zeros, 'sep_start': 150, 'sep_end': 170,
            'reference_rotation_degrees': args.rotation_degrees,
        }
        for key, value in expected.items():
            if key not in metadata or metadata[key] != value:
                raise ValueError(f'SEP metadata mismatch in {path}: '
                                 f'{key}={metadata.get(key)!r}, expected {value!r}')
        if 'checkpoint_sha256' in metadata:
            digest = hashlib.sha256()
            with (args.weights_dir / source_checkpoint).open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != metadata['checkpoint_sha256']:
                raise ValueError(f'Checkpoint SHA256 mismatch for {source_checkpoint}')
    return {
        'policy': ('checkpoint_specific_heldout_sep' if is_heldout else
                   'configuration_shared_best_s2i_supervised_ssim'),
        'source': str(path),
        'sep_network_factor': factor,
        'source_metadata': metadata,
    }


def main():
    args = parse_args()
    args.weights_dir = args.weights_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.weights_dir.is_dir():
        raise FileNotFoundError(args.weights_dir)
    if args.output_dir.exists():
        raise FileExistsError(f'Output already exists: {args.output_dir}')
    checkpoints = choose_checkpoints(args)
    calibrations = {}
    if args.method != 'Supervised':
        for ckpt in checkpoints:
            record = configuration_sep_factor(args, ckpt)
            calibrations[ckpt] = record
            print(f"{ckpt}: SEP factor={record['sep_network_factor']:.12g} "
                  f"from {record['source']}", flush=True)
    if args.perceptual_scale <= 0:
        raise ValueError('--perceptual_scale must be positive')

    start = test_indices(args)
    device = torch.device(args.device)
    model, functions = create_model(args)
    variants = args.inference_types or ['p2p', 's2i', 'ii'] if args.method != 'Supervised' else ['supervised']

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

    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.method != 'Supervised':
        # Preserve the original single-factor metadata layout for a single
        # checkpoint and provide explicit per-checkpoint provenance for all runs.
        manifest = (dict(next(iter(calibrations.values()))) if len(calibrations) == 1
                    else {'policy': 'per_checkpoint_calibration_lookup'})
        manifest['checkpoints'] = calibrations
        (args.output_dir / 'calibration_used.json').write_text(
            json.dumps(manifest, indent=2) + '\n')
    rotation_cases = [
        (f'gt_rotated_{args.rotation_degrees:+.1f}deg'.replace('+', 'p').replace('-', 'm'), float(args.rotation_degrees)),
    ]
    summaries = {label: [] for label, _ in rotation_cases}

    for ckpt in checkpoints:
        path = args.weights_dir / ckpt
        print(f'Loading {path}', flush=True)
        state = torch.load(path, map_location=device, weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        target = model if args.method == 'Supervised' else model.net_denoising
        target.load_state_dict(state, strict=True)
        target.eval()
        if args.method == 'Supervised':
            factor = supervised_target_scale(args, ckpt)
            calibration_policy = 'supervised_target_scale'
            calibration_checkpoint = ckpt
            calibration_source = None
        else:
            record = calibrations[ckpt]
            factor = record['sep_network_factor']
            calibration_policy = record['policy']
            calibration_checkpoint = record['source_metadata']['checkpoint']
            calibration_source = record['source']
        print(f'Output factor: {factor:.12g} ({calibration_policy})', flush=True)

        for variant in variants:
            recos, references = compute_predictions(args, model, functions, base_inputs, base_reference, variant)
            calibrated = None
            rotated_reference = rotate_reference_batch(references, args.rotation_degrees)

            for rot_label, rot_deg in rotation_cases:
                refs_case = rotated_reference
                calibrated, scores = calculate_metrics(recos, refs_case, factor, device, lpips_fn, args.perceptual_scale)
                dst = args.output_dir / rot_label / Path(ckpt).stem / variant
                save_metrics_bundle(dst, scores, calibrated, start, n_test, rot_deg)
                row = dict(
                    method=args.method,
                    checkpoint=ckpt,
                    inference_variant=variant,
                    global_factor=factor,
                    calibration_policy=calibration_policy,
                    calibration_checkpoint=calibration_checkpoint,
                    calibration_source=calibration_source,
                    test_start=start,
                    test_end=start + n_test,
                    gt_rotation_degrees=rot_deg,
                    gt_rotation_label=rot_label,
                )
                row.update({k: float(np.mean(v)) for k, v in scores.items() if len(v)})
                summaries[rot_label].append(row)
                print(f"{rot_label} | {variant}: SSIM={row['ssim']:.5f} PSNR={row['psnr']:.4f} MSE={row['mse']:.8g}")

            del recos, references, rotated_reference, calibrated
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for rot_label, rows in summaries.items():
        pd.DataFrame(rows).to_csv(args.output_dir / rot_label / 'inferences_summary.csv', index=False)
    print('Finished:', args.output_dir)


if __name__ == '__main__':
    main()
