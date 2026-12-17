#!/usr/bin/env python3
"""Re-evaluate both S2I preprocessing configurations on rotated Mode2 GT.
Run from revision/. Requires the existing utils_2detect and utils_r_ablation.
By default use the held-out checkpoint's stored SEP factor per training
configuration, fixed across all r values.
"""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import torch
from scipy.ndimage import rotate
import utils_2detect as base_utils
from utils_r_ablation import Sparse2InverseRAblation, invariant_r_reconstruction, score_reconstruction


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angles', type=int, default=100)
    p.add_argument('--r_values', '--r-values', type=int, nargs='+', default=[100, 200, 400, 800, 1200, 1500, 1800, 2400], help='Dense angular counts M (not refinement factors)')
    p.add_argument('--grid_size', type=int, default=3)
    p.add_argument('--random_mask', action='store_true')
    p.add_argument('--weights-root', type=Path, default=Path('../outputs_revision/weights_all'))
    p.add_argument('--weights-false', type=Path)
    p.add_argument('--weights-true', type=Path)
    p.add_argument('--checkpoint', default='best_heldout_self_supervised_loss.pth')
    p.add_argument('--calibration-checkpoint', choices=['best_s2i_supervised_ssim', 'best_heldout_self_supervised_loss'], default='best_heldout_self_supervised_loss', help='Metadata source for the fixed configuration-specific SEP factor. By default uses the held-out checkpoint JSON; the old GT-SSIM factor is available only by explicit selection.')
    p.add_argument('--output_dir', '--out', type=Path, default=Path('r_ablation_results_rotated_gt_heldout_sep'))
    p.add_argument('--mode', default='mode1')
    p.add_argument('--reference_mode', default='mode2')
    p.add_argument('--sinograms_dir', type=Path)
    p.add_argument('--reconstructions_dir', type=Path)
    p.add_argument('--test_start', type=int, default=950)
    p.add_argument('--test_end', type=int)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def resolve_weights(args, interp):
    explicit = args.weights_true if interp else args.weights_false
    if explicit is not None:
        folder = explicit
    else:
        root = args.weights_root
        if not root.is_dir():
            raise FileNotFoundError(f'Weights root missing: {root}; set --weights-root or both explicit paths')
        matches = [p for p in root.rglob('S2I_gridsize*') if p.is_dir()
                   and f'gridsize_[{args.grid_size}]_' in p.name
                   and f'angles_{args.angles}_' in p.name
                   and f'random_mask_{args.random_mask}_' in p.name
                   and f'interpolate_{interp}_' in p.name
                   and (p / args.checkpoint).is_file()]
        if len(matches) != 1:
            raise ValueError(f'Expected one S2I checkpoint directory for interpolate={interp}; found {matches}. Set --weights-{str(interp).lower()} explicitly.')
        folder = matches[0]
    path = folder / args.checkpoint
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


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


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_metric(summary, out, measured_angles):
    plt.rcParams.update({'text.usetex': False, 'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'axes.labelsize': 20, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
        'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    colors = {False: '#a1d9a1', True: tuple(v * 0.75 for v in to_rgb('#a1d9a1'))}
    for ax, metric, ylabel in zip(axes, ('psnr', 'ssim'), ('PSNR (dB)', 'SSIM')):
        for interp in (False, True):
            entries = sorted((x for x in summary if x['interpolate'] == interp), key=lambda x: x['dense_angles'])
            x = [v['dense_angles'] / measured_angles for v in entries]
            y = [v[f'{metric}_mean'] for v in entries]
            ax.plot(x, y, color=colors[interp], lw=3, marker='s' if interp else 'o',
                    ms=7, markeredgecolor='#333333', markeredgewidth=0.7,
                    label='Interpolation' if interp else 'No interpolation', zorder=3)
        ax.set_xlabel(r'Refinement factor $r$')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.grid(True, linestyle='--', alpha=0.4, zorder=0)
        ax.margins(x=0.035, y=0.12)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(3)
        ax.tick_params(width=3, length=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, fontsize=17)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.86, bottom=0.17, wspace=0.28)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(out / f's2i_r_ablation_rotated_gt.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def main():
    args = parse_args()
    if args.angles < args.grid_size ** 2 or args.grid_size < 1:
        raise ValueError('Require positive grid size and angles >= grid_size**2')
    if not args.r_values or len(set(args.r_values)) != len(args.r_values) or any(m < args.angles or m % args.angles for m in args.r_values):
        raise ValueError('Dense angle counts must be distinct positive integer multiples of measured angles')
    if args.test_start < 950 or args.batch_size < 1:
        raise ValueError('Require held-out test_start >= 950 and positive batch size')
    paths = {i: resolve_weights(args, i) for i in (False, True)}
    if paths[False] == paths[True]:
        raise ValueError('Both configurations resolve to the same checkpoint')

    # Resolve both factors before loading any test references or running inference.
    calibration = {}
    for interp, path in paths.items():
        factor, metadata, source = configuration_sep_factor(path.parent, args.calibration_checkpoint)
        calibration[interp] = dict(
            sep_network_factor=factor,
            calibration_source=str(source),
            calibration_checkpoint=metadata['checkpoint'],
            calibration_epoch=metadata.get('epoch'),
            evaluated_checkpoint=str(path),
        )
        print(f'interpolate={interp}: {path}', flush=True)
        print(f'  SEP factor={factor:.12g} from {source}', flush=True)

    out = args.output_dir
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}. Choose a new --out directory to avoid mixing calibrations.')
    sinos_dir = args.sinograms_dir or Path(f'../../all_sinograms_{args.mode}')
    refs_dir = args.reconstructions_dir or Path(f'../../all_reconstructions_{args.reference_mode}')
    raw = base_utils.load_sinograms_to_tensor(str(sinos_dir), nr_angles=args.angles)
    refs = base_utils.load_reconstructions_to_tensor(str(refs_dir))
    end = args.test_end if args.test_end is not None else min(len(raw), len(refs))
    if not args.test_start < end <= min(len(raw), len(refs)):
        raise ValueError('Invalid held-out test range')
    raw = raw[args.test_start:end].unsqueeze(1).contiguous()
    refs = torch.stack([torch.from_numpy(rotate(x.detach().cpu().numpy(), -3.8, reshape=False, order=1, mode='constant', cval=0).copy()).float() for x in refs[args.test_start:end]])
    if raw.shape[-1] != args.angles:
        raise ValueError('Unexpected sinogram angle count')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'settings.json').write_text(json.dumps({
        'method':'S2I', 'measured_angles':args.angles,
        'dense_angles':sorted(args.r_values), 'grid_size':args.grid_size,
        'random_mask':args.random_mask, 'test_start':args.test_start, 'test_end':end,
        'calibration_policy':('checkpoint_specific_heldout_sep' if args.calibration_checkpoint == 'best_heldout_self_supervised_loss' else 'configuration_shared_best_s2i_supervised_ssim'),
        'calibration_scope':'one stored SEP factor per training configuration, fixed across all dense angle counts and test slices',
        'calibration_checkpoint':args.calibration_checkpoint,
        'calibration':{str(k):v for k,v in calibration.items()},
        'gt_rotation_degrees':-3.8,
        'checkpoint_paths':{str(k):str(v) for k,v in paths.items()},
        'sinograms_dir':str(sinos_dir), 'reference_dir':str(refs_dir)
    }, indent=2))
    (out / 'calibration_used.json').write_text(json.dumps({str(k):v for k,v in calibration.items()}, indent=2))

    rows, summary = [], []
    normalized = None
    for interp in (False, True):
        # Same factor for every dense grid and every slice of this configuration.
        factor = calibration[interp]['sep_network_factor']
        provenance = dict(sep_network_factor=factor,
                          calibration_checkpoint=calibration[interp]['calibration_checkpoint'],
                          calibration_source=calibration[interp]['calibration_source'])
        model = Sparse2InverseRAblation(device=args.device, random=args.random_mask, grid_size=args.grid_size, fill_zeros=interp)
        if normalized is None:
            normalized = base_utils.normalize_sinograms_by_fdk(raw, model)
        state = torch.load(paths[interp], map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.net_denoising.load_state_dict(state, strict=True)
        del state
        model.net_denoising.eval()
        for dense in sorted(args.r_values):
            batch_rows = []
            for start in range(0, len(normalized), args.batch_size):
                stop = min(start + args.batch_size, len(normalized))
                with torch.no_grad():
                    rec = invariant_r_reconstruction(normalized[start:stop], model, r=dense, grid_size=args.grid_size)
                scores = score_reconstruction(rec, refs[start:stop], factor=factor)
                if len(scores) != stop-start:
                    raise RuntimeError('Unexpected metric count')
                for offset, score in enumerate(scores):
                    batch_rows.append(dict(interpolate=interp, checkpoint=args.checkpoint,
                        dense_angles=dense, r=dense/args.angles,
                        test_index=args.test_start+start+offset, gt_rotation_degrees=-3.8,
                        **provenance, **{k:float(score[k]) for k in ('psnr','ssim','mse')}))
                del rec
                print(f'interpolate={interp}, M={dense}: {stop}/{len(normalized)}', flush=True)
            rows.extend(batch_rows)
            entry = dict(interpolate=interp, checkpoint=args.checkpoint, dense_angles=dense,
                         r=dense/args.angles, n_images=len(batch_rows), gt_rotation_degrees=-3.8,
                         **provenance)
            for metric in ('psnr','ssim','mse'):
                values = np.asarray([v[metric] for v in batch_rows])
                if not np.isfinite(values).all():
                    raise ValueError(f'Nonfinite {metric} for interpolate={interp}, M={dense}')
                entry[f'{metric}_mean'] = float(values.mean())
                entry[f'{metric}_std'] = float(values.std(ddof=1)) if len(values)>1 else 0.0
            summary.append(entry)
            write_csv(out / 'per_slice_metrics.csv', rows)
            write_csv(out / 'summary.csv', summary)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    plot_metric(summary, out, args.angles)
    print(f'Results saved to {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()