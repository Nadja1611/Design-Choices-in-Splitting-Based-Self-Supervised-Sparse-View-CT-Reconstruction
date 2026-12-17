"""Supervised 2DeteCT baseline: normalized Mode1 FDK -> Mode2 reconstruction.

Uses the exact UNet from models_2detect.py (including its sigmoid output).
Run from the same working directory as the original run_2detect.py.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, rotate, shift
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.registration import phase_cross_correlation
from skimage.transform import resize
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from models_2detect import UNet
from utils_2detect_ds import (
    Proj2Proj, create_circular_mask, load_reconstructions_to_tensor,
    load_sinograms_to_tensor,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angles', type=int, default=100)
    p.add_argument('--mode', default='mode1')
    p.add_argument('--reference_mode', default='mode2')
    p.add_argument('--sinogram_dir', default=None)
    p.add_argument('--reference_dir', default=None)
    p.add_argument('--output_dir', default=None,
                   help='Optional full weights output folder; by default use the run_2detect folder layout')
    p.add_argument('--noise_intensity', type=float, default=2.0,
                   help='Only for matching the run_2detect experiment folder naming')
    p.add_argument('--random_mask', action='store_true',
                   help='Only for matching the run_2detect TensorBoard folder naming; no masks are used')
    p.add_argument('--correlated_noise', action='store_true',
                   help='Only for selecting the corresponding run_2detect TensorBoard root')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--epochs', type=int, default=6000)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--val_start', type=int, default=100)
    p.add_argument('--val_count', type=int, default=50)
    p.add_argument('--sep_count', type=int, default=20)
    p.add_argument('--test_start', type=int, default=950)
    p.add_argument('--eval_every', type=int, default=10)
    p.add_argument('--save_every', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--alignment_slices', type=int, default=0,
                   help='Number of validation slices for diagnostic rotation/shift estimation (0 disables)')
    p.add_argument('--rotation_sweep_min', type=float, default=2.0,
                   help='Minimum FBP rotation angle for visual sweep (degrees)')
    p.add_argument('--rotation_sweep_max', type=float, default=5.0,
                   help='Maximum FBP rotation angle for visual sweep (degrees)')
    p.add_argument('--rotation_sweep_steps', type=int, default=16,
                   help='Number of equally spaced rotations shown together in TensorBoard')
    p.add_argument('--rotation_compare_slices', type=int, default=5,
                   help='Validation slices in fixed-angle comparison (0 disables)')
    p.add_argument('--rotation_mse_steps', type=int, default=61,
                   help='Number of GT rotation angles in diagnostic MSE curve from -6 to +6 degrees')
    return p.parse_args()


@torch.no_grad()
def prepare_fdk(sinograms, reconstructor):
    """Match the original normalization: sino / max(FDK(raw sino), 1e-8).

    FDK is linear, so FDK(sino/scale) = FDK(sino)/scale. Both the
    normalization and the full FDK input use *only* Mode1 measurements.
    """
    result = []
    for idx in range(len(sinograms)):
        raw = sinograms[idx:idx + 1].float().cpu()
        fdk = reconstructor.fdk_tomosipo(raw).detach().cpu().float()
        scale = fdk.amax().clamp_min(1e-8)
        normalized = fdk[0] / scale
        # Match the *displayed full-angle FDK* in validate_average_ds():
        # circular support is applied after sinogram-based normalization.
        height, width = normalized.shape[-2:]
        circular_mask = torch.from_numpy(
            create_circular_mask(height, width, height // 2 - 10)
        ).to(dtype=normalized.dtype)
        result.append(normalized * circular_mask.unsqueeze(0))
        if (idx + 1) % 50 == 0:
            print(f'FDK: {idx + 1}/{len(sinograms)}', flush=True)
    return torch.stack(result)


@torch.no_grad()
def evaluate(model, loader, device, target_scale):
    model.eval()
    losses, predictions, references = [], [], []
    for inputs, targets in loader:
        output = model(inputs.to(device)).float() * target_scale
        target = targets.to(device).float()
        losses.append((F.mse_loss(output, target, reduction='sum').item(), target.numel()))
        predictions.append(output.cpu())
        references.append(target.cpu())
    predictions = torch.cat(predictions)[:, 0].numpy()
    references = torch.cat(references)[:, 0].numpy()
    metrics = {'mse': sum(v for v, _ in losses) / sum(n for _, n in losses)}
    for name, metric in (('ssim', structural_similarity), ('psnr', peak_signal_noise_ratio)):
        values = []
        for gt, pred in zip(references, predictions):
            data_range = max(float(np.ptp(gt)), 1e-8)
            values.append(float(metric(gt, pred, data_range=data_range)))
        metrics[name] = float(np.mean(values))
    return metrics


@torch.no_grad()
def log_fbp_gt_alignment(writer, input_image, gt_image, step):
    """Display matched validation FBP and Mode2 GT for visual registration QA.

    Each image has its own display intensity scale: their physical/intensity
    units differ, and this panel is for checking *spatial* alignment only.
    """
    fbp = input_image.detach().cpu().float().numpy()
    gt = gt_image.detach().cpu().float().numpy()
    if fbp.shape != gt.shape:
        raise ValueError(f'FBP/GT alignment shapes differ: {fbp.shape} vs {gt.shape}')

    h, w = fbp.shape
    support = create_circular_mask(h, w, h // 2 - 10).astype(bool)

    def display_unit(image):
        vmax = max(float(np.quantile(image[support], 0.995)), 1e-8)
        return np.clip(image / vmax, 0.0, 1.0) * support

    fbp_display = display_unit(fbp)
    gt_display = display_unit(gt)
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    overlay[..., 0] = fbp_display  # FBP: red
    overlay[..., 1] = gt_display   # GT: green

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(fbp_display, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Mode1 FBP (display-normalized)')
    axes[1].imshow(gt_display, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Mode2 GT (display-normalized)')
    axes[2].imshow(overlay, vmin=0, vmax=1)
    axes[2].set_title('Overlay: red=FBP, green=GT, yellow=overlap')
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    writer.add_figure('Alignment/FBP_vs_Mode2_GT', fig, global_step=step)
    plt.close(fig)


@torch.no_grad()
def log_rotation_sweep(writer, input_image, gt_image, min_degrees, max_degrees, steps):
    """Plot every candidate FBP rotation against the unchanged GT at step 0."""
    if steps < 2 or min_degrees >= max_degrees:
        return
    fbp = input_image.detach().cpu().float().numpy()
    gt = gt_image.detach().cpu().float().numpy()
    h, w = fbp.shape
    support = create_circular_mask(h, w, h // 2 - 10).astype(bool)
    def display_unit(image):
        maximum = max(float(np.quantile(image[support], 0.995)), 1e-8)
        return np.clip(image / maximum, 0, 1) * support

    gt_display = display_unit(gt)
    fbp_display = display_unit(fbp)
    angles = np.linspace(min_degrees, max_degrees, steps)
    cols = min(4, steps)
    rows = int(np.ceil(steps / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows),
                             squeeze=False)
    for ax, angle in zip(axes.flat, angles):
        rotated = rotate(fbp_display, float(angle), reshape=False,
                         order=1, mode='constant', cval=0)
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = rotated * support
        rgb[..., 1] = gt_display
        ax.imshow(rgb, vmin=0, vmax=1)
        ax.set_title(f'FBP rotation {angle:+.2f}°')
        ax.axis('off')
    for ax in list(axes.flat)[len(angles):]:
        ax.axis('off')
    fig.suptitle('Red = rotated FBP | Green = unchanged Mode2 GT | Yellow = overlap')
    fig.tight_layout()
    writer.add_figure('Alignment/Rotation_Sweep', fig, global_step=0)
    plt.close(fig)


@torch.no_grad()
def log_multislice_rotation_comparison(writer, inputs, targets,
                                       val_start, val_end, count):
    """Side-by-side rotation overlays on multiple fixed validation slices."""
    if count <= 0:
        return
    slice_indices = np.linspace(val_start, val_end - 1,
                                min(count, val_end - val_start), dtype=int)
    angles = [0.0, 3.6, 4.0, 4.4]
    fig, axes = plt.subplots(len(slice_indices), len(angles),
                             figsize=(14, 3.5 * len(slice_indices)),
                             squeeze=False)
    for row, idx in enumerate(slice_indices):
        fbp = inputs[int(idx), 0].detach().cpu().float().numpy()
        gt = targets[int(idx), 0].detach().cpu().float().numpy()
        h, w = fbp.shape
        support = create_circular_mask(h, w, h // 2 - 10).astype(bool)

        def display_unit(image):
            vmax = max(float(np.quantile(image[support], 0.995)), 1e-8)
            return np.clip(image / vmax, 0, 1) * support

        fbp_display = display_unit(fbp)
        gt_display = display_unit(gt)
        for col, angle in enumerate(angles):
            candidate = rotate(fbp_display, angle, reshape=False,
                               order=1, mode='constant', cval=0) * support
            overlay = np.zeros((h, w, 3), dtype=np.float32)
            overlay[..., 0] = candidate
            overlay[..., 1] = gt_display
            axes[row, col].imshow(overlay, vmin=0, vmax=1)
            axes[row, col].set_title(f'Slice index {idx} | {angle:+.1f}°')
            axes[row, col].axis('off')
    fig.suptitle('Red = rotated FBP | Green = unchanged Mode2 GT | Yellow = overlap')
    fig.tight_layout()
    writer.add_figure('Alignment/Rotation_Comparison_Multiple_Slices',
                      fig, global_step=0)
    plt.close(fig)


@torch.no_grad()
def log_gt_rotation_mse(writer, inputs, targets, val_start, val_end,
                        count, steps, output_dir):
    """Compare FBP and rotated Mode2 GT; diagnostic only, not training loss.

    Independent robust display scaling is required because normalized FBP and
    Mode2 GT are in different units. Downsample to 256 for cheap angle sweeps;
    compute raw and smoothed MSE within the common interior circular ROI.
    """
    if count <= 0 or steps < 2:
        return
    indices = np.linspace(val_start, val_end - 1,
                          min(count, val_end - val_start), dtype=int)
    angles = np.linspace(-6.0, 6.0, steps)
    side = 256
    yy, xx = np.ogrid[:side, :side]
    roi = ((xx - side / 2) ** 2 + (yy - side / 2) ** 2
           <= (side * 0.42) ** 2)

    def display_normalize(array):
        image = resize(array, (side, side), preserve_range=True,
                       anti_aliasing=True).astype(np.float32)
        maximum = max(float(np.quantile(image[roi], 0.995)), 1e-8)
        return np.clip(image / maximum, 0, 1)

    raw_curves, smooth_curves = [], []
    for idx in indices:
        fbp = display_normalize(inputs[int(idx), 0].cpu().numpy())
        gt = display_normalize(targets[int(idx), 0].cpu().numpy())
        fbp_smooth = gaussian_filter(fbp, sigma=1.5)
        raw_values, smooth_values = [], []
        for angle in angles:
            rotated_gt = rotate(gt, float(angle), reshape=False,
                                order=1, mode='constant', cval=0)
            raw_values.append(float(np.mean((fbp[roi] - rotated_gt[roi]) ** 2)))
            gt_smooth = gaussian_filter(rotated_gt, sigma=1.5)
            smooth_values.append(float(np.mean(
                (fbp_smooth[roi] - gt_smooth[roi]) ** 2)))
        raw_curves.append(raw_values)
        smooth_curves.append(smooth_values)

    raw_curves = np.asarray(raw_curves)
    smooth_curves = np.asarray(smooth_curves)
    mean_raw, mean_smooth = raw_curves.mean(axis=0), smooth_curves.mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, curves, average, label in (
        (axes[0], raw_curves, mean_raw, 'Display-normalized MSE'),
        (axes[1], smooth_curves, mean_smooth, 'Smoothed display-normalized MSE'),
    ):
        for idx, curve in zip(indices, curves):
            ax.plot(angles, curve, alpha=0.5, label=f'Slice {idx}')
        ax.plot(angles, average, color='black', linewidth=2.5,
                label=f'Mean (minimum {angles[np.argmin(average)]:+.2f}°)')
        ax.axvline(0, color='gray', linestyle=':', linewidth=1)
        ax.set_xlabel('Rotation applied to Mode2 GT (degrees)')
        ax.set_ylabel('Mean squared difference inside circular ROI')
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    writer.add_figure('Alignment/MSE_vs_GT_Rotation', fig, global_step=0)
    plt.close(fig)

    with (output_dir / 'gt_rotation_mse.csv').open('w', newline='') as handle:
        table = csv.writer(handle)
        table.writerow(['gt_rotation_degrees', 'mean_raw_mse',
                        'mean_smoothed_mse'])
        for angle, raw_value, smooth_value in zip(angles, mean_raw, mean_smooth):
            table.writerow([float(angle), float(raw_value), float(smooth_value)])
    print(f'GT rotation MSE minima: raw={angles[np.argmin(mean_raw)]:+.2f}°, '
          f'smoothed={angles[np.argmin(mean_smooth)]:+.2f}° '
          '(GT is NOT rotated during training)', flush=True)


@torch.no_grad()
def diagnose_rigid_alignment(writer, inputs, targets, val_start, val_end,
                             count, output_dir):
    """Estimate FBP->GT rigid alignment for QA only; never alter model data.

    Correlate smoothed high-intensity anatomy on 224px thumbnails, rather than
    noisy FBP backgrounds. Estimate translations separately for each rotation.
    Results are exploratory: FBP/SIRT contrast and artifacts can bias them.
    """
    sample_positions = np.linspace(val_start, val_end - 1,
                                   min(count, val_end - val_start), dtype=int)
    reports = []
    size = 224
    yy, xx = np.ogrid[:size, :size]
    roi = (xx - (size - 1) / 2) ** 2 + (yy - (size - 1) / 2) ** 2 < (size * 0.38) ** 2

    def feature(image):
        image = resize(image, (size, size), anti_aliasing=True,
                       preserve_range=True).astype(np.float32)
        image = gaussian_filter(image, sigma=1.2)
        lo, hi = np.quantile(image[roi], [0.50, 0.995])
        feature_image = np.clip((image - lo) / max(hi - lo, 1e-8), 0, 1)
        return feature_image * roi

    def correlation(a, b):
        av, bv = a[roi], b[roi]
        av, bv = av - av.mean(), bv - bv.mean()
        return float(np.dot(av, bv) / max(np.linalg.norm(av) * np.linalg.norm(bv), 1e-8))

    for k, sample_index in enumerate(sample_positions):
        raw_fbp = inputs[int(sample_index), 0].numpy()
        raw_gt = targets[int(sample_index), 0].numpy()
        moving, fixed = feature(raw_fbp), feature(raw_gt)
        baseline = correlation(moving, fixed)

        best = (-np.inf, 0.0, np.zeros(2), moving)
        # Coarse and fine searches constrain rotation to +/-10 degrees.
        for angle in np.arange(-10.0, 10.01, 1.0):
            turned = rotate(moving, angle, reshape=False, order=1, mode='constant')
            displacement, _, _ = phase_cross_correlation(
                fixed, turned, upsample_factor=1)
            displacement = np.clip(displacement, -10, 10)
            aligned = shift(turned, displacement, order=1, mode='constant')
            score = correlation(aligned, fixed)
            if score > best[0]:
                best = (score, float(angle), displacement, aligned)
        coarse_angle = best[1]
        for angle in np.arange(max(-10, coarse_angle - 1),
                               min(10, coarse_angle + 1) + 0.001, 0.25):
            turned = rotate(moving, angle, reshape=False, order=1, mode='constant')
            displacement, _, _ = phase_cross_correlation(
                fixed, turned, upsample_factor=2)
            displacement = np.clip(displacement, -10, 10)
            aligned = shift(turned, displacement, order=1, mode='constant')
            score = correlation(aligned, fixed)
            if score > best[0]:
                best = (score, float(angle), displacement, aligned)

        best_score, angle, displacement, aligned = best
        scale_y = raw_gt.shape[0] / size
        scale_x = raw_gt.shape[1] / size
        report = {
            'slice_array_index': int(sample_index),
            'rotation_degrees_FBP_to_GT': angle,
            'shift_y_pixels_FBP_to_GT': float(displacement[0] * scale_y),
            'shift_x_pixels_FBP_to_GT': float(displacement[1] * scale_x),
            'correlation_before': baseline,
            'correlation_after': best_score,
            'note': 'Diagnostic thumbnail registration; no training tensors changed',
        }
        reports.append(report)
        print('Alignment diagnostic:', report, flush=True)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, candidate, title in zip(
            axes, (moving, aligned),
            (f'Before (corr={baseline:.3f})',
             f'After (corr={best_score:.3f}, rotation={angle:+.2f} deg)')
        ):
            rgb = np.zeros((size, size, 3), dtype=np.float32)
            rgb[..., 0] = candidate
            rgb[..., 1] = fixed
            ax.imshow(rgb)
            ax.set_title(title)
            ax.axis('off')
        fig.tight_layout()
        writer.add_figure(f'Alignment/Registration_slice_{int(sample_index)}',
                          fig, global_step=0)
        plt.close(fig)

    (output_dir / 'alignment_diagnostics.json').write_text(
        json.dumps(reports, indent=2))


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.eval_every < 1 or args.save_every < 0:
        raise ValueError('Invalid training, batch, evaluation or snapshot interval')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    sinogram_dir = args.sinogram_dir or f'../../all_sinograms_{args.mode}'
    reference_dir = args.reference_dir or f'../../all_reconstructions_{args.reference_mode}'
    experiment_name = (
        f'Supervised_loss_MSE_image_lr_{args.learning_rate}_angles_{args.angles}'
        f'_mode_{args.mode}_reference_{args.reference_mode}_scaledGT_GTrotm3p8'
    )
    output_dir = (Path(args.output_dir) if args.output_dir else
                  Path(f'../outputs_revision/weights_paper_{args.noise_intensity}_Supervised_{args.mode}')
                  / experiment_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Same parent layout as run_2detect, with Supervised in place of S2I/P2P.
    Path(f'../weights_revision_{args.mode}/{experiment_name}').mkdir(parents=True, exist_ok=True)
    if args.correlated_noise:
        tb_root = Path(f'../tensorboards_revision/tensorboard_correlated_noise_{args.angles}')
    else:
        tb_root = Path(
            f'../tensorboards_revision/tensorboard_ii_{args.angles}_{args.noise_intensity}'
            f'_random_{args.random_mask}_normalized_{args.mode}_2xdown_s'
        )
    tb_dir = tb_root / experiment_name

    sinos = load_sinograms_to_tensor(sinogram_dir, nr_angles=args.angles)
    targets = load_reconstructions_to_tensor(reference_dir)
    if sinos is None or targets is None or len(sinos) != len(targets):
        raise ValueError('Mode1 sinograms and Mode2 targets must have the same nonzero slice count')
    n = len(sinos)
    val_end = args.val_start + args.val_count
    sep_end = val_end + args.sep_count
    if not (0 < args.val_start and args.val_count > 0 and args.sep_count > 0
            and sep_end <= args.test_start < n):
        raise ValueError('Training, validation, SEP and test splits must be disjoint and nonempty')

    # The original training loader uses numerically sorted slices from each folder.
    # Input is one full-angle normalized FDK with the same circular image
    # support as the S2I_ds validation FDK (no sinogram subsampling).
    reconstructor = Proj2Proj(device=str(device))
    inputs = prepare_fdk(sinos.unsqueeze(1), reconstructor)
    original_validation_gt = targets[args.val_start].clone()
    # Apply the chosen fixed rotation to supervised Mode2 targets only.
    # Neither input projections nor LION reconstruction geometry are changed.
    rotated_targets = torch.empty_like(targets, dtype=torch.float32)
    for target_index in range(len(targets)):
        rotated_targets[target_index] = torch.from_numpy(
            rotate(targets[target_index].detach().cpu().numpy(), -3.8,
                   reshape=False, order=1, mode='constant', cval=0).copy()
        ).float()
    targets = rotated_targets
    targets = targets.unsqueeze(1).float()
    if inputs.shape != targets.shape:
        raise ValueError(f'Input shape {inputs.shape} != target shape {targets.shape}')
    if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise ValueError('Non-finite values in inputs or targets')
    # Scale the *training targets only* into the sigmoid's useful [0,1] range.
    # The factor must never be fitted on validation, SEP or test references.
    train_targets = targets[:args.val_start]
    if train_targets.min().item() < 0:
        raise ValueError('Negative Mode2 values are incompatible with the unchanged sigmoid UNet')
    target_scale = float(train_targets.max().item())
    if target_scale <= 1e-12:
        raise ValueError('Training Mode2 targets are zero or effectively zero')
    print(f'Training-only Mode2 target scale: {target_scale:.9g}', flush=True)
    print(f'Training targets range: [{train_targets.min().item():.9g}, '
          f'{train_targets.max().item():.9g}]', flush=True)
    del sinos, reconstructor

    def loader(start, stop, shuffle=False):
        return DataLoader(TensorDataset(inputs[start:stop], targets[start:stop]),
                          batch_size=args.batch_size, shuffle=shuffle)

    train_loader = loader(0, args.val_start, True)
    val_loader = loader(args.val_start, val_end)
    test_loader = loader(args.test_start, n)
    # SEP remains unused: supervised targets already have their original intensity units.
    model = UNet(in_channels=1, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    writer = SummaryWriter(log_dir=str(tb_dir))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    raw_fbp = inputs[args.val_start, 0].numpy()
    support = create_circular_mask(*raw_fbp.shape, raw_fbp.shape[0] // 2 - 10).astype(bool)
    def display_unit_for_check(img):
        scale = max(float(np.quantile(img[support], 0.995)), 1e-8)
        return np.clip(img / scale, 0, 1) * support
    fbp_display = display_unit_for_check(raw_fbp)
    for ax, gt, label in zip(
        axes, (original_validation_gt.numpy(), targets[args.val_start, 0].numpy()),
        ('Original GT', 'GT rotated -3.8 degrees')
    ):
        overlay = np.zeros((*fbp_display.shape, 3), dtype=np.float32)
        overlay[..., 0] = fbp_display
        overlay[..., 1] = display_unit_for_check(gt)
        ax.imshow(overlay)
        ax.set_title(label)
        ax.axis('off')
    fig.tight_layout()
    writer.add_figure('Alignment/GT_Before_After_Correction', fig, global_step=0)
    plt.close(fig)
    # Fixed held-out validation slice; log once because input and GT do not
    # change during supervised training.
    log_fbp_gt_alignment(writer, inputs[args.val_start, 0],
                         targets[args.val_start, 0], step=0)
    log_rotation_sweep(writer, inputs[args.val_start, 0],
                       targets[args.val_start, 0],
                       args.rotation_sweep_min, args.rotation_sweep_max,
                       args.rotation_sweep_steps)
    log_multislice_rotation_comparison(writer, inputs, targets,
                                       args.val_start, val_end,
                                       args.rotation_compare_slices)
    log_gt_rotation_mse(writer, inputs, targets, args.val_start, val_end,
                        args.rotation_compare_slices, args.rotation_mse_steps,
                        output_dir)
    if args.alignment_slices > 0:
        diagnose_rigid_alignment(writer, inputs, targets, args.val_start,
                                 val_end, args.alignment_slices, output_dir)
    config = vars(args) | {'sinogram_dir': sinogram_dir, 'reference_dir': reference_dir,
                           'mode2_target_rotation_degrees': -3.8,
                           'input_normalization': 'FDK(raw Mode1) / max(FDK(raw Mode1), 1e-8)',
                           'loss': 'MSE_on_train_max_scaled_Mode2', 'sep_used': False,
                           'target_scale': target_scale,
                           'prediction_original_units': 'UNet(FDK_input) * target_scale',
                           'train_range': [0, args.val_start],
                           'val_range': [args.val_start, val_end],
                           'sep_range': [val_end, sep_end],
                           'test_range': [args.test_start, n]}
    (output_dir / 'config.json').write_text(json.dumps(config, indent=2))
    best_scores = {'mse': float('inf'), 'ssim': float('-inf'), 'psnr': float('-inf')}
    best_path = output_dir / 'best_validation_mse.pth'

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, pixels = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(x).float()
                ## we scale the target 
                loss = F.mse_loss(prediction, y / target_scale)
                loss.backward()
                optimizer.step()
                total += loss.item() * y.numel()
                pixels += y.numel()
            train_mse = total / pixels
            # Log both the numerically well-conditioned training loss and
            # its equivalent MSE in the original Mode2 intensity units.
            writer.add_scalar('Train/MSE_scaled', train_mse, epoch)
            writer.add_scalar('Train/MSE', train_mse * target_scale ** 2, epoch)
            if args.save_every and epoch % args.save_every == 0:
                torch.save(model.state_dict(), output_dir / f'checkpoint_epoch_{epoch}.pth')
            if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
                val = evaluate(model, val_loader, device, target_scale)
                for metric, value in val.items():
                    writer.add_scalar(f'Validation/{metric.upper()}', value, epoch)
                # Same held-out validation slice at every evaluation step.
                with torch.no_grad():
                    example_input = inputs[args.val_start:args.val_start + 1].to(device)
                    prediction_unit = model(example_input).float().cpu()[0, 0]
                prediction_original = prediction_unit * target_scale
                gt_example = targets[args.val_start, 0]
                input_example = inputs[args.val_start, 0]
                display_max = max(float(torch.quantile(gt_example.flatten(), 0.995)), 1e-8)
                writer.add_image('Reconstruction/Mode2_Ground_Truth',
                                 (gt_example / display_max).clamp(0, 1).unsqueeze(0), epoch)
                writer.add_image('Reconstruction/UNet_Prediction',
                                 (prediction_original / display_max).clamp(0, 1).unsqueeze(0), epoch)
                writer.add_image('Reconstruction/Normalized_FDK_Input',
                                 input_example.clamp(0, 1).unsqueeze(0), epoch)
                for stat, value in (
                    ('min', prediction_original.min()),
                    ('max', prediction_original.max()),
                    ('mean', prediction_original.mean()),
                    ('std', prediction_original.std()),
                ):
                    writer.add_scalar(f'OutputDiagnostics/{stat}', value.item(), epoch)
                for metric in ('mse', 'ssim', 'psnr'):
                    value = val[metric]
                    if not np.isfinite(value):
                        continue
                    improved = (value < best_scores[metric] if metric == 'mse'
                                else value > best_scores[metric])
                    if improved:
                        best_scores[metric] = value
                        checkpoint = output_dir / f'best_validation_{metric}.pth'
                        torch.save(model.state_dict(), checkpoint)
                        (output_dir / f'best_validation_{metric}.json').write_text(
                            json.dumps({'checkpoint': checkpoint.name, 'epoch': epoch,
                                        'selection_metric': metric, 'selection_score': value,
                                        'validation': val, 'target_scale': target_scale,
                                        'global_factor': target_scale}, indent=2))
                        print(f'New best validation {metric.upper()}: {value:.7g} '
                              f'(epoch {epoch})', flush=True)
                print(f'Epoch {epoch}: train MSE={train_mse * target_scale ** 2:.7g}, '
                      f'val MSE={val["mse"]:.7g}, '
                      f'SSIM={val["ssim"]:.5f}, PSNR={val["psnr"]:.3f}', flush=True)

        # Test data is accessed only after checkpoint selection on validation.
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        test = evaluate(model, test_loader, device, target_scale)
        with (output_dir / 'final_test_metrics.csv').open('w', newline='') as fh:
            csv_writer = csv.DictWriter(fh, fieldnames=['method', 'SSIM', 'PSNR', 'MSE', 'global_factor'])
            csv_writer.writeheader()
            csv_writer.writerow({'method': 'Supervised_FDK_UNet', 'SSIM': test['ssim'],
                                 'PSNR': test['psnr'], 'MSE': test['mse'],
                                 'global_factor': target_scale})
        print(f'FINAL TEST (best validation MSE): {test}', flush=True)
        print(f'Weights and metrics: {output_dir}', flush=True)
        print(f'TensorBoard: {tb_dir}', flush=True)
    finally:
        writer.close()


if __name__ == '__main__':
    main()