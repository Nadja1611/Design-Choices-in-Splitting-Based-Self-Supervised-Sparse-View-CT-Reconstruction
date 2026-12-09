# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 14:43:48 2025

@author: Web Lab
"""

# %%
import torch
import cv2 as cv
import os
import matplotlib.pyplot as plt
import torch.optim as optim
import sys
import skimage.metrics as skm
from skimage.data import shepp_logan_phantom
import logging
import numpy as np
from tomosipo.torch_support import (
    to_autograd,
)
import lpips
from models_2detect import *
from torch.optim import lr_scheduler
from torch.utils.data import TensorDataset, DataLoader
from itertools import combinations
import LION.CTtools.ct_utils as ct
from ts_algorithms import fbp, tv_min2d
import LION.CTtools.ct_geometry as ctgeo
from skimage.transform import rescale, resize
import skimage
import argparse
from scipy.ndimage import gaussian_filter, rotate
from torchvision import transforms
import gc
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from utils_2detect_ds import *
from torch.utils.tensorboard import SummaryWriter



# %%
parser = argparse.ArgumentParser(
    description="Arguments for segmentation network.", add_help=False
)
parser.add_argument(
    "-l",
    "--loss_variant",
    type=str,
    help="which loss variant should be used? Options are MSE_data, MSE_image, Sobolev_data",
    default="Sobolev_data",
)

parser.add_argument(
    "-a",
    "--a",
    type=float,
    help="parameter a in sobolev norm",
    default=10000.0,
)
parser.add_argument(
    "-s",
    "--s",
    type=float,
    help="parameter s in sobolev norm",
    default=1.,
)


parser.add_argument(
    "-gaussian_noise_std",
    "--gaussian_noise_std",
    type=float,
    help="The power of noise that is added to the data",
    default=.1,
)
parser.add_argument(
    "-angles",
    "--angles",
    type=int,
    help="number of prosqueuejection angles sinogram",
    default=16,
)

parser.add_argument(
    "-lr",
    "--learning_rate",
    type=float,
    help="which learning rate should be used",
    default=1e-4,
)


parser.add_argument(
    "-noise_intensity",
    "--noise_intensity",
    type=float,
    help="The power of noise that is added to the data",
    default=2.,
)


parser.add_argument(
    "--correlated_noise",
    action="store_true",
    help="Enable correlated Poisson noise via 1D convolution along angle dimension"
)

parser.add_argument(
    "-method",
    "--method",
    type = str,
    help="choose splitting that should be used, S2I , P2P, S2I_ds are the options",
    default = "S2I")


parser.add_argument(
    "-device",
    "--device",
    type = str,
    help="choose the device which is used for training",
    default = "cuda:0")

parser.add_argument(
    "-batch_size",
    "--batch_size",
    type = int,
    help="batch size used for training",
    default = 32)

parser.add_argument(
    "-grid_size",
    "--grid_size",
    type=int,
    nargs="+",          # allow one or more ints
    help="grid size (either one number or multiple for random choice)",
    default=[3]
)


parser.add_argument(
    "-use_2detect",
    "--use_2detect",
    type = bool,
    help = "do we work with 2detect data?",
    default = True)


parser.add_argument(
    "-mode",
    "--mode",
    type = str,
    help="which mode of 2detect data should be used, mode1 or mode2",
    default = "mode1")

parser.add_argument('--reference_mode', type=str, default='mode2',
                    help='Reference reconstruction directory (Mode2); never used for input scaling')
parser.add_argument('--sinogram_dir', default=None,
                    help='Optional explicit directory containing Mode1 sinograms (recommended: verified export)')
parser.add_argument('--reference_dir', default=None,
                    help='Optional explicit directory containing verified Mode2 references')

parser.add_argument(
    "-i", "--fill_zeros",
    action="store_true",
    help="enable interpolation in angular direction"
)

parser.add_argument(
    "-r", "--random_mask",
    action="store_true",
    help="enable random masking"
)



parser.add_argument('--val_start', type=int, default=100)
parser.add_argument('--val_count', type=int, default=50)
parser.add_argument('--sep_count', type=int, default=20)
parser.add_argument('--test_start', type=int, default=950)
parser.add_argument('--eval_every', type=int, default=10)
parser.add_argument('--supervised_eval_every', type=int, default=10,
                    help='SEP-calibrated Mode2 validation SSIM/PSNR checkpoint interval')
parser.add_argument('--save_every', type=int, default=100,
                    help='Save permanent network-weight snapshots every N epochs; 0 disables')
parser.add_argument('--yunker_partitions', type=int, default=100,
                    help='Maximum deterministic partitions for Yunker scores; default uses all')
parser.add_argument('--yunker_start_epoch', type=int, default=1000,
                    help='First completed epoch eligible for saving Yunker best checkpoints')
parser.add_argument('--shared_calibration_json', default=None,
                    help='Existing calibration.json from a predetermined reference run; '
                         'reuse its factor identically across independently trained methods')





'>>-------------------------------------------------------------------------<<'
' Parse arguments and set random seed'
'>>-------------------------------------------------------------------------<<'

torch.manual_seed(0)

args = parser.parse_args()
if args.eval_every <= 0 or args.supervised_eval_every <= 0:
    raise ValueError('eval_every and supervised_eval_every must be positive')
if args.supervised_eval_every % args.eval_every != 0:
    raise ValueError('supervised_eval_every must be a multiple of eval_every')
if args.mode != 'mode1' or args.reference_mode != 'mode2':
    raise ValueError('This 2DeteCT comparison requires Mode1 inputs and Mode2 references')

if args.method == 'S2I':
    N2I = Sparse2Inverse_p2p(random=args.random_mask, grid_size=args.grid_size,
                             fill_zeros=args.fill_zeros, device=args.device)
elif args.method == 'P2P':
    N2I = Proj2Proj(random=args.random_mask, grid_size=args.grid_size,
                    fill_zeros=args.fill_zeros, device=args.device)
elif args.method == 'S2I_ds':
    N2I = Sparse2Inverse_ds_all_combinations(
        random=args.random_mask, grid_size=args.grid_size,
        fill_zeros=args.fill_zeros, device=args.device)
else:
    raise ValueError('Supported methods: S2I, P2P, S2I_ds')

is_double_split = args.method == 'S2I_ds'
average_validator = validate_average_ds if is_double_split else validate_average
invariant_validator = validate_P_invariant_doublesplit if is_double_split else validate_P_invariant

number_angles = args.angles
device = args.device
loss_variant = args.loss_variant
batch_size = args.batch_size

mode = args.mode
print('random and fill', args.random_mask, args.fill_zeros, flush = True)

'>>-------------------------------------------------------------------------<<'
' Loading and augmenting image data. Computing sinograms'
'>>-------------------------------------------------------------------------<<'
if args.use_2detect:

    path_sinos = args.sinogram_dir or rf"../../all_sinograms_{mode}"
    print(path_sinos, flush = True)
    sinograms = load_sinograms_to_tensor(path_sinos, nr_angles = args.angles)
    sinograms = sinograms.unsqueeze(1)
    print(sinograms.shape, flush = True)
    total = len(sinograms)
    val_end = args.val_start + args.val_count
    sep_end = val_end + args.sep_count
    if not (0 < args.val_start and args.val_count > 0 and args.sep_count > 0
            and sep_end <= args.test_start < total):
        raise ValueError('Training, validation, SEP, and test intervals must be disjoint and nonempty')
    sinograms_test = sinograms[args.test_start:]
    sinograms_val = sinograms[args.val_start:val_end]
    sinograms_sep = sinograms[val_end:sep_end]
    sinograms = sinograms[:args.val_start]


    path_reco = args.reference_dir or rf"../../all_reconstructions_{args.reference_mode}"
    # Only load the references needed for the experiment.
    reference_indices = (
        list(range(sep_end))
        + list(range(args.test_start, total))
    )

    images = load_reconstructions_to_tensor(
        path_reco,
        indices=reference_indices
    )

    # Align Mode2 references for supervised stopping, calibration and metrics;
    # leave projection-space self-supervised training entirely unchanged.
    rotated_images = torch.empty_like(images, dtype=torch.float32)
    for image_index in range(len(images)):
        rotated_images[image_index] = torch.from_numpy(
            rotate(images[image_index].detach().cpu().numpy(), -3.8,
                   reshape=False, order=1, mode='constant', cval=0).copy()
        ).float()
    images = rotated_images

    images_training = images[:args.val_start]
    images_val = images[args.val_start:val_end]
    images_sep = images[val_end:sep_end]
    images_test = images[sep_end:]
    print('NR of images ', images_training.shape, images_test.shape, flush = True)

    del(images)
else:
    raise ValueError('The original code only supports 2detect data; no other dataset loader was provided')
'>>-------------------------------------------------------------------------<<'
' Adding noise to the projection data'
'>>-------------------------------------------------------------------------<<'


proj_noisy = sinograms
proj_noisy_test = sinograms_test

'>>-------------------------------------------------------------------------<<'
' Generating dataset'
'>>-------------------------------------------------------------------------<<'
if args.use_2detect:
    # --- 1. Ensure both Tensors are 4D [N, 1, H, W] ---
    # (Assuming images and sinograms are loaded as shown in your previous snippet)
    # FDK-based normalizers use measured sinograms only, never Mode2 images.
    proj_noisy = normalize_sinograms_by_fdk(sinograms, N2I)
    proj_noisy_val = normalize_sinograms_by_fdk(sinograms_val, N2I)
    proj_noisy_sep = normalize_sinograms_by_fdk(sinograms_sep, N2I)
    proj_noisy_test = normalize_sinograms_by_fdk(sinograms_test, N2I)
    # Keep Mode2 in original units for reference-only validation/calibration.


    # --- 4. Create Datasets ---
    dataset = torch.utils.data.TensorDataset(
        proj_noisy, images_training.squeeze()
    )

    dataset_test = torch.utils.data.TensorDataset(
        proj_noisy_test, images_test.squeeze()
    )
    dataset_val = torch.utils.data.TensorDataset(proj_noisy_val, images_val)
    dataset_sep = torch.utils.data.TensorDataset(proj_noisy_sep, images_sep)

    print('Normalized training images shape:', images_training.shape, flush=True)
    print('Normalized training sinograms shape:', proj_noisy.shape, flush=True)




Data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
Data_loader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=False)
if args.use_2detect:
    Data_loader_val = DataLoader(dataset_val, batch_size=batch_size, shuffle=False)
    Data_loader_sep = DataLoader(dataset_sep, batch_size=batch_size, shuffle=False)
    # No global intensity factor is needed for training or checkpoint selection.
    # It is fitted AFTER choosing the checkpoint, on SEP network predictions.
    global_factor = 1.0
else:
    Data_loader_val = Data_loader_test  # Synthetic-data compatibility only.
    global_factor = 1.0


'>>-------------------------------------------------------------------------<<'
'Define training details and prepare output folders / tensorboard'
'>>-------------------------------------------------------------------------<<'

N_epochs = 10000 if is_double_split else 6000



learning_rate = args.learning_rate

if args.correlated_noise:
    if 'Sobo' in args.loss_variant:
        experiment_name = (
        f"{args.method}_gridsize_{args.grid_size}_loss_"
        f"{args.loss_variant}_a_{args.a}_s_{args.s}"
        f"lr_{args.learning_rate}_angles_{args.angles}_random_mask_{args.random_mask}_interpolate_{args.fill_zeros}_noisetype_{args.correlated_noise}_gaussian_std_{args.gaussian_noise_std}"
    )
    else:
        experiment_name = (
        f"{args.method}_gridsize_{args.grid_size}_loss_one_grad_step_"
        f"{args.loss_variant}_"
        f"lr_{args.learning_rate}_angles_{args.angles}_random_mask_{args.random_mask}_interpolate_{args.fill_zeros}_noisetype_{args.correlated_noise}_gaussian_std_{args.gaussian_noise_std}"
    )


else:
    if 'Sobo' in args.loss_variant:
        experiment_name = (
        f"{args.method}_gridsize_{args.grid_size}_loss_"
        f"{args.loss_variant}_a_{args.a}_s_{args.s}"
        f"lr_{args.learning_rate}_angles_{args.angles}_random_mask_{args.random_mask}_interpolate_{args.fill_zeros}_intensity_{args.noise_intensity}"
    )
    else:
        experiment_name = (
        f"{args.method}_gridsize_{args.grid_size}_loss_one_grad_step_"
        f"{args.loss_variant}_"
        f"lr_{args.learning_rate}_angles_{args.angles}_random_mask_{args.random_mask}_interpolate_{args.fill_zeros}_intensity_{args.noise_intensity}"
    )


# Define output path
newpath = os.path.join(f"../weights_revision_{mode}/", experiment_name)
weights_dir = os.path.join(f"../outputs_revision/weights_paper_{args.noise_intensity}_s2i_{mode}", experiment_name)
# Define TensorBoard log path
if args.correlated_noise:
    writer = SummaryWriter(log_dir=os.path.join(f"../tensorboards_revision/tensorboard_correlated_noise_{args.angles}", experiment_name))

else:
    writer = SummaryWriter(log_dir=os.path.join(f"../tensorboards_revision/tensorboard_ii_{args.angles}_{args.noise_intensity}_random_{args.random_mask}_normalized_{mode}_2xdown_s", experiment_name))

if not os.path.exists(newpath):
    os.makedirs(newpath)
if not os.path.exists(weights_dir):
    os.makedirs(weights_dir)

print('Training with loss variant: ', loss_variant)

'>>-------------------------------------------------------------------------<<'
' Define model and optimizer'
'>>-------------------------------------------------------------------------<<'

N2I_optimizer = optim.Adam(N2I.net_denoising.parameters(), lr=learning_rate)


lpips_fn = lpips.LPIPS(net='alex').to(N2I.device)
lpips_fn.eval()
# Initialize lists for tracking performance
l2_list, all_MSEs, all_ssim, all_psnr, all_mse =[], [], [], [], []

all_ssim_p2p, all_psnr_p2p, all_mse_p2p = [], [], []
all_ssim_s2i, all_psnr_s2i, all_mse_s2i = [], [], []
all_ssim_ii, all_psnr_ii, all_mse_ii = [], [], []

all_lpips_p2p, all_lpips_s2i, all_lpips_ii = [], [], []
best_lpips_p2p, best_lpips_s2i, best_lpips_ii = float("inf"), float("inf"), float("inf")

max_ssim_p2p, max_psnr_p2p = 0, 0
max_ssim_s2i, max_psnr_s2i = 0, 0
max_ssim_ii, max_psnr_ii = 0, 0

old_ssim_p2p, old_psnr_p2p = 0, 0
old_ssim_s2i, old_psnr_s2i = 0, 0
old_ssim_ii, old_psnr_ii = 0, 0


# Enable mixed precision training 
scaler = torch.cuda.amp.GradScaler()

old_psnr = 0.1
old_ssim = 0.1
last_supervised_factor = None  # Only used for calibrated TensorBoard figures.

# Independent checkpoint tracks on the held-out validation subset.
best_selection_scores = {}
selection_directions = {
    'heldout_self_supervised_loss': 'min',
    'yunker_absolute_error': 'min',
    'yunker_squared_error': 'min',
    'yunker_ssim': 'max',
    'yunker_psnr': 'max',
}


def fit_sep_network_factor():
    """One LS factor fitted on SEP network outputs across all inference variants."""
    numerator, denominator = 0.0, 0.0
    for infer_fn in (validate_direct, average_validator, invariant_validator):
        with torch.no_grad():
            preds, _, refs, _ = infer_fn(Data_loader_sep, N2I)
        r = preds[:, 0].detach().cpu().double()
        g = refs.detach().cpu().double().squeeze()
        numerator += float((r * g).sum())
        denominator += float((r * r).sum())
        del preds, refs
    if denominator <= 1e-12:
        raise RuntimeError('Cannot calibrate zero SEP network outputs')
    return numerator / denominator


def save_if_better(name, value, epoch, calibration_factor=None):
    if not np.isfinite(value):
        return
    direction = selection_directions.get(name.removesuffix('_from1000'), 'max')
    previous = best_selection_scores.get(name)
    if previous is not None and not (value < previous if direction == 'min' else value > previous):
        return
    best_selection_scores[name] = value
    checkpoint = os.path.join(weights_dir, f'best_{name}.pth')
    torch.save(N2I.net_denoising.state_dict(), checkpoint)
    if name.startswith('yunker_'):
        import json
        with open(os.path.join(weights_dir, f'best_{name}.json'), 'w') as info_file:
            json.dump({'checkpoint': os.path.basename(checkpoint),
                       'epoch': epoch + 1,
                       'metric': name.removeprefix('yunker_'),
                       'score': float(value),
                       'selection': direction}, info_file, indent=2)
    elif calibration_factor is not None:
        import json
        with open(os.path.join(weights_dir, f'best_{name}.json'), 'w') as factor_file:
            json.dump({'checkpoint': os.path.basename(checkpoint),
                       'epoch': epoch, 'sep_network_factor': calibration_factor},
                      factor_file, indent=2)
    writer.add_scalar(f'CheckpointSelection/{name}', value, epoch)
    print(f'Saved {checkpoint}: epoch={epoch}, score={value:.8g}', flush=True)

'>>-------------------------------------------------------------------------<<'
' Training loop'
'>>-------------------------------------------------------------------------<<'
########################### Now training starts ##############
for epoch in range(N_epochs):
    running_loss = 0
    running_L2_loss = 0
    iteration = 0
    for sinos, ims in Data_loader:
        N2I_optimizer.zero_grad()
        if is_double_split:
            # Preserve the original double-split training: independent random
            # angular and detector partitions, two passes, summed masked losses.
            grid = N2I.grid_size
            grid = grid[0] if isinstance(grid, (list, tuple)) else grid
            phases = grid ** 2
            iteration_theta = torch.randint(phases, (1,)).item()
            iteration_s = torch.randint(phases, (1,)).item()
            reco_theta, reco_s, target, sinos, mask_theta, mask_s = (
                N2I.prepare_batch(sinos, iteration_theta, iteration_s)
            )
            sinos = sinos.to(N2I.device)
            target = target.to(N2I.device)
            output_reco_theta, output_sino_theta = N2I.forward(
                reco_theta.to(N2I.device), sinos)
            output_reco_s, output_sino_s = N2I.forward(
                reco_s.to(N2I.device), sinos)
            b = sinos.shape[0]
            theta_mask = mask_theta.unsqueeze(1).expand(b, -1, -1, -1).to(N2I.device)
            detector_mask = mask_s.unsqueeze(1).expand(b, -1, -1, -1).to(N2I.device)
            if args.loss_variant == 'Sobolev_data':
                loss_theta = sobolev_norm_fourier(
                    output_sino_theta * theta_mask, sinos * theta_mask,
                    s=args.s, a=args.a)
                loss_s = sobolev_norm_fourier(
                    output_sino_s * detector_mask, sinos * detector_mask,
                    s=args.s, a=args.a)
            else:
                loss_theta = torch.nn.functional.mse_loss(
                    output_sino_theta * theta_mask, sinos * theta_mask)
                loss_s = torch.nn.functional.mse_loss(
                    output_sino_s * detector_mask, sinos * detector_mask)
            loss = loss_theta + loss_s
            output_reco = 0.5 * (output_reco_theta + output_reco_s)
            with torch.no_grad():
                l2_loss = torch.nn.functional.mse_loss(output_reco.float(), target.float())
            scaler.scale(loss).backward()
            scaler.step(N2I_optimizer)
            scaler.update()
            running_loss += loss.item()
            running_L2_loss += l2_loss.item()
            continue

        recos, sinos, masks = N2I.prepare_batch(sinos, iteration)

        ##### in proj2proj , the ith pixel t be pertrubed is selected modulo number of iteratins if iteration = 17 then 17 mod 16 = 1
        iteration += 1 
        loss_mask = masks

        # input_x corresponds to \tilde{x}_{J^C} in paper,
        # mean is taken over three images in our case)
        # target is \tilde{x}_J, as |J| = 1 , no mean required
        target = recos[:, 0].unsqueeze(1).to(N2I.device)
        'apply the network'

        output_reco, output_sino = N2I.forward(recos.to(N2I.device), sinos)
        loss_mask = loss_mask.float().to(N2I.device)

        B = output_sino.shape[0]
        loss_mask = loss_mask.unsqueeze(1)        # [1, 1, 336, 64]
        loss_mask = loss_mask.repeat(B, 1, 1, 1)  # [B, 1, 336, 64]
        
        if args.loss_variant == 'Sobolev_data':
            print('sobolev loss is used!!! ', flush = True)
            loss = sobolev_norm_fourier(
            output_sino.float() * loss_mask,
            sinos.float().to(N2I.device) * loss_mask, s = args.s, a = args.a
        )            
        else:  
            loss = torch.nn.functional.mse_loss(
            output_sino.float() * loss_mask,
            sinos.float().to(N2I.device) * loss_mask,
        )
            

        with torch.no_grad():
            l2_loss = torch.nn.functional.mse_loss(
                output_reco.float(), target.float().to(device)
            )

        scaler.scale(loss).backward()
        scaler.step(N2I_optimizer)
        scaler.update()
        #loss.backward()
        #N2I_optimizer.step()
        running_loss += loss.item()
        running_L2_loss += l2_loss.item()
        
    l2_list.append(running_loss)

    # Permanent snapshots are independent of all validation/stopping metrics.
    # Epoch numbers in filenames are 1-based: 100, 200, 300, ...
    if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
        snapshot_path = os.path.join(weights_dir, f'checkpoint_epoch_{epoch + 1}.pth')
        torch.save(N2I.net_denoising.state_dict(), snapshot_path)
        print(f'Saved periodic checkpoint: {snapshot_path}', flush=True)



    if not is_double_split:
        del recos, output_reco, output_sino, sinos, loss_mask
    torch.cuda.empty_cache()
            
    '**---------------------------------------------------------------------**'
    ' Validation of the model'
    '**---------------------------------------------------------------------**'
   
    if epoch % args.eval_every == 0:

        full_recos_p2p, MSEs_p2p, Ims_p2p, Recos_p2p = validate_direct(Data_loader_val, N2I)
        full_recos_s2i, MSEs_s2i, Ims_s2i, Recos_s2i = average_validator(Data_loader_val, N2I)
        full_recos_ii, MSEs_ii, Ims_ii, Recos_ii = invariant_validator(Data_loader_val, N2I)


    '**---------------------------------------------------------------------**'
    ' Compute validation metrics and solve the model weights'
    '**---------------------------------------------------------------------**'
    
    if epoch % args.eval_every == 0:

        mean_ssim_p2p, mean_psnr_p2p, mean_mse_p2p = compute_validation_metrics(full_recos_p2p, Ims_p2p, global_factor)
        mean_ssim_s2i, mean_psnr_s2i, mean_mse_s2i = compute_validation_metrics(full_recos_s2i, Ims_s2i, global_factor)
        mean_ssim_ii, mean_psnr_ii, mean_mse_ii = compute_validation_metrics(full_recos_ii, Ims_ii, global_factor)

        # SUPERVISED checkpoint selection: SEP calibrates intensity, validation
        # Mode2 supplies SSIM/PSNR. These are disjoint from FINAL TEST references.
        # Refit a single pooled factor for each candidate epoch; no per-slice
        # or per-inference-method factor is allowed.
        if args.use_2detect and epoch % args.supervised_eval_every == 0:
            supervised_factor = fit_sep_network_factor()
            last_supervised_factor = supervised_factor
            print(f'[Epoch {epoch + 1}] Common SEP network factor: '
                  f'{supervised_factor:.12g}', flush=True)
            writer.add_scalar('SupervisedValidation/SEP_GlobalFactor', supervised_factor, epoch)
            for variant, predictions, references in (
                ('P2P', full_recos_p2p, Ims_p2p),
                ('S2I', full_recos_s2i, Ims_s2i),
                ('II', full_recos_ii, Ims_ii),
            ):
                calibrated_ssim, calibrated_psnr, calibrated_mse = compute_validation_metrics(
                    predictions, references, supervised_factor
                )
                writer.add_scalar(f'SupervisedValidation/{variant}_SSIM', calibrated_ssim, epoch)
                writer.add_scalar(f'SupervisedValidation/{variant}_PSNR', calibrated_psnr, epoch)
                writer.add_scalar(f'SupervisedValidation/{variant}_MSE', calibrated_mse, epoch)
                print(f'[Epoch {epoch + 1}] Calibrated {variant}: '
                      f'SSIM={calibrated_ssim:.5f}, PSNR={calibrated_psnr:.3f} dB, '
                      f'MSE={calibrated_mse:.8g}', flush=True)
                save_if_better(f'{variant.lower()}_supervised_ssim',
                               calibrated_ssim, epoch, supervised_factor)
                save_if_better(f'{variant.lower()}_supervised_psnr',
                               calibrated_psnr, epoch, supervised_factor)

        # Held-out projection-space loss: exactly the same masked loss as training.
        heldout_loss_fn = heldout_self_supervised_loss_ds if is_double_split else heldout_self_supervised_loss
        heldout_loss = heldout_loss_fn(
            Data_loader_val, N2I, args.loss_variant, args.s, args.a
        )
        save_if_better('heldout_self_supervised_loss', heldout_loss, epoch)
        writer.add_scalar('Validation/HeldoutSelfSupervisedLoss', heldout_loss, epoch)
        writer.add_scalar('Stopping/HeldoutLoss', heldout_loss, epoch)
        writer.add_scalar('StoppingBest/HeldoutLoss',
                          best_selection_scores['heldout_self_supervised_loss'], epoch)

        # Four Yunker-style sub-reconstruction scores (encoder cosine removed).
        yunker_fn = yunker_subreconstruction_scores_ds if is_double_split else yunker_subreconstruction_scores
        yunker = yunker_fn(
            Data_loader_val, N2I, max_partitions=args.yunker_partitions
        )
        for metric_name, score in yunker.items():
            if args.method in ('P2P', 'S2I_ds'):
                # Independent best checkpoints before and from epoch 1000.
                checkpoint_name = (f'yunker_{metric_name}' if epoch + 1 < 1000
                                   else f'yunker_{metric_name}_from1000')
                save_if_better(checkpoint_name, score, epoch)
            elif epoch + 1 >= args.yunker_start_epoch:
                save_if_better(f'yunker_{metric_name}', score, epoch)
            writer.add_scalar(f'Yunker/{metric_name}', score, epoch)
            writer.add_scalar(f'Stopping/Yunker_{metric_name}', score, epoch)
            if f'yunker_{metric_name}' in best_selection_scores:
                writer.add_scalar(f'StoppingBest/Yunker_{metric_name}',
                                  best_selection_scores[f'yunker_{metric_name}'], epoch)
            if f'yunker_{metric_name}_from1000' in best_selection_scores:
                writer.add_scalar(f'StoppingBest/Yunker_{metric_name}_from1000',
                                  best_selection_scores[f'yunker_{metric_name}_from1000'], epoch)


        all_ssim_p2p.append(mean_ssim_p2p)
        all_psnr_p2p.append(mean_psnr_p2p)
        all_mse_p2p.append(mean_mse_p2p)

        all_ssim_s2i.append(mean_ssim_s2i)
        all_psnr_s2i.append(mean_psnr_s2i)
        all_mse_s2i.append(mean_mse_s2i)

        all_ssim_ii.append(mean_ssim_ii)
        all_psnr_ii.append(mean_psnr_ii)
        all_mse_ii.append(mean_mse_ii)

        max_ssim_p2p = max(max_ssim_p2p, mean_ssim_p2p)
        max_psnr_p2p = max(max_psnr_p2p, mean_psnr_p2p)

        max_ssim_s2i = max(max_ssim_s2i, mean_ssim_s2i)
        max_psnr_s2i = max(max_psnr_s2i, mean_psnr_s2i)

        max_ssim_ii = max(max_ssim_ii, mean_ssim_ii)
        # Do NOT select checkpoints by Mode2 reference metrics. These diagnostic
        # values are uncalibrated and are not valid final quality estimates.
        max_psnr_ii = max(max_psnr_ii, mean_psnr_ii)
        
        # -------- LPIPS (lower is better) --------
        # full_recos_* is typically [B, K, H, W]; we compare channel 0 recon vs GT
        lpips_p2p = compute_lpips(
            lpips_fn,
            full_recos_p2p[:, 0:1],
            Ims_p2p,
            N2I.device,
            chunk_size=1,
        )
        lpips_s2i = compute_lpips(
            lpips_fn,
            full_recos_s2i[:, 0:1],
            Ims_s2i,
            N2I.device,
            chunk_size=1,
        )
        lpips_ii = compute_lpips(
            lpips_fn,
            full_recos_ii[:, 0:1],
            Ims_ii,
            N2I.device,
            chunk_size=1,
        )


        all_lpips_p2p.append(lpips_p2p)
        all_lpips_s2i.append(lpips_s2i)
        all_lpips_ii.append(lpips_ii)

        fig, axes = plt.subplots(3, 3, figsize=(12, 8))

        for row, (Ims, full_recos, Recos, name) in enumerate([
            (Ims_p2p, full_recos_p2p, Recos_p2p, "P2P"),
            (Ims_s2i, full_recos_s2i, Recos_s2i, "S2I"),
            (Ims_ii, full_recos_ii, Recos_ii, "II")

        ]):

            # A SEP-derived factor is used for the visualization; never fit a
            # factor to this displayed Mode2 validation image.
            gt_img = Ims[0].detach().cpu().squeeze()
            reco_img = full_recos[0, 0].detach().cpu()
            if last_supervised_factor is not None:
                reco_img = last_supervised_factor * reco_img
            input_img = Recos[0, 0].detach().cpu()
            display_max = max(
                float(torch.quantile(gt_img.flatten().float(), 0.995)),
                float(torch.quantile(reco_img.flatten().float(), 0.995)),
                1e-8,
            )
            for ax, img, title in zip(
                axes[row],
                [gt_img, reco_img, input_img],
                ["Mode2 Ground Truth", "SEP-calibrated Reconstruction", "Normalized Input"]
            ):
                # GT and output share one intensity axis; normalized input has
                # an independent display scale (different physical quantity).
                vmax = 1.0 if title == "Normalized Input" else display_max
                im = ax.imshow(img, cmap="gray", vmin=0, vmax=vmax)
                ax.set_title(f"{name} - {title}")
                ax.axis("off")

                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=8)

        plt.tight_layout()
        del full_recos_p2p, MSEs_p2p, Ims_p2p, Recos_p2p
        del full_recos_s2i, MSEs_s2i, Ims_s2i, Recos_s2i
        del full_recos_ii, MSEs_ii, Ims_ii, Recos_ii
        torch.cuda.empty_cache()
        gc.collect()
        # TensorBoard: both inferences in ONE figure
        writer.add_figure("Reconstruction_Comparison/P2P_vs_S2I", fig, global_step=epoch)
        plt.close(fig)

        # -------- TensorBoard logging --------
        writer.add_scalar("UncalibratedDiagnostics/P2P_SSIM", mean_ssim_p2p, epoch)
        writer.add_scalar("UncalibratedDiagnostics/P2P_PSNR", mean_psnr_p2p, epoch)
        writer.add_scalar("UncalibratedDiagnostics/P2P_MSE", mean_mse_p2p, epoch)

        writer.add_scalar("UncalibratedDiagnostics/S2I_SSIM", mean_ssim_s2i, epoch)
        writer.add_scalar("UncalibratedDiagnostics/S2I_PSNR", mean_psnr_s2i, epoch)
        writer.add_scalar("UncalibratedDiagnostics/S2I_MSE", mean_mse_s2i, epoch)

        writer.add_scalar("UncalibratedDiagnostics/II_SSIM", mean_ssim_ii, epoch)
        writer.add_scalar("UncalibratedDiagnostics/II_PSNR", mean_psnr_ii, epoch)
        writer.add_scalar("UncalibratedDiagnostics/II_MSE", mean_mse_ii, epoch)

        writer.add_scalar("UncalibratedDiagnostics/P2P_SSIM_Max", max_ssim_p2p, epoch)
        writer.add_scalar("UncalibratedDiagnostics/S2I_SSIM_Max", max_ssim_s2i, epoch)
        writer.add_scalar("UncalibratedDiagnostics/II_SSIM_Max", max_ssim_ii, epoch)


        writer.add_scalar("UncalibratedDiagnostics/P2P_PSNR_Max", max_psnr_p2p, epoch)
        writer.add_scalar("UncalibratedDiagnostics/S2I_PSNR_Max", max_psnr_s2i, epoch)
        writer.add_scalar("UncalibratedDiagnostics/II_PSNR_Max", max_psnr_ii, epoch)


        writer.add_scalar("UncalibratedDiagnostics/P2P_LPIPS", lpips_p2p, epoch)
        writer.add_scalar("UncalibratedDiagnostics/S2I_LPIPS", lpips_s2i, epoch)
        writer.add_scalar("UncalibratedDiagnostics/II_LPIPS", lpips_ii, epoch)


        writer.add_scalar("Training/Loss", l2_list[-1], epoch)

        print(f"\nEpoch {epoch}", flush = True)
        print(f"UNCALIBRATED diagnostic only — P2P SSIM {mean_ssim_p2p:.4f} | PSNR {mean_psnr_p2p:.2f}", flush=True)
        print(f"UNCALIBRATED diagnostic only — S2I SSIM {mean_ssim_s2i:.4f} | PSNR {mean_psnr_s2i:.2f}", flush=True)
        print(f"UNCALIBRATED diagnostic only — II SSIM {mean_ssim_ii:.4f} | PSNR {mean_psnr_ii:.2f}", flush=True)

# Final test evaluation is performed ONLY after checkpoint selection.
# The default final checkpoint uses the minimum held-out self-supervised loss;
# the other independently selected checkpoints remain available for comparison.
chosen_checkpoint = os.path.join(weights_dir, 'best_heldout_self_supervised_loss.pth')
if args.use_2detect and os.path.isfile(chosen_checkpoint):
    import csv
    import json
    N2I.net_denoising.load_state_dict(torch.load(chosen_checkpoint, map_location=N2I.device, weights_only=True))
    N2I.net_denoising.eval()
    # A single global least-squares factor from NETWORK predictions on SEP.
    # Pool all three inference variants, or reuse a factor from a predeclared
    # calibration run for strict cross-run consistency.
    if args.shared_calibration_json:
        with open(args.shared_calibration_json) as shared_file:
            shared_calibration = json.load(shared_file)
        if int(shared_calibration['angles']) != args.angles:
            raise ValueError('Shared calibration angle count differs')
        if shared_calibration['reference_mode'] != args.reference_mode:
            raise ValueError('Shared calibration Mode2 reference mode differs')
        global_factor = float(shared_calibration['global_factor'])
        calibration_source = f"shared from {args.shared_calibration_json}"
    else:
        global_factor = fit_sep_network_factor()
        calibration_source = 'pooled P2P/S2I/II NETWORK predictions on SEP'
    print(f'Final global SEP network factor: {global_factor:.9g}', flush=True)
    with open(os.path.join(weights_dir, 'calibration.json'), 'w') as calibration_file:
        json.dump({
            'global_factor': global_factor,
            'input_normalization': 'sinogram / max(FDK(sinogram), 1e-8)',
            'calibration_source': calibration_source,
            'checkpoint': os.path.basename(chosen_checkpoint),
            'reference_mode': args.reference_mode,
            'sep_start': args.val_start + args.val_count,
            'sep_end': args.val_start + args.val_count + args.sep_count,
            'test_start': args.test_start,
            'angles': args.angles,
        }, calibration_file, indent=2)
    final_rows = []
    for label, validate_fn in (
        ('P2P', validate_direct), ('S2I', average_validator), ('II', invariant_validator)
    ):
        final_recos, _, final_refs, _ = validate_fn(Data_loader_test, N2I)
        ssim, psnr, mse = compute_validation_metrics(final_recos, final_refs, global_factor)
        final_rows.append({'method': label, 'SSIM': ssim, 'PSNR': psnr,
                           'MSE': mse, 'global_factor': global_factor})
        print(f'FINAL TEST {label}: SSIM={ssim:.5f} PSNR={psnr:.4f} MSE={mse:.8g}', flush=True)
    with open(os.path.join(weights_dir, 'final_test_metrics.csv'), 'w', newline='') as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=final_rows[0].keys())
        writer_csv.writeheader()
        writer_csv.writerows(final_rows)
writer.close()
# %%
