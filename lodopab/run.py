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
from models import *
from torch.optim import lr_scheduler
from torch.utils.data import TensorDataset, DataLoader
from itertools import combinations
import LION.CTtools.ct_utils as ct
from ts_algorithms import fbp, tv_min2d
import LION.CTtools.ct_geometry as ctgeo
from skimage.transform import rescale, resize
import skimage
import argparse
from scipy.ndimage import gaussian_filter
from torchvision import transforms
import gc
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from utils import * 
from torch.utils.tensorboard import SummaryWriter
from utils_lodopab import get_images_from_pt
from checkpoint_metrics import heldout_self_supervised_loss, yunker_subreconstruction_scores
import json
import csv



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
    "-o",
    "--logdir",
    type=str,
    help="directory for log files",
    default="/home/nadja/Noisier2Inverse_Github/Sparse2Inverse/logs",
)
parser.add_argument(
    "-s_interpolation",
    "--s_interpolation",
    type=str,
    help="should the s interpolation be applied",
    default="no",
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
    help="Apply additive Gaussian noise correlated along the detector direction."
)

parser.add_argument(
    "-method",
    "--method",
    type = str,
    help="choose splitting that should be used, S2I , P2P, S2I_ds are the options",
    default = "S2I")


parser.add_argument(
    "-inference",
    "--inference",
    type = str,
    help="choose inference strategy",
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
    "-show_images",
    "--show_images",
    type = bool,
    help = "1 to show images and 0 to save them",
    default = False)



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

parser.add_argument(
    "-number_training_imgs",
    "--number_training_imgs",
    type = int,
    help="number of images used for training",
    default = 1000)

# Match 2DeteCT checkpoint selection without changing LoDoPaB training inputs.
parser.add_argument('--eval_every', type=int, default=10)
parser.add_argument('--supervised_eval_every', type=int, default=10)
parser.add_argument('--save_every', type=int, default=100)
parser.add_argument('--yunker_partitions', type=int, default=100)
parser.add_argument('--yunker_start_epoch', type=int, default=1000)

'>>-------------------------------------------------------------------------<<'
' Parse arguments and set random seed'
'>>-------------------------------------------------------------------------<<'

torch.manual_seed(0)

args = parser.parse_args()
if args.method not in ('P2P', 'S2I'):
    raise ValueError('This checkpoint-matched LoDoPaB script supports P2P and S2I only; use run_doublesplit.py for DS')
if args.eval_every <= 0 or args.supervised_eval_every <= 0:
    raise ValueError('Evaluation intervals must be positive')
if args.supervised_eval_every % args.eval_every:
    raise ValueError('--supervised_eval_every must be a multiple of --eval_every')
if args.yunker_partitions < 2:
    raise ValueError('--yunker_partitions must be at least 2')

number_angles = args.angles
device = args.device
loss_variant = args.loss_variant
batch_size = args.batch_size
n_img = args.number_training_imgs

print('correlated noise ', args.correlated_noise, flush = True)

'>>-------------------------------------------------------------------------<<'
' Loading and augmenting image data. Computing sinograms'
'>>-------------------------------------------------------------------------<<'

print('random and fill', args.random_mask, args.fill_zeros, flush = True)
path = r"../../gt_pt"
images = get_images_from_pt(path, amount_of_images='all', scale_number=1)
images = rescale_images(images, device, target_size = (np.shape(images)[0],336,336))
print(images.shape, flush = True)
#### we ha e 3584 images in total
print(n_img)
images_training = images[584:584+n_img]
images_test = images[400:584]
# Existing [400:584] is now validation, NOT the final test set.
# Training samples and synthetic projection generation remain unchanged.

print('NR of images ', images_training.shape, images_test.shape, flush = True)
sinograms = torch.tensor(
    create_noisy_sinograms_poisson(images_training, number_angles, photon_count=args.noise_intensity, correlated_noise=args.correlated_noise, gaussian_noise_std = args.gaussian_noise_std)
)
sinograms_test = torch.tensor(
    create_noisy_sinograms_poisson(images_test, number_angles, photon_count=args.noise_intensity, correlated_noise=args.correlated_noise, gaussian_noise_std = args.gaussian_noise_std)
)
'>>-------------------------------------------------------------------------<<'
' Adding noise to the projection data'
'>>-------------------------------------------------------------------------<<'


proj_noisy = sinograms
proj_noisy_test = sinograms_test

'>>-------------------------------------------------------------------------<<'
' Generating dataset'
'>>-------------------------------------------------------------------------<<'

dataset = torch.utils.data.TensorDataset(
    proj_noisy, images_training
)


dataset_test = torch.utils.data.TensorDataset(
    proj_noisy_test, images_test
)
Data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
Data_loader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=False)
Data_loader_val = Data_loader_test


'>>-------------------------------------------------------------------------<<'
'Define training details and prepare output folders / tensorboard'
'>>-------------------------------------------------------------------------<<'

if args.method in ('S2I', 'P2P'):
    N_epochs = 10000
else:
    N_epochs = 10000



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
newpath = os.path.join("../weights_revision/", experiment_name)
weights_dir = os.path.join(f"../outputs_revision/weights_paper_{args.noise_intensity}_s2i_checkpointed", experiment_name)
# Define TensorBoard log path
if args.correlated_noise:
    writer = SummaryWriter(log_dir=os.path.join(f"../tensorboards_revision/tensorboard_correlated_noise_{args.angles}", experiment_name))

else:
    writer = SummaryWriter(log_dir=os.path.join(f"../tensorboards_revision/tensorboard_ii_{args.angles}_{args.noise_intensity}_random_{args.random_mask}", experiment_name))

if not os.path.exists(newpath):
    os.makedirs(newpath)
if not os.path.exists(weights_dir):
    os.makedirs(weights_dir)

print('Training with loss variant: ', loss_variant)

'>>-------------------------------------------------------------------------<<'
' Define model and optimizer'
'>>-------------------------------------------------------------------------<<'

if args.method == 'S2I':
    N2I = Sparse2Inverse_p2p(random = args.random_mask, grid_size=args.grid_size, fill_zeros = args.fill_zeros)
elif args.method == 'P2P':
    N2I = Proj2Proj(random = args.random_mask, grid_size=args.grid_size, fill_zeros = args.fill_zeros)
else:
    N2I = Sparse2Inverse_ds_p2p(random = args.random_mask, grid_size=args.grid_size, fill_zeros=args.fill_zeros)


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

best_selection_scores = {}
selection_directions = {
    'heldout_self_supervised_loss': 'min',
    'yunker_absolute_error': 'min',
    'yunker_squared_error': 'min',
    'yunker_ssim': 'max',
    'yunker_psnr': 'max',
}


def save_if_better(name, value, epoch):
    """Use the 2DeteCT checkpoint names, metadata and TensorBoard tags."""
    if not np.isfinite(value):
        return
    direction = selection_directions.get(name.removesuffix('_from1000'), 'max')
    previous = best_selection_scores.get(name)
    if previous is not None and not (value < previous if direction == 'min' else value > previous):
        return
    best_selection_scores[name] = float(value)
    checkpoint = os.path.join(weights_dir, f'best_{name}.pth')
    torch.save(N2I.net_denoising.state_dict(), checkpoint)
    metadata = {'checkpoint': os.path.basename(checkpoint), 'epoch': epoch + 1,
                'score': float(value), 'selection': direction}
    if name.startswith('yunker_'):
        metadata['metric'] = name.removeprefix('yunker_')
    elif name.endswith('_supervised_ssim') or name.endswith('_supervised_psnr'):
        # LoDoPaB is already intensity-normalized. No SEP calibration exists.
        metadata['sep_network_factor'] = 1.0
    with open(os.path.join(weights_dir, f'best_{name}.json'), 'w') as handle:
        json.dump(metadata, handle, indent=2)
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

    if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
        torch.save(N2I.net_denoising.state_dict(),
                   os.path.join(weights_dir, f'checkpoint_epoch_{epoch + 1}.pth'))



    del recos, output_reco, output_sino, sinos, loss_mask
    torch.cuda.empty_cache()
            
    '**---------------------------------------------------------------------**'
    ' Validation of the model'
    '**---------------------------------------------------------------------**'
   
    if epoch % args.eval_every == 0:

        full_recos_p2p, MSEs_p2p, Ims_p2p, Recos_p2p = validate_direct(Data_loader_test, N2I)
        full_recos_s2i, MSEs_s2i, Ims_s2i, Recos_s2i = validate_average(Data_loader_test, N2I)
        full_recos_ii, MSEs_ii, Ims_ii, Recos_ii = validate_P_invariant(Data_loader_test, N2I)


    '**---------------------------------------------------------------------**'
    ' Compute validation metrics and solve the model weights'
    '**---------------------------------------------------------------------**'
    
    if epoch % args.eval_every == 0:

        mean_ssim_p2p, mean_psnr_p2p, mean_mse_p2p = compute_validation_metrics(full_recos_p2p, Ims_p2p)
        mean_ssim_s2i, mean_psnr_s2i, mean_mse_s2i = compute_validation_metrics(full_recos_s2i, Ims_s2i)
        mean_ssim_ii, mean_psnr_ii, mean_mse_ii = compute_validation_metrics(full_recos_ii, Ims_ii)

        if epoch % args.supervised_eval_every == 0:
            for variant, ss, ps, ms in (
                ('P2P', mean_ssim_p2p, mean_psnr_p2p, mean_mse_p2p),
                ('S2I', mean_ssim_s2i, mean_psnr_s2i, mean_mse_s2i),
                ('II', mean_ssim_ii, mean_psnr_ii, mean_mse_ii),
            ):
                writer.add_scalar(f'SupervisedValidation/{variant}_SSIM', ss, epoch)
                writer.add_scalar(f'SupervisedValidation/{variant}_PSNR', ps, epoch)
                writer.add_scalar(f'SupervisedValidation/{variant}_MSE', ms, epoch)
                save_if_better(f'{variant.lower()}_supervised_ssim', ss, epoch)
                save_if_better(f'{variant.lower()}_supervised_psnr', ps, epoch)

        heldout_loss = heldout_self_supervised_loss(
            Data_loader_val, N2I, args.loss_variant, args.s, args.a)
        save_if_better('heldout_self_supervised_loss', heldout_loss, epoch)
        writer.add_scalar('Validation/HeldoutSelfSupervisedLoss', heldout_loss, epoch)
        writer.add_scalar('Stopping/HeldoutLoss', heldout_loss, epoch)
        writer.add_scalar('StoppingBest/HeldoutLoss',
                          best_selection_scores['heldout_self_supervised_loss'], epoch)

        yunker = yunker_subreconstruction_scores(
            Data_loader_val, N2I, max_partitions=args.yunker_partitions)
        for metric_name, score in yunker.items():
            if args.method == 'P2P':
                name = (f'yunker_{metric_name}' if epoch + 1 < 1000
                        else f'yunker_{metric_name}_from1000')
                save_if_better(name, score, epoch)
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
        max_psnr_ii = max(max_psnr_ii, mean_psnr_ii)
        

        # -------- LPIPS (lower is better) --------
        # full_recos_* is typically [B, K, H, W]; we compare channel 0 recon vs GT
        lpips_p2p = compute_lpips(lpips_fn, full_recos_p2p[:, 0:1], Ims_p2p, N2I.device)
        lpips_s2i = compute_lpips(lpips_fn, full_recos_s2i[:, 0:1], Ims_s2i, N2I.device)
        lpips_ii = compute_lpips(lpips_fn, full_recos_ii[:, 0:1], Ims_ii, N2I.device)


        all_lpips_p2p.append(lpips_p2p)
        all_lpips_s2i.append(lpips_s2i)
        all_lpips_ii.append(lpips_ii)

        fig, axes = plt.subplots(3, 3, figsize=(12, 8))

        for row, (Ims, full_recos, Recos, name) in enumerate([
            (Ims_p2p, full_recos_p2p, Recos_p2p, "P2P"),
            (Ims_s2i, full_recos_s2i, Recos_s2i, "S2I"),
            (Ims_ii, full_recos_ii, Recos_ii, "II")

        ]):

            for ax, img, title in zip(
                axes[row],
                [Ims[0], full_recos[0, 0], Recos[0, 0]],
                ["Ground Truth", "Final Reconstruction", "Input"]
            ):
                im = ax.imshow(img.detach().cpu(), cmap="gray")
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
        writer.add_scalar("P2P/SSIM_Last", mean_ssim_p2p, epoch)
        writer.add_scalar("P2P/PSNR_Last", mean_psnr_p2p, epoch)
        writer.add_scalar("P2P/MSE_Last",  mean_mse_p2p,  epoch)

        writer.add_scalar("S2I/SSIM_Last", mean_ssim_s2i, epoch)
        writer.add_scalar("S2I/PSNR_Last", mean_psnr_s2i, epoch)
        writer.add_scalar("S2I/MSE_Last",  mean_mse_s2i,  epoch)

        writer.add_scalar("II/SSIM_Last", mean_ssim_ii, epoch)
        writer.add_scalar("II/PSNR_Last", mean_psnr_ii, epoch)
        writer.add_scalar("II/MSE_Last",  mean_mse_ii,  epoch)

        writer.add_scalar("P2P/SSIM_Max", max_ssim_p2p, epoch)
        writer.add_scalar("S2I/SSIM_Max", max_ssim_s2i, epoch)
        writer.add_scalar("II/SSIM_Max", max_ssim_ii, epoch)


        writer.add_scalar("P2P/PSNR_Max", max_psnr_p2p, epoch)
        writer.add_scalar("S2I/PSNR_Max", max_psnr_s2i, epoch)
        writer.add_scalar("II/PSNR_Max", max_psnr_ii, epoch)


        writer.add_scalar("P2P/LPIPS_Last", lpips_p2p, epoch)
        writer.add_scalar("S2I/LPIPS_Last", lpips_s2i, epoch)
        writer.add_scalar("II/LPIPS_Last", lpips_ii, epoch)


        writer.add_scalar("Training/Loss", l2_list[-1], epoch)

        print(f"\nEpoch {epoch}", flush = True)
        print(f"P2P → SSIM {mean_ssim_p2p:.4f} | PSNR {mean_psnr_p2p:.2f}", flush = True)
        print(f"S2I → SSIM {mean_ssim_s2i:.4f} | PSNR {mean_psnr_s2i:.2f}", flush = True)
        print(f"II → SSIM {mean_ssim_ii:.4f} | PSNR {mean_psnr_ii:.2f}", flush = True)

writer.close()        

# Strictly independent final test: [0:400] was not used for training or
# validation/checkpoint selection. Keep the same LoDoPaB image and sinogram
# generation methods and the same intensity scale (no SEP factor).
chosen_checkpoint = os.path.join(weights_dir, 'best_heldout_self_supervised_loss.pth')
if os.path.isfile(chosen_checkpoint):
    N2I.net_denoising.load_state_dict(
        torch.load(chosen_checkpoint, map_location=N2I.device, weights_only=True))
    N2I.net_denoising.eval()
    images_final_test = images[:400]
    sinograms_final_test = torch.tensor(create_noisy_sinograms_poisson(
        images_final_test, number_angles, photon_count=args.noise_intensity,
        correlated_noise=args.correlated_noise,
        gaussian_noise_std=args.gaussian_noise_std))
    Data_loader_final_test = DataLoader(
        torch.utils.data.TensorDataset(sinograms_final_test, images_final_test),
        batch_size=batch_size, shuffle=False)
    final_rows = []
    for label, validate_fn in (
        ('P2P', validate_direct), ('S2I', validate_average),
        ('II', validate_P_invariant),
    ):
        predictions, _, reference, _ = validate_fn(Data_loader_final_test, N2I)
        ssim, psnr, mse = compute_validation_metrics(predictions, reference)
        final_rows.append({'method': label, 'SSIM': ssim, 'PSNR': psnr,
                           'MSE': mse, 'global_factor': 1.0})
        print(f'FINAL TEST {label}: SSIM={ssim:.5f} PSNR={psnr:.4f} MSE={mse:.8g}', flush=True)
    with open(os.path.join(weights_dir, 'final_test_metrics.csv'), 'w', newline='') as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=final_rows[0].keys())
        writer_csv.writeheader()
        writer_csv.writerows(final_rows)
# %%
