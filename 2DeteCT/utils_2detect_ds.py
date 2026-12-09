# -*- coding: utf-8 -*-
"""
Created on Thu Jun 20 09:51:34 2024

@author: nadja 
"""
#%%

# %%
import torch
import cv2 as cv
from numbers import Number
import os
import random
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
from models_2detect import *
from torch.optim import lr_scheduler
from torch.utils.data import TensorDataset, DataLoader
from itertools import combinations
import LION.CTtools.ct_utils as ct
import LION.CTtools.ct_geometry as ctgeo
from LION.CTtools.ct_utils import make_operator
from ts_algorithms import fdk, nag_ls


from skimage.transform import rescale, resize
import skimage
import argparse
from scipy.ndimage import gaussian_filter
from torchvision import transforms
import gc
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from skimage.transform import downscale_local_mean

import torch.nn.functional as F
from scipy.interpolate import griddata
import itertools
import re

#%%


### Max Kiss geometry for 2detect
def get_default_geometry():
    geometry = ctgeo.Geometry.default_parameters()

    SOD = 431.019989
    SDD = 529.000488

    detPix = 0.0748          # do NOT multiply by 2
    detSubSamp = 2
    detPixSz = detSubSamp * detPix

    nPix = 956
    det_width = detPixSz * nPix
    FOV_width = det_width * SOD / SDD

    # Keep LION scaling reference
    nVox_ref = 1024
    voxSz = FOV_width / nVox_ref
    scaleFactor = 1.0 / voxSz

    SDD = SDD * scaleFactor
    SOD = SOD * scaleFactor
    detPixSz = detPixSz * scaleFactor

    geometry.dsd = SDD
    geometry.dso = SOD

    geometry.detector_shape = [1, 956]
    geometry.detector_size = [detPixSz, detPixSz * 956]

    # 956 x 956 output grid
    geometry.image_shape = [1, 956, 956]

    # Keep LION xy physical FOV, but make z voxel isotropic
    xy_voxel_size = 1024 / 956
    geometry.image_size = [xy_voxel_size, 1024, 1024]

    geometry.image_pos = [0, -1, -1]

    geometry.angles = -np.linspace(
        0, 2 * np.pi, 3600, endpoint=False
    ) + np.pi

    return geometry


'>>-------------------------------------------------------------------------<<'
' Define helper functions'
'>>-------------------------------------------------------------------------<<'



##### poisson noise






##### create gaussian noise sinograms


def sobolev_norm_fourier(f, g, s = 1, a = 1):
    ### f and g have shape (batch size, 1, N_s, N_theta)
    Ff = torch.fft.fft(f,dim = 2)
    Fg = torch.fft.fft(g,dim = 2)
    freq = torch.fft.fftfreq(n = f.shape[-2])
    Fdiff = Ff-Fg
    Ffreq = (a+torch.abs(freq)**2)**(s/2)
    Ffreq = Ffreq.view(1, 1, -1, 1)
    loss = torch.mean(torch.abs((Ffreq.to(f.device)*Fdiff)**2))
    return loss


#### load 2deetect dataset


def load_reconstructions_to_tensor(folder_path, indices=None): 
    """
    Loads all reconstruction.npy files from a folder, sorts them by 
    slice number, and returns them as a single stacked PyTorch tensor.
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"The path {folder_path} does not exist.")

    # List all files in the directory
    all_files = os.listdir(folder_path)
    
    recon_files = []
    for f in all_files:
        if f.startswith("reconstruction_slice_") and f.endswith(".npy"):
            # Extract the slice number for accurate numerical sorting
            match = re.search(r'reconstruction_slice_(\d+)\.npy', f)
            if match:
                slice_num = int(match.group(1))
                recon_files.append((slice_num, f))

    if not recon_files:
        print("No matching reconstruction files found.")
        return None

    # Sort files numerically by slice number (so slice 2 comes before slice 10)
    recon_files.sort(key=lambda x: x[0])
    
    print(f"Found {len(recon_files)} slices. Loading into PyTorch...")

    # Only load the requested images.
    if indices is not None:
        positions = list(indices)

        if len(set(positions)) != len(positions) or any(
            i < 0 or i >= len(recon_files) for i in positions
        ):
            raise ValueError("Invalid reconstruction indices")

        selected_files = [recon_files[i] for i in positions]
    else:
        selected_files = recon_files

    # Allocate the final tensor directly in float32.
    stacked_tensor = torch.empty(
        (len(selected_files), 956, 956),
        dtype=torch.float32
    )

    for position, (_, file_name) in enumerate(selected_files):

        file_path = os.path.join(folder_path, file_name)

        arr = np.load(file_path)

        arr = resize(arr, (956, 956)).astype(
            np.float32, copy=False
        )

        stacked_tensor[position] = torch.flip(
            torch.from_numpy(arr), [1]
        )

    print(
        f"Successfully created tensor with shape: "
        f"{stacked_tensor.shape}"
    )

    return stacked_tensor




#%%

def load_sinograms_to_tensor(folder_path, nr_angles, downsampling_factor=1):
    """
    Loads all sinogram.npy files from a folder, sorts them by 
    slice number, and returns them as a single stacked PyTorch tensor.
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"The path {folder_path} does not exist.")

    # List all files in the directory
    all_files = os.listdir(folder_path)
    
    sinogram_files = []
    for f in all_files:
        if f.startswith("sinogram_slice_") and f.endswith(".npy"):
            # Extract the slice number for accurate numerical sorting
            match = re.search(r'sinogram_slice_(\d+)\.npy', f)
            if match:
                slice_num = int(match.group(1))
                sinogram_files.append((slice_num, f))
    if not sinogram_files:
        print("No matching sinogram files found.")
        return None

    # Sort files numerically by slice number
    sinogram_files.sort(key=lambda x: x[0])
    
    print(f"Found {len(sinogram_files)} sinograms. Loading into PyTorch...")

    # Load arrays into a list
    loaded_slices = []
    for slice_idx, file_name in sinogram_files:
        file_path = os.path.join(folder_path, file_name)
        
        # Load the raw sinogram numpy array
        arr = np.load(file_path).astype(np.float32)
        # --- Flat & Dark Correction ---
        # Preserve the exact numeric suffix of the sinogram filename.
        # Works for both old names (00229) and new names (229).
        slice_suffix = file_name.removeprefix("sinogram_slice_")
        dark_path = os.path.join(folder_path, f"dark_slice_{slice_suffix}")
        flat_path = os.path.join(folder_path, f"flat_slice_{slice_suffix}")
        
        if os.path.exists(dark_path) and os.path.exists(flat_path):

            dark = np.load(dark_path).astype(np.float32)
            flat = np.load(flat_path).astype(np.float32)
            #arr = arr[0:-1,:]
            #arr = shift_img(arr, 3)

            arr = downscale_local_mean(arr, downsampling_factor)
            dark = downscale_local_mean(dark, downsampling_factor)
            flat = downscale_local_mean(flat, downsampling_factor)

            denominator = flat - dark
            denominator = np.where(denominator <= 0, 1e-6, denominator)
            arr = (arr - dark) / denominator
        else:
            raise FileNotFoundError(
                f"Missing Dark/Flat correction for slice {slice_idx}: "
                f"expected {dark_path} and {flat_path}. "
                "Refusing to process an uncorrected sinogram."
            )
        # ------------------------------

        # Select only the second half of raw rows, which corresponds to the valid 0..pi view range.
        #arr = arr[arr.shape[0] // 2 :]

        step = arr.shape[0] // nr_angles
        arr = arr[::step][:nr_angles]
        arr = resize(arr, (nr_angles, arr.shape[-1]))
        arr = np.moveaxis(arr, -2, -1)


        #inter = arr.shape[0]//nr_angles
        ##arr = arr[arr.shape[0]//2:]
        #arr = arr[::inter]
       # arr = resize(arr, (nr_angles, 956))
       # arr = np.moveaxis(arr,-2,-1)
   
        # Convert to PyTorch tensor without duplicating memory
        # Note: Added a tiny clip inside the log to keep it safe from 0 or negative values after correction
        tensor_slice = torch.flip(-torch.log(torch.clamp(torch.from_numpy(arr), min=1e-6)),[1])
        loaded_slices.append(tensor_slice)

    # Stack all slices along dim=0 (creates a [Slices, Views, Detectors] tensor)
    stacked_tensor = torch.stack(loaded_slices, dim=0)
    
    print(f"Successfully created sinogram tensor with shape: {stacked_tensor.shape}")
    return stacked_tensor


# %% function for reading in our walnut data



def create_circular_mask(h, w, radius=None):
    """Creates a circular mask of size h x w with given radius centered in the image."""
    center = (int(w/2), int(h/2))
    if radius is None:
        radius = min(center[0], center[1])
    
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y - center[1])**2)
    mask = dist_from_center <= radius
    return mask.astype(np.float32)



# Apply mask to image (image should already be padded to 442x442)
def apply_mask(image, mask):
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
        #print(image.shape, mask.shape, flush = True)
    return image * np.expand_dims(mask, axis=0)  # broadcast mask to channels





@torch.no_grad()
def compute_lpips(lpips_fn, recos, gts, device, chunk_size=1):
    """
    recos: [B,1,H,W] or [B,H,W]
    gts  : [B,1,H,W] or [B,H,W]
    """
    if recos.shape[0] == 0:
        return 0.0

    if recos.ndim == 3:
        recos = recos.unsqueeze(1)
    if gts.ndim == 3:
        gts = gts.unsqueeze(1)

    original_device = next(lpips_fn.parameters()).device
    model = lpips_fn
    total_lpips = 0.0
    total_count = 0

    def preprocess_chunk(x, eval_device):
        x = x.to(eval_device).float()
        x = torch.clamp(x, 0.0, 1.0)
        x = x.repeat(1, 3, 1, 1)
        x = x * 2.0 - 1.0
        return x

    def eval_on_device(eval_device, eval_model):
        nonlocal total_lpips, total_count
        for i in range(0, recos.shape[0], chunk_size):
            r = preprocess_chunk(recos[i : i + chunk_size], eval_device)
            g = preprocess_chunk(gts[i : i + chunk_size], eval_device)
            total_lpips += eval_model(r, g).sum().item()
            total_count += r.shape[0]

    try:
        eval_on_device(device, model)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and device.type == "cuda":
            torch.cuda.empty_cache()
            total_lpips = 0.0
            total_count = 0
            model = lpips_fn.to("cpu")
            eval_on_device(torch.device("cpu"), model)
        else:
            raise
    finally:
        if next(lpips_fn.parameters()).device != original_device:
            lpips_fn.to(original_device)

    return total_lpips / total_count



















def compute_validation_metrics(full_recos, Ims, global_factor=1.0):
    
    full_recos_np = full_recos[:, 0].detach().cpu().numpy().astype(np.float32)
    Ims_np = Ims.detach().cpu().numpy().astype(np.float32)
    
    ssim_values, psnr_values, mse_values = [], [], []
    for i in range(len(full_recos_np)):
        reconstruction = global_factor * full_recos_np[i]
        data_range = max(float(np.ptp(Ims_np[i])), 1e-8)
        ssim_values.append(structural_similarity(Ims_np[i], reconstruction, data_range=data_range))
        psnr_values.append(peak_signal_noise_ratio(Ims_np[i], reconstruction, data_range=data_range))
        mse_values.append(np.mean((Ims_np[i] - reconstruction) ** 2))

    mean_ssim = np.mean(ssim_values)    
    mean_psnr = np.mean(psnr_values)
    mean_mse = np.mean(mse_values)
    
    return mean_ssim, mean_psnr, mean_mse




def normalize_sinograms_by_fdk(sinograms, reconstruction_model):
    """Normalize using only the measured sinogram, never Mode2."""
    result = []
    for i in range(len(sinograms)):
        sample = sinograms[i:i + 1].detach().cpu()
        with torch.no_grad():
            reco = reconstruction_model.fdk_tomosipo(sample)
        scale = torch.clamp(reco.detach().amax(), min=1e-8)
        result.append(sample / scale)
    return torch.cat(result, dim=0)


def heldout_self_supervised_loss(dataloader, model, loss_variant, s, a):
    """Same masked projection-space objective as training, with no Mode2 target."""
    old_random = model.random
    old_grid = model.grid_size
    model.random = False
    model.grid_size = old_grid[0] if isinstance(old_grid, (list, tuple)) else old_grid
    model.net_denoising.eval()
    losses = []
    try:
        with torch.no_grad():
            for iteration, (sinos, _) in enumerate(dataloader):
                recos, source_sino, mask = model.prepare_batch(sinos, iteration)
                _, output_sino = model.forward(recos.to(model.device), source_sino)
                mask = mask.float().to(model.device)
                mask = mask.unsqueeze(1).expand(output_sino.shape[0], -1, -1, -1)
                prediction = output_sino.float() * mask
                target = source_sino.float().to(model.device) * mask
                if loss_variant == 'Sobolev_data':
                    score = sobolev_norm_fourier(prediction, target, s=s, a=a)
                else:
                    score = F.mse_loss(prediction, target)
                losses.append(float(score.item()))
    finally:
        model.random = old_random
        model.grid_size = old_grid
        model.net_denoising.train()
    return float(np.mean(losses))


def yunker_subreconstruction_scores(dataloader, model, max_partitions=4):
    """Four pairwise scores on held-out predicted sub-reconstructions."""
    old_random, old_grid = model.random, model.grid_size
    grid = old_grid[0] if isinstance(old_grid, (list, tuple)) else old_grid
    model.random, model.grid_size = False, grid
    was_training = model.net_denoising.training
    model.net_denoising.eval()
    observations = {k: [] for k in ('absolute_error', 'squared_error', 'ssim', 'psnr')}
    try:
        with torch.no_grad():
            for sinos, _ in dataloader:
                # Evaluate one image at a time instead of retaining all
                # sub-reconstruction predictions for the entire batch.
                for one_sino in sinos.split(1, dim=0):
                    predictions = []
                    for phase in range(min(grid * grid, max_partitions)):
                        recos, _, _ = model.prepare_batch(one_sino, phase)
                        x = recos.float().to(model.device)
                        prediction = model.net_denoising(x)[0, 0].detach().cpu().numpy()
                        predictions.append(prediction)
                        del recos, x
                    for i, j in combinations(range(len(predictions)), 2):
                        p, q = predictions[i], predictions[j]
                        delta = p - q
                        observations['absolute_error'].append(float(np.mean(np.abs(delta))))
                        observations['squared_error'].append(float(np.mean(delta ** 2)))
                        data_range = max(float(max(np.ptp(p), np.ptp(q))), 1e-8)
                        observations['ssim'].append(float(structural_similarity(p, q, data_range=data_range)))
                        observations['psnr'].append(float(peak_signal_noise_ratio(p, q, data_range=data_range)))
                    del predictions
    finally:
        model.random, model.grid_size = old_random, old_grid
        model.net_denoising.train(was_training)
    return {k: float(np.mean(v)) if v else float('nan') for k, v in observations.items()}


def heldout_self_supervised_loss_ds(dataloader, model, loss_variant, s, a):
    """Deterministic held-out evaluation of the unchanged two-branch DS loss."""
    old_random, old_grid = model.random, model.grid_size
    was_training = model.net_denoising.training
    grid = old_grid[0] if isinstance(old_grid, (list, tuple)) else old_grid
    model.random, model.grid_size = False, grid
    model.net_denoising.eval()
    total, n_batches = 0.0, 0
    try:
        with torch.no_grad():
            for batch_index, (sinos, _) in enumerate(dataloader):
                phase = batch_index % (grid * grid)
                theta_reco, s_reco, _, source, theta_mask, s_mask = (
                    model.prepare_batch(sinos, phase, phase)
                )
                source = source.float().to(model.device)
                _, theta_pred = model.forward(theta_reco.to(model.device), source)
                _, s_pred = model.forward(s_reco.to(model.device), source)
                theta_mask = theta_mask.unsqueeze(1).expand_as(source).to(model.device)
                s_mask = s_mask.unsqueeze(1).expand_as(source).to(model.device)
                if loss_variant == 'Sobolev_data':
                    l_theta = sobolev_norm_fourier(theta_pred * theta_mask, source * theta_mask, s=s, a=a)
                    l_s = sobolev_norm_fourier(s_pred * s_mask, source * s_mask, s=s, a=a)
                else:
                    l_theta = F.mse_loss(theta_pred * theta_mask, source * theta_mask)
                    l_s = F.mse_loss(s_pred * s_mask, source * s_mask)
                total += float((l_theta + l_s).item())
                n_batches += 1
    finally:
        model.random, model.grid_size = old_random, old_grid
        model.net_denoising.train(was_training)
    return total / n_batches if n_batches else float('nan')


def yunker_subreconstruction_scores_ds(dataloader, model, max_partitions=100):
    """Pairwise consistency across the theta- and detector-masked DS inputs.

    Stream one image at a time; avoid keeping pairwise score tensors in RAM.
    This is a DS-specific statistic, not numerically identical to standard S2I.
    """
    old_random, old_grid = model.random, model.grid_size
    was_training = model.net_denoising.training
    grid = old_grid[0] if isinstance(old_grid, (list, tuple)) else old_grid
    model.random, model.grid_size = False, grid
    model.net_denoising.eval()
    names = ('absolute_error', 'squared_error', 'ssim', 'psnr')
    sums = dict.fromkeys(names, 0.0)
    count = 0
    try:
        with torch.no_grad():
            for sinos, _ in dataloader:
                for one_sino in sinos.split(1):
                    predictions = []
                    for phase in range(min(grid * grid, max_partitions)):
                        theta_reco, s_reco, _, _, _, _ = model.prepare_batch(one_sino, phase, phase)
                        # Same two-direction mean as DS inference; one prediction
                        # per partition keeps cost comparable with standard S2I.
                        pred_theta = model.net_denoising(theta_reco.float().to(model.device))
                        pred_s = model.net_denoising(s_reco.float().to(model.device))
                        predictions.append((0.5 * (pred_theta + pred_s))[0, 0].detach().cpu().numpy())
                    for i, j in combinations(range(len(predictions)), 2):
                        p, q = predictions[i], predictions[j]
                        diff = p - q
                        scores = (
                            float(np.mean(np.abs(diff))),
                            float(np.mean(diff ** 2)),
                            float(structural_similarity(p, q, data_range=max(float(np.ptp(p)), float(np.ptp(q)), 1e-8))),
                            float(peak_signal_noise_ratio(p, q, data_range=max(float(np.ptp(p)), float(np.ptp(q)), 1e-8))),
                        )
                        for name, score in zip(names, scores):
                            sums[name] += score
                        count += 1
                    del predictions
    finally:
        model.random, model.grid_size = old_random, old_grid
        model.net_denoising.train(was_training)
    return {name: sums[name] / count if count else float('nan') for name in names}





#-------------------------- Random2inverse -------------------------------#
    
class Proj2Proj:
    def __init__(self, device="cuda:0", random = True, grid_size = 3, fill_zeros = True):
        self.device = device
        self.folds = 1
        self.batch_size = 8
        self.net_denoising = UNet(in_channels=1, out_channels=1).to(device)
        self.grid_size = grid_size
        self.conv_local_avg = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(3, 3), bias=False, padding="same", padding_mode="reflect")
        self.conv_local_avg.requires_grad_(False)
        self.conv_local_avg.weight[...] = torch.tensor([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], dtype=torch.float32)
        self.random = random
        self.fill_zeros = fill_zeros
        
        
    def forward(self, reconstruction, nr_angles, invariant_inference = False):
        output_denoising = self.net_denoising(reconstruction.float().to(self.device)) 
        if invariant_inference == False:
           # mask = create_circular_mask( output_denoising.shape[-2],  output_denoising.shape[-2], output_denoising.shape[-2]//2)
            # Convert to torch tensor if needed
           # mask_tensor = torch.from_numpy(mask)
        #    output_denoising = apply_mask(output_denoising.detach().cpu(), mask_tensor).to(self.device)
            output_denoising_sino = self.projection_tomosipo(output_denoising, nr_angles)
        else:
            mask = create_circular_mask( output_denoising.shape[-2],  output_denoising.shape[-2], output_denoising.shape[-2]//2)
            # Convert to torch tensor if needed
            mask_tensor = torch.from_numpy(mask)
            output_denoising = apply_mask(output_denoising.detach().cpu(), mask_tensor).to(self.device)
            output_denoising_sino, angles, angles_old = self.projection_tomosipo(output_denoising, nr_angles, invariant_inference = True)
        
        if invariant_inference == False:
            return output_denoising, output_denoising_sino
        else:
            return output_denoising, output_denoising_sino, angles, angles_old


    def prepare_batch(self, sinograms, iteration):

        B, C, H, W = sinograms.shape  # (batch, 1, 956, 64)

        # Pick grid size
        if isinstance(self.grid_size, Number):
            grid_size = self.grid_size
        else:
            grid_size = random.choice(self.grid_size)

        phasex = iteration % grid_size
        phasey = (iteration // grid_size) % grid_size

        # Create mask ON GPU directly
        if not self.random:
            sinogram_mask = self.pixel_grid_mask(
                sinograms[0].shape, grid_size, phasex, phasey
            ).to(sinograms.device)
        else:
            sinogram_mask = self.random_safe_mask(
                sinograms.shape, grid_size, sinograms.device
            )
        sinogram_mask_c = 1 - sinogram_mask

        # Masked sinogram
        if self.fill_zeros:
            masked = self.interpolate_mask_new(
                sinograms, sinogram_mask, sinogram_mask_c, iteration
            )
        else:
            masked = sinograms * sinogram_mask_c

        # Compute reconstructions in batch
        # MOVE EVERYTHING TO CPU ONLY IF FBP REQUIRES IT
        masked_cpu = masked[:, 0].detach().cpu()  # (B, H, W)


        theta = -np.linspace(0.0, 2*np.pi, W, endpoint=False)+np.pi

        device = sinograms.device

        # preallocate GPU tensor
        reconstructions = torch.empty(
            (B, 1, H, H), device=device, dtype=sinograms.dtype
        )

        # batch FBP WITHOUT CPU HOPS
        for i in range(B):
            reconstructions[i] = self.fdk_tomosipo(
                masked[i:i+1], angle_vector=theta, folds=self.folds
            )

        return reconstructions, sinograms, sinogram_mask.unsqueeze(0)



            
    def random_safe_3x3_mask(self, shape, grid_size, device):
        """
        shape = (B, C, H, W) or (H, W)
        Returns a mask with:
        - exactly 1 pixel per 3x3 block
        - no 4-connected neighbors across blocks
        """

        if len(shape) == 4:
            H, W = shape[-2:]
        else:
            H, W = shape

        gh = H // grid_size
        gw = W // grid_size

        mask = torch.zeros((H, W), device=device)

        # store chosen offsets per block
        chosen = torch.empty((gh, gw, 2), dtype=torch.long, device=device)

        all_offsets = torch.tensor(
            [(y, x) for y in range(grid_size) for x in range(grid_size)],
            device=device
        )

        for i in range(gh):
            for j in range(gw):

                valid = []

                for off in all_offsets:
                    ok = True

                    # check block above
                    if i > 0:
                        up = chosen[i - 1, j]
                        if off[0] == 0 and up[0] == 2 and off[1] == up[1]:
                            ok = False

                    # check block to the left
                    if j > 0:
                        left = chosen[i, j - 1]
                        if off[1] == 0 and left[1] == 2 and off[0] == left[0]:
                            ok = False

                    if ok:
                        valid.append(off)

                valid = torch.stack(valid)
                idx = torch.randint(len(valid), (1,), device=device)
                chosen[i, j] = valid[idx]

                y = i * grid_size + chosen[i, j, 0]
                x = j * grid_size + chosen[i, j, 1]
                mask[y, x] = 1.0

        return mask
            
    def random_safe_mask(self, shape, grid_size, device):
        """
        shape = (B, C, H, W) or (H, W)
        Returns a mask with:
        - exactly 1 pixel per grid_size×grid_size block
        - no 4-connected neighbors globally
        """

        if len(shape) == 4:
            H, W = shape[-2:]
        else:
            H, W = shape

        gh = H // grid_size
        gw = W // grid_size

        mask = torch.zeros((H, W), device=device)

        # store chosen GLOBAL coordinates per block
        chosen_y = torch.full((gh, gw), -1, dtype=torch.long, device=device)
        chosen_x = torch.full((gh, gw), -1, dtype=torch.long, device=device)

        offsets = torch.stack(torch.meshgrid(
            torch.arange(grid_size, device=device),
            torch.arange(grid_size, device=device),
            indexing="ij"
        ), dim=-1).reshape(-1, 2)

        for i in range(gh):
            for j in range(gw):

                base_y = i * grid_size
                base_x = j * grid_size

                # global coords of all candidates in this block
                cand_y = base_y + offsets[:, 0]
                cand_x = base_x + offsets[:, 1]

                valid = torch.ones(len(offsets), dtype=torch.bool, device=device)

                # check block above
                if i > 0:
                    uy = chosen_y[i-1, j]
                    ux = chosen_x[i-1, j]
                    valid &= ~((cand_y == uy + 1) & (cand_x == ux))

                # check block left
                if j > 0:
                    ly = chosen_y[i, j-1]
                    lx = chosen_x[i, j-1]
                    valid &= ~((cand_y == ly) & (cand_x == lx + 1))

                # pick random valid
                ids = torch.nonzero(valid).squeeze(1)
                k = ids[torch.randint(len(ids), (1,), device=device)]

                y = cand_y[k]
                x = cand_x[k]

                chosen_y[i, j] = y
                chosen_x[i, j] = x
                mask[y, x] = 1.0

        return mask

    def prepare_batch_test(self, sinograms):
        #sinograms = sinograms.squeeze()

        reconstructions = np.zeros(
            (sinograms.shape[0], 1, sinograms.shape[-2], sinograms.shape[-2])
        )
        number_of_angles = sinograms.shape[-1]
            
        theta = -np.linspace(0.0, 2*np.pi, number_of_angles, endpoint=False)+np.pi

        
        for i in range(sinograms.shape[0]):
            for j in range(1):
                I = sinograms[i,j].cpu()
                ### input of fbp should have shape [1,1, s, theta]
                reconstructions[i, j] = self.fdk_tomosipo(
                    torch.tensor(I.unsqueeze(0).unsqueeze(0)),
                    angle_vector=theta,
                    folds=1,
                )

        return (
            torch.tensor(reconstructions),
            sinograms,
        )
    

    def projection_tomosipo(self, img, sino, invariant_inference=False):
        """Compute tomographic projection."""
        angles = sino if isinstance(sino, int) else sino.shape[-1]
      #  geo = ctgeo.Geometry.parallel_default_parameters(
        #    image_shape=(sino.shape[0], 956, 956)
       # )
        geo = get_default_geometry()

        
        if invariant_inference == False:
            geo.angles=-np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
            op = to_autograd(ct.make_operator(geo),num_extra_dims = 1, is_2d = True)
            sino = op(img[:, 0].to(self.device)).unsqueeze(1)
        else:
            geo.angles=-np.linspace(0, 2*np.pi, 1500, endpoint=False)+np.pi
            angles_old = -np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
            op = to_autograd(ct.make_operator(geo),num_extra_dims = 1, is_2d = True)
            sino = op(img[:, 0].to(self.device)).unsqueeze(1)

        if invariant_inference == False:
            return torch.moveaxis(sino, -1, -2)
        else:
            return torch.moveaxis(sino, -1, -2), angles_old, geo.angles

    def fdk_tomosipo(self, sino, angle_vector=None, folds=None):
        """Perform filtered back-projection reconstruction."""
        angles = sino.shape[-1]
        geo = get_default_geometry()

        if angle_vector is not None and angle_vector[0] is not None:
            geo.angles = angle_vector
        else:
            geo.angles=-np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
        op = ct.make_operator(geo)
        sino = torch.moveaxis(sino, -1, -2)
        return fdk(op, sino[:, 0]).unsqueeze(1)


    def pixel_grid_mask(self, shape, patch_size, phase_x, phase_y):
        A = torch.zeros(shape[-2:])
        for i in range(shape[-2]):
            for j in range(shape[-1]):
                if (i % patch_size == phase_x and j % patch_size == phase_y):
                    A[i, j] = 1
        return torch.Tensor(A)



    def interpolate_mask_new(self, tensor, mask, mask_inv, iteration):
        device = tensor.device
        mask = mask.to(device)
        mask_inv = mask_inv.to(device)


        proj_in_copy = torch.clone(tensor)
        #filtered_tensor = self.conv_local_avg(tensor)
        self.conv_local_avg = self.conv_local_avg.to(tensor.device)
        filtered_tensor = self.conv_local_avg(tensor)

        # --- combine: update masked pixels only ---
        combined = filtered_tensor * mask + proj_in_copy * mask_inv

        return combined



#-------------------------Sparse2inverse splitting -------------------------------#
    
class Sparse2Inverse_p2p:
    def __init__(self, device="cuda:0", random = False, grid_size=3, fill_zeros = True):
        self.device = device
        self.folds = 1
        self.batch_size = 8
        self.net_denoising = UNet(in_channels=1, out_channels=1).to(device)
        self.grid_size = grid_size
        self.random = random
        self.interpolate = fill_zeros
        self.conv_local_avg = torch.nn.Conv2d(in_channels=1,out_channels=1,kernel_size=(1, 3),bias=False,padding=(0, 1),padding_mode="reflect")
        self.conv_local_avg.requires_grad_(False)
        self.conv_local_avg.weight[...] =   torch.tensor(
        [[[[0.5, 0.0, 0.5]]]], dtype=torch.float32)


    def forward(self, reconstruction, nr_angles, invariant_inference = False):
        output_denoising = self.net_denoising(reconstruction.float().to(self.device)) 

        if invariant_inference == False:
           # mask = create_circular_mask( output_denoising.shape[-2],  output_denoising.shape[-2], output_denoising.shape[-2]//2)
            # Convert to torch tensor if needed
           # mask_tensor = torch.from_numpy(mask)
        #    output_denoising = apply_mask(output_denoising.detach().cpu(), mask_tensor).to(self.device)
            output_denoising_sino = self.projection_tomosipo(output_denoising, nr_angles)

        else:
            mask = create_circular_mask( output_denoising.shape[-2],  output_denoising.shape[-2], output_denoising.shape[-2]//2)
            # Convert to torch tensor if needed
            mask_tensor = torch.from_numpy(mask)
            output_denoising = apply_mask(output_denoising.detach().cpu(), mask_tensor).to(self.device)
            output_denoising_sino, angles, angles_old = self.projection_tomosipo(output_denoising, nr_angles, invariant_inference = True)
        
        if invariant_inference == False:
            return output_denoising, output_denoising_sino
        else:
            return output_denoising, output_denoising_sino, angles, angles_old



    def prepare_batch(self, sinograms, iteration):

        reconstructions = np.zeros(
            (sinograms.shape[0], 1, sinograms.shape[-2], sinograms.shape[-2])
        )
        number_of_angles = sinograms.shape[-1]

        if isinstance(self.grid_size, Number):
            grid_size = self.grid_size
        elif isinstance(self.grid_size, (list, tuple)):
            grid_size = random.choice(self.grid_size)
        else:
            raise TypeError("grid_size must be a number or a list/tuple of numbers")
        ## in case grid size = 3, we have 9 partitions, so we pick 1 out of 9 angles for each partition, thus G = grid_size^2
        G = grid_size ** 2


        gen = torch.Generator(device='cpu')
        gen.seed()

        # ==========================
        # ANGULAR SPLIT
        # ==========================
        if self.random:
            n_blocks = (number_of_angles + G - 1) // G
            idx_angles = []
            prev_choice = None

            for b in range(n_blocks):
                start = b * G
                end = min((b + 1) * G, number_of_angles)
                choices = torch.arange(start, end)

                if prev_choice is not None:
                    forbidden = torch.tensor(
                        [prev_choice - 1, prev_choice, prev_choice + 1]
                    )
                    choices = choices[~torch.isin(choices, forbidden)]

                # Look ahead when the next (last) block has a single angle.
                # E.g. 100 angles / G=9: the last block is [99]. Choosing
                # angle 98 in the penultimate block would make [99] invalid.
                # Exclude that choice now, while alternatives are available.
                next_start = end
                next_end = min(end + G, number_of_angles)
                if next_end - next_start == 1:
                    choices = choices[(choices < next_start - 1) |
                                      (choices > next_start + 1)]

                # safety check
                if len(choices) == 0:
                    raise RuntimeError(
                        f'No valid angles in block {b} [{start}, {end}) '
                        f'after neighbor/look-ahead exclusion; '
                        f'previous choice={prev_choice}, angles={number_of_angles}, G={G}'
                    )
                # safe CPU generator usage
                idx = torch.randint(len(choices), (1,), generator=gen)  # CPU
                choice = choices[idx.to(choices.device)]                # convert

               # choice = choices[torch.randint(len(choices), (1,), generator=gen)]
                idx_angles.append(choice.item())
                prev_choice = choice.item()

        else:
            index_angle = iteration % G
            idx_angles = []
            while index_angle < number_of_angles:
                idx_angles.append(index_angle)
                index_angle += G

        sinogram_mask = torch.zeros(
            sinograms.shape[-2], sinograms.shape[-1], device=sinograms.device
        )
        sinogram_mask[:, idx_angles] = 1.0
        sinogram_mask_c = 1.0 - sinogram_mask

        sinogram_1 = sinogram_mask_c * sinograms

        theta = -np.linspace(0.0, 2*np.pi, number_of_angles, endpoint=False)+np.pi

        if self.interpolate:
            sinogram_1 = self.interpolate_mask_new(
                sinograms, sinogram_mask, sinogram_mask_c, iteration
            )

        masks = sinogram_mask.cpu()

        # ==========================
        # FDK reconstruction
        # ==========================
        for i in range(sinogram_1.shape[0]):
        #    print(sinogram_1[i].shape)
            I = sinogram_1[i, 0].cpu()
       #     print(I.shape)
            reconstructions[i, 0] = self.fdk_tomosipo(
                torch.tensor(I.unsqueeze(0).unsqueeze(0)),
                angle_vector=theta,
                folds=self.folds,
            )
            mask = create_circular_mask(reconstructions.shape[-2],  reconstructions.shape[-2], reconstructions.shape[-2]//2)
            reconstructions[i,0]*=mask
            

        return (
            torch.tensor(reconstructions),
            sinograms,
            masks.unsqueeze(0)
        )


    def prepare_batch_test(self, sinograms):
        #sinograms = sinograms.squeeze()

        reconstructions = np.zeros(
            (sinograms.shape[0], 1, sinograms.shape[-2], sinograms.shape[-2])
        )
        number_of_angles = sinograms.shape[-1]
            
        theta = -np.linspace(0.0, 2*np.pi, number_of_angles, endpoint=False)+np.pi

        
        for i in range(sinograms.shape[0]):
            for j in range(1):
                I = sinograms[i,j].cpu()
                ### input of fbp should have shape [1,1, s, theta]
                reconstructions[i, j] = self.fdk_tomosipo(
                    torch.tensor(I.unsqueeze(0).unsqueeze(0)),
                    angle_vector=theta,
                    folds=1,
                )

        return (
            torch.tensor(reconstructions),
            sinograms,
        )

    def projection_tomosipo(self, img, sino, invariant_inference=False):
        """Compute tomographic projection."""
        angles = sino if isinstance(sino, int) else sino.shape[-1]
      #  geo = ctgeo.Geometry.parallel_default_parameters(
        #    image_shape=(sino.shape[0], 956, 956)
       # )
        geo = get_default_geometry()

        
        if invariant_inference == False:
            geo.angles=-np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
            #geo.image_shape = (sino.shape[0], 956, 956)
            op = to_autograd(make_operator(geo),num_extra_dims = 1, is_2d = True)
            sino = op(img[:, 0].to(self.device)).unsqueeze(1)
        else:
            geo.angles=-np.linspace(0, 2*np.pi, 1500, endpoint=False)+np.pi
            #geo.image_shape = (sino.shape[0], 956, 956)

            angles_old = -np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
            op = to_autograd(make_operator(geo),num_extra_dims = 1, is_2d = True)
            sino = op(img[:, 0].to(self.device)).unsqueeze(1)

        if invariant_inference == False:
            return torch.moveaxis(sino, -1, -2)
        else:
            return torch.moveaxis(sino, -1, -2), angles_old, geo.angles

    def fdk_tomosipo(self, sino, angle_vector=None, folds=None):
        """Perform filtered back-projection reconstruction."""
        angles = sino.shape[-1]
        geo = get_default_geometry()

        if angle_vector is not None and angle_vector[0] is not None:
            geo.angles = angle_vector
            geo.image_shape = (sino.shape[0], 956, 956)

        else:
            geo.angles=-np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi 
            geo.image_shape = (sino.shape[0], 956, 956)

        op = ct.make_operator(geo)
        sino = torch.moveaxis(sino, -1, -2)
        return fdk(op, sino[:, 0]).unsqueeze(1)


    def interpolate_mask_new(self, tensor, mask, mask_inv, iteration):
        device = tensor.device
        self.conv_local_avg = self.conv_local_avg.to(tensor.device)
        mask = mask.to(device)
        mask_inv = mask_inv.to(device)
        proj_in_copy = torch.clone(tensor)
        filtered_tensor = self.conv_local_avg(tensor)
        # --- combine: update masked pixels only ---
        combined = filtered_tensor * mask + proj_in_copy * mask_inv
        return combined







class Sparse2Inverse_ds_all_combinations:
    def __init__(self, device="cuda:0", random = False, grid_size=3, fill_zeros = True):
        self.device = device
        self.folds = 1
        self.batch_size = 8
        self.net_denoising = UNet(in_channels=1, out_channels=1).to(device)
        self.grid_size = grid_size
        self.random = random
        self.interpolate = fill_zeros
        # θ-direction interpolation (along angles)
        


        self.conv_theta = torch.nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(1, 3),
            padding=(0, 1),
            bias=False,
            padding_mode="reflect",
        )

        # s-direction interpolation (along detector bins)
        self.conv_s = torch.nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=(3, 1),
            padding=(1, 0),
            bias=False,
            padding_mode="reflect",
        )
        self.conv_theta = self.conv_theta.to(self.device)
        self.conv_s     = self.conv_s.to(self.device)
        
        
        for conv in [self.conv_theta, self.conv_s]:
            conv.requires_grad_(False)

        with torch.no_grad():
            self.conv_theta.weight[:] = torch.tensor([[[[0.5, 0.0, 0.5]]]])
            self.conv_s.weight[:] = torch.tensor([[[[0.5], [0.0], [0.5]]]])


    def forward(self, reconstruction, nr_angles, invariant_inference = False):
        output_denoising = self.net_denoising(reconstruction.float().to(self.device))
        if invariant_inference == False:
            output_denoising_sino = self.projection_tomosipo(output_denoising, nr_angles)
        else:
            mask = create_circular_mask( output_denoising.shape[-2],  output_denoising.shape[-2], output_denoising.shape[-2]//2)
            # Convert to torch tensor if needed
            mask_tensor = torch.from_numpy(mask)
            output_denoising = apply_mask(output_denoising.detach().cpu(), mask_tensor).to(self.device)
            output_denoising_sino, angles, angles_old = self.projection_tomosipo(output_denoising, nr_angles, invariant_inference = True)
        
        if invariant_inference == False:
            return output_denoising, output_denoising_sino
        else:
            return output_denoising, output_denoising_sino, angles, angles_old

    

    def prepare_batch(self, sinograms, iteration_theta, iteration_s):

        sinograms = sinograms.to(self.device)
        B = sinograms.shape[0]
        S = sinograms.shape[-2]
        T = sinograms.shape[-1]


        reco_theta = np.zeros((B, 1, S, S), dtype=np.float32)
        reco_s = np.zeros((B, 1, S, S), dtype=np.float32)
        target_reco = np.zeros((B, 1, S, S), dtype=np.float32)

        reconstructions = np.zeros((B, 1, S, S), dtype=np.float32)
        number_of_angles = T

        # --------------------------
        # grid size handling
        # --------------------------
        if isinstance(self.grid_size, Number):
            grid_size = self.grid_size
        elif isinstance(self.grid_size, (list, tuple)):
            grid_size = random.choice(self.grid_size)
        else:
            raise TypeError("grid_size must be number or list/tuple")

        G = grid_size ** 2   

        # =========================================================
        # DOUBLE SPLIT INDEXING (FULL COMBINATIONS)
        # =========================================================
        angle_id = iteration_theta % G
        det_id   = iteration_s % G



        # =========================================================
        # ANGULAR MASK
        # =========================================================
        idx_angles = []
        start_a = angle_id
        while start_a < number_of_angles:
            idx_angles.append(start_a)
            start_a += G

        sinogram_mask = torch.zeros(S, T, device=sinograms.device)
        sinogram_mask[:, idx_angles] = 1.0

        sinogram_mask_c = 1.0 - sinogram_mask
        sino_theta = sinogram_mask_c * sinograms

        # =========================================================
        # DETECTOR MASK
        # =========================================================
        idx_s = []
        start_s = det_id
        while start_s < S:
            idx_s.append(start_s)
            start_s += G

        sinogram_mask_s = torch.zeros(S, T, device=sinograms.device)
        sinogram_mask_s[idx_s, :] = 1.0

        sinogram_mask_s_c = 1.0 - sinogram_mask_s
        sino_s = sinogram_mask_s_c * sinograms

        # =========================================================
        # OPTIONAL INTERPOLATION (kept consistent)
        # =========================================================
        if self.interpolate:
            sino_theta = self.interpolate_mask_new(
                sinograms, sinogram_mask, sinogram_mask_c, iteration_theta, direction="theta"
            )
            sino_s = self.interpolate_mask_new(
                sinograms, sinogram_mask_s, sinogram_mask_s_c, iteration_s, direction="s"
            )

        # =========================================================
        # FBP
        # =========================================================
        theta = -np.linspace(0.0, 2*np.pi, T, endpoint=False)+np.pi



        for i in range(B):
            reco_theta[i, 0] = self.fdk_tomosipo(
                sino_theta[i:i+1].detach().cpu().contiguous(),
                angle_vector=theta,
                folds=self.folds,
            )

            reco_s[i, 0] = self.fdk_tomosipo(
                sino_s[i:i+1].detach().cpu().contiguous(),
                angle_vector=theta,
                folds=self.folds,
            )

        # target (full)
        target_reco = np.zeros((B, 1, S, S), dtype=np.float32)
        for i in range(B):
            target_reco[i, 0] = self.fdk_tomosipo(
                sinograms[i:i+1].detach().cpu().contiguous(),
                angle_vector=theta,
                folds=self.folds,
            )

        return (
            torch.from_numpy(reco_theta).float(),
            torch.from_numpy(reco_s).float(),
            torch.from_numpy(target_reco).float(),
            sinograms,
            sinogram_mask.unsqueeze(0).cpu(),
            sinogram_mask_s.unsqueeze(0).cpu(),
        )
        

    def prepare_batch_test(self, sinograms):
        #sinograms = sinograms.squeeze()

        reconstructions = np.zeros(
            (sinograms.shape[0], 1, sinograms.shape[-2], sinograms.shape[-2])
        )
        number_of_angles = sinograms.shape[-1]
            
        theta = -np.linspace(0.0, 2*np.pi, number_of_angles, endpoint=False)+np.pi

        
        for i in range(sinograms.shape[0]):
            for j in range(1):
                I = sinograms[i,j].cpu()
                ### input of fbp should have shape [1,1, s, theta]
                reconstructions[i, j] = self.fdk_tomosipo(
                    torch.tensor(I.unsqueeze(0).unsqueeze(0)),
                    angle_vector=theta,
                    folds=1,
                )

        return (
            torch.tensor(reconstructions),
            sinograms,
        )




    def projection_tomosipo(self, img, sino, invariant_inference=False):
        """Compute tomographic projection."""
        angles = sino if isinstance(sino, int) else sino.shape[-1]
      #  geo = ctgeo.Geometry.parallel_default_parameters(
        #    image_shape=(sino.shape[0], 956, 956)
       # )
        geo = get_default_geometry()

        
        if invariant_inference == False:
            geo.angles=-np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
            #geo.image_shape = (sino.shape[0], 956, 956)
            op = to_autograd(make_operator(geo),num_extra_dims = 1, is_2d = True)
            sino = op(img[:, 0].to(self.device)).unsqueeze(1)
        else:
            geo.angles=-np.linspace(0, 2*np.pi, 1500, endpoint=False)+np.pi
            #geo.image_shape = (sino.shape[0], 956, 956)

            angles_old = -np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi
            op = to_autograd(make_operator(geo),num_extra_dims = 1, is_2d = True)
            sino = op(img[:, 0].to(self.device)).unsqueeze(1)

        if invariant_inference == False:
            return torch.moveaxis(sino, -1, -2)
        else:
            return torch.moveaxis(sino, -1, -2), angles_old, geo.angles

    def fdk_tomosipo(self, sino, angle_vector=None, folds=None):
        """Perform filtered back-projection reconstruction."""
        angles = sino.shape[-1]
        geo = get_default_geometry()

        if angle_vector is not None and angle_vector[0] is not None:
            geo.angles = angle_vector
            geo.image_shape = (sino.shape[0], 956, 956)

        else:
            geo.angles=-np.linspace(0, 2*np.pi, angles, endpoint=False)+np.pi 
            geo.image_shape = (sino.shape[0], 956, 956)

        op = ct.make_operator(geo)
        sino = torch.moveaxis(sino, -1, -2)
        return fdk(op, sino[:, 0]).unsqueeze(1)


    def interpolate_mask_new(self, tensor, mask, mask_inv, iteration, direction):
        """
        tensor    : [B,1,S,T]
        mask      : [S,T]   (1 = masked → interpolate)
        mask_inv  : [S,T]   (1 = keep original)
        direction : "theta" or "s"
        """

        device = tensor.device

        # Broadcast masks
        mask = mask.to(device).unsqueeze(0).unsqueeze(0)       # [1,1,S,T]
        mask_inv = mask_inv.to(device).unsqueeze(0).unsqueeze(0)

        original = tensor  # no clone
        # -------------------------------
        # Detect mask orientation
        # -------------------------------
        col_variance = mask[0, 0].sum(dim=0).var()   # θ variation
        row_variance = mask[0, 0].sum(dim=1).var()   # s variation



        if col_variance > row_variance:
            filtered = self.conv_theta(tensor)  # angular interpolation
            interp_dir = "theta"
        else:
            filtered = self.conv_s(tensor)      # s-direction interpolation
            interp_dir = "s"

        # Replace masked pixels only
        combined = filtered * mask + original * mask_inv



        return combined





def validate_average(validation_dataloader, N2I, random=False):
    full_recos = []
    MSEs = []
    Ims = []
    Recos = []

    random_partitioning = N2I.random
    N2I.random = False  # ensure deterministic partitioning during validation

    # normalize grid_size
    grid_sizes = N2I.grid_size
    if isinstance(grid_sizes, int):
        grid_sizes = [grid_sizes]

    with torch.no_grad():
        for sinos, ims in validation_dataloader:
            # Expected layout: [B, 1, S, T]
            # S = detector bins, T = angles
            sinos = sinos.to(N2I.device)
            ims = ims.to(N2I.device)

            batch_size = sinos.shape[0]
            S = sinos.shape[-2]
            num_angles = sinos.shape[-1]
            H, W = ims.shape[-2], ims.shape[-1]

            theta = -np.linspace(0.0, 2*np.pi, num_angles, endpoint=False)+np.pi

            # -------------------------------------------------
            # Full FDK reconstruction, sample-by-sample.
            # Avoids passing the whole batch into fdk_tomosipo().
            # -------------------------------------------------
            recos_given_np = np.zeros(
                (batch_size, 1, S, S),
                dtype=np.float32
            )

            for i in range(batch_size):
                I = sinos[i, 0].detach().cpu().clone().contiguous()  # [S, T]

                reco_i = N2I.fdk_tomosipo(
                    I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, T]
                    angle_vector=theta,
                    folds=N2I.folds,
                )

                recos_given_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

            recos_given = torch.from_numpy(recos_given_np).float().to(N2I.device)

            mask = create_circular_mask(
                recos_given.shape[-2],
                recos_given.shape[-2],
                recos_given.shape[-2] // 2 - 10
            )
            recos_given *= torch.from_numpy(mask).to(
                device=recos_given.device,
                dtype=recos_given.dtype
            )

            final_recos_all_grids = []

            # ---------- LOOP OVER GRID SIZES ----------
            for g in grid_sizes:
                N2I.grid_size = g

                num_splits = g ** 2
                assert num_angles >= num_splits

                final_recos = torch.zeros(
                    (batch_size, 1, H, W),
                    device=N2I.device,
                    dtype=ims.dtype,
                )

                # ---------- LOOP OVER PARTITIONS ----------
                for iteration in range(num_splits):
                    recos, sinos_masked, _ = N2I.prepare_batch(
                        sinos.cpu(),
                        iteration
                    )

                    recos = recos.to(N2I.device)
                    sinos_masked = sinos_masked.to(N2I.device)

                    input_x_den = recos[:, 0:1]
                    output_reco, _ = N2I.forward(input_x_den, sinos_masked)

                    mask = create_circular_mask(
                        output_reco.shape[-2],
                        output_reco.shape[-2],
                        output_reco.shape[-2] // 2
                    )
                    mask_tensor = torch.from_numpy(mask)

                    output_reco = apply_mask(
                        output_reco.detach().cpu(),
                        mask_tensor
                    ).to(N2I.device)

                    final_recos += output_reco / num_splits

                final_recos_all_grids.append(final_recos)

            # ---------- AVERAGE OVER GRID SIZES ----------
            final_recos = torch.stack(final_recos_all_grids, dim=0).mean(dim=0)

            full_recos.append(final_recos)
            Ims.append(ims)
            Recos.append(recos_given)

            err = torch.mean(
                torch.mean((final_recos.squeeze(1) - ims) ** 2, dim=-1),
                dim=-1,
            )
            MSEs.append(err)

    # restore original grid_size/random setting
    N2I.grid_size = grid_sizes if len(grid_sizes) > 1 else grid_sizes[0]
    N2I.random = random_partitioning

    full_recos = torch.cat(full_recos, dim=0)
    Ims = torch.cat(Ims, dim=0)
    Recos = torch.cat(Recos, dim=0)
    MSEs = torch.cat(MSEs, dim=0)

    return full_recos, MSEs, Ims, Recos




def validate_P_invariant(validation_dataloader, N2I, random=False, full_size=1500):
    full_recos = []
    MSEs = []
    Ims = []
    Recos = []

    random_partitioning = N2I.random
    N2I.random = False  # ensure deterministic partitioning during validation

    grid_sizes = N2I.grid_size
    if isinstance(grid_sizes, int):
        grid_sizes = [grid_sizes]

    with torch.no_grad():
        for sinos, ims in validation_dataloader:
            # Expected layout: [B, 1, S, T]
            # S = detector bins, T = angles
            sinos = sinos.to(N2I.device)
            ims = ims.to(N2I.device)

            batch_size = sinos.shape[0]
            S = sinos.shape[-2]
            num_angles = sinos.shape[-1]
            H, W = ims.shape[-2], ims.shape[-1]

            theta = -np.linspace(0.0, 2*np.pi, num_angles, endpoint=False)+np.pi

            # -------------------------------------------------
            # Full FDK reconstruction, sample-by-sample.
            # Avoids passing the whole batch into fdk_tomosipo().
            # -------------------------------------------------
            recos_given_np = np.zeros(
                (batch_size, 1, S, S),
                dtype=np.float32
            )

            for i in range(batch_size):
                I = sinos[i, 0].detach().cpu().clone().contiguous()  # [S, T]

                reco_i = N2I.fdk_tomosipo(
                    I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, T]
                    angle_vector=theta,
                    folds=N2I.folds,
                )

                recos_given_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

            recos_given = torch.from_numpy(recos_given_np).float().to(N2I.device)

            final_recos_all_grids = []

            # ---------- LOOP OVER GRID SIZES ----------
            for g in grid_sizes:
                N2I.grid_size = g

                num_splits = g ** 2
                assert num_angles >= num_splits

                final_sino = None
                mask_sum = torch.zeros(
                    (batch_size, 1, S, full_size),
                    device=sinos.device,
                    dtype=sinos.dtype,
                )

                # ---------- LOOP OVER PARTITIONS ----------
                for iteration in range(num_splits):
                    recos, sinos_masked, mask = N2I.prepare_batch(
                        sinos.cpu(),
                        iteration
                    )

                    recos = recos.to(N2I.device)
                    sinos_masked = sinos_masked.to(N2I.device)

                    input_x_den = recos[:, 0:1]
                    _, output_sino, ang, old_ang = N2I.forward(
                        input_x_den,
                        sinos_masked,
                        invariant_inference=True
                    )

                    # mask shape: [1, S, W_orig]
                    _, mask_S, W_orig = mask.shape

                    expand_factor = full_size // W_orig

                    mask_big = torch.ones(
                        (1, S, full_size),
                        dtype=mask.dtype
                    )

                    for i in range(W_orig):
                        # zero/one mask positions corresponding to the original partition
                        mask_big[:, :, i * expand_factor] = mask[:, :, i]

                    mask_big = mask_big.to(
                        device=output_sino.device,
                        dtype=output_sino.dtype
                    )

                    if mask_big.dim() == 3:
                        mask_big = mask_big.unsqueeze(0)  # [1, 1, S, full_size]

                    output_sino_J = output_sino * mask_big

                    if final_sino is None:
                        final_sino = torch.zeros_like(output_sino)

                    final_sino += output_sino_J
                    mask_sum += mask_big

                averaged_sino = final_sino / torch.clamp(mask_sum, min=1e-8)

                # -------------------------------------------------
                # Final FDK from invariant sinogram, sample-by-sample.
                # full_size is the number of angles after invariant inference.
                # -------------------------------------------------
                theta_full = -np.linspace(0.0, 2*np.pi, full_size, endpoint=False)+np.pi

                final_reco_np = np.zeros(
                    (batch_size, 1, S, S),
                    dtype=np.float32
                )

                for i in range(batch_size):
                    I = averaged_sino[i, 0].detach().cpu().clone().contiguous()

                    reco_i = N2I.fdk_tomosipo(
                        I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, full_size]
                        angle_vector=theta_full,
                        folds=N2I.folds,
                    )

                    final_reco_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

                final_reco = torch.from_numpy(final_reco_np).float().to(N2I.device)

                mask = create_circular_mask(
                    final_reco.shape[-2],
                    final_reco.shape[-2],
                    final_reco.shape[-2] // 2
                )
                mask_tensor = torch.from_numpy(mask)

                final_reco = apply_mask(
                    final_reco.detach().cpu(),
                    mask_tensor
                ).to(N2I.device)

                final_recos_all_grids.append(final_reco)

            final_recos = torch.stack(final_recos_all_grids, dim=0).mean(dim=0)

            full_recos.append(final_recos)
            Ims.append(ims)
            Recos.append(recos_given)

            err = torch.mean(
                torch.mean((final_recos.squeeze(1) - ims) ** 2, dim=-1),
                dim=-1,
            )
            MSEs.append(err)

    N2I.grid_size = grid_sizes if len(grid_sizes) > 1 else grid_sizes[0]
    N2I.random = random_partitioning

    full_recos = torch.cat(full_recos, dim=0)
    Ims = torch.cat(Ims, dim=0)
    Recos = torch.cat(Recos, dim=0)
    MSEs = torch.cat(MSEs, dim=0)

    return full_recos, MSEs, Ims, Recos

def validate_average_ds(validation_dataloader, N2I, random=False):
    full_recos = []
    MSEs = []
    Ims = []
    Recos = []

    random_partitioning = N2I.random
    N2I.random = False  # ensure deterministic partitioning during validation

    # normalize grid_size
    grid_sizes = N2I.grid_size
    if isinstance(grid_sizes, int):
        grid_sizes = [grid_sizes]

    with torch.no_grad():
        for sinos, ims in validation_dataloader:
            # Expected layout: [B, 1, S, T]
            sinos = sinos.to(N2I.device)
            ims = ims.to(N2I.device)

            batch_size = sinos.shape[0]
            S = sinos.shape[-2]
            num_angles = sinos.shape[-1]
            H, W = ims.shape[-2], ims.shape[-1]

            theta = -np.linspace(0.0, 2*np.pi, num_angles, endpoint=False) + np.pi

            # -------------------------------------------------
            # Full FDK reconstruction, sample-by-sample.
            # -------------------------------------------------
            recos_given_np = np.zeros((batch_size, 1, S, S), dtype=np.float32)

            for i in range(batch_size):
                I = sinos[i, 0].detach().cpu().clone().contiguous()  # [S, T]

                reco_i = N2I.fdk_tomosipo(
                    I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, T]
                    angle_vector=theta,
                    folds=N2I.folds,
                )

                recos_given_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

            recos_given = torch.from_numpy(recos_given_np).float().to(N2I.device)

            mask = create_circular_mask(
                recos_given.shape[-2],
                recos_given.shape[-2],
                recos_given.shape[-2] // 2 - 10
            )
            recos_given *= torch.from_numpy(mask).to(
                device=recos_given.device,
                dtype=recos_given.dtype
            )

            final_recos_all_grids = []

            # ---------- LOOP OVER GRID SIZES ----------
            for g in grid_sizes:
                N2I.grid_size = g

                num_splits = g ** 2
                assert num_angles >= num_splits

                final_recos = torch.zeros(
                    (batch_size, 1, H, W),
                    device=N2I.device,
                    dtype=ims.dtype,
                )

                # ---------- LOOP OVER PARTITIONS ----------
                for iteration in range(num_splits):
                    reco_theta, reco_s, sinos_masked, _, _, _ = N2I.prepare_batch(
                        sinos.cpu(), iteration, iteration
                    )

                    reco_theta = reco_theta.to(N2I.device)
                    reco_s = reco_s.to(N2I.device)
                    sinos_masked = sinos_masked.to(N2I.device)  # Keep sparse layout intact

                    # Dual-direction pass (fixed: passing matching sparse mask tracking tensor)
                    output_reco_theta, _ = N2I.forward(reco_theta, sinos_masked)
                    output_reco_s, _ = N2I.forward(reco_s, sinos_masked)
                    
                    # Blend the structural passes together 
                    output_reco = 0.5 * (output_reco_theta + output_reco_s)

                    mask_circ = create_circular_mask(
                        output_reco.shape[-2],
                        output_reco.shape[-2],
                        output_reco.shape[-2] // 2
                    )
                    mask_tensor = torch.from_numpy(mask_circ)

                    output_reco = apply_mask(
                        output_reco.detach().cpu(),
                        mask_tensor
                    ).to(N2I.device)

                    final_recos += output_reco / num_splits

                final_recos_all_grids.append(final_recos)

            # ---------- AVERAGE OVER GRID SIZES ----------
            final_recos = torch.stack(final_recos_all_grids, dim=0).mean(dim=0)

            full_recos.append(final_recos)
            Ims.append(ims)
            Recos.append(recos_given)

            err = torch.mean(
                torch.mean((final_recos.squeeze(1) - ims) ** 2, dim=-1),
                dim=-1,
            )
            MSEs.append(err)

    N2I.grid_size = grid_sizes if len(grid_sizes) > 1 else grid_sizes[0]
    N2I.random = random_partitioning

    full_recos = torch.cat(full_recos, dim=0)
    Ims = torch.cat(Ims, dim=0)
    Recos = torch.cat(Recos, dim=0)
    MSEs = torch.cat(MSEs, dim=0)

    return full_recos, MSEs, Ims, Recos

def validate_P_invariant_doublesplit(validation_dataloader, N2I, random=False, full_size=1500):
    full_recos = []
    MSEs = []
    Ims = []
    Recos = []

    random_partitioning = N2I.random
    N2I.random = False  # ensure deterministic partitioning during validation

    grid_sizes = N2I.grid_size
    if isinstance(grid_sizes, int):
        grid_sizes = [grid_sizes]

    with torch.no_grad():
        for sinos, ims in validation_dataloader:
            # Expected layout: [B, 1, S, T]
            sinos = sinos.to(N2I.device)
            ims = ims.to(N2I.device)

            batch_size = sinos.shape[0]
            S = sinos.shape[-2]
            num_angles = sinos.shape[-1]
            H, W = ims.shape[-2], ims.shape[-1]

            theta = -np.linspace(0.0, 2*np.pi, num_angles, endpoint=False) + np.pi

            # -------------------------------------------------
            # Full FDK reconstruction, sample-by-sample.
            # -------------------------------------------------
            recos_given_np = np.zeros((batch_size, 1, S, S), dtype=np.float32)

            for i in range(batch_size):
                I = sinos[i, 0].detach().cpu().clone().contiguous()  # [S, T]

                reco_i = N2I.fdk_tomosipo(
                    I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, T]
                    angle_vector=theta,
                    folds=N2I.folds,
                )

                recos_given_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

            recos_given = torch.from_numpy(recos_given_np).float().to(N2I.device)

            final_recos_all_grids = []

            # ---------- LOOP OVER GRID SIZES ----------
            for g in grid_sizes:
                N2I.grid_size = g

                num_splits = g ** 2
                assert num_angles >= num_splits

                final_sino = None
                mask_sum = torch.zeros(
                    (batch_size, 1, S, full_size),
                    device=sinos.device,
                    dtype=sinos.dtype,
                )

                # ---------- LOOP OVER PARTITIONS ----------
                for iteration in range(num_splits):
                    reco_theta, reco_s, sinos_masked, _, mask_theta, mask_s = N2I.prepare_batch(
                        sinos.cpu(), iteration, iteration
                    )

                    reco_theta = reco_theta.to(N2I.device)
                    reco_s = reco_s.to(N2I.device)
                    sinos_masked = sinos_masked.to(N2I.device)

                    # θ-direction pass
                    _, output_sino_theta, ang, old_ang = N2I.forward(
                        reco_theta,
                        sinos_masked,
                        invariant_inference=True
                    )

                    # s-direction pass
                    _, output_sino_s, ang, old_ang = N2I.forward(
                        reco_s,
                        sinos_masked,
                        invariant_inference=True
                    )

                    # mask shapes: [1, S, W_orig]
                    _, mask_S, W_orig = mask_theta.shape
                    expand_factor = full_size // W_orig

                    mask_big_theta = torch.ones((1, S, full_size), dtype=mask_theta.dtype)
                    mask_big_s = torch.ones((1, S, full_size), dtype=mask_s.dtype)

                    for i in range(W_orig):
                        mask_big_theta[:, :, i * expand_factor] = mask_theta[:, :, i]
                        mask_big_s[:, :, i * expand_factor] = mask_s[:, :, i]

                    mask_big_theta = mask_big_theta.to(device=output_sino_theta.device, dtype=output_sino_theta.dtype)
                    mask_big_s = mask_big_s.to(device=output_sino_s.device, dtype=output_sino_s.dtype)

                    if mask_big_theta.dim() == 3:
                        mask_big_theta = mask_big_theta.unsqueeze(0)  # [1, 1, S, full_size]
                    if mask_big_s.dim() == 3:
                        mask_big_s = mask_big_s.unsqueeze(0)

                    # Accumulate joint channels
                    output_sino_J = (output_sino_theta * mask_big_theta) + (output_sino_s * mask_big_s)
                    mask_comb = mask_big_theta + mask_big_s

                    if final_sino is None:
                        final_sino = torch.zeros_like(output_sino_J)

                    final_sino += output_sino_J
                    mask_sum += mask_comb

                # Safe non-zero division element selection matching single-split structure safely
                averaged_sino = torch.where(mask_sum > 0, final_sino / mask_sum, torch.zeros_like(final_sino))

                # -------------------------------------------------
                # Final FDK from invariant sinogram, sample-by-sample.
                # -------------------------------------------------
                theta_full = -np.linspace(0.0, 2*np.pi, full_size, endpoint=False) + np.pi

                final_reco_np = np.zeros((batch_size, 1, S, S), dtype=np.float32)

                for i in range(batch_size):
                    I = averaged_sino[i, 0].detach().cpu().clone().contiguous()

                    reco_i = N2I.fdk_tomosipo(
                        I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, full_size]
                        angle_vector=theta_full,
                        folds=N2I.folds,
                    )

                    final_reco_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

                final_reco = torch.from_numpy(final_reco_np).float().to(N2I.device)

                mask = create_circular_mask(
                    final_reco.shape[-2],
                    final_reco.shape[-2],
                    final_reco.shape[-2] // 2
                )
                mask_tensor = torch.from_numpy(mask)

                final_reco = apply_mask(
                    final_reco.detach().cpu(),
                    mask_tensor
                ).to(N2I.device)

                final_recos_all_grids.append(final_reco)

            final_recos = torch.stack(final_recos_all_grids, dim=0).mean(dim=0)

            full_recos.append(final_recos)
            Ims.append(ims)
            Recos.append(recos_given)

            err = torch.mean(
                torch.mean((final_recos.squeeze(1) - ims) ** 2, dim=-1),
                dim=-1,
            )
            MSEs.append(err)

    N2I.grid_size = grid_sizes if len(grid_sizes) > 1 else grid_sizes[0]
    N2I.random = random_partitioning

    full_recos = torch.cat(full_recos, dim=0)
    Ims = torch.cat(Ims, dim=0)
    Recos = torch.cat(Recos, dim=0)
    MSEs = torch.cat(MSEs, dim=0)

    return full_recos, MSEs, Ims, Recos


#### -----validate with strategy of Proj2Proj ------ #######
def validate_direct(validation_dataloader, N2I):
    full_recos = []
    MSEs = []
    Ims = []
    Recos = []

    grid_sizes = N2I.grid_size
    if isinstance(grid_sizes, int):
        grid_sizes = [grid_sizes]

    with torch.no_grad():
        for sinos, ims in validation_dataloader:
            # Expected layout: [B, 1, S, T]
            # S = detector bins, T = angles
            sinos = sinos.to(N2I.device)
            ims = ims.to(N2I.device)

            B = sinos.shape[0]
            S = sinos.shape[-2]
            T = sinos.shape[-1]

            theta =-np.linspace(0.0, 2*np.pi, T, endpoint=False)+np.pi

            # -------------------------------------------------
            # Reconstruct full input sinograms sample-by-sample.
            # -------------------------------------------------
            recos_given_np = np.zeros(
                (B, 1, S, S),
                dtype=np.float32
            )

            for i in range(B):
                I = sinos[i, 0].detach().cpu()  # [S, T]

                reco_i = N2I.fdk_tomosipo(
                    I.unsqueeze(0).unsqueeze(0),  # [1, 1, S, T]
                    angle_vector=theta,
                    folds=N2I.folds,
                )

                recos_given_np[i, 0] = reco_i[0, 0].detach().cpu().numpy()

            recos_given = torch.from_numpy(recos_given_np).float().to(N2I.device)

            # Optional mask for consistency with your other validation functions
            mask = create_circular_mask(
                recos_given.shape[-2],
                recos_given.shape[-2],
                recos_given.shape[-2] // 2
            )
            recos_given = recos_given * torch.from_numpy(mask).to(
                device=recos_given.device,
                dtype=recos_given.dtype
            )

            final_recos_all_grids = []

            for g in grid_sizes:
                N2I.grid_size = g

                input_x_den = recos_given[:, 0:1]

                # Pass the original sinogram layout [B, 1, S, T]
                output_reco, _ = N2I.forward(input_x_den, sinos)

                mask = create_circular_mask(
                    output_reco.shape[-2],
                    output_reco.shape[-2],
                    output_reco.shape[-2] // 2
                )

                mask_tensor = torch.from_numpy(mask)
                output_reco = apply_mask(
                    output_reco.detach().cpu(),
                    mask_tensor
                ).to(N2I.device)

                final_recos_all_grids.append(output_reco)

            final_recos = torch.stack(final_recos_all_grids, dim=0).mean(dim=0)

            full_recos.append(final_recos)
            Ims.append(ims)
            Recos.append(recos_given)

            err = torch.mean(
                torch.mean((final_recos.squeeze(1) - ims) ** 2, dim=-1),
                dim=-1,
            )
            MSEs.append(err)

    N2I.grid_size = grid_sizes if len(grid_sizes) > 1 else grid_sizes[0]

    full_recos = torch.cat(full_recos, dim=0)
    Ims = torch.cat(Ims, dim=0)
    Recos = torch.cat(Recos, dim=0)
    MSEs = torch.cat(MSEs, dim=0)

    return full_recos, MSEs, Ims, Recos
