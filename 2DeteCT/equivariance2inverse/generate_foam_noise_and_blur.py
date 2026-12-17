#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import math

import ct_experiment_utils as ceu
from folder_locations import get_foam_folder

def calc_gaussian_PSF(sigma, radius, sampling):
    num_samples = (2*radius+1) * sampling
    offset = 0.5-(1/(sampling))/2
    x = torch.linspace(-radius-offset, radius+offset, num_samples, dtype=torch.float32)
    oversampled_kernel = 1/math.sqrt(2*math.pi*sigma*sigma)*torch.exp(-(x*x)/(2*sigma*sigma))
    kernel = torch.mean(oversampled_kernel.reshape(-1, sampling), axis=1)
    return kernel / torch.sum(kernel)

def simulate_detector(proj, photon_count, blur_weights=None, gauss_var=0): 
    # Undo log transform and flat fielding and add poisson noise
    # a constant flat field at *photon_count* is assumed
    photon_proj = torch.poisson(
        torch.exp(-proj)*photon_count
    )
    photon_proj
    
    if blur_weights is not None:
        blur_weights = blur_weights[None, :]
        conv = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=blur_weights.size(), bias=False, padding="same", padding_mode="replicate")
        conv.requires_grad_(False)
        conv.weight[...] = blur_weights[None, None, ...]
        photon_proj = conv(photon_proj[:, None, ...].to(dtype=torch.float32))[:, 0, ...]
    
    if gauss_var != 0 :
        photon_proj = torch.normal(photon_proj, math.sqrt(gauss_var))
        
    photon_proj = torch.round(photon_proj).to(dtype=torch.int32)
    
    # A measurement of zero or negative photons would
    # result in numerical problems, so at least one photon is assumed everywhere
    photon_proj[photon_proj < 1] = 1

    return photon_proj

if __name__ == "__main__":
    base_path = get_foam_folder()
    proj_in_path = base_path / "proj"
    proj_out_path = base_path / "proj_poisson500_gaus50"
    proj_out_path_blurred = base_path / "proj_blurred_poisson500_gaus50"
    proj_ref_path = base_path / "proj_poisson500_gaus50_ref"
    proj_ref_path_blurred = base_path / "proj_blurred_poisson500_gaus50_ref"
    
    photon_count = 500
    gauss_var = 50
    batch_size = 512
    num_imgs = 5120
    
    ref_img = 1024
    num_noisy_ref_imgs = 1024
    
    blur_weights = calc_gaussian_PSF(sigma=0.8, radius=3, sampling=11)
    print(f"blur_weights = {repr(blur_weights.numpy())}")
    
    
    steps = list(range(0, num_imgs, batch_size))+[num_imgs]
    for i in range(len(steps)-1):
        start = steps[i]
        stop = steps[i+1]
        proj_clean = torch.from_numpy(ceu.load_stack(proj_in_path, range_start=start, range_stop=stop))
        
        print(f"min transmittance = {torch.min(torch.exp(-proj_clean))}")
        
        print("Simulating non-blurred noise")
        proj = simulate_detector(proj_clean, photon_count=photon_count, blur_weights=None, gauss_var=gauss_var)
        ceu.save_stack(proj_out_path, proj, range_start=start)
        
        print("Simulating blurred noise")
        proj = simulate_detector(proj_clean, photon_count=photon_count, blur_weights=blur_weights, gauss_var=gauss_var)
        ceu.save_stack(proj_out_path_blurred, proj, range_start=start, exist_ok=True)
    
    proj_clean = torch.from_numpy(ceu.load_stack(proj_in_path, range_start=ref_img, range_stop=ref_img+1))
    batch_clean = proj_clean.repeat(batch_size, 1, 1)
    
    steps = list(range(0, num_noisy_ref_imgs, batch_size))+[num_noisy_ref_imgs]
    for i in range(len(steps)-1):
        start = steps[i]
        curr_batch_size = steps[i+1]-start
        
        print("Simulating non-blurred noise for reference images")
        proj = simulate_detector(batch_clean, photon_count=photon_count, blur_weights=None, gauss_var=gauss_var)
        ceu.save_stack(proj_ref_path, proj, range_start=start, exist_ok=True)
        
        print("Simulating blurred noise for reference images")
        proj = simulate_detector(batch_clean, photon_count=photon_count, blur_weights=blur_weights, gauss_var=gauss_var)
        ceu.save_stack(proj_ref_path_blurred, proj, range_start=start, exist_ok=True)