#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

from folder_locations import get_foam_folder, get_twodet_folder
from data_loaders import TiffFolderLoader, ProjectionLoader2Detect
from tqdm import tqdm
from dataset_consts import get_dataset_const

def calc_data_std(proj_loader, selected_slices, estimation_region):
    regions = []
    for i in tqdm(selected_slices):
        proj = proj_loader[i]
        regions.append(proj[estimation_region[0], estimation_region[1]])
        
    region_std = np.mean(np.std(np.stack(regions, axis=0), axis=0))
    return region_std

if __name__ == "__main__":
    foam_path = get_foam_folder() / "proj_poisson500_gaus50_ref"
    foam_path_blurred = get_foam_folder() / "proj_blurred_poisson500_gaus50_ref"
    foam_selected_slices = range(0, 1024)
    foam_estimation_region = (slice(0, 512), slice(0, 384))
    foam_prf = get_dataset_const("prf_foam")
    foam_photon_count = 500
    
    foam_std = calc_data_std(
        TiffFolderLoader(foam_path, log_transform=True, photon_count=foam_photon_count, deconvolve_prf = None),
        foam_selected_slices,
        foam_estimation_region
        )
    print(f'"std_foam" : {foam_std},')
    foam_std_blurred = calc_data_std(
        TiffFolderLoader(foam_path_blurred, log_transform=True, photon_count=foam_photon_count, deconvolve_prf = None),
        foam_selected_slices,
        foam_estimation_region
        )
    print(f'"std_foam_blur" : {foam_std_blurred},')
    foam_std_deconvolved = calc_data_std(
        TiffFolderLoader(foam_path_blurred, log_transform=True, photon_count=foam_photon_count, deconvolve_prf = foam_prf),
        foam_selected_slices,
        foam_estimation_region
        )
    print(f'"std_foam_deconvolved" : {foam_std_deconvolved},')
    
    for downsampling in [1, 2, 4]:
        twodet_path = get_twodet_folder()
        twodet_selected_slices = range(4200, 4500)
        twodet_estimation_region = (slice(1000, 3000), slice(1850//downsampling, 1950//downsampling))
        twodet_prf = (
            get_dataset_const(f"prf_twodet_1_down{downsampling}"),
            get_dataset_const(f"prf_twodet_2_down{downsampling}")
            )
        
        for mode in [1, 2]:        
            twodet_std_blurred = calc_data_std(
                ProjectionLoader2Detect(twodet_path, mode=mode, log_transform=True, correct_flatfield=True, output_flatfield=False, deconvolve_prf = None, downsampling = downsampling),
                twodet_selected_slices,
                twodet_estimation_region
                )
            print(f'"std_twodet_{mode}_down{downsampling}" : {twodet_std_blurred},')
            twodet_std_deconvolved = calc_data_std(
                ProjectionLoader2Detect(twodet_path, mode=mode, log_transform=True, correct_flatfield=True, output_flatfield=False, deconvolve_prf = twodet_prf[mode-1], downsampling = downsampling),
                twodet_selected_slices,
                twodet_estimation_region
                )
            print(f'"std_twodet_{mode}_down{downsampling}_deconvolved" : {twodet_std_deconvolved},')
        
        