#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strongly based upon code from the below repositories:
- https://github.com/ahendriksen/noise2inverse
- https://github.com/dmpelt/foam_ct_phantom
"""

import foam_ct_phantom 
import numpy as np
import ct_experiment_utils as ceu
from folder_locations import get_foam_folder

# Phantom parameters
phantom_base_path = get_foam_folder()
h5_path = phantom_base_path / "h5"
h5_path.mkdir(parents=True, exist_ok=True)
num_voxels=256
num_slices=256
num_angles=512
supersampling_proj=4
supersampling_volume=4

random_seeds=[
    9388, 3907, 7804, 7127, 9613,
    3080, 9745, 2842, 4354, 6428,
    380, 1558, 5045, 9789, 9881,
    6262, 8865, 3549, 4005, 602]

nspheres_per_unit=10000

for i, random_seed in enumerate(random_seeds):
    # Paths
    phantom_path_h5 = h5_path / f"phantom_{i}.h5"
    proj_path_h5 = h5_path / f"proj_{i}.h5"
    vol_path_h5 = h5_path / f"vol_{i}.h5"
    
    out_proj_path = phantom_base_path / "proj"
    out_vol_path = phantom_base_path / "vol"
    
    foam_ct_phantom.FoamPhantom.generate(phantom_path_h5, random_seed, nspheres_per_unit=nspheres_per_unit)
    
    # Define projection geometry
    pg = foam_ct_phantom.ParallelGeometry(
        nx=num_voxels * 3 // 2,
        ny=num_slices,
        angles=np.linspace(0, np.pi, num_angles, False),
        pixsize=2 / num_voxels,
        supersampling=supersampling_proj,
    )
    
    # define volume geometry
    vg = foam_ct_phantom.VolumeGeometry(
        nx=num_voxels,
        ny=num_slices,
        nz=num_voxels,
        voxsize=2 / num_voxels,
        supersampling=supersampling_volume
        )

    print("Reading in phantom sphere locations")
    phantom = foam_ct_phantom.FoamPhantom(str(phantom_path_h5))
    
    print("Generating the projections")
    phantom.generate_projections(str(proj_path_h5), pg)
    proj = foam_ct_phantom.load_projections(str(proj_path_h5))
    ceu.save_stack(out_proj_path, proj, exist_ok=True, range_start=num_slices*i, stack_axis=1)
    proj_path_h5.unlink()
    
    print("Generating the volume")
    phantom.generate_volume(vol_path_h5, vg)
    vol = foam_ct_phantom.load_volume(vol_path_h5)
    ceu.save_stack(out_vol_path, vol, exist_ok=True, range_start=num_slices*i)
    vol_path_h5.unlink()
