#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 30 09:04:27 2025

@author: des
"""

import numpy as np
import tomosipo as ts
from tomosipo.torch_support import (
    autograd_operator
)

    
def make_foam_geoms(angle_indices):
    width = 256
    num_angles_full = 512
    
    vol_shape = (1, width, width)
    vg = ts.volume(size=2, pos=0, shape=vol_shape)
    
    det_shape = (1, (width//2)*3)
    angles = np.linspace(0, np.pi, num=num_angles_full, endpoint=False)
    angles = angles[angle_indices]
    
    pg = ts.parallel(angles=angles, size=(2, 3), shape=det_shape)
    
    return vg, pg
    
def make_2detect_geoms(angle_indices, downsampling=1):
    detPix = 0.0748 * downsampling # Physical size of one detector pixel in mm.
    
    # Create ASTRA objects for reconstruction.
    SOD = 431.019989 
    SDD = 529.000488

    # Down-sampled width of the detector.
    nPix = 1912 // downsampling
    det_width = detPix * nPix

    # Physical width of the field of view in the measurement plane via intersect theorem.
    FOV_width = det_width * SOD/SDD

    # True voxel size with a given number of voxels to be used.
    nVox = 2048 // downsampling
    voxSz = FOV_width / nVox
    
    angles = np.linspace(0,2*np.pi, 3600, endpoint=False)
    angles = angles[angle_indices]
    
    vg = ts.volume(shape=(1, nVox, nVox), size=(voxSz, nVox*voxSz, nVox*voxSz))
    pg = ts.cone(
        angles = angles,
        src_det_dist = SDD,
        src_orig_dist = SOD,
        shape=(1, nPix),
        size=(1, det_width)
        )
    
    return vg, pg

def make_op(vg, pg):
    return autograd_operator(vg, pg, is_2d=True, num_extra_dims=2)

def make_sub_ops(vg, pg, num_splits):
    sub_ops = []
    for i in range(num_splits):
        pg_sub = pg[i::num_splits]
        sub_ops.append(make_op(vg, pg_sub))
    return sub_ops

def make_foam_op(angle_indices):
    return make_op(*make_foam_geoms(angle_indices))

def make_2detect_op(angle_indices, downsampling):
    return make_op(*make_2detect_geoms(angle_indices, downsampling))

def make_foam_subops(angle_indices, num_splits):
    vg, pg = make_foam_geoms(angle_indices)
    op = make_op(vg, pg)
    sub_ops = make_sub_ops(vg, pg, num_splits)
    return op, sub_ops

def make_2detect_subops(angle_indices, num_splits, downsampling):
    vg, pg = make_2detect_geoms(angle_indices, downsampling)
    op = make_op(vg, pg)
    sub_ops = make_sub_ops(vg, pg, num_splits)
    return op, sub_ops
    
    
