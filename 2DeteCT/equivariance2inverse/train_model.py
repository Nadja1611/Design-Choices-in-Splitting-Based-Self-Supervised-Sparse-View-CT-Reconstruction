#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch
import pytorch_lightning as pl
import argparse
import ts_algorithms as tsa
import math
import shlex
from pathlib import Path

import ct_experiment_utils as ceu
from folder_locations import get_results_folder, get_foam_folder, get_twodet_folder
from operators import make_2detect_op, make_2detect_subops, make_foam_op, make_foam_subops
from data_loaders import TiffFolderLoader, ProjectionLoader2Detect, SupervisedProjDataset, SupervisedVolDataset, Noise2InverseDataset, Equivariance2InverseDataset, RobustEquivariantImagingDataset, Proj2ProjDataset, Noisier2NoiseDataset
from modules import Noise2InverseLRModule, SupervisedVolLRModule, SupervisedProjLRModule, Equivariance2InverseLRModule, RobustEquivariantImagingLRModule, Proj2ProjLRModule, Noisier2InverseLRModule
from dataset_consts import get_dataset_const

def make_arg_parser():
    parser = argparse.ArgumentParser(description="Learned CT reconstruction")
    parser.add_argument("--continue_from", help="Continue training from the last checkpoint in the provided folder.")
    parser.add_argument("--dataset", help="(foam, 2detect) Dataset to train on.")
    parser.add_argument("--method", help="(N2I, S2I, P2P, NN2I, REI, E2I, SUP) Method used for training.")
    parser.add_argument("--num_gpus", default=4, type=int, help="Number of GPUs to use for training.")
    
    # 2Detect arguments
    parser.add_argument("--scenario", type=int, help="(1, 2) Scenario 1 is fully sampled high noise data, 2 is sparse low noise data (2detect dataset only).")
    parser.add_argument("--downsampling", type=int, default=1, help="Number of times the volume and projection data are downsampled.")
    # foam arguments
    parser.add_argument("--num_angles", type=int, help="Number of angles (512) is fully sampled operator) (foam dataset only).")
    parser.add_argument("--blur", action=argparse.BooleanOptionalAction, help="Add this argument to use blurred projection data (foam dataset only).")
    # Applicable to both datasets
    parser.add_argument("--deconvolved", action=argparse.BooleanOptionalAction, help="Add this argument to use deconvolved projection data.")

    # Used by N2I and S2I
    parser.add_argument("--num_splits", type=int, default=4, help="Number of splits (for the projections).")
    # Used by E2I
    parser.add_argument("--num_remove_angles", type=int, default=1, help="Number of angles that are removed from the input to be used as reference.")
    # Used by REI and E2I
    parser.add_argument("--eq_weight", type=float, help="Weight of the equivariance loss term.")
    # Used by NN2I and E2I
    parser.add_argument("--assume_correlated_noise", action=argparse.BooleanOptionalAction, help="Add correlated noise instead of uncorrelated noise")
    
    return parser

def indices_from_groups_2detect(csv_path, val_groups, test_groups, detectors):
    train = []
    val = []
    test = []
    
    with open(csv_path, "r") as file:
        for line in file.readlines()[1:]:
            parts = line.split(",")
            group_n = int(parts[1])
            slice_n = int(parts[0][5:])
            detector_n = int(parts[7])
            
            if group_n in val_groups:
                val.append(slice_n)
            elif group_n in test_groups:
                test.append(slice_n)
            elif detector_n in detectors:
                train.append(slice_n)
                
    return train, val, test

def get_2detect_splits():
    val_groups = [82, 96, 70, 64]
    test_groups = [102, 95, 65, 100]
    csv_path = Path("2detect_metadata") / "default_data_records.csv"
    
    slices_train, slices_val, slices_test = indices_from_groups_2detect(
        csv_path,
        val_groups,
        test_groups,
        detectors=(2,))
    return slices_train, slices_val, slices_test

def get_foam_splits():
    slices_train = np.arange(1024, 5120)
    slices_val = np.arange(512, 1024)
    slices_test = np.arange(0, 512)
    return slices_train, slices_val, slices_test


def train_model(module, experiment_folder, loader_train, loader_val, patience, max_epochs, num_gpus, val_check_interval=1.0):
    callbacks = []
    callbacks.append(pl.callbacks.ModelCheckpoint(
        dirpath=experiment_folder / "checkpoints" / "mse",
        filename="best_{epoch}_{mse_v_epoch:.10f}",
        monitor="mse_v_epoch",
        save_top_k=1,
        mode="min"))
    callbacks.append(pl.callbacks.ModelCheckpoint(
        dirpath=experiment_folder / "checkpoints" / "last",
        filename="{epoch}_{mse_v_epoch:.10f}",
        monitor=None))
    callbacks.append(pl.callbacks.EarlyStopping(
        monitor="mse_v_epoch",
        patience=patience))
    
    tb_logger = pl.loggers.TensorBoardLogger(save_dir=experiment_folder / "logs")
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="gpu",
        devices=num_gpus,
        accumulate_grad_batches=4//num_gpus,
        logger=tb_logger,
        log_every_n_steps=10,
        val_check_interval=val_check_interval,
        callbacks = callbacks)
    trainer.fit(module, loader_train, loader_val)

def parse_dataset_args(args, eval_mode=False):
    if eval_mode:
        log_transform = True
    else:
        log_transform = not args.method in ["REI",]
    
    # Some variables are only used in certain cases
    # They are None if they are unused
    op_ref = None
    ref_loader = None
    sub_ops = None
    
    if args.dataset == "foam":
        la_angles = np.arange(0, args.num_angles)       
        foam_path = get_foam_folder()
        if args.blur or args.deconvolved:
            proj_in_path = foam_path / "proj_blurred_poisson500_gaus50"
        else:
            proj_in_path = foam_path / "proj_poisson500_gaus50"
            
        if args.deconvolved:
            # We use the calculated convolution kernel
            prf = get_dataset_const("prf_foam")
        else:
            prf = None

        if not eval_mode and args.method == "REI":
            photon_count = None
        else:
            photon_count = 500
        proj_loader = TiffFolderLoader(proj_in_path, log_transform=log_transform, photon_count=photon_count, deconvolve_prf = prf)
        
        slices_train, slices_val, slices_test = get_foam_splits()
 
        if args.method == "N2I" or args.method == "S2I":
            op, sub_ops = make_foam_subops(la_angles, args.num_splits)
        else:
            op = make_foam_op(la_angles)
            
        if args.method == "SUP" or eval_mode:
            vol_ref_path = foam_path / "vol"
            ref_loader = TiffFolderLoader(vol_ref_path)
            ref_angles = np.arange(0, 512)
            op_ref = make_foam_op(ref_angles)
        recon_fun=tsa.fbp
            
    elif args.dataset == "2detect":
        twodet_path = get_twodet_folder()
        if args.deconvolved:
            if args.scenario==1:
                prf = get_dataset_const(f"prf_twodet_1_down{args.downsampling}")
            else:
                prf = get_dataset_const(f"prf_twodet_2_down{args.downsampling}")
        else:
            prf = None
        if not eval_mode and args.method == "REI":
            correct_flatfield=False
            output_flatfield=True
        else:
            correct_flatfield=True
            output_flatfield=False
        if args.scenario==1:
            la_angles = np.arange(0, 3600, args.downsampling)
            mode = 1
        elif args.scenario==2:
            la_angles = np.arange(0, 1360, 10)
            mode = 2
        elif args.scenario==3:
            la_angles = np.arange(0, 3600, 1)
            mode = 2
        proj_loader = ProjectionLoader2Detect(twodet_path, mode=mode, log_transform=log_transform, correct_flatfield=correct_flatfield, output_flatfield=output_flatfield, deconvolve_prf = prf, downsampling=args.downsampling)
            
        slices_train, slices_val, slices_test = get_2detect_splits()
        
        if args.method == "N2I" or args.method == "S2I":
            op, sub_ops = make_2detect_subops(la_angles, args.num_splits, downsampling=args.downsampling)
        else:
            op = make_2detect_op(la_angles, downsampling=args.downsampling)
            
        if args.method == "SUP" or eval_mode:
            ref_angles = np.arange(0, 3600)
            op_ref = make_2detect_op(ref_angles, downsampling=args.downsampling)
            ref_loader = ProjectionLoader2Detect(twodet_path, mode=2, log_transform=True, downsampling=args.downsampling)
        recon_fun=tsa.fdk
            
    return proj_loader, ref_loader, la_angles, op, sub_ops, op_ref, recon_fun, slices_train, slices_val, slices_test
    
def get_checkpoint_path(experiment_path, checkpoint_type):
    return next((experiment_path /  "checkpoints" / checkpoint_type).glob("*.ckpt"))

def get_experiment_args(experiment_path, parser):
    with open(experiment_path / "console_argv.txt") as f:
        args_raw = shlex.split(f.read())
    args = parser.parse_args(args_raw[1:])
    if args.continue_from is not None:
        return get_experiment_args(get_results_folder() / args.continue_from, parser)
    else:
        return args

if __name__ == "__main__":
    parser = make_arg_parser()
    args = parser.parse_args()
    new_experiment = True
    
    if args.continue_from is not None:
        new_experiment = False
        experiment_path_in = get_results_folder() / args.continue_from
        checkpoint_path = get_checkpoint_path(experiment_path_in, "last")
        args = get_experiment_args(experiment_path_in, make_arg_parser())
    
    experiment_folder = ceu.make_new_experiment_folder(
        get_results_folder(),
        name=f"train_{args.method}_{args.dataset}"
    )
    
    proj_loader, ref_loader, la_angles, op, sub_ops, op_ref, recon_fun, slices_train, slices_val, _ = parse_dataset_args(args)
    
    if args.dataset == "foam":
        norm_factor=0.35 # Roughly the standard deviation of reconstruction
        n_features=64
        n_depth=4
        n_group_channels=8
        patience=250
        max_epochs=1000
        rei_photon_count=500
        rei_noise_std=math.sqrt(50)
        rei_tau=0.1
        rei_gain=get_dataset_const("gain_foam")
        if args.deconvolved:
            new_noise_std=get_dataset_const("std_foam_deconvolved")
            new_noise_prf=None
        elif args.blur:
            if args.assume_correlated_noise:
                new_noise_std=get_dataset_const("std_foam_deconvolved")
                new_noise_prf=torch.from_numpy(get_dataset_const("prf_foam"))
            else:
                new_noise_std=get_dataset_const("std_foam_blur")
                new_noise_prf=None
        else:
            new_noise_std=get_dataset_const("std_foam")
            new_noise_prf=None
    elif args.dataset == "2detect":
        norm_factor=0.01 # Roughly the standard deviation of reconstruction
        n_features=8*args.downsampling # Narrower but deeper U-Net to use less memory
        n_depth=7-int(round(math.log2(args.downsampling)))
        n_group_channels=8
        patience=250
        max_epochs=1000
        rei_photon_count=None
        rei_noise_std=0
        rei_tau=1
        if args.scenario == 1:
            rei_gain=get_dataset_const(f"gain_twodet_1_down{args.downsampling}")
            if args.deconvolved:
                new_noise_std=get_dataset_const(f"std_twodet_1_down{args.downsampling}_deconvolved")
                new_noise_prf=None
            else:
                if args.assume_correlated_noise:
                    new_noise_std=get_dataset_const(f"std_twodet_1_down{args.downsampling}_deconvolved")
                    new_noise_prf=torch.from_numpy(get_dataset_const(f"prf_twodet_1_down{args.downsampling}"))
                else:
                    new_noise_std=get_dataset_const(f"std_twodet_1_down{args.downsampling}")
                    new_noise_prf=None
        else:
            rei_gain=get_dataset_const(f"gain_twodet_2_down{args.downsampling}")
            if args.deconvolved:
                new_noise_std=get_dataset_const(f"std_twodet_2_down{args.downsampling}_deconvolved")
                new_noise_prf=None
            else:
                if args.assume_correlated_noise:
                    new_noise_std=get_dataset_const(f"std_twodet_2_down{args.downsampling}_deconvolved")
                    new_noise_prf=torch.from_numpy(get_dataset_const(f"prf_twodet_2_down{args.downsampling}"))
                else:
                    new_noise_std=get_dataset_const(f"std_twodet_2_down{args.downsampling}")
                    new_noise_prf=None
        
    val_check_interval = 1.0
    if args.method == "N2I" or args.method == "S2I":
        dataset_train = Noise2InverseDataset(
            proj_loader,
            la_angles,
            slices_train,
            num_splits=args.num_splits)
        dataset_val = Noise2InverseDataset(
            proj_loader,
            la_angles,
            slices_val,
            num_splits=args.num_splits)
        if new_experiment:
            module = Noise2InverseLRModule(
                op=op,
                sub_ops=sub_ops,
                recon_fun=recon_fun,
                norm_factor=norm_factor,
                n_features=n_features,
                n_depth=n_depth,
                n_group_channels=n_group_channels,
                method=args.method,
                num_splits=args.num_splits
                )
        else:
            module = Noise2InverseLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                sub_ops=sub_ops,
                recon_fun=recon_fun
                )
        val_check_interval = 1/args.num_splits
    elif args.method == "P2P":
        dataset_train = Proj2ProjDataset(
            proj_loader,
            la_angles,
            slices_train)
        dataset_val = Proj2ProjDataset(
            proj_loader,
            la_angles,
            slices_val)
        if new_experiment:
            module = Proj2ProjLRModule(
                op=op,
                recon_fun=recon_fun,
                norm_factor=norm_factor,
                n_features=n_features,
                n_depth=n_depth,
                n_group_channels=n_group_channels
                )
        else:
            module = Proj2ProjLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                recon_fun=recon_fun,
                )
        val_check_interval = 1/16
    elif args.method == "NN2I":
        dataset_train = Noisier2NoiseDataset(
            proj_loader,
            la_angles,
            slices_train)
        dataset_val = Noisier2NoiseDataset(
            proj_loader,
            la_angles,
            slices_val)
        if new_experiment:
            module = Noisier2InverseLRModule(
                op=op,
                recon_fun=recon_fun,
                norm_factor=norm_factor,
                n_features=n_features,
                n_depth=n_depth,
                n_group_channels=n_group_channels,
                noise_std=new_noise_std,
                noise_prf=new_noise_prf)
        else:
            module = Noisier2InverseLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                recon_fun=recon_fun,
                )
    elif args.method == "REI":
        dataset_train = RobustEquivariantImagingDataset(
            proj_loader,
            la_angles,
            slices_train,
            photon_count=rei_photon_count)
        dataset_val = RobustEquivariantImagingDataset(
            proj_loader,
            la_angles,
            slices_val,
            photon_count=rei_photon_count,
            num_record_items=len(slices_val))
        if new_experiment:
            module = RobustEquivariantImagingLRModule(
                op=op,
                recon_fun=recon_fun,
                norm_factor=norm_factor,
                n_features=n_features,
                n_depth=n_depth,
                n_group_channels=n_group_channels,
                eq_weight=args.eq_weight,
                noise_std=rei_noise_std,
                tau=rei_tau,
                gain=rei_gain
                )
        else:
            module = RobustEquivariantImagingLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                recon_fun=recon_fun,
                )
    elif args.method == "E2I":
        dataset_train = Equivariance2InverseDataset(
            proj_loader,
            la_angles,
            slices_train,
            num_remove_angles=args.num_remove_angles)
        dataset_val = Equivariance2InverseDataset(
            proj_loader,
            la_angles,
            slices_val,
            num_remove_angles=args.num_remove_angles,
            num_record_items=len(slices_val))
        if new_experiment:
            module = Equivariance2InverseLRModule(
                op=op,
                recon_fun=recon_fun,
                norm_factor=norm_factor,
                n_features=n_features,
                n_depth=n_depth,
                n_group_channels=n_group_channels,
                eq_weight=args.eq_weight,
                noise_std=new_noise_std,
                noise_prf=new_noise_prf,
                num_remove_angles=args.num_remove_angles
                )
        else:
            module = Equivariance2InverseLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                recon_fun=recon_fun
                )
    elif args.method == "SUP":
        if args.dataset == "foam":
            dataset_train = SupervisedVolDataset(
                proj_loader,
                ref_loader,
                la_angles,
                slices_train)
            dataset_val = SupervisedVolDataset(
                proj_loader,
                ref_loader,
                la_angles,
                slices_val)
            if new_experiment:
                module = SupervisedVolLRModule(
                    op=op,
                    recon_fun=recon_fun,
                    norm_factor=norm_factor,
                    n_features=n_features,
                    n_depth=n_depth,
                    n_group_channels=n_group_channels,
                    )
            else:
                module = SupervisedVolLRModule.load_from_checkpoint(
                    checkpoint_path,
                    op=op,
                    recon_fun=recon_fun,
                    )
        elif args.dataset == "2detect":
            dataset_train = SupervisedProjDataset(
                proj_loader,
                ref_loader,
                la_angles,
                slices_train)
            dataset_val = SupervisedProjDataset(
                proj_loader,
                ref_loader,
                la_angles,
                slices_val)
            if new_experiment:
                module = SupervisedProjLRModule(
                    op=op,
                    op_ref=op_ref,
                    recon_fun=recon_fun,
                    norm_factor=norm_factor,
                    n_features=n_features,
                    n_depth=n_depth,
                    n_group_channels=n_group_channels,
                    )
            else:
                module = SupervisedProjLRModule.load_from_checkpoint(
                    checkpoint_path,
                    op=op,
                    op_ref=op_ref,
                    recon_fun=recon_fun
                    )
        
    loader_val = torch.utils.data.DataLoader(dataset_val, batch_size=1, num_workers=4)
    loader_train = torch.utils.data.DataLoader(dataset_train, batch_size=1, num_workers=4, shuffle=True, drop_last=True)
    
    max_epochs = int(round(max_epochs*val_check_interval))
    
    train_model(
        module,
        experiment_folder,
        loader_train,
        loader_val,
        patience,
        max_epochs,
        args.num_gpus,
        val_check_interval)
