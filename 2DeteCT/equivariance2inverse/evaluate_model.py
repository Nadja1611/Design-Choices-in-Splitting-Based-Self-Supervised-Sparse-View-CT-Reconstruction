#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch
from tqdm import tqdm
import shlex
import tifffile
import argparse
from skimage.metrics import \
    mean_squared_error as mse, \
    peak_signal_noise_ratio as psnr, \
    structural_similarity as ssim

import ct_experiment_utils as ceu
from train_model import make_arg_parser, parse_dataset_args, get_checkpoint_path, get_experiment_args
from folder_locations import get_results_folder
from modules import Noise2InverseLRModule, SupervisedVolLRModule, SupervisedProjLRModule, Equivariance2InverseLRModule, RobustEquivariantImagingLRModule, Proj2ProjLRModule, Noisier2InverseLRModule, NoLearningModule

def write_and_print_line(file, line):
    print(line)
    file.write(line + "\n")

def evaluate_model(module, proj_in_loader, ref_loader, la_angles, slices_test, data_range, training_args, out_folder, op_ref=None):
    figures_folder = out_folder / "figures"
    figures_folder.mkdir()
    metrics_path = out_folder / "metrics.csv"
    summary_path = out_folder / "summary.txt"
    csv_summary_path = out_folder / "summary.csv"
    
    mses = []
    psnrs = []
    ssims = []
    
    for i in tqdm(slices_test):
        proj_in = torch.from_numpy(proj_in_loader[i][la_angles,:])
        if training_args.dataset == "2detect":
            proj_ref = torch.from_numpy(ref_loader[i])
            vol_ref = module.recon_fun(op_ref, proj_ref[None, None, ...].cuda()).cpu()        
            vol_ref = vol_ref.numpy()[0, 0, ...]
        else:
            vol_ref = ref_loader[i]
        
        vol_out = module.reconstruct(proj_in[None, None, ...].cuda()).cpu()        
        vol_out = vol_out.numpy()[0, 0, ...]
        
        mses.append(mse(vol_ref, vol_out))
        psnrs.append(psnr(vol_ref, vol_out, data_range=data_range))
        ssims.append(ssim(vol_ref, vol_out, data_range=data_range))
        
        file_path = figures_folder / f"{i:04d}.tif"
        tifffile.imwrite(str(file_path), vol_out)
        
    with open(summary_path, "w") as f:
        write_and_print_line(f, f"training_args = {training_args}")
        write_and_print_line(f, f"MSE = {np.average(mses)} ± {np.std(mses, ddof=1)}")
        write_and_print_line(f, f"PSNR = {np.average(psnrs)} ± {np.std(psnrs, ddof=1)}")
        write_and_print_line(f, f"SSIM = {np.average(ssims)} ± {np.std(ssims, ddof=1)}")
    with open(csv_summary_path, "w") as f:
        f.write(f"{training_args.eq_weight},{np.average(psnrs)},{np.std(psnrs, ddof=1)},{np.average(ssims)},{np.std(ssims, ddof=1)},{out_folder.name}\n")
        
    np.savetxt(metrics_path,
               np.asarray([mses, psnrs, ssims]).T,
               header = "MSE,PSNR,SSIM",
               comments='',
               delimiter=","
               )

def get_fbp_args(fbp_args, parser):
    args_raw = shlex.split(fbp_args)
    return parser.parse_args(args_raw)

def make_eval_arg_parser():
    parser = argparse.ArgumentParser(description="Supervised learned CT reconstruction")
    parser.add_argument("--folder", help="Name of the experiment folder.")
    parser.add_argument("--input_recon_args", help="Input FBP/FDK reconstruction with the following train_model arguments.")
    parser.add_argument("--set", default="test", help="Name of the experiment folder.")
    parser.add_argument("--checkpoint_type", default="mse", help="(mse, last) Type of checkpoint.")
    return parser

if __name__ == "__main__":
    parser = make_eval_arg_parser()
    args = parser.parse_args()
    
    if args.folder is not None:
        experiment_path_in = get_results_folder() / args.folder
        checkpoint_path = get_checkpoint_path(experiment_path_in, args.checkpoint_type)
        training_args = get_experiment_args(experiment_path_in, make_arg_parser())
    elif args.input_recon_args is not None:
        training_args = get_fbp_args(args.input_recon_args, make_arg_parser())
    else:
        raise(Exception("Either --folder or --input_recon_args should be provided."))
        
    
    proj_loader, ref_loader, la_angles, op, sub_ops, op_ref, recon_fun, slices_train, slices_val, slices_test = parse_dataset_args(training_args, eval_mode=True)
        
    if args.input_recon_args is not None:
        module = NoLearningModule(
            op=op,
            recon_fun=recon_fun
            )
    elif training_args.method == "N2I" or training_args.method == "S2I":
        module = Noise2InverseLRModule.load_from_checkpoint(
            checkpoint_path,
            op=op,
            sub_ops=sub_ops,
            recon_fun=recon_fun
            )
    elif training_args.method == "P2P":
        module = Proj2ProjLRModule.load_from_checkpoint(
            checkpoint_path,
            op=op,
            recon_fun=recon_fun,
            )
    elif training_args.method == "NN2I":
        module = Noisier2InverseLRModule.load_from_checkpoint(
            checkpoint_path,
            op=op,
            recon_fun=recon_fun,
            )
    elif training_args.method == "REI":
        module = RobustEquivariantImagingLRModule.load_from_checkpoint(
            checkpoint_path,
            op=op,
            recon_fun=recon_fun,
            )
    elif training_args.method == "E2I":
        module = Equivariance2InverseLRModule.load_from_checkpoint(
            checkpoint_path,
            op=op,
            recon_fun=recon_fun
            )
    elif training_args.method == "SUP":
        if training_args.dataset == "foam":
            module = SupervisedVolLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                recon_fun=recon_fun,
                )
        elif training_args.dataset == "2detect":
            module = SupervisedProjLRModule.load_from_checkpoint(
                checkpoint_path,
                op=op,
                op_ref=op_ref,
                recon_fun=recon_fun
                )
    
    if args.input_recon_args is None:
        module.freeze()
        module.eval()
        experiment_folder = ceu.make_new_experiment_folder(
            get_results_folder(),
            name=f"eval_({args.folder})"
        )
    else:
        experiment_folder = ceu.make_new_experiment_folder(
            get_results_folder(),
            name=f"eval_({args.input_recon_args})"
        )
    
    slices = {"train":slices_train, "val":slices_val, "test":slices_test}[args.set]
    data_range = {"foam":1, "2detect":0.09}[training_args.dataset]
        
    evaluate_model(module, proj_loader, ref_loader, la_angles, slices, data_range, training_args, experiment_folder, op_ref=op_ref)
