#!/usr/bin/env python3
"""LoDoPaB TV baseline: validation lambda selection and optional independent test.
Run in lodopab/ alongside utils.py, utils_lodopab.py and
inference_lodopab_revision_supervised.py. No neural network is instantiated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from ts_algorithms import tv_min2d
import LION.CTtools.ct_utils as ct
import LION.CTtools.ct_geometry as ctgeo
from utils import create_noisy_sinograms_poisson, rescale_images, create_circular_mask
from utils_lodopab import get_images_from_pt
from inference_lodopab_revision_supervised import compute_metrics

H = 336
VAL = (400, 584)
TEST = (0, 400)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angles', type=int, default=32)
    p.add_argument('--noise_intensity', type=float, default=6000.)
    p.add_argument(
        '--tv_lambda',
        type=float,
        nargs='+',
        default=[1e-5, 1e-4, 5e-4, 1e-3, 2e-3,
                5e-3, 1e-2, 2e-2, 5e-2, 1e-1]
    )   
    p.add_argument('--tv_iterations', type=int, default=500)
    p.add_argument('--selection_metric', choices=['ssim','psnr','mse'], default='ssim')
    p.add_argument('--gt_dir', default='../gt_pt')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output_dir', type=Path)
    p.add_argument('--test_output_dir', type=Path, help='Also evaluate the frozen selected lambda on [0:400] and save here')
    p.add_argument('--progress_bar', action='store_true')
    a = p.parse_args()
    if min(a.angles, a.tv_iterations) <= 0 or not np.isfinite(a.noise_intensity) or a.noise_intensity <= 0 or any(not np.isfinite(x) or x <= 0 for x in a.tv_lambda):
        p.error('Positive finite photon count, lambdas, angles and iterations required')
    if len(set(a.tv_lambda)) != len(a.tv_lambda):
        p.error('Duplicate lambda candidates')
    return a


def geometry(n, angles):
    g = ctgeo.Geometry.parallel_default_parameters(image_shape=(n,H,H))
    g.angles = np.linspace(0,np.pi,angles,endpoint=False)
    g.image_pos = np.array([0.,0.,0.])
    return ct.make_operator(g)


def generate(images, bounds, args):
    # Generate the complete split in one call: the benchmark normalizes by
    # its split-wide sinogram maximum and uses a fixed Poisson RNG.
    start,end = bounds
    refs = images[start:end]
    y = torch.as_tensor(create_noisy_sinograms_poisson(
        refs, args.angles, photon_count=args.noise_intensity,
        correlated_noise=False, gaussian_noise_std=.1)).detach().cpu().float()
    if y.ndim != 4 or y.shape[:2] != (end-start,1) or y.shape[-1] != args.angles:
        raise ValueError(f'Unexpected benchmark sinogram layout: {y.shape}')
    return y, refs.detach().cpu().float()


@torch.no_grad()
def reconstruct(sinos, op, args, lam):
    mask = torch.as_tensor(create_circular_mask(H,H,H//2)).float()
    out = []
    for i, sino in enumerate(sinos):
        # Benchmark [1, detectors, angles] -> Tomosipo [1, angles, detectors].
        y = sino.transpose(-1,-2).contiguous().to(args.device)
        if tuple(y.shape) != tuple(op.range_shape):
            raise ValueError(f'Sinogram {y.shape} != operator range {op.range_shape}')
        x = tv_min2d(op,y,float(lam),num_iterations=args.tv_iterations,
                     non_negativity=True,progress_bar=args.progress_bar)
        x = x.detach().cpu().float()
        if tuple(x.shape) != (1,H,H) or not torch.isfinite(x).all():
            raise ValueError(f'Invalid TV reconstruction {i}: {x.shape}')
        out.append(x*mask)
        if (i+1)%20 == 0 or i+1 == len(sinos):
            print(f'  lambda={lam:g}: {i+1}/{len(sinos)}',flush=True)
    return torch.stack(out)


def means(scores):
    return {k:float(np.mean(v)) for k,v in scores.items() if len(v)}


def save(root, pred, refs, sinos, bounds, args, lam, lp, selection):
    dst = root/'best_validation_tv'/'tv'
    dst.mkdir(parents=True,exist_ok=False)
    imgs,scores = compute_metrics(pred,refs,torch.device(args.device),lp,1.)
    if any(len(v)!=len(refs) or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError('Invalid metric arrays')
    torch.save(imgs,dst/'all_reconstructions.pt')
    np.savez(dst/'metrics.npz',**scores)
    pd.DataFrame(scores).assign(test_index=np.arange(*bounds)).to_csv(dst/'metrics.csv',index=False)
    meta = dict(method='TV',lambda_tv=float(lam),iterations=args.tv_iterations,
                angles=args.angles,noise_intensity=args.noise_intensity,correlated_noise=False,
                global_factor=1.,perceptual_scale=1.,output_mask_radius=168,
                non_negativity=True,dataset_indices=list(range(*bounds)),
                validation_indices=list(range(*VAL)),selection_metric=args.selection_metric,
                selection=selection,shape=list(imgs.shape),
                sinogram_sha256=hashlib.sha256(sinos.contiguous().numpy().tobytes()).hexdigest())
    (dst/'reconstruction_manifest.json').write_text(json.dumps(meta,indent=2))
    row = dict(method='TV',lambda_tv=lam,iterations=args.tv_iterations,test_start=bounds[0],test_end=bounds[1],global_factor=1.,**means(scores))
    pd.DataFrame([row]).to_csv(root/'inferences_summary.csv',index=False)
    print(row,flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dev = torch.device(args.device)
    if dev.type=='cuda': torch.cuda.set_device(dev)
    name = f'TV_LoDoPaB_angles_{args.angles}_intensity_{args.noise_intensity}_iter_{args.tv_iterations}'
    root = args.output_dir or Path('predictions_all_experiments_revision')/name
    for p in (root,args.test_output_dir):
        if p is not None and p.exists(): raise FileExistsError(f'Choose a new output directory: {p}')
    if args.test_output_dir and root.resolve()==args.test_output_dir.resolve():
        raise ValueError('Validation and test output directories must differ')
    images = get_images_from_pt(args.gt_dir,amount_of_images='all',scale_number=1)
    images = rescale_images(images,str(dev),target_size=(np.shape(images)[0],H,H))
    if len(images)<VAL[1]: raise ValueError('Insufficient ground truth images')
    y,g = generate(images,VAL,args)
    op = geometry(1,args.angles)
    if tuple(op.domain_shape)!=(1,H,H): raise ValueError(f'Unexpected geometry: {op.domain_shape}')
    root.mkdir(parents=True,exist_ok=False)
    rows=[]; best=None; best_pred=None
    for lam in args.tv_lambda:
        pred = reconstruct(y,op,args,lam)
        _,scores = compute_metrics(pred,g,dev,None,1.)
        row = dict(lambda_tv=lam,iterations=args.tv_iterations,**means(scores))
        score = row[args.selection_metric]
        if not np.isfinite(score): raise ValueError(f'Invalid selection metric: {row}')
        rows.append(row)
        pd.DataFrame(rows).to_csv(root/'validation_metrics.csv',index=False)
        print(row,flush=True)
        if best is None or (score<best[args.selection_metric] if args.selection_metric=='mse' else score>best[args.selection_metric]):
            best=row.copy(); best_pred=pred
        del pred
    lam=best['lambda_tv']
    selection=dict(best=best,candidates=args.tv_lambda,selection_metric=args.selection_metric,
                   validation_start=VAL[0],validation_end=VAL[1],selection='min' if args.selection_metric=='mse' else 'max')
    (root/'selection.json').write_text(json.dumps(selection,indent=2))
    import lpips
    lp=lpips.LPIPS(net='alex').to(dev).eval()
    save(root,best_pred,g,y,VAL,args,lam,lp,selection)
    if args.test_output_dir:
        yt,gt=generate(images,TEST,args)
        pred=reconstruct(yt,op,args,lam)
        args.test_output_dir.mkdir(parents=True,exist_ok=False)
        (args.test_output_dir/'selection.json').write_text(json.dumps(selection,indent=2))
        save(args.test_output_dir,pred,gt,yt,TEST,args,lam,lp,selection)

if __name__=='__main__':
    main()
