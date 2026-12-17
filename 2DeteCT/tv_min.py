#!/usr/bin/env python3
"""TV baseline on 2DeteCT with TV-specific SEP calibration and independent validation/test.
Place beside utils_2detect.py and inference_rot_method_specific.py.
No network is instantiated. For every lambda fit one factor on SEP, then select
on validation; freeze both lambda and factor before test. No test fitting.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import rotate
from ts_algorithms import fdk, tv_min2d
from LION.CTtools.ct_utils import make_operator
from utils_2detect import (get_default_geometry, load_sinograms_to_tensor,
    load_reconstructions_to_tensor, create_circular_mask)
from inference_rot_heldout_sep import calculate_metrics

H = 956
ROT = -3.8
PERCEPTUAL_SCALE = 0.011


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--angles', type=int, default=100)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--mode', default='mode1')
    p.add_argument('--reference_mode', default='mode2')
    p.add_argument('--sinogram_path', '--sinos', type=Path)
    p.add_argument('--reference_path', '--references', type=Path)
    p.add_argument('--val_start', type=int, default=100)
    p.add_argument('--val_count', type=int, default=50)
    p.add_argument('--sep_count', type=int, default=20)
    p.add_argument('--test_start', type=int, default=950)
    p.add_argument('--test_end', type=int, default=1000)
    p.add_argument('--tv_lambda', '--lambdas', nargs='+', type=float,
                   default=[1e-5,1e-4,5e-4,1e-3,2e-3,5e-3,1e-2,2e-2,5e-2,1e-1])
    p.add_argument('--tv_iterations', '--iterations', type=int, default=500)
    p.add_argument('--selection_metric', type=str.lower, choices=['ssim','psnr','mse'], default='ssim')
    p.add_argument('--output_dir', type=Path, default=Path('../outputs_revision/TV_2DeteCT_SEP'))
    p.add_argument('--progress_bar', action='store_true')
    p.add_argument('--validation_only', action='store_true')
    a = p.parse_args()
    if min(a.angles,a.tv_iterations,a.val_count,a.sep_count) <= 0 or any(not np.isfinite(v) or v <= 0 for v in a.tv_lambda):
        p.error('Positive finite lambdas and positive counts required')
    if len(set(a.tv_lambda)) != len(a.tv_lambda):
        p.error('Duplicate lambda candidates')
    if a.output_dir.exists():
        p.error(f'Output already exists: {a.output_dir}')
    return a


def slice_ids(path, prefix):
    ids = sorted(int(m.group(1)) for f in path.iterdir()
                 if (m := re.fullmatch(prefix + r'_(\d+)\.npy', f.name)))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'No unique slice IDs in {path}')
    return ids


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + '\n')


def fit_factor(pred, refs):
    r, g = pred.reshape(-1).double(), refs.reshape(-1).double()
    if r.shape != g.shape:
        raise ValueError('SEP shapes differ')
    den = torch.dot(r, r).item()
    if den <= 1e-12:
        raise ValueError('Zero SEP prediction energy')
    c = torch.dot(r, g).item() / den
    if not np.isfinite(c) or c <= 0:
        raise ValueError(f'Invalid SEP factor: {c}')
    return c


@torch.no_grad()
def normalize(raw, A):
    ys, scales = [], []
    for sino in raw:
        y = sino.reshape(1,H,-1).transpose(-1,-2).contiguous().cpu()
        if tuple(y.shape) != tuple(A.range_shape):
            raise ValueError(f'Sinogram shape {y.shape} != {A.range_shape}')
        scale = fdk(A,y).amax().clamp_min(1e-8).cpu()
        if not torch.isfinite(scale):
            raise ValueError('Nonfinite FDK scale')
        ys.append(y/scale)
        scales.append(float(scale))
    return torch.stack(ys), scales


def align(refs):
    return torch.stack([torch.from_numpy(rotate(im.squeeze().cpu().numpy(), ROT,
        reshape=False, order=1, mode='constant', cval=0).copy()).float() for im in refs])


@torch.no_grad()
def reconstruct(ys, A, args, lam, mask, tag):
    out = []
    for j,y in enumerate(ys):
        x = tv_min2d(A,y.to(args.device),float(lam),num_iterations=args.tv_iterations,
                     non_negativity=True,progress_bar=args.progress_bar)
        if tuple(x.shape) != (1,H,H) or not torch.isfinite(x).all():
            raise RuntimeError(f'Invalid TV reconstruction {tag} {j}')
        out.append(x.detach().cpu().float()*mask)
        if (j+1)%10 == 0 or j+1 == len(ys):
            print(f'lambda={lam:g} {tag}: {j+1}/{len(ys)}',flush=True)
    return torch.stack(out)


def score(pred, refs, factor, args, lp=None):
    calibrated, metrics = calculate_metrics(pred,refs,factor,torch.device(args.device),lp,PERCEPTUAL_SCALE)
    metrics = {k:v for k,v in metrics.items() if len(v)}
    if any(len(v)!=len(refs) or not np.isfinite(v).all() for v in metrics.values()):
        raise ValueError('Invalid metrics')
    return calibrated, metrics


def means(metrics):
    return {k:float(np.mean(v)) for k,v in metrics.items()}


def main():
    a = parse_args()
    torch.manual_seed(0); np.random.seed(0)
    if torch.device(a.device).type == 'cuda':
        torch.cuda.set_device(torch.device(a.device))
    sd = a.sinogram_path or Path(f'../../all_sinograms_{a.mode}')
    rd = a.reference_path or Path(f'../../all_reconstructions_{a.reference_mode}')
    ids = slice_ids(sd,'sinogram_slice')
    if ids != slice_ids(rd,'reconstruction_slice'):
        raise ValueError('Sinogram/reference IDs do not match')
    ve = a.val_start+a.val_count; se = ve+a.sep_count
    if not 0 <= a.val_start < ve < se <= a.test_start < a.test_end <= len(ids):
        raise ValueError('Invalid or overlapping splits')
    splits = {'validation':list(range(a.val_start,ve)), 'sep':list(range(ve,se)),
              'test':list(range(a.test_start,a.test_end))}
    raw = torch.as_tensor(load_sinograms_to_tensor(str(sd),nr_angles=a.angles)).cpu().float()
    refs = torch.as_tensor(load_reconstructions_to_tensor(str(rd))).cpu().float()
    if tuple(raw.shape) != (len(ids),H,a.angles) or len(refs)!=len(ids) or tuple(refs.shape[-2:])!=(H,H):
        raise ValueError(f'Unexpected input shapes: {raw.shape}, {refs.shape}')
    geo = get_default_geometry()
    geo.angles = -np.linspace(0,2*np.pi,a.angles,endpoint=False)+np.pi
    A = make_operator(geo)
    if tuple(A.domain_shape)!=(1,H,H) or tuple(A.range_shape)!=(1,a.angles,H):
        raise ValueError(f'Unexpected operator shapes {A.domain_shape}, {A.range_shape}')
    mask = torch.as_tensor(create_circular_mask(H,H,H//2)).float()
    out = a.output_dir
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'split_ids.json',{k:[ids[i] for i in v] for k,v in splits.items()})
    config = dict(**vars(a),reference_rotation=ROT,perceptual_scale=PERCEPTUAL_SCALE,
                  output_mask_radius=H//2,non_negativity=True,
                  input_normalization='sinogram / max(FDK(sinogram), 1e-8)',
                  calibration_source='TV predictions on SEP, pooled least squares per lambda')
    dump(out/'config.json',config)
    sy, ss = normalize(raw[ve:se], A); sg = align(refs[ve:se])
    vy, vs = normalize(raw[a.val_start:ve], A); vg = align(refs[a.val_start:ve])
    scales = {'sep':ss,'validation':vs}
    rows = []
    for lam in a.tv_lambda:
        sp = reconstruct(sy,A,a,lam,mask,'SEP')
        factor = fit_factor(sp,sg)
        del sp
        vp = reconstruct(vy,A,a,lam,mask,'validation')
        _, metrics = score(vp,vg,factor,a)
        row = dict(method='TV',lambda_tv=lam,iterations=a.tv_iterations,global_factor=factor,**means(metrics))
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False)
        print(row,flush=True)
        del vp
    best = (min if a.selection_metric=='mse' else max)(rows,key=lambda r:r[a.selection_metric])
    lam, factor = best['lambda_tv'],best['global_factor']
    meta = dict(best=best, candidates=a.tv_lambda,selection_metric=a.selection_metric,
                global_factor=factor,lambda_tv=lam,angles=a.angles,iterations=a.tv_iterations,
                reference_mode=a.reference_mode,reference_rotation=ROT,
                validation_start=a.val_start,validation_end=ve,sep_start=ve,sep_end=se,
                test_start=a.test_start,test_end=a.test_end,calibration_source=config['calibration_source'])
    dump(out/'calibration.json',meta)
    dump(out/'selection.json',meta)
    print(f'Selected lambda={lam:g}, TV-specific SEP factor={factor:.12g}',flush=True)
    if a.validation_only:
        dump(out/'normalization_factors.json',scales)
        return
    ty, ts = normalize(raw[a.test_start:a.test_end],A); tg = align(refs[a.test_start:a.test_end])
    scales['test']=ts; dump(out/'normalization_factors.json',scales)
    del raw, refs
    pred = reconstruct(ty,A,a,lam,mask,'test')
    import lpips
    lp = lpips.LPIPS(net='alex').to(a.device).eval()
    calibrated,metrics = score(pred,tg,factor,a,lp)
    result = dict(method='TV',lambda_tv=lam,iterations=a.tv_iterations,test_start=a.test_start,
                  test_end=a.test_end,global_factor=factor,**means(metrics))
    dst = out/'test'; dst.mkdir()
    torch.save(calibrated.unsqueeze(1),dst/'all_reconstructions.pt')
    np.savez(dst/'metrics.npz',**metrics)
    pd.DataFrame(metrics).assign(test_index=splits['test'],slice_id=[ids[i] for i in splits['test']]).to_csv(dst/'metrics.csv',index=False)
    dump(dst/'reconstruction_manifest.json',dict(dataset_indices=splits['test'],slice_ids=[ids[i] for i in splits['test']],
        calibrated=True,intensity_factor=factor,shape=list(calibrated.unsqueeze(1).shape),**meta))
    dump(dst/'config.json',{**config,'lambda':lam,'phase':'test'})
    pd.DataFrame([result]).to_csv(out/'inferences_summary.csv',index=False)
    pd.DataFrame([result]).to_csv(out/'final_test_metrics.csv',index=False)
    print('FINAL TEST:',result,flush=True)
    print('Outputs:',out.resolve(),flush=True)


if __name__=='__main__':
    main()