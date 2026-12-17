#!/usr/bin/env python3
"""Calibrate existing E2I held-out checkpoints on the original 20 SEP slices.
Run inside revision_e2i/equivariance2inverse, beside the original E2I adapter.
Default: pooled LS over the three masked-output benchmark variants.
--original-direct: only copy the original direct-only factor from calibration.json.
No training, test evaluation, or changes to .pth files.
"""
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CKPT = 'best_heldout_self_supervised_loss.pth'
META = 'best_heldout_self_supervised_loss.json'
VARIANTS = ('p2p', 's2i', 'ii')
EXP = ('E2I_mode1_angles_100_lambda_1_remove_1_correlated_False_norm_0.1_'
       'epochs_6000_noise_published_leaveone_three_interp_{}_dense_1500_sep_0.02')
EXPECTED = dict(angles=100, eq_weight=1, remove_angles=1, norm_factor=.1,
                dense_angles=1500, correlated_noise=False, reference_mode='mode2',
                val_start=100, val_count=50, sep_count=20, test_start=950)
START, END = 150, 170


def read_json(path):
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return obj


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def positive(x, label):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f'Invalid {label}: {x}')
    return x


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights-root', type=Path, default=ROOT/'outputs_revision')
    p.add_argument('--weights-dir', type=Path, action='append', help='Exact experiment directory; repeatable')
    p.add_argument('--sinograms-dir', type=Path, default=ROOT.parent/'all_sinograms_mode1')
    p.add_argument('--references-dir', type=Path, default=ROOT.parent/'all_reconstructions_mode2')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--original-direct', action='store_true', help='Copy original direct-only factor, without GPU inference (not pooled)')
    p.add_argument('--overwrite', action='store_true', help='Allow replacing an existing sep_network_factor; back up the JSON first')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def discover(a):
    paths = a.weights_dir or [a.weights_root/EXP.format(v) for v in (False, True)]
    jobs = []
    for path in paths:
        folder = path.expanduser().resolve()
        cfg = read_json(folder/'config.json')
        for key, val in EXPECTED.items():
            if cfg.get(key) != val:
                raise ValueError(f'{folder}: {key}={cfg.get(key)!r}, expected {val!r}')
        interp = cfg.get('interpolate')
        if type(interp) is not bool:
            raise ValueError(f'{folder}: missing boolean interpolate')
        if folder.name != EXP.format(interp) and not a.weights_dir:
            raise ValueError(f'Unexpected experiment folder: {folder}')
        if not (folder/CKPT).is_file():
            raise FileNotFoundError(folder/CKPT)
        selection = read_json(folder/META)
        if selection.get('checkpoint') != CKPT or selection.get('selection') != 'min':
            raise ValueError(f'{folder}: expected original held-out selection metadata')
        old = read_json(folder/'calibration.json') if (folder/'calibration.json').is_file() else None
        if old is not None:
            for k,v in dict(checkpoint=CKPT, angles=100, reference_mode='mode2', sep_start=START, sep_end=END, test_start=950).items():
                if old.get(k) != v:
                    raise ValueError(f'{folder}/calibration.json: invalid {k}={old.get(k)!r}, expected {v!r}')
        if a.original_direct and (old is None or old.get('calibration_source') != 'E2I NETWORK predictions on SEP'):
            raise ValueError(f'{folder}: no verified original E2I-specific direct factor (shared factors are rejected)')
        split = read_json(folder/'split_ids.json')
        if len(split.get('sep', [])) != END-START or len(set(split['sep'])) != END-START:
            raise ValueError(f'{folder}: expected 20 unique SEP slice IDs')
        if 'sep_network_factor' in selection and not a.overwrite:
            if not a.dry_run:
                raise FileExistsError(f'{folder/META} already contains sep_network_factor; use --overwrite to replace it')
        jobs.append((folder, cfg, selection, old, split))
    if len({j[0] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate experiment directories')
    return jobs


def file_map(folder, prefix):
    result = {}
    for p in Path(folder).iterdir():
        m = re.fullmatch(re.escape(prefix)+r'_(\d+)\.npy', p.name)
        if m:
            i = int(m.group(1))
            if i in result:
                raise ValueError(f'Duplicate numerical slice ID {i} in {folder}')
            result[i] = p.resolve()
    return result


def load_sep(a, jobs, utils, torch, rotate):
    # Use the original loaders unchanged, but expose only SEP files via temporary
    # symlinks. This preserves numeric sorting, resize/flip and dark/flat correction.
    sino = file_map(a.sinograms_dir.expanduser().resolve(), 'sinogram_slice')
    refs = file_map(a.references_dir.expanduser().resolve(), 'reconstruction_slice')
    all_ids = sorted(sino)
    if all_ids != sorted(refs) or len(all_ids) != 1000:
        raise ValueError('Expected 1000 aligned, unique Mode1/Mode2 slice IDs')
    sep_ids = all_ids[START:END]
    for folder, _, _, _, split in jobs:
        for k, i, j in [('train',0,100),('val',100,150),('sep',150,170),('test',950,1000)]:
            if split.get(k) != all_ids[i:j]:
                raise ValueError(f'{folder}: saved {k} IDs do not match current dataset')
    with tempfile.TemporaryDirectory(prefix='e2i_sep_') as tmp:
        sdir, rdir = Path(tmp)/'sinos', Path(tmp)/'refs'
        sdir.mkdir(); rdir.mkdir()
        for i in sep_ids:
            src = sino[i]
            suffix = src.name.removeprefix('sinogram_slice_')
            for p in (src, src.parent/f'dark_slice_{suffix}', src.parent/f'flat_slice_{suffix}'):
                if not p.is_file():
                    raise FileNotFoundError(p)
                (sdir/p.name).symlink_to(p)
            (rdir/refs[i].name).symlink_to(refs[i])
        raw = utils.load_sinograms_to_tensor(str(sdir), nr_angles=100).float()
        gt = utils.load_reconstructions_to_tensor(str(rdir)).float()
    if tuple(raw.shape) != (20,956,100) or tuple(gt.shape) != (20,956,956):
        raise ValueError(f'Unexpected calibration shapes: {raw.shape}, {gt.shape}')
    gt = torch.stack([torch.from_numpy(rotate(x.cpu().numpy(), -3.8, reshape=False,
                     order=1, mode='constant', cval=0).copy()).float() for x in gt])
    if not torch.isfinite(raw).all() or not torch.isfinite(gt).all():
        raise ValueError('Nonfinite calibration data')
    return raw, gt, sep_ids


def pooled_factor(folder, cfg, raw, gt, torch, np, utils, LRModule, ThreeInference, to_autograd, fdk, device):
    geo = utils.get_default_geometry()
    geo.angles = -np.linspace(0, 2*np.pi, 100, endpoint=False) + np.pi
    op = utils.make_operator(geo)
    def recon_fun(_op, y):
        b,c = y.shape[:2]
        return fdk(op, y.reshape(b*c,100,956).contiguous()).reshape(b,c,956,956)
    model = LRModule(to_autograd(op,num_extra_dims=2,is_2d=True),recon_fun,.1,16,6,8).to(device)
    state = torch.load(folder/CKPT, map_location='cpu', weights_only=True)
    model.model.load_state_dict(state, strict=True)
    del state
    model.eval()
    three = ThreeInference(angles=100, interpolate=cfg['interpolate'], dense=1500)
    mask = torch.as_tensor(utils.create_circular_mask(956,956,478)).float()
    numer = {k:0. for k in VARIANTS}; denom = {k:0. for k in VARIANTS}
    scales = []
    with torch.no_grad():
        for i, sino in enumerate(raw):
            y = sino.T.contiguous()[None,None]
            scale = recon_fun(None,y).amax().clamp_min(1e-8).cpu()
            scales.append(positive(scale.item(),'FDK normalization'))
            pred = three.predict(model,(y/scale).to(device))
            g = gt[i].cpu().double()
            for k in VARIANTS:
                r = pred[k][0,0].detach().cpu().double()
                if r.shape != g.shape or not torch.isfinite(r).all():
                    raise ValueError(f'Invalid {k} SEP prediction at index {START+i}')
                if torch.count_nonzero(r*(1-mask)):
                    raise ValueError(f'Missing expected output mask for {k}')
                numer[k] += float((r*g).sum())
                denom[k] += float((r*r).sum())
            print(f'{folder.name}: SEP {i+1}/20',flush=True)
    n, d = sum(numer.values()), sum(denom.values())
    if d <= 1e-12:
        raise ValueError('Zero pooled prediction energy')
    return positive(n/d,'SEP factor'), dict(numerator=n, denominator=d,
        contributions={k:dict(numerator=numer[k], denominator=denom[k]) for k in VARIANTS},
        normalization_factors=scales)


def save(folder, selection, payload, overwrite):
    path = folder/META
    # Preserve the original held-out epoch, score and selection direction.
    current = read_json(path)
    if current != selection:
        raise RuntimeError(f'{path} changed while running; refusing to overwrite')
    if 'sep_network_factor' in current and not overwrite:
        raise FileExistsError(path)
    backup = folder/(META+'.before_sep.bak')
    if not backup.exists():
        with backup.open('x') as f:
            f.write(path.read_text())
    out = dict(current, **payload)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=folder, prefix='.sep_', suffix='.json', delete=False) as f:
            tmp = Path(f.name)
            json.dump(out,f,indent=2,allow_nan=False); f.write('\n')
        os.replace(tmp,path)
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()
    print(f'Saved {path}: sep_network_factor={out["sep_network_factor"]:.12g}',flush=True)


def main():
    a = parse_args()
    jobs = discover(a)
    for folder,cfg,_,old,_ in jobs:
        print(f'{folder} | interpolate={cfg["interpolate"]} | original factor={None if old is None else old["global_factor"]}',flush=True)
    if a.dry_run:
        return
    if not a.original_direct:
        import numpy as np
        import torch
        from scipy.ndimage import rotate
        from tomosipo.torch_support import to_autograd
        from ts_algorithms import fdk
        import utils_2detect as utils
        from modules import LRModule
        from run_e2i_2detect_leaveone_three import ThreeInference
        device = torch.device(a.device)
        if device.type == 'cuda': torch.cuda.set_device(device)
        torch.manual_seed(0)
        torch.set_float32_matmul_precision('high')
        raw, gt, sep_ids = load_sep(a,jobs,utils,torch,rotate)
    for folder,cfg,selection,old,split in jobs:
        digest = sha_file(folder/CKPT)
        if a.original_direct:
            factor = positive(old['global_factor'],'original direct SEP factor')
            source = 'original calibration.json: direct unmasked E2I predictions only'
            details = {}
            sep_ids = split['sep']
        else:
            factor, details = pooled_factor(folder,cfg,raw,gt,torch,np,utils,LRModule,ThreeInference,to_autograd,fdk,device)
            source = 'heldout checkpoint; pooled D-inf, A-inf, P-inf predictions on SEP'
        payload = dict(checkpoint=CKPT, checkpoint_sha256=digest, sep_network_factor=factor,
            calibration_policy='original_direct_only' if a.original_direct else 'checkpoint_specific_heldout_pooled_sep',
            calibration_source=source, method='E2I', angles=100, dense_angles=1500,
            interpolate=cfg['interpolate'], mode='mode1', reference_mode='mode2',
            sep_start=START, sep_end=END, sep_indices=list(range(START,END)), sep_slice_ids=sep_ids,
            test_start=950, reference_rotation_degrees=-3.8, gt_rotation_degrees=-3.8,
            output_mask_radius=None if a.original_direct else 478,
            original_calibration=old, **details)
        if sha_file(folder/CKPT) != digest:
            raise RuntimeError(f'Checkpoint changed while calibrating: {folder/CKPT}')
        save(folder,selection,payload,a.overwrite)
        if not a.original_direct and device.type == 'cuda': torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
