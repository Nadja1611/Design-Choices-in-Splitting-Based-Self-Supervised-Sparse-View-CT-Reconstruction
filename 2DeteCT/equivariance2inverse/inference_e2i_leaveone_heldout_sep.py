#!/usr/bin/env python3
"""Frozen E2I heldout checkpoint; checkpoint-specific pooled heldout SEP factor; rotated GT only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tomosipo.torch_support import to_autograd
from ts_algorithms import fdk
from modules import LRModule
import utils_2detect as utils
from run_e2i_2detect_leaveone_three import ThreeInference, ids

ROOT = Path(__file__).resolve().parents[2]
EXP = 'E2I_mode1_angles_100_lambda_1_remove_1_correlated_False_norm_0.1_epochs_6000_noise_published_leaveone_three_interp_True_dense_1500_sep_0.02'
CKPT = 'best_heldout_self_supervised_loss.pth'
VARIANTS = ('p2p', 's2i', 'ii')


def rotate_reference_batch(reference, degrees):
    from scipy.ndimage import rotate
    if degrees is None or abs(float(degrees)) < 1e-12:
        return reference.clone()
    out = []
    add_channel = False
    if reference.ndim == 4:
        add_channel = True
        base = reference[:, 0]
    elif reference.ndim == 3:
        base = reference
    else:
        raise ValueError(f'Unexpected reference shape: {tuple(reference.shape)}')
    for img in base:
        arr = img.detach().cpu().numpy()
        rot = rotate(arr, degrees, reshape=False, order=1, mode='constant', cval=0)
        out.append(torch.from_numpy(rot.copy()).float())
    out = torch.stack(out)
    if add_channel:
        out = out.unsqueeze(1)
    return out


def calculate_metrics(recos, references, factor, device, lpips_fn, perceptual_scale):
    metrics = {k: [] for k in ('ssim', 'psnr', 'mse', 'lpips', 'haarpsi')}
    saved = []
    if recos.ndim == 3:
        recos = recos.unsqueeze(1)
    for i in range(len(recos)):
        predicted = (factor * recos[i, 0]).detach().cpu().float()
        reference = references[i].detach().cpu().float().squeeze()
        p, g = predicted.numpy(), reference.numpy()
        rng = max(float(np.ptp(g)), 1e-8)
        metrics['ssim'].append(float(structural_similarity(g, p, data_range=rng)))
        metrics['psnr'].append(float(peak_signal_noise_ratio(g, p, data_range=rng)))
        metrics['mse'].append(float(np.mean((g - p) ** 2)))
        saved.append(predicted)
        if lpips_fn is not None:
            from piq import haarpsi
            pt = (predicted / perceptual_scale).clamp(0, 1)[None, None].to(device)
            gt = (reference / perceptual_scale).clamp(0, 1)[None, None].to(device)
            with torch.no_grad():
                metrics['lpips'].append(float(lpips_fn(2 * pt - 1, 2 * gt - 1).item()))
                metrics['haarpsi'].append(float(haarpsi(pt, gt, data_range=1.0).item()))
    return torch.stack(saved), {key: np.asarray(vals) for key, vals in metrics.items()}


def save_metrics_bundle(dst, scores, calibrated, start, n_test, gt_rotation_degrees):
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(calibrated, dst / 'all_reconstructions.pt')
    np.savez(dst / 'metrics.npz', **scores)
    pd.DataFrame({k: v for k, v in scores.items() if len(v)}).assign(
        test_index=np.arange(start, start + n_test),
        gt_rotation_degrees=gt_rotation_degrees,
    ).to_csv(dst / 'metrics.csv', index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights_dir', type=Path, default=ROOT/'outputs_revision'/EXP)
    p.add_argument('--output_dir', type=Path)
    p.add_argument('--sinograms_dir', type=Path, default=ROOT.parent/'all_sinograms_mode1')
    p.add_argument('--reconstructions_dir', type=Path, default=ROOT.parent/'all_reconstructions_mode2')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--no_plots', action='store_true', help='Accepted for compatibility; plots are always disabled.')
    a=p.parse_args()
    weights=a.weights_dir.resolve()
    out=(a.output_dir or ROOT/'revision'/'predictions_rotation_heldout_sep'/weights.name).resolve()
    if out.exists(): raise FileExistsError(f'Output already exists: {out}; choose a fresh --output_dir')
    cfg=json.loads((weights/'config.json').read_text())
    expected=dict(angles=100, eq_weight=1, remove_angles=1, norm_factor=.1, dense_angles=1500, correlated_noise=False, reference_mode='mode2', val_start=100, val_count=50, sep_count=20, test_start=950)
    for k,v in expected.items():
        if cfg.get(k)!=v: raise ValueError(f'Config mismatch {k}: {cfg.get(k)!r} != {v!r}')
    interpolate=cfg.get('interpolate')
    if type(interpolate) is not bool: raise ValueError('Missing or invalid interpolate in config.json')
    calibration_path=weights/f'{Path(CKPT).stem}.json'
    calibration=json.loads(calibration_path.read_text())
    expected_calibration=dict(checkpoint=CKPT, selection='min',
        calibration_policy='checkpoint_specific_heldout_pooled_sep',
        method='E2I', angles=100, dense_angles=1500, interpolate=interpolate,
        mode='mode1', reference_mode='mode2', sep_start=150, sep_end=170,
        sep_indices=list(range(150,170)), test_start=950,
        reference_rotation_degrees=-3.8, output_mask_radius=478)
    for key, value in expected_calibration.items():
        if calibration.get(key)!=value:
            raise ValueError(f'Calibration mismatch {key} in {calibration_path}: {calibration.get(key)!r} != {value!r}')
    if isinstance(calibration['sep_network_factor'], bool):
        raise ValueError('SEP factor must be numeric, not boolean')
    factor=float(calibration['sep_network_factor'])
    if not np.isfinite(factor) or factor<=0: raise ValueError(f'Invalid SEP factor: {factor}')
    calibration_used=dict(source=str(calibration_path), global_factor=factor,
                          calibration_policy=calibration['calibration_policy'],
                          sep_start=150, sep_end=170,
                          checkpoint_sha256=calibration['checkpoint_sha256'],
                          calibration_checkpoint=calibration['checkpoint'],
                          calibration_epoch=calibration.get('epoch'),
                          evaluated_checkpoint=CKPT, interpolate=interpolate)
    print(f'SEP factor: {factor:.12g} from {calibration_path}',flush=True)
    checkpoint=weights/CKPT
    blob=checkpoint.read_bytes(); digest=hashlib.sha256(blob).hexdigest()
    if calibration.get('checkpoint_sha256')!=digest:
        raise ValueError(f'Calibration checksum does not match {checkpoint}')
    state=torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True); del blob
    selection=calibration
    if selection.get('checkpoint')!=CKPT or selection.get('selection')!='min': raise ValueError('Unexpected checkpoint selection metadata')
    sino_ids=ids(a.sinograms_dir,'sinogram_slice'); ref_ids=ids(a.reconstructions_dir,'reconstruction_slice')
    if sino_ids!=ref_ids or len(sino_ids)!=1000 or len(set(sino_ids))!=1000: raise ValueError('Expected 1000 aligned unique slice IDs')
    split=json.loads((weights/'split_ids.json').read_text())
    for k,i,j in [('train',0,100),('val',100,150),('sep',150,170),('test',950,1000)]:
        if split[k]!=sino_ids[i:j]: raise ValueError(f'Mismatched split {k}')
    if calibration.get('sep_slice_ids')!=split['sep']:
        raise ValueError('Calibration slice IDs differ from original SEP split')
    device=torch.device(a.device)
    if device.type=='cuda': torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    geo=utils.get_default_geometry(); geo.angles=-np.linspace(0,2*np.pi,100,endpoint=False)+np.pi
    op=utils.make_operator(geo)
    def recon_fun(_op,y):
        b,c=y.shape[:2]
        return fdk(op,y.reshape(b*c,100,956).contiguous()).reshape(b,c,956,956)
    model=LRModule(to_autograd(op,num_extra_dims=2,is_2d=True),recon_fun,.1,16,6,8).to(device)
    model.model.load_state_dict(state,strict=True); del state
    model.eval()
    three=ThreeInference(angles=100,interpolate=interpolate,dense=1500)
    raw=utils.load_sinograms_to_tensor(str(a.sinograms_dir),nr_angles=100)[950:1000].clone().float()
    refs=utils.load_reconstructions_to_tensor(str(a.reconstructions_dir))[950:1000].clone().float()
    if tuple(raw.shape)!=(50,956,100) or tuple(refs.shape)!=(50,956,956): raise ValueError(f'Unexpected shape {raw.shape}, {refs.shape}')
    rotated=rotate_reference_batch(refs,-3.8)
    mask=torch.as_tensor(utils.create_circular_mask(956,956,478)).float()
    predictions={k:[] for k in VARIANTS}; scales=[]
    import lpips
    lp=lpips.LPIPS(net='alex').to(device).eval()
    out.mkdir(parents=True,exist_ok=False)
    (out/'calibration_used.json').write_text(json.dumps(calibration_used,indent=2))
    print(f'Checkpoint: {checkpoint} | epoch {selection.get("epoch")} | SHA256 {digest}',flush=True)
    with torch.no_grad():
        for i,sino in enumerate(raw):
            y=sino.T.contiguous()[None,None]
            scale=recon_fun(None,y).amax().clamp_min(1e-8).cpu()
            if not torch.isfinite(scale): raise ValueError('Invalid normalization')
            scales.append(float(scale))
            pred=three.predict(model,(y/scale).to(device))
            for k in VARIANTS:
                x=pred[k][0,0].detach().cpu().float()
                if x.shape!=mask.shape or not torch.isfinite(x).all(): raise ValueError(f'Invalid output {k}, slice {950+i}')
                if torch.count_nonzero(x*(1-mask)): raise ValueError(f'Missing output mask: {k}')
                predictions[k].append(x)
            print(f'All three inferences: {i+1}/50',flush=True)
    summaries={'gt_rotated_m3.8deg':[]}
    for k in VARIANTS:
        recos=torch.stack(predictions.pop(k))
        for label,deg,g in [('gt_rotated_m3.8deg',-3.8,rotated)]:
            calibrated,scores=calculate_metrics(recos,g,factor,device,lp,.011)
            if any(len(v)!=50 or not np.isfinite(v).all() for v in scores.values()): raise ValueError(f'Invalid metrics: {k}, {label}')
            dst=out/label/Path(CKPT).stem/k
            save_metrics_bundle(dst,scores,calibrated,950,50,deg)
            meta=dict(checkpoint=CKPT,checkpoint_path=str(checkpoint),checkpoint_sha256=digest,checkpoint_epoch=selection.get('epoch'),selection='min heldout self-supervised loss',inference_variant=k,interpolate=interpolate,remove_angles=1,angles=100,dense_angles=1500,global_factor=factor,calibration_source=str(calibration_path),calibration_policy=calibration['calibration_policy'],calibration_checkpoint=calibration['checkpoint'],calibration_epoch=calibration.get('epoch'),calibrated=True,shape=list(calibrated.shape),dataset_indices=list(range(950,1000)),slice_ids=sino_ids[950:1000],normalization_factors=scales,output_mask_radius=478,input_mask=False,gt_rotation_degrees=deg,perceptual_scale=.011)
            (dst/'reconstruction_manifest.json').write_text(json.dumps(meta,indent=2))
            row=dict(method='E2I_leaveone',checkpoint=CKPT,inference_variant=k,checkpoint_sha256=digest,global_factor=factor,calibration_policy=calibration['calibration_policy'],calibration_checkpoint=CKPT,test_start=950,test_end=1000,gt_rotation_degrees=deg,gt_rotation_label=label)
            row.update({m:float(v.mean()) for m,v in scores.items()}); summaries[label].append(row)
            print(row,flush=True)
    for label,rows in summaries.items(): pd.DataFrame(rows).to_csv(out/label/'inferences_summary.csv',index=False)
    print('Finished:',out,flush=True)

if __name__=='__main__': main()
