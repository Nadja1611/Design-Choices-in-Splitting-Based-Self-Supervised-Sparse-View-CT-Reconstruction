#!/usr/bin/env python3
"""Re-fit original pooled SEP calibration for frozen held-out 2DeteCT weights.
Run from revision/ with the original project utilities available on sys.path.
Only a new checkpoint-specific JSON is written; no training or test evaluation.
"""
import argparse
import gc
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile

ROOT = Path('/home/nadja/Documents/Projects/S2I_2detect/BenchS2I-Benchmark-and-Extensions-of-Splitting-based-methods-for-Self-Supervised-Sparse-View-CT/outputs_revision/weights_all')
CHECKPOINT = 'best_heldout_self_supervised_loss.pth'
METADATA = 'best_heldout_self_supervised_loss.json'
SEP_START, SEP_END = 150, 170
ROTATION = -3.8
PATTERN = re.compile(r'^(?P<method>S2I_ds|S2I|P2P)_gridsize_(?P<grid>\[[0-9, ]+\])_loss_.*?_angles_(?P<angles>\d+)_random_mask_(?P<random>True|False)_interpolate_(?P<interp>True|False)(?:_|$)')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights-root', type=Path, default=ROOT)
    p.add_argument('--sinograms-dir', type=Path, default=Path('../../all_sinograms_mode1'))
    p.add_argument('--references-dir', type=Path, default=Path('../../all_reconstructions_mode2'))
    p.add_argument('--angles', type=int, default=100)
    p.add_argument('--methods', nargs='+', choices=['S2I','P2P','S2I_ds'], default=['S2I','P2P','S2I_ds'])
    p.add_argument('--grid-size', type=int, nargs='+', default=None, help='Optional exact grid list filter; default all grids')
    p.add_argument('--experiment', action='append', help='Optional exact experiment folder name, repeatable')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=1, help='Default matches final inference; use 32 for training-script default')
    p.add_argument('--overwrite', action='store_true', help='Replace only the new checkpoint-specific JSON')
    p.add_argument('--dry-run', action='store_true', help='List selected directories without importing CT libraries or writing files')
    a = p.parse_args()
    if a.angles <= 0 or a.batch_size <= 0:
        p.error('Positive angles and batch size required')
    return a


def discover(a):
    root = a.weights_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    selected = []
    # Match the complete method token (S2I_ds must never be treated as S2I).
    for folder in sorted(root.rglob('*_gridsize_*')):
        if not folder.is_dir():
            continue
        m = PATTERN.match(folder.name)
        if not m:
            if (folder / CHECKPOINT).exists():
                print(f'SKIP unrecognized configuration: {folder}', flush=True)
            continue
        c = m.groupdict()
        c['grid'] = json.loads(c['grid'])
        c['angles'] = int(c['angles'])
        c['random'] = c['random'] == 'True'
        c['interp'] = c['interp'] == 'True'
        if c['method'] not in a.methods or c['angles'] != a.angles:
            continue
        if a.grid_size is not None and c['grid'] != a.grid_size:
            continue
        if a.experiment and folder.name not in a.experiment:
            continue
        if not (folder / CHECKPOINT).is_file():
            print(f'SKIP no {CHECKPOINT}: {folder}', flush=True)
            continue
        selected.append((folder, c))
    if not selected:
        raise RuntimeError('No matching held-out checkpoints found')
    if a.experiment and set(a.experiment) != {f.name for f, _ in selected}:
        raise RuntimeError('At least one requested experiment was not found')
    return selected


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def original_calibration(folder, c):
    path = folder / 'calibration.json'
    if not path.is_file():
        print(f'WARNING: no {path}; using original training defaults [150:170], Mode2', flush=True)
        return None
    old = json.loads(path.read_text())
    for k, expected in {'angles': c['angles'], 'reference_mode': 'mode2', 'sep_start': SEP_START, 'sep_end': SEP_END}.items():
        if k not in old or old[k] != expected:
            raise ValueError(f'{path}: {k}={old.get(k)!r}; expected {expected!r}')
    if old.get('mode', 'mode1') != 'mode1':
        raise ValueError(f'{path}: unexpected input mode')
    if old.get('test_start', 950) < SEP_END:
        raise ValueError(f'{path}: calibration/test overlap')
    return old


def ordered_ids(folder, prefix):
    rx = re.compile(re.escape(prefix) + r'(\d+)\.npy$')
    ids = sorted(int(m.group(1)) for f in folder.iterdir() if (m := rx.fullmatch(f.name)))
    if len(ids) != len(set(ids)) or len(ids) < SEP_END:
        raise ValueError(f'Insufficient or duplicate numeric slice IDs in {folder}')
    return ids


def load_sep(a, utils):
    import torch
    from scipy.ndimage import rotate
    sdir = a.sinograms_dir.expanduser().resolve()
    rdir = a.references_dir.expanduser().resolve()
    sids = ordered_ids(sdir, 'sinogram_slice_')
    rids = ordered_ids(rdir, 'reconstruction_slice_')
    # Original scripts select by position in numerically sorted files, NOT filename suffix.
    if sids[SEP_START:SEP_END] != rids[SEP_START:SEP_END]:
        raise ValueError('Numeric Mode1/Mode2 IDs differ on the SEP positions. Check original exports before calibration.')
    raw = utils.load_sinograms_to_tensor(str(sdir), nr_angles=a.angles)
    if raw is None or len(raw) != len(sids):
        raise ValueError('Unexpected sinogram loader count')
    y = torch.as_tensor(raw[SEP_START:SEP_END]).detach().cpu().clone().unsqueeze(1)
    del raw
    # DS training uses the indices argument. Older single-split loaders load all.
    load_ref = utils.load_reconstructions_to_tensor
    if 'indices' in inspect.signature(load_ref).parameters:
        refs = load_ref(str(rdir), indices=list(range(SEP_START, SEP_END)))
    else:
        all_refs = load_ref(str(rdir))
        if all_refs is None or len(all_refs) != len(rids):
            raise ValueError('Unexpected reference loader count')
        refs = all_refs[SEP_START:SEP_END].clone()
        del all_refs
    refs = torch.as_tensor(refs).detach().cpu()
    if refs.ndim != 3 or refs.shape[0] != SEP_END - SEP_START:
        raise ValueError(f'Unexpected SEP reference shape: {refs.shape}')
    g = torch.stack([torch.from_numpy(rotate(im.numpy(), ROTATION, reshape=False, order=1, mode='constant', cval=0).copy()).float() for im in refs])
    if y.ndim != 4 or y.shape[:2] != (20, 1) or y.shape[-1] != a.angles:
        raise ValueError(f'Unexpected SEP sinogram shape: {y.shape}')
    if not torch.isfinite(y).all() or not torch.isfinite(g).all():
        raise ValueError('Nonfinite SEP inputs or references')
    return y, g, sids[SEP_START:SEP_END], str(sdir), str(rdir)


def make_model(utils, c, device):
    name = {'S2I':'Sparse2Inverse_p2p', 'P2P':'Proj2Proj', 'S2I_ds':'Sparse2Inverse_ds_all_combinations'}[c['method']]
    model = getattr(utils, name)(random=c['random'], grid_size=c['grid'], fill_zeros=c['interp'], device=device)
    if c['method'] == 'S2I_ds':
        validators = (utils.validate_direct, utils.validate_average_ds, utils.validate_P_invariant_doublesplit)
    else:
        validators = (utils.validate_direct, utils.validate_average, utils.validate_P_invariant)
    return model, validators


def fit_sep(model, validators, loader):
    import torch
    numerator, denominator = 0.0, 0.0
    details = {}
    for label, fn in zip(('D-inf', 'A-inf', 'P-inf'), validators):
        model.net_denoising.eval()
        with torch.no_grad():
            preds, errors, refs, inputs = fn(loader, model)
        # Exactly the original fit_sep_network_factor formula, in float64 on CPU.
        r = preds[:, 0].detach().cpu().double()
        g = refs.detach().cpu().double().squeeze()
        if r.shape != g.shape or r.ndim != 3 or len(r) != 20:
            raise ValueError(f'{label}: mismatched SEP arrays {r.shape} / {g.shape}')
        if not torch.isfinite(r).all() or not torch.isfinite(g).all():
            raise ValueError(f'{label}: nonfinite reconstruction or reference')
        n = float((r * g).sum())
        d = float((r * r).sum())
        numerator += n
        denominator += d
        details[label] = {'numerator': n, 'denominator': d, 'n_slices': len(r), 'validator': fn.__name__}
        print(f'  {label}: {len(r)} SEP reconstructions, dot={n:.12g}, energy={d:.12g}', flush=True)
        del preds, errors, refs, inputs, r, g
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if denominator <= 1e-12:
        raise RuntimeError('Cannot calibrate zero SEP network outputs')
    c = numerator / denominator
    if not math.isfinite(c) or c <= 0:
        raise ValueError(f'Invalid SEP factor: {c}')
    return c, numerator, denominator, details


def save_json(path, data, overwrite):
    # Atomic write, no replacement of existing files unless explicitly requested.
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.sep_', suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    try:
        if overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    a = parse_args()
    selected = discover(a)
    print(f'{len(selected)} matching configurations:', flush=True)
    for folder, c in selected:
        print(f'  {folder} | {c}', flush=True)
    if a.dry_run:
        return
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    # Group by original training module; load only SEP arrays into the persistent cache.
    cache = {}
    for folder, c in selected:
        dst = folder / METADATA
        if dst.exists() and not a.overwrite:
            print(f'SKIP existing {dst} (use --overwrite to recompute)', flush=True)
            continue
        old = original_calibration(folder, c)
        module = 'utils_2detect_ds' if c['method'] == 'S2I_ds' else 'utils_2detect'
        utils = importlib.import_module(module)
        if module not in cache:
            cache[module] = load_sep(a, utils)
        raw, refs, ids, sdir, rdir = cache[module]
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        model, validators = make_model(utils, c, a.device)
        ckpt = folder / CHECKPOINT
        digest = sha_file(ckpt)
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        model.net_denoising.load_state_dict(state, strict=True)
        del state
        model.net_denoising.eval()
        model.net_denoising.requires_grad_(False)
        with torch.no_grad():
            y = utils.normalize_sinograms_by_fdk(raw.clone(), model).detach().cpu()
        if not torch.isfinite(y).all() or y.shape != raw.shape:
            raise ValueError(f'Invalid normalized sinograms: {y.shape}')
        loader = DataLoader(TensorDataset(y, refs), batch_size=a.batch_size, shuffle=False, num_workers=0)
        print(f'Calibrating {folder.name} on positions [150:170], actual IDs={ids}', flush=True)
        factor, numerator, denominator, details = fit_sep(model, validators, loader)
        if sha_file(ckpt) != digest:
            raise RuntimeError('Checkpoint changed during calibration; refusing to write metadata')
        meta = {'checkpoint': CHECKPOINT, 'sep_network_factor': factor,
                'selection': 'min heldout self-supervised validation loss',
                'calibration_source': 'pooled D-inf/A-inf/P-inf predictions of this frozen checkpoint on SEP',
                'sep_start': SEP_START, 'sep_end': SEP_END, 'sep_slice_ids': ids,
                'mode': 'mode1', 'reference_mode': 'mode2', 'reference_rotation_degrees': ROTATION,
                'input_normalization': 'original normalize_sinograms_by_fdk',
                'angles': c['angles'], 'grid_size': c['grid'], 'method': c['method'],
                'random_mask': c['random'], 'interpolate': c['interp'],
                'batch_size': a.batch_size, 'utility_module': module,
                'utility_file': str(Path(utils.__file__).resolve()),
                'utility_sha256': sha_file(Path(utils.__file__)),
                'checkpoint_sha256': digest, 'normalized_sep_sha256': sha_tensor(y),
                'rotated_sep_reference_sha256': sha_tensor(refs),
                'sinograms_dir': sdir, 'references_dir': rdir,
                'numerator': numerator, 'denominator': denominator, 'variants': details}
        if old is not None and 'global_factor' in old:
            old_factor = float(old['global_factor'])
            if math.isfinite(old_factor):
                meta['previous_calibration_json_factor'] = old_factor
                meta['previous_calibration_source'] = old.get('calibration_source')
                meta['difference_from_previous_factor'] = factor - old_factor
                print(f'  Existing calibration.json: {old_factor:.12g} | difference: {factor-old_factor:+.12g}', flush=True)
        save_json(dst, meta, a.overwrite)
        print(f'  SEP factor = {factor:.12g}\n  Saved {dst}', flush=True)
        del model, validators, loader, y
        gc.collect()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    print('Finished. No weights or existing calibration.json files were modified.', flush=True)


if __name__ == '__main__':
    main()
