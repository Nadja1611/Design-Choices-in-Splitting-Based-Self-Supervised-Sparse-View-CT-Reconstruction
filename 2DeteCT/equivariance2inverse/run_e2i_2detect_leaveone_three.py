"""Adapter for official E2I using the 2DeteCT benchmark protocol.

Run this from inside the cloned equivariance2inverse repository with
utils_2detect.py and models_2detect.py available on PYTHONPATH / cwd.

Goal: keep the authors' E2I model and loss, but make data loading,
normalization, split handling, SEP calibration, checkpointing and
benchmark logging match the user's 2DeteCT benchmark as closely as
possible.
"""
import argparse
import csv
import hashlib
import io
import gc
import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
from scipy.ndimage import rotate
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tomosipo.torch_support import to_autograd
from ts_algorithms import fdk

import lpips
from data_loaders import Equivariance2InverseDataset
from dataset_consts import get_dataset_const
from modules import Equivariance2InverseLRModule
from utils_2detect import (
    create_circular_mask,
    compute_lpips,
    compute_validation_metrics,
    get_default_geometry,
    load_reconstructions_to_tensor,
    load_sinograms_to_tensor,
    make_operator,
)


def ids(folder, prefix):
    return sorted(
        int(m.group(1))
        for p in Path(folder).iterdir()
        if (m := re.fullmatch(prefix + r"_(\d+)\.npy", p.name))
    )


class ScaledDataset(Equivariance2InverseDataset):
    def __init__(self, projections, scales, indices, k, fixed=False):
        super().__init__(
            projections,
            np.arange(projections.shape[1]),
            indices,
            num_remove_angles=k,
            num_record_items=len(indices) if fixed else None,
        )
        self.scales = scales

    def __getitem__(self, index):
        p, removed, rotation = super().__getitem__(index)
        idx = self.selected_slices[index % len(self.selected_slices)]
        return p, removed, rotation, self.scales[idx]


class ScaledE2I(Equivariance2InverseLRModule):
    """Preserve upstream loss; convert synthetic noise to each sample's units."""

    def calc_loss(self, batch):
        p, removed, rotation, scale = batch
        if p.shape[0] != 1:
            raise ValueError("This adapter uses batch size one")
        original = self.noise_std
        try:
            self.noise_std = original / float(scale.item())
            return super().calc_loss((p, removed, rotation))
        finally:
            self.noise_std = original


def masked_input(y, removed, interpolate):
    """One angle per image; never read the heldout value for interpolation."""
    out = y.clone()
    n = y.shape[-2]
    for i, idx in enumerate(removed):
        idx = int(idx.item())
        if interpolate:
            left = 1 if idx == 0 else idx - 1
            right = n - 2 if idx == n - 1 else idx + 1
            out[i, :, idx, :] = (y[i, :, left, :] + y[i, :, right, :]) * .5
        else:
            out[i, :, idx, :] = 0
    return out if interpolate else out * (n / (n - 1))


class InterpolatedE2I(ScaledE2I):
    def calc_data_consistency(self, proj_in, removed_angles):
        # Only the input filling differs from upstream Eq. 8.
        vol = self.reconstruct(masked_input(proj_in, removed_angles, True))
        proj_out = self.op(vol)
        dc = torch.stack([torch.nn.functional.mse_loss(proj_in[i,:,idx,:],
                         proj_out[i,:,idx,:]) for i, idx in enumerate(removed_angles)]).mean()
        return dc, vol


class ThreeInference:
    names = {"p2p": "Direct", "s2i": "Average", "ii": "P-invariant"}
    def __init__(self, angles, interpolate, dense=1500):
        if dense % angles:
            raise ValueError("Dense angles must be divisible by measured angles")
        self.angles, self.dense, self.interpolate = angles, dense, interpolate
        geo = get_default_geometry()
        geo.angles = -np.linspace(0, 2*np.pi, dense, endpoint=False) + np.pi
        self.raw = make_operator(geo)
        self.stride = dense // angles

    @torch.no_grad()
    def predict(self, model, y):
        direct = model.reconstruct(y)
        mask = torch.as_tensor(create_circular_mask(956,956,478), device=y.device, dtype=direct.dtype)
        avg = torch.zeros_like(direct)
        held = torch.empty_like(y)
        for j in range(self.angles):
            idx = torch.full((len(y),1), j, device=y.device, dtype=torch.long)
            x = model.reconstruct(masked_input(y, idx, self.interpolate)) * mask
            avg += x
            held[:,:,j,:] = model.op(x)[:,:,j,:]
        avg /= self.angles
        # Linearity: average of dense projections == projection of average.
        dense_y = self.raw(avg.reshape(-1,956,956).contiguous()).reshape(len(y),1,self.dense,956)
        # Check that measured and dense geometries coincide before substitution.
        measured_avg = model.op(avg)
        torch.testing.assert_close(dense_y[:,:,::self.stride,:], measured_avg, rtol=2e-3, atol=2e-4)
        dense_y[:,:,::self.stride,:] = held
        pi = fdk(self.raw,dense_y.reshape(-1,self.dense,956).contiguous()).reshape_as(avg) * mask
        return {"p2p": direct*mask, "s2i": avg, "ii": pi}


class FairBenchmarkCallback(pl.Callback):
    def __init__(
        self,
        *,
        out_dir,
        tb_dir,
        projections,
        sino_ids,
        splits,
        scales,
        refs,
        recon_fun,
        val_dataset,
        sep_indices,
        test_indices,
        angles,
        eq_weight,
        reference_mode,
        eval_every,
        supervised_eval_every,
        save_every,
        num_workers,
        shared_calibration_json,
        lpips_fn,
    ):
        super().__init__()
        self.out_dir = Path(out_dir)
        self.tb_dir = Path(tb_dir)
        self.writer = SummaryWriter(str(self.tb_dir))
        self.projections = projections
        self.sino_ids = sino_ids
        self.splits = splits
        self.scales = scales
        self.refs = refs
        self.recon_fun = recon_fun
        self.val_dataset = val_dataset
        self.sep_indices = list(sep_indices)
        self.test_indices = list(test_indices)
        self.angles = angles
        self.eq_weight = float(eq_weight)
        self.reference_mode = reference_mode
        self.eval_every = int(eval_every)
        self.supervised_eval_every = int(supervised_eval_every)
        self.save_every = int(save_every)
        self.num_workers = int(num_workers)
        self.shared_calibration_json = shared_calibration_json
        self.lpips_fn = lpips_fn
        self.best_selection_scores = {}
        self.selection_directions = {
            "heldout_self_supervised_loss": "min",
            "s2i_supervised_ssim": "max",
            "s2i_supervised_psnr": "max",
        }
        self.last_supervised_factor = None
        self.best_supervised_factor_for_metric = {}

    def close(self):
        self.writer.flush()
        self.writer.close()

    def _ref(self, i):
        arr = self.refs[i].detach().cpu().numpy()
        return torch.from_numpy(
            rotate(arr, -3.8, reshape=False, order=1, mode="constant", cval=0).copy()
        ).float()

    @torch.no_grad()
    def _predict(self, pl_module, i):
        device = pl_module.device
        return pl_module.reconstruct(self.projections[i : i + 1, None].to(device)).cpu()

    @torch.no_grad()
    def _input_reconstruction(self, i):
        return self.recon_fun(None, self.projections[i : i + 1, None]).cpu()

    @torch.no_grad()
    def _heldout_self_supervised_loss(self, pl_module):
        loader = DataLoader(self.val_dataset, batch_size=1, shuffle=False, num_workers=self.num_workers)
        losses = []
        was_training = pl_module.training
        pl_module.eval()
        for batch in loader:
            batch = tuple(t.to(pl_module.device) for t in batch)
            dc, eq = pl_module.calc_loss(batch)
            score = dc + self.eq_weight * eq
            losses.append(float(score.item()))
        pl_module.train(was_training)
        return float(np.mean(losses))

    @torch.no_grad()
    def _fit_sep_factor(self, pl_module):
        if self.shared_calibration_json:
            shared = json.loads(Path(self.shared_calibration_json).read_text())
            if int(shared["angles"]) != self.angles:
                raise ValueError("Shared calibration angle count differs")
            if shared["reference_mode"] != self.reference_mode:
                raise ValueError("Shared calibration Mode2 reference mode differs")
            return float(shared["global_factor"]), f"shared from {self.shared_calibration_json}"
        numerator, denominator = 0.0, 0.0
        for i in self.sep_indices:
            r = self._predict(pl_module, i)[0, 0].double()
            g = self._ref(i).double()
            numerator += float((r * g).sum())
            denominator += float((r * r).sum())
        if denominator <= 1e-12:
            raise RuntimeError("Cannot calibrate zero SEP prediction energy")
        return numerator / denominator, "E2I NETWORK predictions on SEP"

    @torch.no_grad()
    def _evaluate_indices(self, pl_module, indices, factor=1.0, need_inputs=False):
        preds, refs = [], []
        first_input = None
        first_pred = None
        first_ref = None
        for idx in indices:
            pred = self._predict(pl_module, idx)
            ref = self._ref(idx)
            preds.append(pred)
            refs.append(ref)
            if first_pred is None:
                first_pred = pred[0, 0].detach().cpu()
                first_ref = ref.detach().cpu()
                if need_inputs:
                    first_input = self._input_reconstruction(idx)[0, 0].detach().cpu()
        preds = torch.cat(preds, dim=0)
        refs = torch.stack(refs, dim=0)
        ssim, psnr, mse = compute_validation_metrics(preds, refs, factor)
        result = {
            "preds": preds,
            "refs": refs,
            "ssim": float(ssim),
            "psnr": float(psnr),
            "mse": float(mse),
            "first_pred": first_pred,
            "first_ref": first_ref,
            "first_input": first_input,
        }
        return result

    def _save_if_better(self, name, value, epoch, pl_module, calibration_factor=None):
        if not np.isfinite(value):
            return
        direction = self.selection_directions.get(name, "max")
        previous = self.best_selection_scores.get(name)
        if previous is not None and not (value < previous if direction == "min" else value > previous):
            return
        self.best_selection_scores[name] = float(value)
        checkpoint = self.out_dir / f"best_{name}.pth"
        torch.save(pl_module.model.state_dict(), checkpoint)
        payload = {
            "checkpoint": checkpoint.name,
            "epoch": int(epoch),
            "selection": direction,
            "score": float(value),
        }
        if calibration_factor is not None:
            payload["sep_network_factor"] = float(calibration_factor)
            self.best_supervised_factor_for_metric[name] = float(calibration_factor)
        with (self.out_dir / f"best_{name}.json").open("w") as f:
            json.dump(payload, f, indent=2)
        self.writer.add_scalar(f"CheckpointSelection/{name}", float(value), epoch)
        print(f"Saved {checkpoint}: epoch={epoch}, score={value:.8g}", flush=True)

    def _log_reconstruction_figure(self, epoch, pred, ref, input_img, factor):
        if pred is None or ref is None or input_img is None:
            return
        reco_img = factor * pred
        gt_img = ref
        display_max = max(
            float(torch.quantile(gt_img.flatten().float(), 0.995)),
            float(torch.quantile(reco_img.flatten().float(), 0.995)),
            1e-8,
        )
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, img, title in zip(
            axes,
            [gt_img, reco_img, input_img],
            ["Mode2 Ground Truth", "SEP-calibrated Reconstruction", "Normalized Input"],
        ):
            vmax = 1.0 if title == "Normalized Input" else display_max
            im = ax.imshow(img, cmap="gray", vmin=0, vmax=vmax)
            ax.set_title(f"E2I - {title}")
            ax.axis("off")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
        plt.tight_layout()
        self.writer.add_figure("Reconstruction_Comparison/E2I", fig, global_step=epoch)
        plt.close(fig)

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch
        if self.save_every > 0 and (epoch + 1) % self.save_every == 0:
            snapshot_path = self.out_dir / f"checkpoint_epoch_{epoch + 1}.pth"
            torch.save(pl_module.model.state_dict(), snapshot_path)
            print(f"Saved periodic checkpoint: {snapshot_path}", flush=True)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch
        if self.eval_every <= 0 or epoch % self.eval_every != 0:
            return

        heldout_loss = self._heldout_self_supervised_loss(pl_module)
        self._save_if_better("heldout_self_supervised_loss", heldout_loss, epoch, pl_module)
        self.writer.add_scalar("Validation/HeldoutSelfSupervisedLoss", heldout_loss, epoch)
        self.writer.add_scalar("Stopping/HeldoutLoss", heldout_loss, epoch)
        self.writer.add_scalar(
            "StoppingBest/HeldoutLoss",
            self.best_selection_scores["heldout_self_supervised_loss"],
            epoch,
        )

        val_uncal = self._evaluate_indices(pl_module, self.splits["val"], factor=1.0, need_inputs=False)
        lpips_val = compute_lpips(
            self.lpips_fn,
            val_uncal["preds"][:, 0:1],
            val_uncal["refs"],
            pl_module.device,
            chunk_size=1,
        )
        self.writer.add_scalar("UncalibratedDiagnostics/S2I_SSIM", val_uncal["ssim"], epoch)
        self.writer.add_scalar("UncalibratedDiagnostics/S2I_PSNR", val_uncal["psnr"], epoch)
        self.writer.add_scalar("UncalibratedDiagnostics/S2I_MSE", val_uncal["mse"], epoch)
        self.writer.add_scalar("UncalibratedDiagnostics/S2I_LPIPS", lpips_val, epoch)
        print(
            f"\nEpoch {epoch}",
            flush=True,
        )
        print(
            f"UNCALIBRATED diagnostic only — S2I SSIM {val_uncal['ssim']:.4f} | "
            f"PSNR {val_uncal['psnr']:.2f} | LPIPS {lpips_val:.5f}",
            flush=True,
        )

        if self.supervised_eval_every > 0 and epoch % self.supervised_eval_every == 0:
            supervised_factor, factor_source = self._fit_sep_factor(pl_module)
            self.last_supervised_factor = supervised_factor
            self.writer.add_scalar("SupervisedValidation/SEP_GlobalFactor", supervised_factor, epoch)
            print(
                f"[Epoch {epoch + 1}] Common SEP network factor: {supervised_factor:.12g}",
                flush=True,
            )
            val_cal = self._evaluate_indices(
                pl_module, self.splits["val"], factor=supervised_factor, need_inputs=True
            )
            self.writer.add_scalar("SupervisedValidation/S2I_SSIM", val_cal["ssim"], epoch)
            self.writer.add_scalar("SupervisedValidation/S2I_PSNR", val_cal["psnr"], epoch)
            self.writer.add_scalar("SupervisedValidation/S2I_MSE", val_cal["mse"], epoch)
            print(
                f"[Epoch {epoch + 1}] Calibrated S2I: "
                f"SSIM={val_cal['ssim']:.5f}, PSNR={val_cal['psnr']:.3f} dB, "
                f"MSE={val_cal['mse']:.8g}",
                flush=True,
            )
            self._save_if_better(
                "s2i_supervised_ssim", val_cal["ssim"], epoch, pl_module, supervised_factor
            )
            self._save_if_better(
                "s2i_supervised_psnr", val_cal["psnr"], epoch, pl_module, supervised_factor
            )
            self._log_reconstruction_figure(
                epoch,
                val_cal["first_pred"],
                val_cal["first_ref"],
                val_cal["first_input"],
                supervised_factor,
            )
            # Save a convenience JSON with the latest factor used for supervised validation.
            with (self.out_dir / "latest_supervised_validation.json").open("w") as f:
                json.dump(
                    {
                        "epoch": int(epoch),
                        "sep_network_factor": float(supervised_factor),
                        "calibration_source": factor_source,
                    },
                    f,
                    indent=2,
                )

        self.writer.flush()
        del val_uncal
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class ThreeBenchmarkCallback(FairBenchmarkCallback):
    def __init__(self, *, interpolate, dense, comparison_every, **kwargs):
        super().__init__(**kwargs)
        self.three = ThreeInference(self.angles, interpolate, dense)
        self.comparison_every = comparison_every
        self.history = []

    @torch.no_grad()
    def evaluate_three(self, model, indices, export=None):
        from skimage.metrics import structural_similarity, peak_signal_noise_ratio
        from piq import haarpsi
        scores = {k: [] for k in self.three.names}
        saved = {k: [] for k in self.three.names}
        first = None
        for i in indices:
            y = self.projections[i:i+1,None].to(model.device)
            g = self._ref(i).float()
            predictions = self.three.predict(model,y)
            current = {}
            for k, x in predictions.items():
                x = x[0,0].cpu().float() * .02
                if not torch.isfinite(x).all(): raise RuntimeError(f"Nonfinite {k}, slice {i}")
                a,b = x.numpy(),g.numpy()
                rng = max(float(np.ptp(b)),1e-8)
                pt = (x/.011).clamp(0,1)[None,None].to(model.device)
                gt = (g/.011).clamp(0,1)[None,None].to(model.device)
                scores[k].append(dict(test_index=i, ssim=float(structural_similarity(b,a,data_range=rng)),
                    psnr=float(peak_signal_noise_ratio(b,a,data_range=rng)), mse=float(np.mean((b-a)**2)),
                    lpips=float(self.lpips_fn(2*pt-1,2*gt-1).item()),
                    haarpsi=float(haarpsi(pt,gt,data_range=1.).item())))
                current[k] = x
                if export is not None: saved[k].append(x)
            if first is None: first = (g, current)
        means = {k:{m:float(np.mean([r[m] for r in rows])) for m in ('ssim','psnr','mse','lpips','haarpsi')} for k,rows in scores.items()}
        if export is not None:
            import pandas as pd
            root, digest = export
            for k,rows in scores.items():
                dst = root/k; dst.mkdir(parents=True,exist_ok=False)
                df = pd.DataFrame(rows).assign(gt_rotation_degrees=-3.8)
                df.to_csv(dst/'metrics.csv',index=False)
                np.savez(dst/'metrics.npz', **{m:df[m].to_numpy() for m in means[k]})
                images = torch.stack(saved[k]); torch.save(images,dst/'all_reconstructions.pt')
                (dst/'reconstruction_manifest.json').write_text(json.dumps(dict(checkpoint_sha256=digest,global_factor=.02,calibrated=True,output_mask_radius=478,gt_rotation_degrees=-3.8,perceptual_scale=.011,dataset_indices=list(indices),slice_ids=[self.sino_ids[i] for i in indices],shape=list(images.shape),inference_variant=k,interpolate=self.three.interpolate,dense_angles=self.three.dense),indent=2))
            pd.DataFrame([dict(inference_variant=k,**v) for k,v in means.items()]).to_csv(root/'inferences_summary.csv',index=False)
        return means, first

    def on_validation_epoch_end(self, trainer, pl_module):
        super().on_validation_epoch_end(trainer,pl_module)
        if trainer.sanity_checking or trainer.current_epoch % self.comparison_every: return
        epoch = trainer.current_epoch
        # Preserve training RNG and model state. This is evaluation only.
        was_training = pl_module.training
        pl_module.eval()
        try:
            with torch.random.fork_rng(devices=[pl_module.device.index or 0]):
                means, first = self.evaluate_three(pl_module,self.splits['val'])
        finally:
            pl_module.train(was_training)
        for metric in ('ssim','psnr','mse','lpips','haarpsi'):
            self.writer.add_scalars('Performance/'+metric.upper(),{self.three.names[k]:v[metric] for k,v in means.items()},epoch)
            for k,v in means.items(): self.writer.add_scalar(f'BenchmarkFixed/{k.upper()}_{metric.upper()}',v[metric],epoch)
        self.history.extend(dict(epoch=epoch,inference_variant=k,**v) for k,v in means.items())
        import pandas as pd
        pd.DataFrame(self.history).to_csv(self.out_dir/'three_inference_validation.csv',index=False)
        fig,axes = plt.subplots(2,3,figsize=(14,8))
        for ax,metric in zip(axes.flat,('ssim','psnr','mse','lpips','haarpsi')):
            for k,label in self.three.names.items():
                rows=[r for r in self.history if r['inference_variant']==k]
                ax.plot([r['epoch'] for r in rows],[r[metric] for r in rows],label=label)
            ax.set_title(metric.upper()); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=.2)
        axes.flat[-1].axis('off'); fig.tight_layout()
        self.writer.add_figure('Performance/All_Inferences',fig,epoch)
        fig.savefig(self.out_dir/'performance_curves.png',dpi=180); plt.close(fig)
        g,current=first
        fig,axes=plt.subplots(1,4,figsize=(16,4))
        for ax,x,label in zip(axes,[g,*current.values()],['GT',*self.three.names.values()]):
            ax.imshow(x,cmap='gray',vmin=0,vmax=.011); ax.set_title(label); ax.axis('off')
        self.writer.add_figure('Reconstruction_Comparison/Three_Inferences',fig,epoch); plt.close(fig)
        self.writer.flush()
        print(f'Fixed-factor comparison epoch {epoch}: {means}',flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sinos", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--angles", type=int, default=100)
    parser.add_argument("--eq-weight", type=float, required=True)
    parser.add_argument("--remove-angles", type=int, default=1)
    parser.add_argument("--noise-std", type=float, default=None, help="Pre-normalization post-log standard deviation")
    parser.add_argument("--correlated-noise", action="store_true")
    parser.add_argument("--norm-factor", type=float, default=0.1, help="Network input normalization in already normalized image units")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--val-start", type=int, default=100)
    parser.add_argument("--val-count", type=int, default=50)
    parser.add_argument("--sep-count", type=int, default=20)
    parser.add_argument("--test-start", type=int, default=950)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--reference-mode", default="mode2")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--supervised-eval-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default=None, help="Override experiment output directory")
    parser.add_argument(
        "--weights-root",
        default=str(Path(__file__).resolve().parents[2] / "outputs_revision"),
    )
    parser.add_argument(
        "--tensorboard-root",
        default=str(Path(__file__).resolve().parents[2] / "tensorboards_revision"),
    )
    parser.add_argument("--shared-calibration-json", default=None)
    parser.add_argument("--interpolate", action="store_true")
    parser.add_argument("--dense-angles", type=int, default=1500)
    parser.add_argument("--comparison-every", type=int, default=10)
    args = parser.parse_args()
    if args.remove_angles != 1 or args.comparison_every <= 0 or args.dense_angles < args.angles or args.dense_angles % args.angles:
        parser.error("Require one removed angle, positive comparison interval and divisible dense angle count")

    if args.eval_every <= 0 or args.supervised_eval_every <= 0:
        parser.error("eval-every and supervised-eval-every must be positive")
    if args.supervised_eval_every % args.eval_every != 0:
        parser.error("supervised-eval-every must be a multiple of eval-every")
    if not 0 < args.remove_angles < args.angles or args.eq_weight <= 0 or args.norm_factor <= 0:
        parser.error("Require positive eq weight and norm factor, and 0 < remove angles < angles")

    torch.set_float32_matmul_precision("high")
    pl.seed_everything(0, workers=True)

    experiment_name = (
        f"E2I_mode1_angles_{args.angles}_lambda_{args.eq_weight:g}"
        f"_remove_{args.remove_angles}_correlated_{args.correlated_noise}"
        f"_norm_{args.norm_factor:g}_epochs_{args.epochs}"
        f"_noise_{args.noise_std if args.noise_std is not None else 'published'}"
    )
    experiment_name += f"_leaveone_three_interp_{args.interpolate}_dense_{args.dense_angles}_sep_0.02"
    out_dir = Path(args.out or (Path(args.weights_root) / experiment_name)).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    tb_parent = Path(args.tensorboard_root).resolve()
    tb_parent.mkdir(parents=True, exist_ok=True)
    logger = pl.loggers.TensorBoardLogger(str(tb_parent), name=experiment_name)
    print(f"Weights and metrics: {out_dir}", flush=True)
    print(f"TensorBoard: {logger.log_dir}", flush=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    sino_ids = ids(args.sinos, "sinogram_slice")
    ref_ids = ids(args.references, "reconstruction_slice")
    if sino_ids != ref_ids or len(set(sino_ids)) != len(sino_ids):
        raise ValueError("Input and reference slice IDs must match uniquely; do not silently align by position")

    val_end = args.val_start + args.val_count
    sep_end = val_end + args.sep_count
    if not (0 < args.val_start < val_end < sep_end <= args.test_start < len(sino_ids)):
        raise ValueError("Invalid split")
    splits = {
        "train": list(range(args.val_start)),
        "val": list(range(args.val_start, val_end)),
        "sep": list(range(val_end, sep_end)),
        "test": list(range(args.test_start, len(sino_ids))),
    }
    (out_dir / "split_ids.json").write_text(
        json.dumps({k: [sino_ids[i] for i in v] for k, v in splits.items()}, indent=2)
    )

    raw = load_sinograms_to_tensor(args.sinos, nr_angles=args.angles).float()
    if tuple(raw.shape[1:]) != (956, args.angles):
        raise ValueError(f"Expected [N,956,{args.angles}], got {raw.shape}")

    geo = get_default_geometry()
    geo.angles = -np.linspace(0, 2 * np.pi, args.angles, endpoint=False) + np.pi
    raw_op = make_operator(geo)
    autograd_op = to_autograd(raw_op, num_extra_dims=2, is_2d=True)

    def recon_fun(_op, y):
        b, c = y.shape[:2]
        return fdk(raw_op, y.reshape(b * c, args.angles, 956).contiguous()).reshape(b, c, 956, 956)

    # Upstream E2I dataset expects [N, angles, detectors].
    projections = raw.transpose(-1, -2).contiguous()
    scales = torch.ones(len(raw), dtype=torch.float32)
    all_needed_indices = sorted(sum(splits.values(), []))
    with torch.no_grad():
        for i in all_needed_indices:
            y = projections[i : i + 1, None]
            scale = recon_fun(autograd_op, y).amax().clamp_min(1e-8).cpu()
            scales[i] = scale
            projections[i] /= scale
    del raw

    noise_key = "std_twodet_1_down2" + ("_deconvolved" if args.correlated_noise else "")
    noise_std = args.noise_std if args.noise_std is not None else float(get_dataset_const(noise_key))
    prf = torch.from_numpy(get_dataset_const("prf_twodet_1_down2")).float() if args.correlated_noise else None
    if noise_std < 0:
        raise ValueError("Noise std must be nonnegative")

    model_class = InterpolatedE2I if args.interpolate else ScaledE2I
    model = model_class(
        op=autograd_op,
        recon_fun=recon_fun,
        norm_factor=args.norm_factor,
        n_features=16,
        n_depth=6,
        n_group_channels=8,
        eq_weight=args.eq_weight,
        noise_std=noise_std,
        noise_prf=prf,
        num_remove_angles=args.remove_angles,
    ).to(device)

    train_dataset = ScaledDataset(projections, scales, splits["train"], args.remove_angles, fixed=False)
    val_dataset = ScaledDataset(projections, scales, splits["val"], args.remove_angles, fixed=True)

    with torch.no_grad():
        y = projections[0:1, None].to(device)
        x = model.reconstruct(y)
        assert x.shape == (1, 1, 956, 956), x.shape
        assert autograd_op(x).shape == y.shape
        first_batch = next(iter(DataLoader(train_dataset, batch_size=1, shuffle=False)))
        dc, eq = model.calc_loss(tuple(z.to(device) for z in first_batch))
        if not torch.isfinite(dc + eq):
            raise RuntimeError("Nonfinite initial E2I loss")

    refs_all = load_reconstructions_to_tensor(args.references).float()
    required_ref_indices = sorted(set(splits["val"] + splits["sep"] + splits["test"]))
    refs = {i: refs_all[i].clone() for i in required_ref_indices}
    del refs_all
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    lpips_fn.eval()

    callback = ThreeBenchmarkCallback(
        interpolate=args.interpolate, dense=args.dense_angles, comparison_every=args.comparison_every,
        out_dir=out_dir,
        tb_dir=logger.log_dir,
        projections=projections,
        sino_ids=sino_ids,
        splits=splits,
        scales=scales,
        refs=refs,
        recon_fun=recon_fun,
        val_dataset=val_dataset,
        sep_indices=splits["sep"],
        test_indices=splits["test"],
        angles=args.angles,
        eq_weight=args.eq_weight,
        reference_mode=args.reference_mode,
        eval_every=args.eval_every,
        supervised_eval_every=args.supervised_eval_every,
        save_every=args.save_every,
        num_workers=args.num_workers,
        shared_calibration_json=args.shared_calibration_json,
        lpips_fn=lpips_fn,
    )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=[args.gpu],
        max_epochs=args.epochs,
        accumulate_grad_batches=4,
        callbacks=[callback],
        logger=logger,
        enable_checkpointing=False,
        default_root_dir=str(out_dir),
    )
    trainer.fit(
        model,
        DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=args.num_workers),
        DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=args.num_workers),
    )

    chosen_checkpoint = out_dir / "best_heldout_self_supervised_loss.pth"
    if not chosen_checkpoint.exists():
        raise FileNotFoundError(
            f"Expected {chosen_checkpoint} after training, but it was not created."
        )

    model.model.load_state_dict(torch.load(chosen_checkpoint, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    final_factor, calibration_source = callback._fit_sep_factor(model)
    print(f"Final global SEP network factor: {final_factor:.9g}", flush=True)
    with (out_dir / "calibration.json").open("w") as calibration_file:
        json.dump(
            {
                "global_factor": final_factor,
                "input_normalization": "sinogram / max(FDK(sinogram), 1e-8)",
                "calibration_source": calibration_source,
                "checkpoint": chosen_checkpoint.name,
                "reference_mode": args.reference_mode,
                "sep_start": args.val_start + args.val_count,
                "sep_end": args.val_start + args.val_count + args.sep_count,
                "test_start": args.test_start,
                "angles": args.angles,
            },
            calibration_file,
            indent=2,
        )

    final_rows = []
    test_preds, test_refs = [], []
    for i in splits["test"]:
        pred = callback._predict(model, i)
        ref = callback._ref(i)
        ssim, psnr, mse = compute_validation_metrics(pred, ref[None], final_factor)
        final_rows.append(
            {
                "slice_id": sino_ids[i],
                "SSIM": float(ssim),
                "PSNR": float(psnr),
                "MSE": float(mse),
            }
        )
        test_preds.append(pred)
        test_refs.append(ref)
    with (out_dir / "per_slice_metrics.csv").open("w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=final_rows[0].keys())
        writer_csv.writeheader()
        writer_csv.writerows(final_rows)

    test_preds = torch.cat(test_preds, dim=0)
    test_refs = torch.stack(test_refs, dim=0)
    final_lpips = compute_lpips(lpips_fn, final_factor * test_preds[:, 0:1], test_refs, device, chunk_size=1)
    result = {
        "method": "E2I",
        "SSIM": float(np.mean([r["SSIM"] for r in final_rows])),
        "PSNR": float(np.mean([r["PSNR"] for r in final_rows])),
        "MSE": float(np.mean([r["MSE"] for r in final_rows])),
        "global_factor": float(final_factor),
    }
    with (out_dir / "final_test_metrics.csv").open("w", newline="") as f:
        writer_csv = csv.DictWriter(f, fieldnames=result.keys())
        writer_csv.writeheader()
        writer_csv.writerow(result)

    callback.writer.add_scalar("FinalTest/SSIM", result["SSIM"], args.epochs)
    callback.writer.add_scalar("FinalTest/PSNR", result["PSNR"], args.epochs)
    callback.writer.add_scalar("FinalTest/MSE", result["MSE"], args.epochs)
    callback.writer.add_scalar("FinalTest/LPIPS", final_lpips, args.epochs)
    callback.writer.flush()

    print(result)
    blob = chosen_checkpoint.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    model.model.load_state_dict(torch.load(io.BytesIO(blob),map_location=device,weights_only=True),strict=True)
    del blob
    comparison, _ = callback.evaluate_three(model, splits["test"], export=(out_dir/"final_test"/"gt_rotated_m3.8deg"/chosen_checkpoint.stem,digest))
    print("Final fixed-factor comparison:",comparison,flush=True)
    callback.close()


if __name__ == "__main__":
    main()