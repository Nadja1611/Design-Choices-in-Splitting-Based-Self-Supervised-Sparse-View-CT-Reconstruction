# Design Choices in Splitting-Based Self-Supervised Sparse-View CT Reconstruction

This repository accompanies our study of partitioning, preprocessing and inference strategies for splitting-based self-supervised sparse-view CT reconstruction. It contains separate experiment pipelines for **LoDoPaB-CT** and **2DeteCT**.

The implemented splitting methods are:

- `S2I`: angular splitting;
- `P2P`: lattice splitting;
- `S2I_ds`: multi-partition splitting (joint angular and detector splitting, adapted from Double-SPLIT).

The inference variants `p2p`, `s2i` and `ii` in the scripts correspond to D-inf (direct), A-inf (average) and P-inf (invariant assembly), respectively.

## Data and directory layout

### LoDoPaB-CT

- Original dataset: https://zenodo.org/records/3384092
- Preprocessed PyTorch image files: https://drive.google.com/drive/folders/1CyKf-GlcJ0v8jNaRDHmzvdmTyrnI6QBo?usp=drive_link

The scripts generate synthetic sparse-view sinograms from the image files. Place the `.pt` files in `gt_pt/` next to the repository (not inside `lodopab/`). The training scripts expect `../../gt_pt` when launched from `lodopab/`; pass `--gt_dir ../../gt_pt` explicitly to the inference and TV scripts to use the same files.

### 2DeteCT

- Preprocessed mode-1 sinograms: https://drive.google.com/drive/folders/1YWk3CH6CSc4kEN20zCr2dh462vTQYtDF?usp=sharing
- Previously shared mode-1 reconstructions: https://drive.google.com/drive/folders/1fsn2fK0liVrvm2kfSeHn8hbwaRs6YV81?usp=drive_link

**The revised evaluation uses mode-1 measurements and full mode-2 reference reconstructions.** The mode-1 reconstruction link is not a substitute for mode-2 references. Obtain the mode-2 reconstructions from the original dataset and organize them using `2DeteCT/restructure_2detect.py`. Set its `base_dir` to the local processed dataset before running it. The preprocessing utilities are in `2DeteCT/preprocess_2detect.py`.

Use the following directory layout, or adjust the data paths consistently in the scripts:

```text
workspace/
├── gt_pt/
├── all_sinograms_mode1/
├── all_reconstructions_mode2/
└── Design-Choices-in-Splitting-Based-Self-Supervised-Sparse-View-CT-Reconstruction/
    ├── lodopab/
    ├── 2DeteCT/
    └── outputs_revision/    # created by training
```

Keep the original data ordering and matching sinogram/reference slice identifiers. The index ranges below refer to zero-based positions in the loaded data, with an exclusive upper bound.

## Repository structure

```text
lodopab/
├── run.py                          # angular and lattice training
├── run_doublesplit.py               # multi-partition training
├── inference.py                    # checkpoint-based evaluation
├── checkpoint_metrics.py           # self-supervised stopping metrics
├── tv_min_lodopab_revision.py       # TV validation and test evaluation
├── models.py
├── utils.py
├── utils_lodopab.py
└── run_commands                    # historical command examples

2DeteCT/
├── run.py                          # angular and lattice training
├── run_doublesplit.py               # multi-partition training
├── run_supervised.py                # supervised U-Net baseline
├── inference.py                    # checkpoint-based evaluation
├── calibrate_heldout_sep_2detect.py  # separate held-out calibration
├── inference_component_ablation.py # same-checkpoint component ablation
├── inference_r_ablation.py         # angular refinement ablation
├── utils_r_ablation.py             # refinement ablation utilities
├── tv_min.py                        # TV baseline with separate calibration
├── models_2detect.py
├── utils.py
├── utils_2detect_ds.py
├── preprocess_2detect.py
├── restructure_2detect.py
└── run_commands                    # training, calibration and inference
```

Run commands from the corresponding dataset directory so that local modules such as `utils` resolve to the intended implementation. The examples below use the revised evaluation protocol.

## Installation

```bash
git clone https://github.com/Nadja1611/Design-Choices-in-Splitting-Based-Self-Supervised-Sparse-View-CT-Reconstruction.git
cd Design-Choices-in-Splitting-Based-Self-Supervised-Sparse-View-CT-Reconstruction
```

The code requires a compatible Python/PyTorch/CUDA environment with LION, Tomosipo and `ts_algorithms`. Other dependencies include NumPy, SciPy, pandas, scikit-image, OpenCV, Matplotlib, TensorBoard, LPIPS, PIQ and tqdm. An environment snapshot is provided in `environment.yml`; remove the machine-specific `prefix:` line before using it on a different system.

For LION installation, follow the instructions in the [LION repository](https://github.com/CambridgeCIA/LION). For example, from a separate workspace directory:

```bash
git clone https://github.com/CambridgeCIA/LION.git
cd LION
git submodule update --init --recursive
conda env create --file=env_base.yml --name=lion
conda activate lion
# Install PyTorch/torchvision matching the CUDA version of this environment.
# Example for CUDA 12.8:
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
```

Return to the paper repository and install any missing dependencies in the same environment. The CUDA wheel example is not a requirement for every GPU or driver configuration. Ensure that Tomosipo and `ts_algorithms` are available in the selected environment.

## Experimental protocol

| Setting | LoDoPaB-CT | 2DeteCT |
|---|---|---|
| Measured angles | 16 or 32 | 100 |
| Angular range | `[0, pi)` | Full `2pi` rotation |
| Reconstruction operator | FBP | Central-slice FDK |
| Training positions | `[584:1584]` | `[0:100]` |
| Validation positions | `[400:584]` | `[100:150]` |
| Separate calibration positions | Not required | `[150:170]` |
| Final test positions | `[0:400]` | `[950:1000]` |
| Refined angular grid | 544 | 1500 |
| Training batch size | 32 | 4 |
| Learning rate | 0.0001 | 0.0001 |
| Epochs: S2I/P2P | 10000 | 6000 |
| Epochs: S2I_ds | 10000 | 10000 |

LoDoPaB-CT uses synthetic Poisson noise (including photon counts 3500 and 6000) or correlated additive Gaussian noise. The revised 2DeteCT protocol uses mode-1 measurements, mode-2 references rotated by -3.8 degrees, measurement-derived FDK normalization, and separate intensity calibration. These splits characterize held-out-slice generalization, not necessarily unseen patients or physical objects.

## Training and inference: LoDoPaB-CT

From the repository root:

```bash
cd lodopab
```

Representative 32-view, 6000-photon, grid-size-3 training commands (regular splitting, interpolation enabled):

```bash
python run.py -l MSE_data --grid_size 3 --angles 32 --number_training_imgs 1000 --learning_rate 0.0001 -i --method S2I --batch_size 32 --noise_intensity 6000
python run.py -l MSE_data --grid_size 3 --angles 32 --number_training_imgs 1000 --learning_rate 0.0001 -i --method P2P --batch_size 32 --noise_intensity 6000
python run_doublesplit.py -l MSE_data --grid_size 3 --angles 32 --number_training_imgs 1000 --learning_rate 0.0001 -i --method S2I_ds --batch_size 32 --noise_intensity 6000
```

For the other configurations, use the angle count, grid size, masking and preprocessing settings reported in the paper. Omit `-i` for zero-filling without interpolation; add `-r` for irregular masking where supported; add `--correlated_noise` for the correlated Gaussian noise experiments. The argument name `--fill_zeros` (`-i` in training) historically denotes **interpolation enabled**. These commands illustrate individual configurations; the existing `lodopab/run_commands` is a historical example, not a complete automated reproduction of every table.

Example: held-out inference for the regular angular configuration above. The default weight path below assumes the training output has not been moved.

```bash
weights='../outputs_revision/weights_paper_6000.0_s2i_checkpointed/S2I_gridsize_[3]_loss_one_grad_step_MSE_data_lr_0.0001_angles_32_random_mask_False_interpolate_True_intensity_6000.0'
python inference.py \
    --method S2I --angles 32 --grid_size 3 --fill_zeros \
    --noise_intensity 6000 --gt_dir ../../gt_pt \
    --weights_dir "$weights" --output_dir ./predictions_heldout_s2i \
    --checkpoint best_heldout_self_supervised_loss.pth \
    --test_start 0 --test_end 400 --batch_size 8 --perceptual_metrics
```

Use the same noise model and masking/preprocessing settings at inference as at training. For correlated noise, pass `--correlated_noise` and select the corresponding weights directory. If weights have been consolidated in `outputs_revision/weights_all`, set `--weights_dir` accordingly.

## Training, calibration and inference: 2DeteCT

From the repository root, enter `2DeteCT/`:

```bash
cd 2DeteCT
```

The `run_commands` script includes the seven splitting configurations of the revised Table II. Execute stages separately as needed:

```bash
bash -n run_commands
bash run_commands train
bash run_commands calibrate
bash run_commands inference
```

`bash run_commands` without an argument launches **all stages, including training**. Existing inference outputs should not be overwritten. For a fresh clone, the script must check for the actual `utils.py` file, not the obsolete `utils_2detect.py` name.

### Separate calibration

Fit one pooled least-squares intensity factor for each selected held-out checkpoint on the separate calibration subset. This factor is shared across D-inf, A-inf and P-inf and is kept fixed during test evaluation.

```bash
weights_root=../outputs_revision/weights_paper_2.0_s2i_mode1
python calibrate_heldout_sep_2detect.py \
    --weights-root "$weights_root" \
    --sinograms-dir ../../all_sinograms_mode1 \
    --references-dir ../../all_reconstructions_mode2 \
    --angles 100 --grid-size 3 --batch-size 1 --dry-run
```

Remove `--dry-run` to perform the actual calibration. The script writes `best_heldout_self_supervised_loss.json` beside the checkpoint. Use the actual weight root if it differs from the training default.

### Individual inference example

```bash
weights="$weights_root/S2I_gridsize_[3]_loss_one_grad_step_MSE_data_lr_0.0001_angles_100_random_mask_False_interpolate_True_intensity_2.0"
python inference.py \
    --method S2I --angles 100 --grid_size 3 --fill_zeros \
    --mode mode1 --reference_mode mode2 \
    --weights_dir "$weights" --output_dir ./predictions_heldout_s2i \
    --test_start 950 --test_end 1000 \
    --checkpoint best_heldout_self_supervised_loss.pth \
    --rotation_degrees -3.8 --batch_size 1 --perceptual_scale 0.011
```

`--weights_dir` and `--output_dir` are required for inference. Unlike the training scripts, inference does not accept learning-rate or loss-variant arguments to locate weights automatically.

### Checkpoint selection

For both datasets, use the same `best_heldout_self_supervised_loss.pth` checkpoint for all three inference methods in the Heldout comparison. For Best SSIM, use these inference-specific validation checkpoints:

| Inference | Checkpoint | Argument |
|---|---|---|
| D-inf | `best_p2p_supervised_ssim.pth` | `--inference_types p2p` |
| A-inf | `best_s2i_supervised_ssim.pth` | `--inference_types s2i` |
| P-inf | `best_ii_supervised_ssim.pth` | `--inference_types ii` |

On 2DeteCT, the Best SSIM evaluation uses the calibration factor associated with `best_s2i_supervised_ssim.json`, shared across the three inference-specific checkpoints. The calibration is reference-assisted, but no test references are used to fit intensity factors or select checkpoints.

## Additional experiments in the revision

### Supervised baseline (2DeteCT)

From `2DeteCT/`:

```bash
python run_supervised.py --angles 100 --mode mode1 --reference_mode mode2 \
    --epochs 6000 --batch_size 4 --learning_rate 0.0001 \
    --output_dir ../outputs_revision/supervised_2detect

python inference.py --method Supervised --angles 100 \
    --mode mode1 --reference_mode mode2 \
    --weights_dir ../outputs_revision/supervised_2detect \
    --output_dir ./predictions_supervised_2detect \
    --checkpoint best_validation_mse.pth --test_start 950 --test_end 1000 \
    --rotation_degrees -3.8
```

The supervised baseline uses its stored training-target scale rather than the splitting-based SEP factor.

### Total-variation baselines

Both TV scripts select the regularization parameter independently on validation data. The 2DeteCT script additionally fits a separate factor on the calibration subset for each candidate before validation. Test evaluation uses the frozen selected parameter (and, for 2DeteCT, its frozen factor).

The documented candidate grid includes the reported value `0.002` and the scripts use 500 nonnegative TV iterations. The grid must match the one used for the reported experiments.

From `lodopab/`:

```bash
python tv_min_lodopab_revision.py --angles 32 --noise_intensity 6000 \
    --gt_dir ../../gt_pt --tv_iterations 500 --selection_metric ssim \
    --tv_lambda 1e-5 1e-4 5e-4 1e-3 2e-3 5e-3 1e-2 2e-2 5e-2 1e-1 \
    --output_dir ./tv_validation --test_output_dir ./tv_test
```

From `2DeteCT/`:

```bash
python tv_min.py --angles 100 --mode mode1 --reference_mode mode2 \
    --tv_iterations 500 --selection_metric ssim \
    --tv_lambda 1e-5 1e-4 5e-4 1e-3 2e-3 5e-3 1e-2 2e-2 5e-2 1e-1 \
    --test_start 950 --test_end 1000 --output_dir ./tv_revision
```

### Inference-component ablation (Supplementary Table 4)

Use regular angular splitting, grid size 3, and the same held-out checkpoint for all five inference variants within each preprocessing configuration. Run after the checkpoint-specific calibration. For the revised protocol the ablation script must load the stored SEP factor from the checkpoint metadata, not a fixed `0.02` factor.

From `2DeteCT/`:

```bash
weights_root=../outputs_revision/weights_paper_2.0_s2i_mode1
for interp in False True; do
    flags=()
    if [[ "$interp" == True ]]; then flags+=(--fill_zeros); fi
    exp="S2I_gridsize_[3]_loss_one_grad_step_MSE_data_lr_0.0001_angles_100_random_mask_False_interpolate_${interp}_intensity_2.0"
    python inference_component_ablation.py \
        --method S2I --angles 100 --grid_size 3 \
        --mode mode1 --reference_mode mode2 \
        --weights_dir "$weights_root/$exp" --output_dir "./component_ablation_${interp}" \
        --checkpoint best_heldout_self_supervised_loss.pth \
        --inference_types p2p single_masked s2i dense_cycle ii \
        --test_start 950 --test_end 1000 --rotation_degrees -3.8 \
        --no_plots "${flags[@]}"
done
```

Use the rotated-reference results for comparison with the revised manuscript. The script also exports unrotated-reference diagnostics.

### Angular refinement ablation (Supplementary Fig. 12)

From `2DeteCT/`:

```bash
python inference_r_ablation.py \
    --weights-root ../outputs_revision/weights_paper_2.0_s2i_mode1 \
    --angles 100 --grid_size 3 \
    --r_values 100 200 400 800 1200 1500 1800 2400 \
    --checkpoint best_heldout_self_supervised_loss.pth \
    --test_start 950 --test_end 1000 --output_dir ./refinement_ablation
```

Despite its name, `--r_values` takes the dense angular counts M, corresponding to r = 1, 2, 4, 8, 12, 15, 18 and 24. Within each preprocessing configuration the checkpoint and calibration factor remain fixed.

### Reproducibility scope

This repository includes the splitting pipelines, 2DeteCT supervised baseline, TV baselines and the two inference ablations. The original LoDoPaB-CT supervised training script is not included in this snapshot. The E2I adaptation, computational benchmark and irregular-mask ensemble ablation scripts are also not included in this snapshot; the original E2I implementation is available at https://github.com/D1rk123/equivariance2inverse. The repository should not be taken as an independently verified reproduction of every numerical result in the manuscript. Exact training configurations, data and checkpoints are needed for numerical reproduction.

## Quick checks

From the respective dataset directory, verify the CLI and imports before launching long GPU runs:

```bash
python -m py_compile *.py
python run.py --help
python run_doublesplit.py --help
python inference.py --help
```

For 2DeteCT, also run `bash -n run_commands` and the calibration dry run above. Syntax checks and `--help` are not substitutes for a full reconstruction test. A one-slice 2DeteCT inference test can use `--test_start 950 --test_end 951` with an existing calibrated checkpoint and a new output directory.

## Paper and citation

**Design Choices in Splitting-Based Self-Supervised Sparse-View CT Reconstruction**  
Nadja Gruber, Lukas Neumann, Ander Biguri, Gyeongha Hwang, Markus Haltmeier, and Johannes Schwab.

- arXiv: https://arxiv.org/abs/2607.10898
- DOI: https://doi.org/10.48550/arXiv.2607.10898

```bibtex
@article{gruber2026design,
  title   = {Design Choices in Splitting-Based Self-Supervised Sparse-View CT Reconstruction},
  author  = {Gruber, Nadja and Neumann, Lukas and Biguri, Ander and Hwang, Gyeongha and Haltmeier, Markus and Schwab, Johannes},
  journal = {arXiv preprint arXiv:2607.10898},
  year    = {2026},
  doi     = {10.48550/arXiv.2607.10898}
}
```
