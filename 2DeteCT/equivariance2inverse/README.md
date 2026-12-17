# Equivariance2Inverse

## Attribution

This implementation is adapted from the original
Equivariance2Inverse (E2I) repository by Dirk Elias Schut,
Adriaan Graas, Robert van Liere, and Tristan van Leeuwen.

- Original repository:
  https://github.com/D1rk123/equivariance2inverse
- Paper:
  https://doi.org/10.1109/TCI.2026.3684416
- License: GNU General Public License v3.0 (GPL-3.0)

## Modifications

The original implementation has been adapted for the
experimental comparison in our manuscript
"Design Choices in Splitting-Based Self-Supervised
Sparse-View CT Reconstruction".

The modifications include:

- Adaptation to our sparse-view 2DeteCT benchmark protocol.
- Integration of linear interpolation as a preprocessing option.
- Extension to average inference (A-inf) and
  partition-invariant inference (P-inf).
- Self-supervised checkpoint selection.
- Separate intensity calibration and held-out test evaluation.

The original rotation-equivariance loss and angular
masking principle are retained.

## Citation

When using Equivariance2Inverse, please cite the original work:

```bibtex
@article{schut2026equivariance2inverse,
  title   = {Equivariance2Inverse: A Practical Self-Supervised CT
             Reconstruction Method Benchmarked on Real,
             Limited-Angle, and Blurred Data},
  author  = {Schut, Dirk Elias and Graas, Adriaan and
             van Liere, Robert and van Leeuwen, Tristan},
  journal = {IEEE Transactions on Computational Imaging},
  volume  = {12},
  pages   = {800--811},
  year    = {2026},
  doi     = {10.1109/TCI.2026.3684416}
}
```
