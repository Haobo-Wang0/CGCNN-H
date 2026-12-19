# Inference and analysis

[Overview and installation](../README.md) · [Reference data](../data/README.md) · [Results](../docs/README.md)

## Hamiltonian models

The [CGCNN-H network](hamiltonian/wannier_model/model.py) uses six layers of gated graph convolution. All atoms contribute to the local atomic environments. The model predicts matrix blocks for the Pb and I Wannier orbitals. The message-passing and matrix-element cutoffs are 6 and 13 Å, respectively. Both models include a volume-dependent onsite shift and predict the position operator.

| Calculation | Model | Explicit site potential |
| --- | --- | --- |
| SR in Table S10 and Figs. S6 and S7 | [scalar_SR.pt](../data/weights/scalar_SR.pt) | Absent |
| SR+LR in Table S10 and Figs. S6 and S7, LR on in Table S11 | [scalar_SR_LR.pt](../data/weights/scalar_SR_LR.pt) | Enabled |
| LR off in Table S11 | Same SR+LR weights | Disabled at inference |

Table S10 evaluates two models on the same 35 configurations. Table S11 evaluates the SR+LR model twice on each configuration. Switching the explicit potential off or on changes only the diagonal onsite elements. The weights, volume contribution, hopping elements and position matrices remain fixed.

The [loader](hamiltonian/infer.py) constructs both networks from the [shared inference specification](../data/inference.example.json) and checks all weight names and shapes. SR loads its own parameters. With LR enabled, the [electrostatic module](hamiltonian/wannier_model/electrostatics.py) centers the latent charges within the periodic cell, evaluates the reciprocal-space potential and removes the Gaussian self term. Its contribution to the onsite energy is −Φᵢ.

### Predict a single structure

Run from the repository root in the activated environment.

```bash
python code/hamiltonian/infer.py --structure data/benchmark/structures/19.vasp --output results/single
```

The three files `sr.npz`, `sr_lr.npz` and `lr_off.npz` store zero-based orbital indices in `row` and `col`, integer cell translations in `translations`, Hamiltonian elements in eV in `values` and Cartesian position elements in Å in `position_A`. The orbital order follows host atoms in the structure, with (s, pz, px, py) for Pb and (pz, px, py) for I. These are real-space predictions before Hermitian symmetrization of the Bloch Hamiltonian.

## Interatomic potentials

The benchmark compares [MACE](../data/weights/mace.model) and [MACE–LES](../data/weights/mace_les.model) with DFT reference energies, forces and stresses for the same 40 configurations. The DFT wavefunction and charge-density cutoffs were 100 and 400 Ry, respectively. The [MACE–LES forward method](force_field/les_forward.py) includes electrostatics from the learned monopoles, dipoles and quadrupoles. The [evaluation script](force_field/infer.py) verifies the original serialized models against their published SHA-256 digests before loading them.

For a single-structure test of both force fields, run

```bash
python code/force_field/infer.py --output results/force-sample
```

For Fig. 3 and Table S6, run `bash code/run --full --only forces` to calculate all 40 predictions per model.

## Runtime and output

The [driver](run.py) accepts `--quick` for analysis from archived predictions or `--full` for model inference. Choose `--only forces`, `--only bands` or `--only tables` to limit either mode. Omit `--only` to run all three. Each invocation writes to a separate directory under `results/`. Use `--output PATH` to select another empty directory. The driver checks the numerical inputs at startup. A successful run ends with `PASS` and writes an output index and a machine-readable `summary.json`.

| Group | Full calculation | Main output files |
| --- | --- | --- |
| `forces` | Predict both force fields and calculate 60 RMSEs against DFT | `forces/Fig3.pdf`, `forces/Table_S6.csv`, `forces/comparison.json` |
| `bands` | Predict both Hamiltonians and diagonalize 481 distinct wavevectors in Fig. S6 and 69 in Fig. S7 for each model | `H_288/bands.pdf`, `H_2592/bands.pdf`, `Band_comparison.csv`, `bands.json` and eigenvalue arrays in each cell directory |
| `tables` | Predict and compare matrix elements, diagonalize the 20 near-gap bands for the three settings, then average within each of nine geometries | `tables/Table_S10.csv`, `tables/Table_S11.csv`, `tables/per_frame.csv`, `tables/means.csv`, `Source_Data_S10_S11.xlsx` |

Allow 2 GB of working disk space beyond the installation and a few GB of RAM for small worker counts. The full table calculation covers 7,814 distinct wavevectors summed over 35 structures for each of three settings. The gap and band errors use all 8,689 path entries after restoring the return segments. It can take hours with a small number of CPUs. Increase `--workers` only within the allocated CPU and memory limits. Each additional eigensolver process requires memory for a dense complex matrix and LAPACK workspace. The launcher limits each BLAS process to one thread. Keep Python assertions enabled.

### Numerical checks

- [Force-field inference](force_field/infer.py) checks the maximum absolute changes from the stored energies, force components and stress components against 2 × 10⁻⁶ eV/atom, 5 × 10⁻⁵ eV/Å and 2 × 10⁻⁶ eV/Å³.
- [Band reconstruction](bands/calculate.py) uses the Hermitian part of the Fourier transform. The checks allow 2 × 10⁻⁵ eV in predicted matrix elements and 5 × 10⁻⁵ eV in predicted eigenvalues relative to their archived counterparts.
- [Matrix tests](hamiltonian/matrix_test.py) verify the ordered orbital support and all six per-frame matrix errors within 0.001 meV. [Path diagonalization](hamiltonian/path_spectra.py) checks the three predicted spectra. The [table calculation](benchmark.py) verifies all 135 displayed values and retains the unrounded results.

These tolerances quantify numerical reproducibility. The errors relative to DFT are reported in the figures and tables.
