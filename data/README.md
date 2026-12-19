# Benchmark inputs

[Overview](../README.md) · [Inference guide](../code/README.md) · [Checksums](../inputs.csv) · [Zenodo dataset](https://doi.org/10.5281/zenodo.25428102)

The [four weight files](weights/) are byte-identical to their counterparts in the deposited `Model.zip`. The [example JSON](inference.example.json) specifies the shared Hamiltonian architecture. The serialized force fields carry their own architectures. The standard calculations require no additional download.

## Hamiltonian test set

- [Structure index](benchmark/structures.csv) maps the 35 deposited sample identifiers to the zero-based [POSCAR filenames](benchmark/structures/) and lists SCF meshes, cutoffs, occupancies and path lengths. All structures in these tables use scalar-relativistic DFT at 50/200 Ry.
- [Compact references](benchmark/matrices/) contain the DFT–Wannier onsite diagonal and intersite matrix elements on the evaluated support. The [reader](../code/hamiltonian/wannier_reference.py) divides by lattice degeneracies and Wigner–Seitz image multiplicities. The [comparison script](../code/hamiltonian/matrix_test.py) sorts the retained entries by translation and then by orbital indices. The support digest covers the resulting five signed, little-endian 32-bit integers per entry. Divide the real and imaginary arrays by `units_per_eV` to recover eV. Encoding checks exact recovery of both components.
- [Path spectra](benchmark/spectra/) contain the fractional wavevectors, DFT–Wannier near-gap bands and the three archived predictions. The keys `SR_ind`, `SR_LR` and `SR_off` identify the independent SR model, the SR+LR model and the latter with its explicit potential disabled. Eigenvalues are in eV.
- [Individual errors](benchmark/frames.csv) and [supercell means](benchmark/reference.csv) enable a quick check of the published tables. In full mode the code predicts the matrix elements, computes the errors against the compact references and solves for the near-gap bands at each distinct wavevector. It restores repeated points before computing the path averages.
- The two band examples include the [Fig. S6](bands/FigS6/) and [Fig. S7](bands/FigS7/) reference spectra and archived Hamiltonians. Fig. S6 also includes Wannier90 real-space matrices and Wigner–Seitz vectors. Fig. S7 uses the deposited Wannier90 band energies. Both examples use all eigenvalues for the plots.

## Optional check against original Wannier90 files

Download `test_hamiltonian.tar.zst` from [Zenodo](https://doi.org/10.5281/zenodo.25428102). Allow approximately 8.4 GB for extraction. With the environment active, set `ARCHIVE` and `WORK` to your archive path and a new working directory. The SHA-256 sum is recorded below. Run from the repository root on Linux.

```bash
ARCHIVE=/path/to/test_hamiltonian.tar.zst
WORK=/path/to/wannier-check
mkdir -p "$WORK"
echo "54f7c144ce3c12e361c47bd87f9bd34d74c1584a446e10e79a89b06c2280cea9  $ARCHIVE" | sha256sum -c -
zstd -dc "$ARCHIVE" | tar -xf - -C "$WORK"
python code/hamiltonian/matrix_test.py --wannier "$WORK/test" --output "$WORK/errors.csv"
```

The last command checks the structure bytes, reference band energies, wavevectors and projected matrix entries. Use `--frames 0` to inspect the first case. Add `--export "$WORK/new-matrices"` to build a separate set of compact files from the original HR and WS records. The original files have fixed-width records with LF line endings.

## Force-field test set

[force_test.npz](force_field/force_test.npz) contains 40 structures, DFT labels and archived predictions. The `case_ids` array identifies configurations and `offsets` delimits atomic rows. The suffixes `ref`, `mace` and `les` identify DFT, MACE and MACE–LES. Energies are in eV per cell. The DFT target subtracts −1727.60 eV per MAPbI₃ formula unit from the total energy. Forces are in eV/Å and stresses in eV/Å³ in the order xx, yy, zz, yz, xz, xy. [Group metadata](force_field/force_reference_metrics.csv) define the ten test conditions.
