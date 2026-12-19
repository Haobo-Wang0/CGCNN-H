# CGCNN-H

**Scalable Wannier Hamiltonian learning with long-range electrostatics for dynamically disordered materials**

Haobo Wang and Fan Zheng · ShanghaiTech University

This package evaluates four trained models for methylammonium lead iodide (MAPbI₃). The Hamiltonian benchmarks test transfer across supercell shapes and sizes. The interatomic potential benchmarks compare predictions with density functional theory (DFT) at three temperatures.

| Results | What is compared | Data |
| --- | --- | --- |
| [Table S10](docs/Table_S10.csv) | SR and SR+LR predictions against the same DFT–Wannier references | [35 configurations](data/benchmark/structures.csv) · [Source data](docs/Source_Data_S10_S11.xlsx) |
| [Table S11](docs/Table_S11.csv) | The SR+LR model with the explicit electrostatic term switched off and on at fixed weights | [35 configurations](data/benchmark/structures.csv) · [Source data](docs/Source_Data_S10_S11.xlsx) |
| [Fig. S6](docs/FigS6_12S2S2_20p0ps.pdf) and [Fig. S7](docs/FigS7_6x6x6_16p0ps.pdf) | Scalar-relativistic DFT–Wannier, SR and SR+LR bands for 12 × √2 × √2 and 6 × 6 × 6 supercells | [Band errors](docs/Band_comparison.csv) · [Figures and paths](docs/README.md) |
| [Fig. 3](docs/Fig3.pdf) and [Table S6](docs/Table_S6.csv) | MACE and MACE–LES energies, forces and stresses relative to DFT | [40 configurations](data/force_field/force_test.npz) · [Results](docs/README.md#interatomic-potentials) |

Both Hamiltonian comparisons retain the volume-dependent onsite shift. The [model guide](code/README.md#hamiltonian-models) lists the weights and the electrostatic setting for each calculation.

## Run the examples

Download and extract the [v1.0.0 archive](https://github.com/Haobo-Wang0/CGCNN-H/releases/download/v1.0.0/CGCNN-H-v1.0.0.zip) or clone the [versioned source](https://github.com/Haobo-Wang0/CGCNN-H/tree/v1.0.0). Run these commands from the repository root on Linux x86-64 with Python 3.11. The examples run on CPU. All inputs for the selected comparisons are included.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu"
python -m pip install -r requirements.txt
python -m pip check
python verify_inputs.py
bash code/run --quick
```

Open `results/quick-all/README.md` to inspect the results calculated from archived predictions. To repeat inference from the final weights, run any of the following commands.

```bash
bash code/run --full --only forces
bash code/run --full --only bands --workers 2
bash code/run --full --only tables --workers 2
```

The last command performs the most work. It rebuilds three spectra per structure and retains the full return segment of every path. For all three calculations in one run, use `bash code/run --full`. See [runtime, outputs and numerical checks](code/README.md) for details.

## Code availability

CGCNN-H v1.0.0 contains inference and analysis code for Fig. 3, Figs. S6 and S7 and Tables S6, S10 and S11. It covers the four final models. Training, production dynamics, spin–orbit coupling and optical response are outside this edition.

## Data availability

The [Zenodo dataset](https://doi.org/10.5281/zenodo.25428102) contains the original test references and trained models. This package includes [the four corresponding weights](data/weights/), [one shared inference example](data/inference.example.json), the test structures and the reference data needed here. The [input guide](data/README.md) describes how to check the compact matrix references against the original Wannier90 files.

[Checksums](inputs.csv) · [Software credits and licences](third_party/README.md) · [Citation](CITATION.cff)
