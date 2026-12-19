# Third-party software and notices

[Project overview](../README.md) · [Model guide](../code/README.md)

## Graph convolution

The gated crystal graph convolution follows [Xie and Grossman](https://doi.org/10.1103/PhysRevLett.120.145301). An earlier implementation of this layer drew on [CGConv in DeepH-pack](https://github.com/mzjb/DeepH-pack/blob/141faaaba1d5e17248283ef939bcd2ead2d8e677/deeph/model.py#L75-L172) ([Li et al.](https://doi.org/10.1038/s43588-022-00265-6)). That layer credits PyTorch Geometric. The current [CGCNN-H implementation](../code/hamiltonian/wannier_model/v3_backbone.py) uses PyTorch Geometric's `MessagePassing` interface and runs without DeepH-pack.

The [CGConv MIT notice](CGConv-MIT.txt) and [DeepH-pack license](DeepH-pack-LICENSE.txt) are provided here for attribution.

## Interatomic potentials

The force-field wrapper uses the published [MACE](https://github.com/ACEsuit/mace) distribution. The MACE–LES forward method adapts MACE for this study. The [MIT notice](../code/force_field/MACE_LICENSE.md) credits the MACE contributors.

The [LES modules](../code/force_field/les/) are adapted from [Latent Ewald Summation](https://github.com/ChengUCB/les) by Bingqing Cheng and contributors, distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). These modules include the multipolar periodic interaction used by the MACE–LES weights.

## Electronic reference calculations

[Quantum ESPRESSO](https://www.quantum-espresso.org/) and [Wannier90](https://wannier.org/) generated the electronic references. The [Zenodo dataset](https://doi.org/10.5281/zenodo.25428102) includes the original test inputs and the pseudopotential identifiers.
