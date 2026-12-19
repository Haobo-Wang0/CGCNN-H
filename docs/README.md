# Results for MAPbI₃

[Software and data](../README.md) · [Run the comparisons](../code/README.md) · [Source data workbook](Source_Data_S10_S11.xlsx)

## Hamiltonian transfer

[Table S10](Table_S10.csv) compares the SR and SR+LR models against the same DFT–Wannier references. SR+LR gives lower mean absolute errors for all four reported quantities in each of the nine supercell geometries.

[Table S11](Table_S11.csv) evaluates the explicit electrostatic term at fixed SR+LR weights. Turning on this term reduces the onsite and gap errors in all nine geometries and the near-gap band error in eight. In the 2 × 2 × 2 cell the band error is 9.27 meV with LR off and 10.61 meV with LR on. The hopping elements and the volume-dependent onsite shift remain unchanged.

The two tables use the same 35 configurations at 300 K. Each supercell mean gives equal weight to every configuration. Hopping includes matrix elements between distinct atomic sites separated by less than 13 Å, including periodic images. Onsite refers to diagonal entries. Band gaps are the minimum conduction energy minus the maximum valence energy on the stored Γ–X–Γ–R path. Band errors average the absolute errors of the ten highest valence and ten lowest conduction bands over all points on that path. Both quantities retain the original energy reference. The [calculation](../code/benchmark.py) keeps the return segment in the statistics, including for the 6 × 6 × 6 cells.

## Band structures

The figures show individual snapshots. The distributed plots and CSV use the archived predictions. Small floating-point differences in CPU inference can affect the last digit of a gap expressed to six decimal places. Blue curves show the model predictions and red circles show DFT–Wannier energies. All curves for a given structure use the same DFT valence-band maximum as the display zero. Errors are evaluated before applying the common display shift.

| Figure | Snapshot | DFT gap (eV) | SR gap (eV) | SR+LR gap (eV) | SR band MAE (meV) | SR+LR band MAE (meV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S6 | 20.0 ps | 1.135670 | 1.310627 | 1.145936 | 41.25 | 11.66 |
| S7 | 16.0 ps | 1.733613 | 1.695447 | 1.730212 | 16.68 | 4.69 |

[Path gaps and signed errors](Band_comparison.csv) · [Near-gap errors and extrema](FigS6_FigS7_10V10C.csv)

### Fig. S6 · 12 × √2 × √2

[![Four cuts through the 288-atom band structure for SR and SR+LR](FigS6_12S2S2_20p0ps.png)](FigS6_12S2S2_20p0ps.pdf)

The [288-atom snapshot](../data/benchmark/structures/19.vasp) has 312 Wannier orbitals and 240 occupied bands. Four 121-point cuts connect Γ to (½, 0, 0), (0, ½, 0), (0, 0, ½) and (½, ½, ½). Counting Γ once leaves 481 distinct points. The near-gap interval comprises bands 231–250, indexed from one.

### Fig. S7 · 6 × 6 × 6

[![Band structures along X–Gamma–R for the 2,592-atom cell](FigS7_6x6x6_16p0ps.png)](FigS7_6x6x6_16p0ps.pdf)

The [2,592-atom snapshot](../data/benchmark/structures/32.vasp) has 2,808 Wannier orbitals and 2,160 occupied bands. The [path reader](../code/bands/cubic.py) checks the overlapping segment of the 94-point DFT–Wannier path and uses 69 distinct points for X–Γ–R. The near-gap interval comprises bands 2,151–2,170. The Γ-only SCF mesh and the interpolated band path refer to different stages.

## Interatomic potentials

[![Force errors in the ten temperature and supercell groups](Fig3.png)](Fig3.pdf)

[Table S6](Table_S6.csv) gives unrounded RMSEs for the energy per atom, force components and six independent stress components in meV/atom, meV/Å and GPa, respectively. Each of the ten groups contains four test structures. The [source metadata](../data/force_field/force_reference_metrics.csv) record the stress errors in MPa. At 150 K in the 96-atom cubic cell the force RMSEs are 7.03 meV/Å for MACE and 2.42 meV/Å for MACE–LES.

### Numerical precision

The distributed CSV retains the precision of the archived predictions. Three MACE–LES stress RMSEs round differently from the values printed in the submitted supplement when rounded directly to four decimal places. This does not change the comparison.

| Temperature (K) | Supercell | Archived RMSE (GPa) | Direct rounding (GPa) | Submitted Table S6 (GPa) |
| ---: | --- | ---: | ---: | ---: |
| 150 | 4 × 2√2 × √2 | 0.00374514 | 0.0037 | 0.0038 |
| 450 | 4 × 2√2 × √2 | 0.00754806 | 0.0075 | 0.0076 |
| 450 | 8 × √2 × √2 | 0.00574583 | 0.0057 | 0.0058 |

Fresh predictions may differ slightly at floating-point precision. For example, the MACE energy RMSE for the 300 K 8 × √2 × √2 cell is 0.08543 meV/atom in the archive and approximately 0.08556 meV/atom in the CPU check. The calculation records its source in the final CSV column.
