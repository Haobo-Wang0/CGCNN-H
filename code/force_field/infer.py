"""Evaluate the paired MACE and MACE–LES models on the Fig. 3 test set."""
import argparse
import hashlib
import json
from pathlib import Path
from types import MethodType

import numpy as np

from statistics_force import DATA, force_statistics, plot_forces, write_force_table

MODELS = {
    "mace": ("mace.model", "6b91a2830d308c1a3d0402a2b170de2f85e20cfe91e9ac147c90e0f9034499a3"),
    "les": ("mace_les.model", "6466feee270a180044ebe799ab35bf2987c4fc6175f56262ffe3806fc6f1f0db"),
}


def predict(count, arrays):
    import torch
    from ase import Atoms
    from mace.calculators import MACECalculator
    from les_forward import forward

    torch.set_num_threads(1)
    offsets = arrays["offsets"][:count + 1]
    predicted = {"case_ids": arrays["case_ids"][:count], "offsets": offsets}
    comparison = {}
    for mode, (filename, sha) in MODELS.items():
        print(f"Evaluating {filename} on {count} test structure(s)", flush=True)
        path = DATA.parent / "weights" / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Published checkpoint fingerprint differs for {filename}")
        model = torch.load(path, weights_only=False, map_location="cpu").eval()
        if mode == "les":
            # Use the multipolar forward method with the original serialized modules.
            model.forward = MethodType(forward, model)
        calc = MACECalculator(models=model, device="cpu", default_dtype="float32")
        energies, forces, stresses = [], [], []
        for i in range(count):
            atoms_in_frame = slice(offsets[i], offsets[i + 1])
            atoms = Atoms(numbers=arrays["numbers"][atoms_in_frame],
                          positions=arrays["positions"][atoms_in_frame],
                          cell=arrays["cell"][i], pbc=True, calculator=calc)
            energies.append(atoms.get_potential_energy())
            forces.append(atoms.get_forces())
            stresses.append(atoms.get_stress())
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{count}", flush=True)

        energy = predicted["E_" + mode] = np.asarray(energies, dtype=float)
        force = predicted["F_" + mode] = np.concatenate(forces)
        stress = predicted["S_" + mode] = np.stack(stresses)
        maximum = np.array([
            np.max(np.abs(energy - arrays["E_" + mode][:count]) / np.diff(offsets)),
            np.max(np.abs(force - arrays["F_" + mode][:offsets[-1]])),
            np.max(np.abs(stress - arrays["S_" + mode][:count])),
        ])
        tolerance = np.array([2e-6, 5e-5, 2e-6])
        if not np.isfinite(maximum).all() or np.any(maximum > tolerance):
            raise ValueError(f"{mode} differences {maximum} exceed {tolerance} or are nonfinite")
        comparison[mode] = {"frames": count, "max_energy_eV_atom": float(maximum[0]),
                            "max_force_eV_A": float(maximum[1]), "max_stress_eV_A3": float(maximum[2])}
    return predicted, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--all-frames", action="store_true", help="Run both models on all 40 test structures.")
    choices.add_argument("--archived", action="store_true", help="Analyse all 40 archived predictions without MACE.")
    parser.add_argument("--output", type=Path, help="Directory for this calculation.")
    args = parser.parse_args()
    default = "force_archived" if args.archived else "force_inference" if args.all_frames else "force_sample"
    output = args.output or Path("outputs") / default
    output.mkdir(parents=True, exist_ok=True)

    predicted = None
    if not args.archived:
        with np.load(DATA / "force_test.npz", allow_pickle=False) as data:
            arrays = dict(data)
        count = len(arrays["case_ids"]) if args.all_frames else 1
        predicted, comparison = predict(count, arrays)
        np.savez_compressed(output / "predictions.npz", **predicted)
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        print(json.dumps(comparison))

    if args.archived or args.all_frames:
        source = "archived" if args.archived else "inference"
        stats = force_statistics(predicted)
        write_force_table(stats, output, source)
        plot_forces(stats, output)
        print(f"Wrote Fig3.pdf, Fig3.png and Table_S6.csv from {source} predictions in {output}")


if __name__ == "__main__":
    main()
