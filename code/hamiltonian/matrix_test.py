"""Verify the three predictions on the common intersite and onsite support of Tables S10 and S11."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from infer import ROOT, Poscar, load_hamiltonians, predict_all
from wannier_reference import check_spectra, read_hr, require

DATA = ROOT / "data"
BENCH = DATA / "benchmark"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def support(arrays, symbols):
    """Sort by translation, then orbital pair, independent of neighbor ordering."""
    host = np.repeat(np.arange(len(symbols)), np.where(symbols == "Pb", 4, np.where(symbols == "I", 3, 0)))
    i, j, t = (arrays[k] for k in ("row", "col", "translations"))
    local = (host[i] == host[j]) & (t == 0).all(axis=1)
    slots = np.flatnonzero((~local) | (i == j))
    keys = np.column_stack((t[slots], i[slots], j[slots])).astype("<i4")
    sort = np.lexsort(keys.T[::-1])
    keys = keys[sort]
    require(not np.any((keys[1:] == keys[:-1]).all(axis=1)), "Duplicate matrix entry")
    slots = slots[sort]
    return slots, local[slots], hashlib.sha256(keys.tobytes()).hexdigest()


def save_reference(path, digest, values):
    """Encode the deposited decimals, including tiny imaginary parts, without loss."""
    components = {}
    for label, part in (("real", values.real), ("imag", values.imag)):
        scaled = np.rint(part * 2_000_000).astype("<i4")
        np.testing.assert_array_equal(scaled / 2_000_000, part)
        components[label] = scaled
    np.savez_compressed(path, support_sha256=digest, units_per_eV=2_000_000, **components)


def unpack_reference(path, digest):
    with np.load(path, allow_pickle=False) as saved:
        require(str(saved["support_sha256"]) == digest, "Matrix index mismatch")
        require(int(saved["units_per_eV"]) == 2_000_000, "Unexpected reference units")
        values = np.empty(len(saved["real"]), dtype=np.complex128)
        values.real = saved["real"] / 2_000_000
        values.imag = saved["imag"] / 2_000_000
    return values


def reference(args, row, structure_path, arrays, selected, digest):
    idx = int(row["index"])
    name = f"{idx}.npz"
    if args.wannier:
        folder = args.wannier / row["sample_id"]
        require((folder / "POSCAR").read_bytes() == structure_path.read_bytes(), "Wrong structure")
        n = int(row["num_wann"])
        check_spectra(BENCH / "spectra" / name, row, folder, n)
        i, j, t = (arrays[k][selected] for k in ("row", "col", "translations"))
        values = read_hr(folder, n, i, j, t)
        if args.export:
            save_reference(args.export / name, digest, values)
    reference_dir = args.export or BENCH / "matrices"
    packed = unpack_reference(reference_dir / name, digest)
    if args.wannier:
        np.testing.assert_array_equal(values, packed)
    values = packed
    require(values.shape == selected.shape and np.isfinite(values).all(), "Invalid reference matrix")
    return values


def evaluate(args, row, frame, models):
    idx = int(row["index"])
    require((row["supercell"], row["natoms"], row["time_ps"], row["index"], row["path_kpoints"]) ==
            (frame["system"], frame["atoms"], frame["time_ps"], frame["index"], frame["path_kpoints"]),
            "Structure metadata mismatch")
    structure_path = BENCH / f"structures/{idx}.vasp"
    structure = Poscar.from_file(structure_path, check_for_potcar=False).structure
    symbols = np.array([s.specie.symbol for s in structure])
    require(len(symbols) == int(row["natoms"]), "Atom count")
    result = {"index": idx, "sample_id": row["sample_id"]}
    for mode, arrays in predict_all(models, structure):
        slots, on, digest = support(arrays, symbols)
        if mode == "SR_ind":
            require(on.sum() == int(frame["n_diag"]) == int(row["num_wann"]), "Diagonal support")
            require((~on).sum() == int(frame["n_hopping"]), "Intersite support")
            expected = digest
            ref = reference(args, row, structure_path, arrays, slots, digest)
        require(expected == digest, "Inconsistent graph support")
        errors = np.abs(arrays["values"][slots] - ref) * 1000
        for category, mask in (("onsite", on), ("hopping", ~on)):
            key = f"{category}_{mode}_meV"
            result[key] = float(errors[mask].mean())
            delta = result[key] - float(frame[key])
            result[key + "_delta"] = delta
            require(abs(delta) < 0.001, f"Structure {idx} {key} differs by {delta} meV")
        if args.save_hr:
            np.savez_compressed(args.save_hr / f"{idx}_{mode}.npz",
                                **{k: v for k, v in arrays.items() if k != "position_A"})
        del arrays
    require(result["hopping_SR_LR_meV"] == result["hopping_SR_off_meV"], "Hopping changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", help="Zero-based indices, default all 35")
    parser.add_argument("--wannier", type=Path, help="The extracted test/ directory from Zenodo")
    parser.add_argument("--export", type=Path, help="Rebuild the compact references from --wannier")
    parser.add_argument("--save-hr", type=Path, help="Store the predicted matrices for path diagonalization")
    args = parser.parse_args()
    if args.export and not args.wannier:
        parser.error("--export requires --wannier")
    for folder in [args.export, args.save_hr]:
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
    selected = args.frames or list(range(35))
    if not set(selected) <= set(range(35)) or len(selected) != len(set(selected)):
        parser.error("Choose distinct structure indices from 0 through 34")
    metadata, frames = rows(BENCH / "structures.csv"), rows(BENCH / "frames.csv")
    require(len(metadata) == len(frames) == 35, "Incomplete structure list")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = load_hamiltonians(DATA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        for count, idx in enumerate(selected, 1):
            require(int(metadata[idx]["index"]) == idx, "Unexpected order")
            result = evaluate(args, metadata[idx], frames[idx], models)
            if count == 1:
                writer = csv.DictWriter(stream, fieldnames=result)
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            delta = max(abs(v) for k, v in result.items() if k.endswith("_delta"))
            print(f"{count}/{len(selected)} {result['sample_id']}  max |MAE deviation| = {delta:.6g} meV", flush=True)


if __name__ == "__main__":
    main()
