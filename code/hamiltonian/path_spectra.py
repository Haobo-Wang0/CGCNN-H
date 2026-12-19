"""Diagonalize the three predicted Hamiltonians along each full tabulated k path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

INPUT = Path(__file__).resolve().parents[2] / "data/benchmark/spectra"
MODES = ("SR_ind", "SR_LR", "SR_off")


def solve(task):
    """Each Linux worker inherits one frame's read-only arrays from its parent."""
    mode, point = task
    hk = np.zeros((size, size), dtype=np.complex128, order="F")
    phases = np.exp(2j * np.pi * (translations @ points[point]))
    for phase, (i, j, section) in zip(phases, blocks, strict=True):
        hk[i, j] += phase * entries[mode][section]
    hk += hk.conj().T
    hk *= 0.5
    bands = eigvalsh(hk, subset_by_index=[occupied - 10, occupied + 9],
                     overwrite_a=True, driver="evr", check_finite=False)
    return mode, point, bands


def evaluate(index, directory, output, workers):
    global size, occupied, translations, points, blocks, entries
    with np.load(INPUT / f"{index}.npz", allow_pickle=False) as ref:
        k = ref["kpoints_fractional"]
        occupied = int(ref["occupied_bands"])
    points, inverse = np.unique(k, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    entries = {}
    for mode in MODES:
        with np.load(directory / f"{index}_{mode}.npz", allow_pickle=False) as saved:
            if mode == "SR_ind":
                size = int(saved["num_wann"])
                i, j, r = (saved[key] for key in ("row", "col", "translations"))
                # Several translations can share an orbital pair. Accumulate each block separately.
                translations, group = np.unique(r, axis=0, return_inverse=True)
                group = group.ravel()
                order = np.argsort(group, kind="stable")
                ends = np.r_[0, np.cumsum(np.bincount(group))]
                blocks = []
                for first, stop in zip(ends, ends[1:]):
                    select = order[first:stop]
                    pairs = i[select] * size + j[select]
                    if len(np.unique(pairs)) != len(select):
                        raise ValueError("Duplicate orbital pair within a translation")
                    blocks.append((i[select], j[select], slice(first, stop)))
            else:
                for field, reference in (("row", i), ("col", j), ("translations", r)):
                    np.testing.assert_array_equal(saved[field], reference)
            entries[mode] = saved["values"][order]
            if not np.isfinite(entries[mode]).all():
                raise ValueError("Invalid predicted matrix")
    spectra = {mode: np.full((len(points), 20), np.nan) for mode in MODES}
    tasks = [(mode, p) for p in range(len(points)) for mode in MODES]
    if workers == 1:
        for mode, p, values in map(solve, tasks):
            spectra[mode][p] = values
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=mp.get_context("fork")) as pool:
            for mode, p, values in pool.map(solve, tasks):
                spectra[mode][p] = values
    worst = 0.0
    result = {"kpoints_fractional": k, "occupied_bands": occupied}
    with np.load(INPUT / f"{index}.npz", allow_pickle=False) as ref:
        for mode in MODES:
            values = spectra[mode][inverse]
            key = mode + "_eV"
            np.testing.assert_allclose(values, ref[key], atol=5e-5, rtol=0, equal_nan=False)
            worst = max(worst, float(np.abs(values - ref[key]).max()))
            result[key] = values
    np.savez_compressed(output / f"{index}.npz", **result)
    print(f"Structure {index}: {len(k)} path points, {len(points)} unique, "
          f"maximum difference from stored spectra {worst:.3g} eV", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hr", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--frames", type=int, nargs="+", default=list(range(35)))
    args = p.parse_args()
    if args.workers < 1 or len(set(args.frames)) != len(args.frames) or not set(args.frames) <= set(range(35)):
        p.error("Use a positive worker count and distinct frame numbers between 0 and 34")
    args.output.mkdir(parents=True, exist_ok=True)
    for index in args.frames:
        evaluate(index, args.hr, args.output, args.workers)


if __name__ == "__main__":
    main()
