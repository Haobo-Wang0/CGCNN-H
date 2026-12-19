"""Fourier-interpolation inputs from Wannier90 with orbital-pair WS translations."""
import gzip

import numpy as np


def wannier_blocks(directory):
    """Expand Wannier90 record degeneracies and orbital-pair-dependent WS images."""
    prefix = "MAPbI3_" if (directory/"MAPbI3_hr.dat.gz").exists() else ""
    with gzip.open(directory / (prefix+"hr.dat.gz"), "rt") as stream:
        next(stream)
        norb, nr = int(next(stream)), int(next(stream))
        degeneracies = []
        while len(degeneracies) < nr:
            degeneracies.extend(map(int, next(stream).split()))
        raw = np.loadtxt(stream).reshape(nr, norb**2, 7)
    hr = {}
    for rows, degeneracy in zip(raw, degeneracies, strict=True):
        key = tuple(rows[0, :3].astype(int))
        i, j = rows[:, 3:5].astype(int).T - 1
        matrix = np.zeros((norb, norb), complex)
        matrix[i, j] = (rows[:, 5] + 1j * rows[:, 6]) / degeneracy
        hr[key] = matrix
    effective = {}
    with gzip.open(directory / (prefix+"wsvec.dat.gz"), "rt") as stream:
        if "use_ws_distance=.true." not in next(stream):
            raise ValueError("Expected orbital-pair Wigner–Seitz translations")
        for line in stream:
            rx, ry, rz, i, j = map(int, line.split())
            copies = int(next(stream))
            value = hr[(rx, ry, rz)][i-1, j-1] / copies
            for _ in range(copies):
                dx, dy, dz = map(int, next(stream).split())
                key = (rx+dx, ry+dy, rz+dz)
                if key not in effective:
                    effective[key] = np.zeros((norb, norb), complex)
                effective[key][i-1, j-1] += value
    return np.asarray(list(effective)), np.stack(list(effective.values()))


def sparse_blocks(path):
    with np.load(path, allow_pickle=False) as data:
        nr = int(data["num_wann"])
        shifts, inverse = np.unique(data["translations"], axis=0, return_inverse=True)
        blocks = np.zeros((len(shifts), nr, nr), complex)
        np.add.at(blocks, (inverse, data["row"], data["col"]), data["values"])
    return shifts, blocks


def eigenvalues(shifts, blocks, points):
    unique, inverse = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    bands = []
    for k in unique:
        phase = np.exp(2j * np.pi * (shifts @ k))
        hk = (phase @ blocks.reshape(len(shifts), -1)).reshape(blocks.shape[1:])
        bands.append(np.linalg.eigvalsh((hk + hk.conj().T) * 0.5))
    return np.asarray(bands)[inverse].reshape((*points.shape[:-1], blocks.shape[1]))
