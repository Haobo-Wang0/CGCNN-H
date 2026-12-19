"""Aggregate all 35 configurations into Tables S10 and S11."""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/benchmark"
MODES = ("SR_ind", "SR_LR", "SR_off")
FIELDS = ("hopping", "onsite", "gap", "bands")


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def gap(energy):
    return energy[:, 10].min() - energy[:, 9].max()


def table(means, number):
    result = []
    left, labels = (("SR_ind", ("SR", "SR+LR")) if number == 10
                    else ("SR_off", ("LR off", "LR on")))
    for record in means:
        row = {k: record[k] for k in ("system", "atoms", "frames")}
        for field in FIELDS:
            if number == 11 and field == "hopping":
                row["hopping_shared_meV"] = format(record["hopping_SR_LR_meV"], ".2f")
            else:
                for mode, name in zip((left, "SR_LR"), labels):
                    row[f"{field}_{name}_meV"] = format(record[f"{field}_{mode}_meV"], ".2f")
        result.append(row)
    return result


def add_errors(frame, reference, predicted):
    k = reference["kpoints_fractional"]
    dft = reference["reference_eV"]
    assert dft.shape == (int(frame["path_kpoints"]), 20) == (len(k), 20)
    np.testing.assert_allclose(k[[0, 25, 50, -1]], [[0, 0, 0], [.5, 0, 0], [0, 0, 0], [.5, .5, .5]],
                               atol=1e-9, rtol=0)
    for key in ("kpoints_fractional", "occupied_bands"):
        np.testing.assert_array_equal(reference[key], predicted[key])
    for mode in MODES:
        values = predicted[mode + "_eV"]
        assert values.shape == dft.shape and np.isfinite(values).all()
        np.testing.assert_allclose(values, reference[mode + "_eV"], atol=5e-5, rtol=0)
        frame[f"gap_{mode}_meV"] = float(abs(gap(values) - gap(dft)) * 1000)
        frame[f"bands_{mode}_meV"] = float(np.mean(np.abs(values - dft)) * 1000)


def evaluate(dest, matrices=None, spectra=None):
    dest.mkdir(parents=True, exist_ok=True)
    frames = read(INPUT / "frames.csv")
    metadata = read(INPUT / "structures.csv")
    new = read(matrices) if matrices else None
    if new is not None:
        assert len(new) == len(frames)
    assert len(frames) == len({r["geometry_sha256"] for r in frames}) == 35
    for index, (frame, info) in enumerate(zip(frames, metadata, strict=True)):
        assert frame["index"] == info["index"] == str(index)
        assert (frame["system"], frame["time_ps"]) == (info["supercell"], info["time_ps"])
        if new is not None:
            record = new[index]
            assert record["index"] == str(index) and record["sample_id"] == info["sample_id"]
            for metric in ("onsite", "hopping"):
                for mode in MODES:
                    key = f"{metric}_{mode}_meV"
                    assert abs(float(record[key]) - float(frame[key])) < 0.001
                    frame[key] = record[key]
        assert float(frame["hopping_SR_off_meV"]) == float(frame["hopping_SR_LR_meV"])
        with np.load(INPUT / f"spectra/{index}.npz", allow_pickle=False) as ref:
            if spectra:
                with np.load(spectra / f"{index}.npz", allow_pickle=False) as pred:
                    add_errors(frame, ref, pred)
            else:
                add_errors(frame, ref, ref)

    means = []
    for target in read(INPUT / "reference.csv"):
        group = [f for f in frames if f["system"] == target["system"]]
        assert len(group) == int(target["frames"]) and all(f["atoms"] == target["atoms"] for f in group)
        row = {k: target[k] for k in ("system", "atoms", "frames")}
        for field in FIELDS:
            for mode in MODES:
                key = f"{field}_{mode}_meV"
                value = np.mean([float(f[key]) for f in group])
                direct = matrices if field in ("hopping", "onsite") else spectra
                np.testing.assert_allclose(value, float(target[key]), atol=0.001 if direct else 1e-8, rtol=0)
                row[key] = float(value)
        means.append(row)
    assert len(means) == len({f["system"] for f in frames}) == 9
    write(dest / "per_frame.csv", frames)
    write(dest / "means.csv", means)
    differences = []
    count = 0
    for number in (10, 11):
        filename = f"Table_S{number}.csv"
        generated = table(means, number)
        write(dest / filename, generated)
        for row, published in zip(generated, read(ROOT / "docs" / filename), strict=True):
            assert row.keys() == published.keys()
            for key, value in row.items():
                if key.endswith("_meV"):
                    count += 1
                    if value != published[key]:
                        differences.append(f"S{number} {row['system']} {key} {value} vs {published[key]}")
                else:
                    assert value == published[key]
    assert count == 135
    if differences:
        raise ValueError("Differences at the reported precision\n" + "\n".join(differences))
    print("Tables S10 and S11 match at the reported precision (135 values, 35 structures).")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matrices", type=Path, help="Matrix errors from matrix_test.py")
    parser.add_argument("--spectra", type=Path, help="Spectra from path_spectra.py")
    args = parser.parse_args()
    evaluate(args.output, args.matrices, args.spectra)
