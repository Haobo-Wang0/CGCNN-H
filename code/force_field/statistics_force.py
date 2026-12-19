"""Compute Fig. 3 and Table S6 from the common 40-structure DFT test set."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data/force_field"


def rows(name):
    with (DATA/name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def force_statistics(predictions=None):
    """Use common DFT labels and identical RMSE definitions for both sources."""
    results = []
    with np.load(DATA/"force_test.npz", allow_pickle=False) as data:
        if predictions is not None:
            for key in ("case_ids", "offsets"):
                np.testing.assert_array_equal(predictions[key], data[key])
        pred = data if predictions is None else predictions
        groups = np.array(["/".join(k.split("__")[:2]) for k in data["case_ids"]])
        offsets = data["offsets"]
        counts = np.diff(offsets)
        metadata = rows("force_reference_metrics.csv")
        if len(groups) != 40 or len(np.unique(data["case_ids"])) != 40:
            raise ValueError("Expected 40 distinct force-field test structures")
        if len(metadata) != 10 or {row["source_group"] for row in metadata} != set(groups):
            raise ValueError("Mismatch between test structures and reference groups")
        for row in metadata:
            frames = groups == row["source_group"]
            if frames.sum() != 4 or not np.all(counts[frames] == int(row["atoms_per_cell"])):
                raise ValueError(f"Check test frames for {row['source_group']}")
            atoms = np.repeat(frames, counts)
            record = {"group": row["source_group"]}
            for label, model in (("MACE", "mace"), ("MACE-LES", "les")):
                errors = [
                    rms((pred["E_"+model][frames] - data["E_ref"][frames]) / counts[frames]) * 1000,
                    rms(pred["F_"+model][atoms] - data["F_ref"][atoms]) * 1000,
                    rms(pred["S_"+model][frames] - data["S_ref"][frames]) * 160217.66208,
                ]
                if not np.isfinite(errors).all():
                    raise ValueError(f"Non-finite errors for {label} in {record['group']}")
                # New predictions have passed the per-component checks in infer.py.
                if predictions is None:
                    refs = [float(row[f"{label}_{q}_RMSE"]) for q in ("E_meV_atom", "F_meV_A", "S6_MPa")]
                    np.testing.assert_allclose(errors, refs, atol=2e-5, rtol=0)
                record[label] = dict(zip(("energy_meV_atom", "force_meV_A", "stress_MPa"), map(float, errors)))
            results.append(record)
    return results


def write_force_table(stats, output, source):
    """Use the units and group order of Supplementary Table S6."""
    with (output / "Table_S6.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        labels = ("MACE", "MACE-LES")
        units = ("E_meV_atom", "F_meV_A", "stress_GPa")
        writer.writerow(["temperature_K", "supercell", "atoms_per_cell",
                         *(f"{name}_{unit}_RMSE" for name in labels for unit in units), "source"])
        for row, record in zip(rows("force_reference_metrics.csv"), stats, strict=True):
            if row["source_group"] != record["group"]:
                raise ValueError("Unexpected force-field group order")
            numbers = []
            for name in labels:
                m = record[name]
                numbers.extend([m["energy_meV_atom"], m["force_meV_A"], m["stress_MPa"] / 1000])
            writer.writerow([row["temperature_K"], row["supercell"], row["atoms_per_cell"],
                             *numbers, source])


def plot_forces(stats, output):
    """Draw Fig. 3 from all Cartesian force errors in the 40 test structures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metadata = {r["source_group"]: r for r in rows("force_reference_metrics.csv")}
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    fig.subplots_adjust(left=.101, right=.985, top=.98, bottom=.135)
    ticks, labels = [], []
    for k, temp in enumerate((150, 300, 450)):
        group = [r for r in stats if int(metadata[r["group"]]["temperature_K"]) == temp]
        x = np.arange(len(group)) + len(ticks) + .5
        ticks.extend(x)
        for r in group:
            info = metadata[r["group"]]
            labels.append(f"{info['supercell']}\n{info['atoms_per_cell']}")
        ax.text(x.mean(), 22.6, f"{temp} K", ha="center", va="center",
                weight="bold", fontsize=10)
        if k:
            ax.axvline(x[0] - .5, color=".75", lw=.65)
        for model, color, style, marker, offset in [
                ("MACE", "#D55E00", "-", "o", 10),
                ("MACE-LES", "#0072B2", "--", "s", -12)]:
            y = [r[model]["force_meV_A"] for r in group]
            ax.plot(x, y, color=color, ls=style, marker=marker, ms=3.4, lw=1,
                    mfc=color if model == "MACE" else "white", mew=.85,
                    label=model if k == 0 else None)
            for j, (pos, value) in enumerate(zip(x, y)):
                dx = (-5 if j == 0 else 5 if j == len(y)-1 else 0)
                ax.annotate(f"{value:.2f}", (pos, value), xytext=(dx, offset),
                            textcoords="offset points", ha="center", fontsize=8)
    ax.set(xlim=(0, len(ticks)), ylim=(0, 24), yticks=np.arange(0, 21, 5))
    ax.set_xticks(ticks, labels, fontsize=7.4, linespacing=1.5)
    ax.tick_params(axis="x", length=0, pad=5.5)
    ax.tick_params(axis="y", direction="in", right=True, labelsize=8.5)
    ax.set_ylabel(r"Force RMSE (meV $\mathrm{\AA}^{-1}$)", fontsize=9.5)
    ax.text(0, -.024, "Supercell\nAtoms", ha="right", va="top", linespacing=1.5,
            transform=ax.transAxes, fontsize=7.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0, .91), fontsize=8, frameon=False)
    fig.savefig(output / "Fig3.pdf", metadata={"CreationDate": None})
    fig.savefig(output / "Fig3.png", dpi=180)
    plt.close(fig)
