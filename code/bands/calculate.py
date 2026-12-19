"""Reconstruct and check the two manuscript spectra from the predicted H(R)."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

GROUPS = {288: "FigS6", 2592: "FigS7"}
LABELS = {"wannier90": "DFT–Wannier", "SR": "SR", "SR_LR": "SR+LR"}


def draw(root, archive, energies, output):
    """Use the original figure renderer and preserve each system's DFT energy zero."""
    spec = importlib.util.spec_from_file_location("render_bands", root / "plot.py")
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    data = dict(archive)
    for tag, values in energies.items():
        data[tag + "_eV"] = values
    with mpl.rc_context(fname=root / "bands.mplstyle"):
        fig, _, title = renderer.build_figure(data)
        fig.savefig(output / "bands.pdf", metadata={"Title": title, "CreationDate": None})
        fig.savefig(output / "bands.png", dpi=200)
        renderer.plt.close(fig)


def four_cuts(src, out, ref):
    from four_cuts import eigenvalues, sparse_blocks, wannier_blocks

    k = ref["kpoints_fractional"]
    ends = np.array([[.5, 0, 0], [0, .5, 0], [0, 0, .5], [.5, .5, .5]])
    np.testing.assert_allclose(k, np.linspace(0, 1, 121)[None, :, None] * ends[:, None, :],
                               rtol=0, atol=1e-14)
    curves = {}
    for tag, file in (("wannier90", None), ("SR", "sr.npz"), ("SR_LR", "sr_lr.npz")):
        blocks = wannier_blocks(src / "hamiltonians") if file is None else sparse_blocks(out / file)
        curves[tag] = eigenvalues(*blocks, k)
    return curves, 481


def xgr(out, ref, workers):
    from cubic import diagonalize, reference, TICKS

    k, _, dft = reference()
    np.testing.assert_allclose(k, ref["kpoints_fractional"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(dft, ref["wannier90_eV"])
    np.testing.assert_array_equal(ref["tick_indices"], TICKS)
    indices = np.arange(len(k))
    curves = {"wannier90": dft}
    for tag, file in (("SR", "sr.npz"), ("SR_LR", "sr_lr.npz")):
        solved = diagonalize(out / file, min(workers, len(indices)), indices)
        curves[tag] = solved
    return curves, len(indices)


def calculate(root, dest, atoms, workers, archived):
    group = GROUPS[atoms]
    src = root / "data/bands" / group
    out = dest / f"H_{atoms}"
    fig, time, n, n_k, n_bands = (("Fig. S6", 20.0, 240, 481, 312) if atoms == 288
                                   else ("Fig. S7", 16.0, 2160, 69, 2808))
    out.mkdir(exist_ok=True, parents=True)
    if not archived:
        assert json.loads((out / "comparison.json").read_text())["atoms"] == atoms
    with np.load(src / "data/source_data.npz", allow_pickle=False) as ref:
        assert int(ref["occupied_bands"]) == n
        assert str(ref["SR_weights"]) == "scalar_SR.pt" and str(ref["SR_LR_weights"]) == "scalar_SR_LR.pt"
        k = ref["kpoints_fractional"]
        _, first = np.unique(k.reshape(-1, 3), axis=0, return_index=True)
        assert len(first) == n_k
        if archived:
            curves = {key: ref[key + "_eV"] for key in LABELS}
            checked = 0
        elif atoms == 288:
            curves, checked = four_cuts(src, out, ref)
        else:
            curves, checked = xgr(out, ref, workers)
        metrics = {}
        # The four cuts meet at Gamma. Give each distinct wavevector unit weight.
        spectra = {key: x.reshape(-1, n_bands)[first] for key, x in curves.items()}
        dft = spectra["wannier90"]
        zero = float(dft[:, n - 1].max())
        np.testing.assert_allclose(zero, ref["reference_vbm_eV"], rtol=0, atol=1e-9)
        for tag, curve in curves.items():
            stored = ref[tag + "_eV"]
            assert curve.shape == (*k.shape[:-1], n_bands)
            diff = curve - stored
            assert np.isfinite(curve).all()
            np.testing.assert_allclose(diff, 0., rtol=0, atol=1e-9 if tag == "wannier90" else 5e-5)
            if archived:
                diff = None
            s = spectra[tag]
            gap = float(s[:, n].min() - s[:, n - 1].max())
            metrics[tag] = dict(path_gap_eV=gap, signed_gap_error_meV=(gap - (dft[:, n].min() - zero)) * 1e3,
                                max_delta_vs_archive_eV=None if archived else float(np.abs(diff).max()))
            delta = (s - dft)[:, n-10:n+10]
            metrics[tag]["mae_10v10c_meV"] = float(np.abs(delta).mean() * 1e3)
            metrics[tag]["max_abs_10v10c_meV"] = float(np.abs(delta).max() * 1e3)
        source = "predicted H(R)" if checked == n_k else "archived spectra"
        np.savez_compressed(out / "eigenvalues_eV.npz", **curves, kpoints_fractional=k, occupied_bands=n,
                            model_spectra_source=source, reference_vbm_eV=zero)
        draw(root / "code/bands" / group, ref, curves, out)
        report = dict(figure=fig, atoms=atoms, time_ps=time, occupied_bands=n, unique_k_points=n_k,
                      ml_k_points_recalculated=checked, model_spectra_source=source, metrics=metrics)
        (out / "bands.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return [dict(figure=fig, atoms=atoms, time_ps=time, k_points=n_k, method=LABELS[tag],
                     path_gap_eV=f"{v['path_gap_eV']:.6f}", signed_gap_error_meV=f"{v['signed_gap_error_meV']:.2f}",
                     mae_10v10c_meV=f"{v['mae_10v10c_meV']:.2f}")
                for tag, v in metrics.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("output", type=Path)
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = []
    for size in GROUPS:
        rows += calculate(root, args.output, size, args.workers, args.archived)
    with (root / "docs/Band_comparison.csv").open(encoding="utf-8", newline="") as stream:
        for actual, expected in zip(rows, csv.DictReader(stream), strict=True):
            for key in ("figure", "atoms", "time_ps", "k_points", "method"):
                assert str(actual[key]) == expected[key]
            for key, limit in (("path_gap_eV", 5e-5), ("signed_gap_error_meV", .05), ("mae_10v10c_meV", .05)):
                np.testing.assert_allclose(float(actual[key]), float(expected[key]), atol=limit, rtol=0)
    with (args.output / "Band_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
