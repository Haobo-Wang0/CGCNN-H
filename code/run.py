"""Rebuild selected MAPbI3 figures and tables from stored predictions or the final models."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, "-Bu", str(ROOT / script), *map(str, args)], check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Use the distributed predictions")
    mode.add_argument("--full", action="store_true", help="Recompute predictions with the final weights")
    p.add_argument("--only", choices=("all", "forces", "bands", "tables"), default="all")
    p.add_argument("--workers", type=int, default=2, help="CPU processes for diagonalization")
    p.add_argument("--output", type=Path, help="New or empty results directory")
    args = p.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        p.error("Enable assertions by removing Python optimization flags")
    if args.workers < 1:
        p.error("--workers must be positive")
    mode_name = "full" if args.full else "quick"
    out = (args.output or ROOT / "results" / f"{mode_name}-{args.only}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("Choose an empty output directory to keep different runs separate")
    run("verify_inputs.py")
    groups = ("forces", "bands", "tables") if args.only == "all" else (args.only,)
    summary = {"version": (ROOT / "code/VERSION").read_text().strip(), "mode": mode_name}
    intro = ("Predictions were recomputed from the final weights." if args.full else
             "The figures and tables use archived predictions. This run did not perform model inference.")
    lines = ["# CGCNN-H results for MAPbI₃", "", intro, ""]
    workers = str(args.workers)
    with tempfile.TemporaryDirectory(prefix="cgcnnh-") as temp:
        tmp = Path(temp)
        os.environ["MPLCONFIGDIR"] = str(tmp / "mpl")
        if "forces" in groups:
            force = out / "forces"
            run("code/force_field/infer.py", "--all-frames" if args.full else "--archived", "--output", force)
            with (force / "Table_S6.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 10 and all(r["source"] == ("inference" if args.full else "archived") for r in rows)
            if args.quick:
                assert (force / "Table_S6.csv").read_bytes() == (ROOT / "docs/Table_S6.csv").read_bytes()
            summary["forces"] = {"frames": 40, "conditions": len(rows), "rmse_values": 60}
            lines.append("- [Fig. 3](forces/Fig3.pdf) and [Table S6](forces/Table_S6.csv) cover 40 structures.")
        if "bands" in groups:
            if args.full:
                for label, nat in (("S6", 288), ("S7", 2592)):
                    run("code/hamiltonian/infer.py", "--figure", label, "--output", out / f"H_{nat}")
            run("code/bands/calculate.py", out, "--workers", workers, *([] if args.full else ["--archived"]))
            summary["bands"] = {}
            for nat, num in ((288, 481), (2592, 69)):
                data = json.loads((out / f"H_{nat}/bands.json").read_text())
                assert data["ml_k_points_recalculated"] == (num if args.full else 0)
                summary["bands"][data["figure"]] = data
            lines.append("- [Fig. S6](H_288/bands.pdf) and [Fig. S7](H_2592/bands.pdf) use two individual "
                         "snapshots. [Band errors](Band_comparison.csv) refer to the plotted paths.")
        if "tables" in groups:
            tables = out / "tables"
            opts = []
            if args.full:
                mae = out / "matrix_errors.csv"
                spectra = out / "spectra"
                run("code/hamiltonian/matrix_test.py", "--output", mae, "--save-hr", tmp / "hr")
                run("code/hamiltonian/path_spectra.py", "--hr", tmp / "hr", "--output", spectra,
                    "--workers", workers)
                opts = ["--matrices", mae, "--spectra", spectra]
            run("code/benchmark.py", "--output", tables, *opts)
            run("code/workbook.py", tables, out / "Source_Data_S10_S11.xlsx")
            summary["tables"] = {"frames": 35, "supercells": 9, "reported_values_checked": 135}
            lines.extend(["- [Table S10](tables/Table_S10.csv) compares the SR and SR+LR models on the same 35 configurations.",
                          "- [Table S11](tables/Table_S11.csv) compares LR off and LR on at fixed SR+LR weights.",
                          "- [Workbook](Source_Data_S10_S11.xlsx) and [configuration errors](tables/per_frame.csv) "
                          "include the full Γ–X–Γ–R paths."])
    summary["passed"] = True
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(f"PASS  {out / 'README.md'}")


if __name__ == "__main__":
    main()
