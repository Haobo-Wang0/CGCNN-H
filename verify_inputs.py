"""Verify all distributed data and pretrained model files using the standard library."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    data = ROOT / "data"
    with (ROOT / "inputs.csv").open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    paths = {r["path"] for r in records}
    if len(paths) != len(records) or len(paths) != 126:
        raise SystemExit("Incomplete or duplicate input records")
    failures = []
    for row in records:
        path = ROOT / row["path"]
        if not path.is_file() or path.resolve() != path or not path.is_relative_to(data):
            failures.append(row["path"])
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != row["sha256"] or path.stat().st_size != int(row["bytes"]):
            failures.append(row["path"])
    if failures:
        raise SystemExit("Missing or changed inputs\n" + "\n".join(failures))
    print(f"Verified all {len(paths)} inputs, including the four final models.")


if __name__ == "__main__":
    main()
