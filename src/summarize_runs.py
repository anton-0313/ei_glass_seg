import csv
import json
import os
from pathlib import Path


def read_args(run_dir):
    path = run_dir / "args.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def best_row(metrics_path):
    rows = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return None
    return max(rows, key=lambda r: float(r.get("iou", 0.0)))


def main():
    root = Path(os.environ.get("RUN_ROOT", "/root/autodl-tmp/ei_glass_seg/runs"))
    out = Path(os.environ.get("SUMMARY_OUT", "/root/autodl-tmp/ei_glass_seg/results/summary.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)

    fields = ["run", "experiment", "epoch", "iou", "f1", "precision", "recall", "mae", "loss"]
    records = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics = run_dir / "metrics.csv"
        if not metrics.exists():
            continue
        args = read_args(run_dir)
        row = best_row(metrics)
        if not row:
            continue
        records.append({
            "run": run_dir.name,
            "experiment": args.get("experiment", ""),
            "epoch": row.get("epoch", ""),
            "iou": row.get("iou", ""),
            "f1": row.get("f1", ""),
            "precision": row.get("precision", ""),
            "recall": row.get("recall", ""),
            "mae": row.get("mae", ""),
            "loss": row.get("loss", ""),
        })

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    print(out)
    for r in records:
        print(r)


if __name__ == "__main__":
    main()

