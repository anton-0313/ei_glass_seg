import csv
import glob
import json
import os


def main():
    run_root = "/root/autodl-tmp/ei_glass_seg/runs_rigorous"
    out_dir = "/root/autodl-tmp/ei_glass_seg/results_rigorous"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(run_root, "*", "final_test_metrics.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        run_dir = os.path.basename(os.path.dirname(path))
        val = data["best_val"]
        test = data["test"]
        rows.append(
            {
                "run": run_dir,
                "experiment": data["experiment"],
                "best_val_epoch": val["epoch"],
                "val_iou": val["iou"],
                "val_f1": val["f1"],
                "test_iou": test["iou"],
                "test_f1": test["f1"],
                "test_precision": test["precision"],
                "test_recall": test["recall"],
                "test_mae": test["mae"],
            }
        )
    csv_path = os.path.join(out_dir, "summary.csv")
    fields = [
        "run",
        "experiment",
        "best_val_epoch",
        "val_iou",
        "val_f1",
        "test_iou",
        "test_f1",
        "test_precision",
        "test_recall",
        "test_mae",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
