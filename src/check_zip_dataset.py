import argparse
import json
import os
import zipfile
from collections import Counter


def folder_name(path):
    parts = path.split("/")
    return parts[0] if parts else ""


def inspect_zip(path):
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
    counts = Counter(folder_name(n) for n in names)
    samples = {}
    for name in names:
        root = folder_name(name)
        samples.setdefault(root, name)
    return {
        "path": path,
        "exists": os.path.exists(path),
        "bytes": os.path.getsize(path) if os.path.exists(path) else 0,
        "files": len(names),
        "folders": dict(sorted(counts.items())),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ei_glass_seg/data")
    parser.add_argument("--out", default="/root/autodl-tmp/ei_glass_seg/logs/dataset_check.json")
    args = parser.parse_args()

    report = {}
    for filename in ["train.zip", "test.zip"]:
        path = os.path.join(args.data_dir, filename)
        report[filename] = inspect_zip(path)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
