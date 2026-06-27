import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_rigorous_unet import RGBPZipSplit, build_model

try:
    import cv2
except Exception:
    cv2 = None


RUNS = {
    "RGB-P+RGB/Sobel": ("rgb_p_rgb_edge", "rgb_p_rgb_edge_20260612_145114"),
    "RGB-P+PolarEdge": ("rgb_p_polar_edge", "rgb_p_polar_edge_20260612_153511"),
    "Full": ("full", "full_20260612_162117"),
}


def load_model(run_root, experiment, run_name, device):
    ckpt_path = os.path.join(run_root, run_name, "best_val.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})
    model = build_model(experiment, args.get("base", 16)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def boundary(mask):
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return mask
    eroded = erode_bool(mask, 3)
    return np.logical_and(mask, np.logical_not(eroded))


def dilate_bool(mask, kernel_size):
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    out = F.max_pool2d(t, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    return out[0, 0].numpy() > 0.5


def erode_bool(mask, kernel_size):
    t = torch.from_numpy(mask.astype(np.float32))[None, None]
    padded = F.pad(t, (kernel_size // 2,) * 4, mode="constant", value=0.0)
    weight = torch.ones((1, 1, kernel_size, kernel_size), dtype=torch.float32)
    count = F.conv2d(padded, weight)
    return count[0, 0].numpy() >= float(kernel_size * kernel_size)


def hd95_distance(pred_b, gt_b):
    if cv2 is None:
        return float("nan")
    src_to_gt = np.where(gt_b, 0, 255).astype(np.uint8)
    src_to_pred = np.where(pred_b, 0, 255).astype(np.uint8)
    dist_to_gt = cv2.distanceTransform(src_to_gt, cv2.DIST_L2, 3)
    dist_to_pred = cv2.distanceTransform(src_to_pred, cv2.DIST_L2, 3)
    d1 = dist_to_gt[pred_b]
    d2 = dist_to_pred[gt_b]
    if d1.size + d2.size == 0:
        return float("nan")
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def boundary_scores(pred, gt, tol=2):
    pred_b = boundary(pred)
    gt_b = boundary(gt)
    pred_n = pred_b.sum()
    gt_n = gt_b.sum()
    if pred_n == 0 and gt_n == 0:
        return 1.0, 1.0, 1.0, 0.0
    if pred_n == 0 or gt_n == 0:
        return 0.0, 0.0, 0.0, float(max(pred.shape))
    gt_dil = dilate_bool(gt_b, 2 * tol + 1)
    pred_dil = dilate_bool(pred_b, 2 * tol + 1)
    bp = float(np.logical_and(pred_b, gt_dil).sum() / (pred_n + 1e-6))
    br = float(np.logical_and(gt_b, pred_dil).sum() / (gt_n + 1e-6))
    bf = float(2 * bp * br / (bp + br + 1e-6))

    hd95 = hd95_distance(pred_b, gt_b)
    return bp, br, bf, hd95


def mask_scores(prob, gt):
    pred = prob >= 0.5
    gt_bin = gt >= 0.5
    inter = np.logical_and(pred, gt_bin).sum()
    union = np.logical_or(pred, gt_bin).sum()
    tp = inter
    fp = np.logical_and(pred, np.logical_not(gt_bin)).sum()
    fn = np.logical_and(np.logical_not(pred), gt_bin).sum()
    iou = float(inter / (union + 1e-6))
    precision = float(tp / (tp + fp + 1e-6))
    recall = float(tp / (tp + fn + 1e-6))
    f1 = float(2 * precision * recall / (precision + recall + 1e-6))
    mae = float(np.abs(prob - gt).mean())
    bp, br, bf, hd95 = boundary_scores(pred, gt_bin)
    return {
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mae": mae,
        "boundary_precision": bp,
        "boundary_recall": br,
        "boundary_f1": bf,
        "hd95": hd95,
    }


def aggregate(rows):
    keys = [
        "iou",
        "precision",
        "recall",
        "f1",
        "mae",
        "boundary_precision",
        "boundary_recall",
        "boundary_f1",
        "hd95",
    ]
    out = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in rows], dtype=np.float64)
        out[k] = float(np.nanmean(vals))
        out[f"{k}_median"] = float(np.nanmedian(vals))
    return out


def bootstrap_diff(a, b, n_boot=2000, seed=42):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    diff = b - a
    mean = float(diff.mean()) if diff.size else float("nan")
    if diff.size < 2:
        return mean, float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return mean, float(lo), float(hi), min(p, 1.0)


def save_paired_edge_comparison(all_rows, out_dir):
    split = "test"
    left = "RGB-P+RGB/Sobel"
    right = "RGB-P+PolarEdge"
    left_rows = {
        r["key"]: r
        for r in all_rows.get((split, left), [])
    }
    right_rows = {
        r["key"]: r
        for r in all_rows.get((split, right), [])
    }
    keys = sorted(set(left_rows) & set(right_rows))
    metrics = ["iou", "f1", "precision", "recall", "mae", "boundary_f1", "boundary_precision", "boundary_recall", "hd95"]
    rows = []
    for metric in metrics:
        a = [left_rows[k][metric] for k in keys]
        b = [right_rows[k][metric] for k in keys]
        mean, lo, hi, p = bootstrap_diff(a, b)
        rows.append(
            {
                "split": split,
                "comparison": f"{right} minus {left}",
                "metric": metric,
                "n": len(keys),
                "mean_diff": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "bootstrap_p_two_sided": p,
            }
        )
    path = os.path.join(out_dir, "paired_edge_comparison_test.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_overlay(rgb, mask, color=(255, 64, 32), alpha=0.36):
    rgb8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out = rgb8.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    out[mask >= 0.5] = out[mask >= 0.5] * (1 - alpha) + color_arr * alpha
    return np.clip(out / 255.0, 0, 1)


def enhance_rgb(rgb):
    out = np.empty_like(rgb, dtype=np.float32)
    for c in range(3):
        lo, hi = np.percentile(rgb[..., c], [1, 99])
        out[..., c] = np.clip((rgb[..., c] - lo) / (hi - lo + 1e-6), 0, 1)
    return np.power(out, 0.82)


@torch.no_grad()
def evaluate_split(label, model, dataset, device, split, out_dir, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    rows = []
    examples = []
    for batch in tqdm(loader, desc=f"{label} {split}", leave=False):
        x = batch["x"].to(device)
        probs = torch.sigmoid(model(x)["mask"])[:, 0].detach().cpu().numpy()
        gts = batch["mask"][:, 0].numpy()
        keys = list(batch["key"])
        for i, key in enumerate(keys):
            gt = gts[i]
            prob = probs[i]
            metrics = mask_scores(prob, gt)
            metrics.update({"key": key, "method": label, "split": split})
            rows.append(metrics)
            if split == "test" and label == "Full":
                rgb = np.transpose(batch["x"][i, :3].numpy(), (1, 2, 0))
                examples.append((metrics["iou"], key, enhance_rgb(rgb), gt, prob, metrics["hd95"]))
    path = os.path.join(out_dir, f"per_sample_{split}_{label.replace('/', '_').replace('+', 'plus')}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["split", "method", "key"] + [k for k in rows[0] if k not in {"split", "method", "key"}]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows, examples


def save_failure_grid(examples, out_path):
    chosen = sorted(examples, key=lambda x: x[0])[:4]
    cols = ["RGB", "GT", "Full Pred", "Error"]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(1.8 * len(cols), 1.6 * len(chosen)), dpi=240)
    if len(chosen) == 1:
        axes = axes[None, :]
    for c, title in enumerate(cols):
        axes[0, c].set_title(title, fontsize=8)
    for r, (iou, key, rgb, gt, prob, hd95) in enumerate(chosen):
        pred = prob >= 0.5
        fp = np.logical_and(pred, gt < 0.5)
        fn = np.logical_and(np.logical_not(pred), gt >= 0.5)
        err = rgb.copy()
        err[fp] = err[fp] * 0.35 + np.array([1.0, 0.15, 0.05]) * 0.65
        err[fn] = err[fn] * 0.35 + np.array([0.05, 0.35, 1.0]) * 0.65
        images = [
            (rgb, "rgb"),
            (gt, "gray"),
            (make_overlay(rgb, pred), "rgb"),
            (err, "rgb"),
        ]
        for c, (img, mode) in enumerate(images):
            ax = axes[r, c]
            if mode == "gray":
                ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(img)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(f"IoU {iou:.2f}\nHD95 {hd95:.1f}", fontsize=7)
    fig.tight_layout(pad=0.12)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ei_glass_seg/data")
    parser.add_argument("--run-dir", default="/root/autodl-tmp/ei_glass_seg/runs_rigorous")
    parser.add_argument("--results-dir", default="/root/autodl-tmp/ei_glass_seg/results_rigorous")
    parser.add_argument("--out-dir", default="/root/autodl-tmp/ei_glass_seg/results_rigorous/boundary_metrics")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    split_path = os.path.join(args.run_dir, "rgb_20260612_121825", "split.json")
    with open(split_path, encoding="utf-8") as f:
        split = json.load(f)
    val_keys = split["val_keys"]
    test_keys = split["test_keys"]

    summary_rows = []
    full_examples = []
    all_rows = {}
    for label, (exp, run_name) in RUNS.items():
        model = load_model(args.run_dir, exp, run_name, device)
        for split_name, zip_name, keys in [
            ("test", "test.zip", test_keys),
        ]:
            ds = RGBPZipSplit(os.path.join(args.data_dir, zip_name), args.image_size, exp, keys=keys, require_aux=False)
            rows, examples = evaluate_split(label, model, ds, device, split_name, args.out_dir, args.batch_size)
            all_rows[(split_name, label)] = rows
            if examples:
                full_examples.extend(examples)
            agg = aggregate(rows)
            summary_rows.append(
                {
                    "split": split_name,
                    "method": label,
                    **{k: agg[k] for k in [
                        "iou",
                        "f1",
                        "precision",
                        "recall",
                        "mae",
                        "boundary_f1",
                        "boundary_precision",
                        "boundary_recall",
                        "hd95",
                        "hd95_median",
                    ]},
                }
            )

    summary_path = os.path.join(args.out_dir, "boundary_metrics_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    save_failure_grid(full_examples, os.path.join(args.out_dir, "failure_cases_full.png"))
    paired_path = save_paired_edge_comparison(all_rows, args.out_dir)
    print(summary_path)
    print(paired_path)
    print(os.path.join(args.out_dir, "failure_cases_full.png"))


if __name__ == "__main__":
    main()
