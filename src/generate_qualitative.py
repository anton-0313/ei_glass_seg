import argparse
import csv
import os
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from train_zip_unet import RGBPGlassZip, TinyUNet, in_channels, pil_from_zip, polar_edge, resize_image


PAPER_RUNS = {
    "RGB": ("rgb", "rgb_20260612_002621"),
    "RGB-P": ("rgb_p", "rgb_p_20260612_011607"),
    "RGB-P-Boundary": ("rgb_p_edge", "rgb_p_edge_20260612_020418"),
    "Full": ("full", "full_20260612_025056"),
}


def load_model(run_root, experiment, run_name, device, base=16):
    ckpt_path = os.path.join(run_root, run_name, "best.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})
    model = TinyUNet(in_channels(experiment), args.get("base", base)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def tensor_to_gray(t):
    arr = t.detach().cpu().squeeze().numpy()
    return np.clip(arr, 0.0, 1.0)


def mask_iou(prob, target, threshold=0.5):
    pred = (prob >= threshold).astype(np.uint8)
    gt = (target >= 0.5).astype(np.uint8)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / (union + 1e-6))


def mae(prob, target):
    return float(np.abs(prob - target).mean())


def make_overlay(rgb, mask, color=(255, 70, 20), alpha=0.42):
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    overlay = rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    m = mask >= 0.5
    overlay[m] = overlay[m] * (1 - alpha) + color_arr * alpha
    return np.clip(overlay / 255.0, 0, 1)


def save_panel(path, sample, preds, metrics, title_suffix=""):
    key = sample["key"]
    rgb = np.transpose(sample["rgb"], (1, 2, 0))
    gt = sample["mask"]
    aolp = sample["aolp"]
    dolp = sample["dolp"]
    p_edge = sample["p_edge"]

    columns = [
        ("RGB", rgb, "rgb"),
        ("AoLP", aolp, "gray"),
        ("DoLP", dolp, "gray"),
        ("Polar Edge", p_edge, "gray"),
        ("GT", gt, "gray"),
    ]
    for name in ["RGB", "RGB-P", "RGB-P-Boundary", "Full"]:
        label = f"{name}\nIoU {metrics[name]['iou']:.3f}"
        columns.append((label, make_overlay(rgb, preds[name]), "rgb"))

    fig, axes = plt.subplots(1, len(columns), figsize=(2.05 * len(columns), 2.35), dpi=180)
    for ax, (label, img, mode) in zip(axes, columns):
        if mode == "gray":
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(img)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{key}{title_suffix}", fontsize=9, y=0.98)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_sample_visuals(dataset, idx):
    item = dataset[idx]
    key = item["key"]
    rgb = item["x"][:3].detach().cpu().numpy()
    channels = item["x"].shape[0]

    if channels >= 5:
        aolp = tensor_to_gray(item["x"][3])
        dolp = tensor_to_gray(item["x"][4])
    else:
        # RGB samples do not include polarization in x, so reload those views from zip.
        aolp = None
        dolp = None

    if aolp is None:
        zf = dataset._zip()
        aolp_img = pil_from_zip(zf, dataset.maps["aolp"][key])
        dolp_img = pil_from_zip(zf, dataset.maps["dolp"][key])
        from train_zip_unet import gray_tensor

        aolp_t = gray_tensor(aolp_img, dataset.image_size)
        dolp_t = gray_tensor(dolp_img, dataset.image_size)
        aolp = tensor_to_gray(aolp_t)
        dolp = tensor_to_gray(dolp_t)
    else:
        from train_zip_unet import gray_tensor

        aolp_t = torch.from_numpy(aolp.astype(np.float32)).unsqueeze(0)
        dolp_t = torch.from_numpy(dolp.astype(np.float32)).unsqueeze(0)

    p_edge = tensor_to_gray(polar_edge(aolp_t, dolp_t))
    mask = tensor_to_gray(item["mask"])
    return {"key": key, "rgb": rgb, "aolp": aolp, "dolp": dolp, "p_edge": p_edge, "mask": mask}


def predict_one(model, item, device):
    x = item["x"].unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)["mask"])[0, 0].detach().cpu().numpy()
    return np.clip(prob, 0, 1)


def choose_indices(score_rows, top_k):
    primary = [
        r
        for r in score_rows
        if r["edge_iou"] >= 0.55 and r["edge_gain_rgbp"] > 0.03 and r["edge_gain"] > 0.08
    ]
    secondary = [
        r
        for r in score_rows
        if r["edge_iou"] >= 0.50 and r["edge_gain_rgbp"] > 0.0 and r["edge_gain"] > 0.05
    ]
    rows = sorted(primary, key=lambda r: (r["edge_gain_rgbp"], r["edge_iou"]), reverse=True)
    rows += sorted(secondary, key=lambda r: (r["edge_gain_rgbp"], r["edge_iou"]), reverse=True)
    rows += sorted(score_rows, key=lambda r: (r["edge_gain"], r["edge_iou"]), reverse=True)
    chosen = []
    seen = set()
    for row in rows:
        if row["key"] in seen:
            continue
        chosen.append(row)
        seen.add(row["key"])
        if len(chosen) >= top_k:
            break
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ei_glass_seg/data")
    parser.add_argument("--run-dir", default="/root/autodl-tmp/ei_glass_seg/runs")
    parser.add_argument("--out-dir", default="/root/autodl-tmp/ei_glass_seg/results/qualitative")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--scan-limit", type=int, default=160)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    models = {
        label: load_model(args.run_dir, exp, run_name, device)
        for label, (exp, run_name) in PAPER_RUNS.items()
    }
    datasets = {
        label: RGBPGlassZip(
            os.path.join(args.data_dir, "test.zip"),
            args.image_size,
            exp,
            limit=args.scan_limit,
            require_aux=False,
        )
        for label, (exp, _) in PAPER_RUNS.items()
    }

    base_ds = datasets["RGB"]
    score_rows = []
    all_preds = {}
    for idx in range(len(base_ds)):
        key = base_ds.keys[idx]
        gt = tensor_to_gray(base_ds[idx]["mask"])
        preds = {}
        metrics = {}
        for label in PAPER_RUNS:
            item = datasets[label][idx]
            prob = predict_one(models[label], item, device)
            preds[label] = prob
            metrics[label] = {"iou": mask_iou(prob, gt), "mae": mae(prob, gt)}
        all_preds[key] = preds
        score_rows.append(
            {
                "idx": idx,
                "key": key,
                "rgb_iou": metrics["RGB"]["iou"],
                "rgb_p_iou": metrics["RGB-P"]["iou"],
                "edge_iou": metrics["RGB-P-Boundary"]["iou"],
                "full_iou": metrics["Full"]["iou"],
                "edge_gain": metrics["RGB-P-Boundary"]["iou"] - metrics["RGB"]["iou"],
                "edge_gain_rgbp": metrics["RGB-P-Boundary"]["iou"] - metrics["RGB-P"]["iou"],
                "full_gain": metrics["Full"]["iou"] - metrics["RGB"]["iou"],
                "edge_mae": metrics["RGB-P-Boundary"]["mae"],
                "full_mae": metrics["Full"]["mae"],
            }
        )

    selected = choose_indices(score_rows, args.top_k)
    csv_path = os.path.join(args.out_dir, "qualitative_selection.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(score_rows[0].keys()))
        writer.writeheader()
        writer.writerows(selected)

    panel_paths = []
    for rank, row in enumerate(selected, start=1):
        idx = row["idx"]
        key = row["key"]
        sample = build_sample_visuals(base_ds, idx)
        preds = all_preds[key]
        metrics = {
            label: {"iou": mask_iou(preds[label], sample["mask"]), "mae": mae(preds[label], sample["mask"])}
            for label in PAPER_RUNS
        }
        out_path = os.path.join(args.out_dir, f"qual_{rank:02d}_{key}.png")
        save_panel(out_path, sample, preds, metrics, title_suffix=f" | edge gain {row['edge_gain']:.3f}")
        panel_paths.append(out_path)

    # Build a compact manuscript figure from selected samples.
    rows = []
    for row in selected:
        idx = row["idx"]
        key = row["key"]
        sample = build_sample_visuals(base_ds, idx)
        preds = all_preds[key]
        rows.append((sample, preds, row))

    col_names = ["Input", "GT", "RGB Pred", "RGB-P", "P-Boundary", "Full"]
    fig, axes = plt.subplots(len(rows), len(col_names), figsize=(2.1 * len(col_names), 1.85 * len(rows)), dpi=200)
    if len(rows) == 1:
        axes = axes[None, :]
    for c, name in enumerate(col_names):
        axes[0, c].set_title(name, fontsize=9)
    for r, (sample, preds, row) in enumerate(rows):
        rgb = np.transpose(sample["rgb"], (1, 2, 0))
        gt = sample["mask"]
        images = [
            (rgb, "rgb"),
            (gt, "gray"),
            (make_overlay(rgb, preds["RGB"]), "rgb"),
            (make_overlay(rgb, preds["RGB-P"]), "rgb"),
            (make_overlay(rgb, preds["RGB-P-Boundary"]), "rgb"),
            (make_overlay(rgb, preds["Full"]), "rgb"),
        ]
        for c, (img, mode) in enumerate(images):
            ax = axes[r, c]
            if mode == "gray":
                ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(img)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(f"{r + 1}", rotation=0, labelpad=8, fontsize=9, va="center")
    fig.tight_layout(pad=0.15)
    grid_path = os.path.join(args.out_dir, "paper_qualitative_grid.png")
    fig.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)

    print(f"saved {len(panel_paths)} panels")
    print(grid_path)
    print(csv_path)


if __name__ == "__main__":
    main()
