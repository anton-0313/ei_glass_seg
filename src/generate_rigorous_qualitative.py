import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train_rigorous_unet import (
    RGBPZipSplit,
    build_model,
    circular_polar_edge,
    gray_tensor,
    pil_from_zip,
    rgb_sobel_edge,
)


RUNS = {
    "RGB": ("rgb", "rgb_20260612_121825"),
    "RGB-P": ("rgb_p", "rgb_p_20260612_140709"),
    "RGB/Sobel": ("rgb_p_rgb_edge", "rgb_p_rgb_edge_20260612_145114"),
    "Polar Edge": ("rgb_p_polar_edge", "rgb_p_polar_edge_20260612_153511"),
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


def tensor_to_gray(t):
    arr = t.detach().cpu().squeeze().numpy()
    return np.clip(arr, 0.0, 1.0)


def mask_iou(prob, target, threshold=0.5):
    pred = prob >= threshold
    gt = target >= 0.5
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / (union + 1e-6))


def mae(prob, target):
    return float(np.abs(prob - target).mean())


def make_overlay(rgb, mask, color=(255, 64, 32), alpha=0.36):
    rgb8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out = rgb8.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    m = mask >= 0.5
    out[m] = out[m] * (1.0 - alpha) + color_arr * alpha
    return np.clip(out / 255.0, 0, 1)


def enhance_rgb_for_display(rgb):
    arr = rgb.astype(np.float32)
    out = np.empty_like(arr)
    for c in range(3):
        channel = arr[..., c]
        lo, hi = np.percentile(channel, [1, 99])
        if hi <= lo:
            hi = lo + 1e-6
        out[..., c] = np.clip((channel - lo) / (hi - lo), 0, 1)
    out = np.power(out, 0.82)
    return np.clip(out, 0, 1)


def load_aux_views(dataset, item):
    key = item["key"]
    zf = dataset._zip()
    aolp = gray_tensor(pil_from_zip(zf, dataset.maps["aolp"][key]), dataset.image_size)
    dolp = gray_tensor(pil_from_zip(zf, dataset.maps["dolp"][key]), dataset.image_size)
    rgb = item["x"][:3].detach().cpu()
    return {
        "aolp": tensor_to_gray(aolp),
        "dolp": tensor_to_gray(dolp),
        "rgb_edge": tensor_to_gray(rgb_sobel_edge(rgb)),
        "polar_edge": tensor_to_gray(circular_polar_edge(aolp, dolp)),
    }


@torch.no_grad()
def predict(model, item, device):
    x = item["x"].unsqueeze(0).to(device)
    prob = torch.sigmoid(model(x)["mask"])[0, 0].detach().cpu().numpy()
    return np.clip(prob, 0, 1)


def choose_rows(rows, top_k):
    preferred = [
        r
        for r in rows
        if r["full_iou"] >= 0.55
        and r["polar_iou"] >= 0.55
        and r["full_gain_rgb"] > 0.05
        and r["polar_gain_rgb_edge"] > 0.02
        and r["polar_gain_rgbp"] > -0.01
    ]
    supportive = [
        r
        for r in rows
        if r["full_iou"] >= 0.50
        and r["polar_iou"] >= 0.50
        and r["full_gain_rgb"] > 0.03
        and r["polar_gain_rgb_edge"] > 0.0
        and r["polar_gain_rgbp"] > -0.03
    ]
    fallback = rows
    ordered = []
    for group in (preferred, supportive, fallback):
        ordered.extend(
            sorted(
                group,
                key=lambda r: (
                    r["full_iou"],
                    r["polar_iou"],
                    r["polar_gain_rgb_edge"],
                    r["full_gain_rgb"],
                ),
                reverse=True,
            )
        )
    chosen, seen = [], set()
    for row in ordered:
        if row["key"] in seen:
            continue
        chosen.append(row)
        seen.add(row["key"])
        if len(chosen) >= top_k:
            break
    return chosen


def save_individual_panel(path, sample, views, preds, metrics):
    rgb = sample["rgb"]
    gt = sample["gt"]
    columns = [
        ("RGB", rgb, "rgb"),
        ("AoLP", views["aolp"], "gray"),
        ("DoLP", views["dolp"], "gray"),
        ("RGB Edge", views["rgb_edge"], "gray"),
        ("Polar Edge", views["polar_edge"], "gray"),
        ("GT", gt, "gray"),
        ("RGB", make_overlay(rgb, preds["RGB"]), "rgb"),
        ("RGB-P", make_overlay(rgb, preds["RGB-P"]), "rgb"),
        ("RGB/Sobel", make_overlay(rgb, preds["RGB/Sobel"]), "rgb"),
        ("Polar Edge", make_overlay(rgb, preds["Polar Edge"]), "rgb"),
        ("Full", make_overlay(rgb, preds["Full"]), "rgb"),
    ]
    fig, axes = plt.subplots(1, len(columns), figsize=(1.55 * len(columns), 2.0), dpi=220)
    for ax, (title, img, mode) in zip(axes, columns):
        if mode == "gray":
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(img)
        ax.axis("off")
        if title in metrics:
            title = f"{title}\nIoU {metrics[title]['iou']:.2f}"
        ax.set_title(title, fontsize=7)
    fig.suptitle(sample["key"], fontsize=8, y=1.0)
    fig.tight_layout(pad=0.15)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_grid(path, rows, title_cols, image_fn, figsize_unit=(1.55, 1.5)):
    fig, axes = plt.subplots(
        len(rows),
        len(title_cols),
        figsize=(figsize_unit[0] * len(title_cols), figsize_unit[1] * len(rows)),
        dpi=240,
    )
    if len(rows) == 1:
        axes = axes[None, :]
    for c, title in enumerate(title_cols):
        axes[0, c].set_title(title, fontsize=8)
    for r, row in enumerate(rows):
        images = image_fn(row)
        for c, (img, mode) in enumerate(images):
            ax = axes[r, c]
            if mode == "gray":
                ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(img)
            ax.axis("off")
            if c == 0:
                ax.set_ylabel(str(r + 1), rotation=0, labelpad=7, fontsize=8, va="center")
    fig.tight_layout(pad=0.12)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ei_glass_seg/data")
    parser.add_argument("--run-dir", default="/root/autodl-tmp/ei_glass_seg/runs_rigorous")
    parser.add_argument("--results-dir", default="/root/autodl-tmp/ei_glass_seg/results_rigorous")
    parser.add_argument("--out-dir", default="/root/autodl-tmp/ei_glass_seg/results_rigorous/qualitative_paper")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--scan-limit", type=int, default=360)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    valid_path = os.path.join(args.results_dir, "valid_test_keys.json")
    with open(valid_path, encoding="utf-8") as f:
        test_keys = json.load(f)["keys"]
    if args.scan_limit:
        test_keys = test_keys[: args.scan_limit]

    models = {label: load_model(args.run_dir, exp, run_name, device) for label, (exp, run_name) in RUNS.items()}
    datasets = {
        label: RGBPZipSplit(
            os.path.join(args.data_dir, "test.zip"),
            args.image_size,
            exp,
            keys=test_keys,
            require_aux=False,
        )
        for label, (exp, _) in RUNS.items()
    }
    base_ds = datasets["RGB"]

    rows = []
    cache = {}
    for idx in range(len(base_ds)):
        key = base_ds.keys[idx]
        base_item = base_ds[idx]
        gt = tensor_to_gray(base_item["mask"])
        raw_rgb = np.transpose(base_item["x"][:3].detach().cpu().numpy(), (1, 2, 0))
        rgb = enhance_rgb_for_display(raw_rgb)
        views = load_aux_views(base_ds, base_item)
        preds, metrics = {}, {}
        for label in RUNS:
            item = datasets[label][idx]
            prob = predict(models[label], item, device)
            preds[label] = prob
            metrics[label] = {"iou": mask_iou(prob, gt), "mae": mae(prob, gt)}
        row = {
            "idx": idx,
            "key": key,
            "rgb_iou": metrics["RGB"]["iou"],
            "rgb_p_iou": metrics["RGB-P"]["iou"],
            "rgb_edge_iou": metrics["RGB/Sobel"]["iou"],
            "polar_iou": metrics["Polar Edge"]["iou"],
            "full_iou": metrics["Full"]["iou"],
            "full_gain_rgb": metrics["Full"]["iou"] - metrics["RGB"]["iou"],
            "polar_gain_rgb_edge": metrics["Polar Edge"]["iou"] - metrics["RGB/Sobel"]["iou"],
            "polar_gain_rgbp": metrics["Polar Edge"]["iou"] - metrics["RGB-P"]["iou"],
            "full_mae": metrics["Full"]["mae"],
        }
        rows.append(row)
        cache[key] = {
            "sample": {"key": key, "rgb": rgb, "gt": gt},
            "views": views,
            "preds": preds,
            "metrics": metrics,
        }

    selected = choose_rows(rows, args.top_k)
    with open(os.path.join(args.out_dir, "qualitative_selection.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        writer.writeheader()
        writer.writerows(selected)

    selected_payload = []
    for rank, row in enumerate(selected, start=1):
        payload = cache[row["key"]]
        selected_payload.append(payload)
        save_individual_panel(
            os.path.join(args.out_dir, f"qual_{rank:02d}_{row['key']}.png"),
            payload["sample"],
            payload["views"],
            payload["preds"],
            payload["metrics"],
        )

    cue_cols = ["RGB", "GT", "AoLP", "DoLP", "RGB Edge", "Polar Edge"]
    save_grid(
        os.path.join(args.out_dir, "figure1_polar_cues_grid.png"),
        selected_payload,
        cue_cols,
        lambda p: [
            (p["sample"]["rgb"], "rgb"),
            (p["sample"]["gt"], "gray"),
            (p["views"]["aolp"], "gray"),
            (p["views"]["dolp"], "gray"),
            (p["views"]["rgb_edge"], "gray"),
            (p["views"]["polar_edge"], "gray"),
        ],
        figsize_unit=(1.65, 1.45),
    )

    pred_cols = ["RGB", "GT", "RGB", "RGB-P", "RGB/Sobel", "Polar Edge", "Full"]
    save_grid(
        os.path.join(args.out_dir, "figure2_prediction_grid.png"),
        selected_payload,
        pred_cols,
        lambda p: [
            (p["sample"]["rgb"], "rgb"),
            (p["sample"]["gt"], "gray"),
            (make_overlay(p["sample"]["rgb"], p["preds"]["RGB"]), "rgb"),
            (make_overlay(p["sample"]["rgb"], p["preds"]["RGB-P"]), "rgb"),
            (make_overlay(p["sample"]["rgb"], p["preds"]["RGB/Sobel"]), "rgb"),
            (make_overlay(p["sample"]["rgb"], p["preds"]["Polar Edge"]), "rgb"),
            (make_overlay(p["sample"]["rgb"], p["preds"]["Full"]), "rgb"),
        ],
        figsize_unit=(1.65, 1.45),
    )

    print(os.path.join(args.out_dir, "figure1_polar_cues_grid.png"))
    print(os.path.join(args.out_dir, "figure2_prediction_grid.png"))
    print(os.path.join(args.out_dir, "qualitative_selection.csv"))


if __name__ == "__main__":
    main()
