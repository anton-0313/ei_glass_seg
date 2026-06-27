import argparse
import csv
import io
import json
import os
import random
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_suffix(name, suffix):
    return name[: -len(suffix)] if name.endswith(suffix) else name


def normalize_gray(arr):
    arr = arr.astype(np.float32)
    if arr.size == 0:
        return arr
    lo = np.nanpercentile(arr, 1)
    hi = np.nanpercentile(arr, 99)
    if hi <= lo:
        hi = float(np.nanmax(arr)) if np.nanmax(arr) > lo else lo + 1.0
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return arr


def pil_from_zip(zf, name):
    with zf.open(name) as f:
        data = f.read()
    return Image.open(io.BytesIO(data)).copy()


def resize_image(img, size, mode):
    resample = Image.BILINEAR if mode == "image" else Image.NEAREST
    return img.resize((size, size), resample=resample)


def rgb_tensor(img, size):
    img = resize_image(img.convert("RGB"), size, "image")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def gray_tensor(img, size, binary=False):
    img = resize_image(img, size, "mask" if binary else "image")
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if binary:
        arr = (arr > 0).astype(np.float32)
    else:
        arr = normalize_gray(arr)
    return torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)


def polar_edge(aolp, dolp):
    a = aolp.squeeze(0).numpy()
    d = dolp.squeeze(0).numpy()
    ay, ax = np.gradient(a)
    dy, dx = np.gradient(d)
    edge = np.sqrt(ax * ax + ay * ay) + np.sqrt(dx * dx + dy * dy)
    edge = normalize_gray(edge)
    return torch.from_numpy(edge.astype(np.float32)).unsqueeze(0)


class RGBPGlassZip(Dataset):
    def __init__(self, zip_path, image_size, experiment, limit=None, require_aux=False):
        self.zip_path = zip_path
        self.image_size = image_size
        self.experiment = experiment
        self.require_aux = require_aux
        self.zf = None

        with zipfile.ZipFile(zip_path) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]

        self.maps = {
            "image": {},
            "aolp": {},
            "dolp": {},
            "mask": {},
            "edge": {},
            "reflection": {},
        }
        suffixes = {
            "image": "_rgb.tiff",
            "aolp": "_aolp.tiff",
            "dolp": "_dolp.tiff",
            "mask": "_mask.png",
            "edge": "_edge.png",
            "reflection": "_reflection.png",
        }
        for name in names:
            folder = name.split("/")[0]
            base = os.path.basename(name)
            if folder in self.maps and base.endswith(suffixes[folder]):
                key = strip_suffix(base, suffixes[folder])
                self.maps[folder][key] = name

        keys = sorted(set(self.maps["image"]) & set(self.maps["aolp"]) & set(self.maps["dolp"]) & set(self.maps["mask"]))
        if require_aux:
            keys = [k for k in keys if k in self.maps["edge"] and k in self.maps["reflection"]]
        if limit:
            keys = keys[:limit]
        self.keys = keys

    def __len__(self):
        return len(self.keys)

    def _zip(self):
        if self.zf is None:
            self.zf = zipfile.ZipFile(self.zip_path)
        return self.zf

    def __getitem__(self, idx):
        key = self.keys[idx]
        zf = self._zip()
        rgb = rgb_tensor(pil_from_zip(zf, self.maps["image"][key]), self.image_size)
        aolp = gray_tensor(pil_from_zip(zf, self.maps["aolp"][key]), self.image_size)
        dolp = gray_tensor(pil_from_zip(zf, self.maps["dolp"][key]), self.image_size)
        mask = gray_tensor(pil_from_zip(zf, self.maps["mask"][key]), self.image_size, binary=True)

        channels = [rgb]
        if self.experiment in {"rgb_p", "rgb_p_edge", "full"}:
            channels.extend([aolp, dolp])
        if self.experiment in {"rgb_p_edge", "full"}:
            channels.append(polar_edge(aolp, dolp))
        x = torch.cat(channels, dim=0)

        edge = torch.zeros_like(mask)
        refl = torch.zeros_like(mask)
        if key in self.maps["edge"]:
            edge = gray_tensor(pil_from_zip(zf, self.maps["edge"][key]), self.image_size, binary=True)
        if key in self.maps["reflection"]:
            refl = gray_tensor(pil_from_zip(zf, self.maps["reflection"][key]), self.image_size, binary=True)

        return {
            "x": x,
            "mask": mask,
            "edge": edge,
            "reflection": refl,
            "key": key,
        }


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TinyUNet(nn.Module):
    def __init__(self, in_ch, base=16):
        super().__init__()
        self.e1 = ConvBlock(in_ch, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.b = ConvBlock(base * 4, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = ConvBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.mask_head = nn.Conv2d(base, 1, 1)
        self.edge_head = nn.Conv2d(base, 1, 1)
        self.reflection_head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.b(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return {
            "mask": self.mask_head(d1),
            "edge": self.edge_head(d1),
            "reflection": self.reflection_head(d1),
        }


def dice_loss(logits, target):
    prob = torch.sigmoid(logits)
    num = 2 * (prob * target).sum(dim=(1, 2, 3)) + 1e-6
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
    return 1 - (num / den).mean()


def mask_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals = {"intersection": 0.0, "union": 0.0, "tp": 0.0, "fp": 0.0, "fn": 0.0, "mae": 0.0, "n": 0}
    for batch in tqdm(loader, desc="eval", leave=False):
        x = batch["x"].to(device)
        y = batch["mask"].to(device)
        out = model(x)["mask"]
        prob = torch.sigmoid(out)
        pred = (prob > 0.5).float()
        totals["intersection"] += (pred * y).sum().item()
        totals["union"] += ((pred + y) > 0).float().sum().item()
        totals["tp"] += (pred * y).sum().item()
        totals["fp"] += (pred * (1 - y)).sum().item()
        totals["fn"] += ((1 - pred) * y).sum().item()
        totals["mae"] += torch.abs(prob - y).mean().item() * x.size(0)
        totals["n"] += x.size(0)
    iou = totals["intersection"] / (totals["union"] + 1e-6)
    precision = totals["tp"] / (totals["tp"] + totals["fp"] + 1e-6)
    recall = totals["tp"] / (totals["tp"] + totals["fn"] + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    mae = totals["mae"] / max(totals["n"], 1)
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1, "mae": mae}


def in_channels(experiment):
    return {
        "rgb": 3,
        "rgb_p": 5,
        "rgb_p_edge": 6,
        "full": 6,
    }[experiment]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ei_glass_seg/data")
    parser.add_argument("--run-dir", default="/root/autodl-tmp/ei_glass_seg/runs")
    parser.add_argument("--experiment", choices=["rgb", "rgb_p", "rgb_p_edge", "full"], default="rgb")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    run_name = f"{args.experiment}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = os.path.join(args.run_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    train_zip = os.path.join(args.data_dir, "train.zip")
    test_zip = os.path.join(args.data_dir, "test.zip")
    require_aux = args.experiment == "full"
    train_ds = RGBPGlassZip(train_zip, args.image_size, args.experiment, args.train_limit or None, require_aux=require_aux)
    val_ds = RGBPGlassZip(test_zip, args.image_size, args.experiment, args.val_limit or None, require_aux=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyUNet(in_channels(args.experiment), args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"device={device} train={len(train_ds)} val={len(val_ds)} out={out_dir}", flush=True)
    best_iou = -1.0
    csv_path = os.path.join(out_dir, "metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "iou", "precision", "recall", "f1", "mae"])
        writer.writeheader()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            edge = batch["edge"].to(device)
            refl = batch["reflection"].to(device)
            out = model(x)
            loss = mask_loss(out["mask"], mask)
            if args.experiment == "full":
                loss = loss + 0.3 * F.binary_cross_entropy_with_logits(out["edge"], edge)
                loss = loss + 0.2 * F.binary_cross_entropy_with_logits(out["reflection"], refl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)
            seen += x.size(0)
            pbar.set_postfix(loss=total_loss / max(seen, 1))

        metrics = evaluate(model, val_loader, device)
        metrics["epoch"] = epoch
        metrics["loss"] = total_loss / max(seen, 1)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "iou", "precision", "recall", "f1", "mae"])
            writer.writerow(metrics)
        with open(os.path.join(out_dir, "latest_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(json.dumps(metrics, indent=2), flush=True)

        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            torch.save({"model": model.state_dict(), "args": vars(args), "metrics": metrics}, os.path.join(out_dir, "best.pt"))

    with open(os.path.join(out_dir, "done.txt"), "w", encoding="utf-8") as f:
        f.write("done\n")


if __name__ == "__main__":
    main()
