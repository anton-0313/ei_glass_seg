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
from PIL import ImageFile
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EXPERIMENTS = ["rgb", "rgb_unetpp", "rgb_p", "rgb_p_rgb_edge", "rgb_p_polar_edge", "full"]
ImageFile.LOAD_TRUNCATED_IMAGES = True


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_suffix(name, suffix):
    return name[: -len(suffix)] if name.endswith(suffix) else name


def normalize_gray(arr):
    arr = arr.astype(np.float32)
    lo = np.nanpercentile(arr, 1)
    hi = np.nanpercentile(arr, 99)
    if hi <= lo:
        hi = float(np.nanmax(arr)) if np.nanmax(arr) > lo else lo + 1.0
    return np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)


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


def gradient_magnitude(arr):
    gy, gx = np.gradient(arr.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy)


def rgb_sobel_edge(rgb):
    arr = rgb.detach().cpu().numpy()
    gray = 0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2]
    return torch.from_numpy(normalize_gray(gradient_magnitude(gray)).astype(np.float32)).unsqueeze(0)


def circular_aolp(aolp):
    a = aolp.squeeze(0).detach().cpu().numpy().astype(np.float32)
    theta2 = 2.0 * np.pi * a
    sin2 = np.sin(theta2).astype(np.float32)
    cos2 = np.cos(theta2).astype(np.float32)
    return torch.from_numpy(sin2).unsqueeze(0), torch.from_numpy(cos2).unsqueeze(0)


def circular_polar_edge(aolp, dolp):
    sin2, cos2 = circular_aolp(aolp)
    s = sin2.squeeze(0).numpy()
    c = cos2.squeeze(0).numpy()
    d = dolp.squeeze(0).detach().cpu().numpy().astype(np.float32)
    edge = gradient_magnitude(s) + gradient_magnitude(c) + gradient_magnitude(d)
    return torch.from_numpy(normalize_gray(edge).astype(np.float32)).unsqueeze(0)


def scan_zip(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
    maps = {k: {} for k in ["image", "aolp", "dolp", "mask", "edge", "reflection"]}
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
        if folder in maps and base.endswith(suffixes[folder]):
            maps[folder][strip_suffix(base, suffixes[folder])] = name
    keys = sorted(set(maps["image"]) & set(maps["aolp"]) & set(maps["dolp"]) & set(maps["mask"]))
    return maps, keys


def key_is_readable(zip_path, maps, key, require_aux=False):
    required = ["image", "aolp", "dolp", "mask"]
    if require_aux:
        required.extend(["edge", "reflection"])
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for group in required:
                if key not in maps[group]:
                    return False
                img = pil_from_zip(zf, maps[group][key])
                img.load()
        return True
    except Exception:
        return False


def valid_keys(zip_path, maps, keys, cache_path, require_aux=False):
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        return [k for k in cached["keys"] if k in keys]
    good = []
    for key in tqdm(keys, desc=f"validate {os.path.basename(zip_path)}", leave=False):
        if key_is_readable(zip_path, maps, key, require_aux=require_aux):
            good.append(key)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"zip": zip_path, "require_aux": require_aux, "keys": good, "dropped": len(keys) - len(good)}, f, indent=2)
    return good


def make_train_val_keys(keys, train_count, val_count, seed):
    rng = random.Random(seed)
    shuffled = list(keys)
    rng.shuffle(shuffled)
    if train_count + val_count > len(shuffled):
        raise ValueError(f"Requested {train_count}+{val_count} samples, but only {len(shuffled)} keys exist.")
    return shuffled[:train_count], shuffled[train_count : train_count + val_count]


class RGBPZipSplit(Dataset):
    def __init__(self, zip_path, image_size, experiment, keys=None, limit=0, require_aux=False):
        self.zip_path = zip_path
        self.image_size = image_size
        self.experiment = experiment
        self.require_aux = require_aux
        self.maps, all_keys = scan_zip(zip_path)
        self.zf = None
        keys = list(keys) if keys is not None else all_keys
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
        sin2, cos2 = circular_aolp(aolp)

        channels = [rgb]
        if self.experiment in {"rgb_p", "rgb_p_rgb_edge", "rgb_p_polar_edge", "full"}:
            channels.extend([sin2, cos2, dolp])
        if self.experiment == "rgb_p_rgb_edge":
            channels.append(rgb_sobel_edge(rgb))
        if self.experiment in {"rgb_p_polar_edge", "full"}:
            channels.append(circular_polar_edge(aolp, dolp))
        x = torch.cat(channels, dim=0)

        edge = torch.zeros_like(mask)
        refl = torch.zeros_like(mask)
        if key in self.maps["edge"]:
            edge = gray_tensor(pil_from_zip(zf, self.maps["edge"][key]), self.image_size, binary=True)
        if key in self.maps["reflection"]:
            refl = gray_tensor(pil_from_zip(zf, self.maps["reflection"][key]), self.image_size, binary=True)
        return {"x": x, "mask": mask, "edge": edge, "reflection": refl, "key": key}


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
        return {"mask": self.mask_head(d1), "edge": self.edge_head(d1), "reflection": self.reflection_head(d1)}


class TinyUNetPP(nn.Module):
    def __init__(self, in_ch, base=16):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.x00 = ConvBlock(in_ch, base)
        self.x10 = ConvBlock(base, base * 2)
        self.x20 = ConvBlock(base * 2, base * 4)
        self.x30 = ConvBlock(base * 4, base * 8)

        self.up10 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.x01 = ConvBlock(base * 2, base)

        self.up20 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.x11 = ConvBlock(base * 4, base * 2)
        self.up11 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.x02 = ConvBlock(base * 3, base)

        self.up30 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.x21 = ConvBlock(base * 8, base * 4)
        self.up21 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.x12 = ConvBlock(base * 6, base * 2)
        self.up12 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.x03 = ConvBlock(base * 4, base)

        self.mask_head = nn.Conv2d(base, 1, 1)
        self.edge_head = nn.Conv2d(base, 1, 1)
        self.reflection_head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x00 = self.x00(x)
        x10 = self.x10(self.pool(x00))
        x20 = self.x20(self.pool(x10))
        x30 = self.x30(self.pool(x20))

        x01 = self.x01(torch.cat([x00, self.up10(x10)], dim=1))
        x11 = self.x11(torch.cat([x10, self.up20(x20)], dim=1))
        x02 = self.x02(torch.cat([x00, x01, self.up11(x11)], dim=1))
        x21 = self.x21(torch.cat([x20, self.up30(x30)], dim=1))
        x12 = self.x12(torch.cat([x10, x11, self.up21(x21)], dim=1))
        x03 = self.x03(torch.cat([x00, x01, x02, self.up12(x12)], dim=1))
        return {"mask": self.mask_head(x03), "edge": self.edge_head(x03), "reflection": self.reflection_head(x03)}


def in_channels(experiment):
    return {"rgb": 3, "rgb_unetpp": 3, "rgb_p": 6, "rgb_p_rgb_edge": 7, "rgb_p_polar_edge": 7, "full": 7}[experiment]


def build_model(experiment, base):
    if experiment == "rgb_unetpp":
        return TinyUNetPP(in_channels(experiment), base)
    return TinyUNet(in_channels(experiment), base)


def dice_loss(logits, target):
    prob = torch.sigmoid(logits)
    num = 2 * (prob * target).sum(dim=(1, 2, 3)) + 1e-6
    den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
    return 1 - (num / den).mean()


def mask_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def evaluate(model, loader, device, desc="eval"):
    model.eval()
    totals = {"intersection": 0.0, "union": 0.0, "tp": 0.0, "fp": 0.0, "fn": 0.0, "mae": 0.0, "n": 0}
    for batch in tqdm(loader, desc=desc, leave=False):
        x = batch["x"].to(device)
        y = batch["mask"].to(device)
        prob = torch.sigmoid(model(x)["mask"])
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


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ei_glass_seg/data")
    parser.add_argument("--run-dir", default="/root/autodl-tmp/ei_glass_seg/runs_rigorous")
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="rgb")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--train-count", type=int, default=1600)
    parser.add_argument("--val-count", type=int, default=400)
    parser.add_argument("--test-count", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.run_dir, exist_ok=True)
    run_name = f"{args.experiment}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = os.path.join(args.run_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    train_zip = os.path.join(args.data_dir, "train.zip")
    test_zip = os.path.join(args.data_dir, "test.zip")
    train_maps, train_all_keys = scan_zip(train_zip)
    test_maps, test_all_keys = scan_zip(test_zip)
    valid_dir = os.path.join(os.path.dirname(args.run_dir), "results_rigorous")
    train_all_keys = valid_keys(
        train_zip,
        train_maps,
        train_all_keys,
        os.path.join(valid_dir, "valid_train_keys.json"),
        require_aux=False,
    )
    test_keys = valid_keys(
        test_zip,
        test_maps,
        test_all_keys,
        os.path.join(valid_dir, "valid_test_keys.json"),
        require_aux=False,
    )
    train_keys, val_keys = make_train_val_keys(train_all_keys, args.train_count, args.val_count, args.seed)
    write_json(os.path.join(out_dir, "split.json"), {"seed": args.seed, "train_keys": train_keys, "val_keys": val_keys, "test_keys": test_keys})
    write_json(os.path.join(out_dir, "args.json"), vars(args))

    require_aux = args.experiment == "full"
    train_ds = RGBPZipSplit(train_zip, args.image_size, args.experiment, keys=train_keys, require_aux=require_aux)
    val_ds = RGBPZipSplit(train_zip, args.image_size, args.experiment, keys=val_keys, require_aux=False)
    test_ds = RGBPZipSplit(test_zip, args.image_size, args.experiment, keys=test_keys, limit=args.test_count, require_aux=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.experiment, args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(
        f"device={device} exp={args.experiment} train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} out={out_dir}",
        flush=True,
    )
    csv_path = os.path.join(out_dir, "val_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "iou", "precision", "recall", "f1", "mae"])
        writer.writeheader()

    best_iou = -1.0
    best_metrics = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        pbar = tqdm(train_loader, desc=f"{args.experiment} epoch {epoch}/{args.epochs}")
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

        metrics = evaluate(model, val_loader, device, desc="val")
        metrics["epoch"] = epoch
        metrics["loss"] = total_loss / max(seen, 1)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "iou", "precision", "recall", "f1", "mae"])
            writer.writerow(metrics)
        write_json(os.path.join(out_dir, "latest_val_metrics.json"), metrics)
        print(json.dumps(metrics, indent=2), flush=True)
        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            best_metrics = dict(metrics)
            torch.save({"model": model.state_dict(), "args": vars(args), "val_metrics": metrics}, os.path.join(out_dir, "best_val.pt"))

    ckpt = torch.load(os.path.join(out_dir, "best_val.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, device, desc="test")
    result = {"run": run_name, "experiment": args.experiment, "best_val": best_metrics, "test": test_metrics}
    write_json(os.path.join(out_dir, "final_test_metrics.json"), result)
    with open(os.path.join(out_dir, "done.txt"), "w", encoding="utf-8") as f:
        f.write("done\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
