"""IMPACT EXP-003: 3D TransUNet for pneumothorax segmentation.

This compact 3D implementation follows the published TransUNet design: a CNN
encoder produces multi-scale features, a ViT bottleneck models long-range
context, and a U-Net decoder restores voxel resolution. It consumes the same
2.5-mm ``.npz`` cache and patient split as the SwinUNETR experiment.

Examples on the Windows GPU VM::

    python impact_pt_transunet.py --mode check
    python impact_pt_transunet.py --mode smoke
    python impact_pt_transunet.py --mode train --epochs 80

The held-out test split is never read by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORK = Path(r"D:\IMPACT_PT\cache_2p5mm")
SPLIT = Path(r"Z:\Model_data\PT_model_experiments\EXP001_SegResNet\patient_split.json")
OUTPUT = Path(r"Z:\Model_data\PT_model_experiments\EXP003_TransUNet")
SEED = 20261110
PATCH = (64, 64, 64)


def load_cases(work: Path, split: Path) -> dict[str, list[str]]:
    if not split.is_file():
        raise FileNotFoundError(f"Missing patient split: {split}")
    pairs = json.loads(split.read_text(encoding="utf-8"))
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError("Unexpected or empty patient split JSON")
    names = {phase: sorted(k for k, v in pairs.items() if v == phase)
             for phase in ("train", "val", "test")}
    for phase, cases in names.items():
        if not cases:
            raise ValueError(f"No {phase} cases in split")
    patients = {phase: {case.split("-")[0] for case in cases} for phase, cases in names.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = patients[a] & patients[b]
        if overlap:
            raise ValueError(f"Patient overlap in {a}/{b}: {sorted(overlap)}")
    for case in sum(names.values(), []):
        if not (work / f"{case}.npz").is_file():
            raise FileNotFoundError(f"Missing preprocessed case: {work / (case + '.npz')}")
    return names


class NPZCache:
    def __init__(self, work: Path, limit: int = 2):
        self.work = work
        self.items: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.limit = limit

    def get(self, case: str) -> tuple[np.ndarray, np.ndarray]:
        if case in self.items:
            self.items.move_to_end(case)
            return self.items[case]
        with np.load(self.work / f"{case}.npz") as data:
            image = data["image"].astype(np.float32)
            label = data["label"].astype(np.uint8)
        if image.ndim != 3 or label.shape != image.shape or not np.isfinite(image).all():
            raise ValueError(f"Invalid image/label arrays for {case}")
        if not np.isin(np.unique(label), [0, 1]).all():
            raise ValueError(f"Non-binary label for {case}")
        self.items[case] = (image, label)
        if len(self.items) > self.limit:
            self.items.popitem(last=False)
        return image, label


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True), nn.GELU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransUNet3D(nn.Module):
    """CNN encoder + ViT bottleneck + U-Net decoder for 3D volumes."""

    def __init__(self, base: int = 16, hidden: int = 256, layers: int = 4, heads: int = 8):
        super().__init__()
        self.enc1 = ConvBlock(1, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.token_in = nn.Conv3d(base * 8, hidden, 1)
        self.position = nn.Parameter(torch.zeros(1, 64, hidden))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers)
        self.token_out = nn.Conv3d(hidden, base * 8, 1)
        self.dec4 = ConvBlock(base * 8 + base * 8, base * 8)
        self.dec3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = ConvBlock(base * 2 + base, base)
        self.head = nn.Conv3d(base, 1, 1)

    @staticmethod
    def _up(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(F.max_pool3d(s1, 2))
        s3 = self.enc3(F.max_pool3d(s2, 2))
        s4 = self.enc4(F.max_pool3d(s3, 2))
        bottleneck = self.token_in(F.max_pool3d(s4, 2))
        shape = bottleneck.shape[2:]
        tokens = bottleneck.flatten(2).transpose(1, 2)
        if tokens.shape[1] > self.position.shape[1]:
            raise ValueError(f"Patch creates {tokens.shape[1]} transformer tokens; use a smaller patch")
        tokens = self.transformer(tokens + self.position[:, :tokens.shape[1]])
        bottleneck = tokens.transpose(1, 2).reshape(bottleneck.shape[0], -1, *shape)
        x = self.token_out(bottleneck)
        x = self.dec4(torch.cat((self._up(x, s4), s4), dim=1))
        x = self.dec3(torch.cat((self._up(x, s3), s3), dim=1))
        x = self.dec2(torch.cat((self._up(x, s2), s2), dim=1))
        x = self.dec1(torch.cat((self._up(x, s1), s1), dim=1))
        return self.head(x)


def patch_from_case(image: np.ndarray, mask: np.ndarray, rng: random.Random):
    size = np.array(PATCH)
    pads = [(0, max(0, int(s - v))) for v, s in zip(image.shape, size)]
    if any(p[1] for p in pads):
        image, mask = np.pad(image, pads), np.pad(mask, pads)
    shape = np.array(image.shape)
    if mask.any() and rng.random() < 0.7:
        foreground = np.argwhere(mask > 0)
        center = foreground[rng.randrange(len(foreground))]
        starts = [int(np.clip(center[d] - rng.randrange(int(size[d])), 0, shape[d] - size[d])) for d in range(3)]
    else:
        starts = [rng.randrange(int(shape[d] - size[d]) + 1) for d in range(3)]
    sub = tuple(slice(s, s + int(p)) for s, p in zip(starts, size))
    x, y = image[sub].copy(), mask[sub].copy()
    for axis in range(3):
        if rng.random() < 0.5:
            x, y = np.flip(x, axis=axis).copy(), np.flip(y, axis=axis).copy()
    return (torch.from_numpy(np.ascontiguousarray(x))[None, None].float(),
            torch.from_numpy(np.ascontiguousarray(y))[None, None].float())


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    dims = tuple(range(1, probability.ndim))
    intersection = (probability * target).sum(dims)
    denominator = probability.sum(dims) + target.sum(dims)
    return 1 - ((2 * intersection + 1) / (denominator + 1)).mean()


def predict_volume(model, image: np.ndarray, device: torch.device) -> np.ndarray:
    size = np.array(PATCH)
    pads = [(0, max(0, int(s - v))) for v, s in zip(image.shape, size)]
    padded = np.pad(image, pads, mode="constant")
    starts = [list(range(0, max(1, padded.shape[d] - int(size[d]) + 1), max(1, int(size[d] // 2)))) for d in range(3)]
    for d in range(3):
        last = padded.shape[d] - int(size[d])
        if starts[d][-1] != last:
            starts[d].append(last)
    logits, counts = np.zeros(padded.shape, np.float32), np.zeros(padded.shape, np.float32)
    model.eval()
    with torch.inference_mode():
        for z in starts[0]:
            for y in starts[1]:
                for x in starts[2]:
                    patch = padded[z:z + size[0], y:y + size[1], x:x + size[2]]
                    tensor = torch.from_numpy(np.ascontiguousarray(patch))[None, None].to(device)
                    context = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
                    with context:
                        pred = model(tensor)
                    pred = pred.float().cpu().numpy()[0, 0]
                    logits[z:z + size[0], y:y + size[1], x:x + size[2]] += pred
                    counts[z:z + size[0], y:y + size[1], x:x + size[2]] += 1
    return (logits / np.maximum(counts, 1))[tuple(slice(0, int(v)) for v in image.shape)]


def evaluate(model, cases, cache, device, limit=None):
    rows = []
    selected = cases if limit is None else cases[:limit]
    for index, case in enumerate(selected, 1):
        image, label = cache.get(case)
        pred, gt = predict_volume(model, image, device) > 0, label.astype(bool)
        denom = int(pred.sum()) + int(gt.sum())
        score = 2 * int(np.logical_and(pred, gt).sum()) / denom if denom else 1.0
        rows.append({"case": case, "dice": round(score, 6), "gt_voxels": int(gt.sum()), "pred_voxels": int(pred.sum())})
        print(f"[VAL {index}/{len(selected)}] {case} Dice={score:.4f}", flush=True)
    return rows


def write_rows(path: Path, rows: list[dict], append=False):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not append or handle.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def train(names, work, output, mode, epochs, steps, lr, allow_cpu):
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError("CUDA is unavailable. Use the GPU VM or add --allow-cpu for a slow wiring test.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    cache, model = NPZCache(work), TransUNet3D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = random.Random(SEED)
    output.mkdir(parents=True, exist_ok=True)
    latest, bestfile = output / "latest_model.pt", output / "best_model.pt"
    start, best = 1, -1.0
    if mode != "smoke" and latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"]); scaler.load_state_dict(state["scaler"])
        start, best = int(state["epoch"]) + 1, float(state["best_val_dice"])
        print(f"[RESUME] epoch={start} best={best:.4f}")
    if mode == "smoke":
        epochs, steps = 1, 2
    print(f"[GPU] {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"[MODE] {mode}; train={len(names['train'])}, val={len(names['val'])}, test={len(names['test'])} (test held out)")
    for epoch in range(start, epochs + 1):
        model.train(); losses = []
        for step in range(steps):
            image, label = cache.get(rng.choice(names["train"]))
            x, y = patch_from_case(image, label, rng); x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
            with context:
                logits = model(x)
                loss = dice_loss(logits, y) + F.binary_cross_entropy_with_logits(logits, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            losses.append(float(loss.detach().cpu()))
            print(f"[TRAIN epoch={epoch} step={step + 1}/{steps}] loss={losses[-1]:.4f}", flush=True)
        scores = evaluate(model, names["val"], cache, device, limit=1 if mode == "smoke" else None)
        val = float(np.mean([row["dice"] for row in scores]))
        print(f"[EPOCH {epoch}/{epochs}] mean_loss={np.mean(losses):.4f} val_dice={val:.4f}", flush=True)
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "best_val_dice": max(best, val)}, latest)
        if val > best:
            best = val
            torch.save({"epoch": epoch, "model": model.state_dict(), "val_dice": val}, bestfile)
            write_rows(output / "best_val_per_case.csv", scores)
        write_rows(output / "train_history.csv", [{"epoch": epoch, "train_loss": round(float(np.mean(losses)), 6),
                                                     "val_dice": round(val, 6)}], append=True)
    print(f"[DONE] Outputs: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("check", "smoke", "train"), default="check")
    parser.add_argument("--work", type=Path, default=WORK); parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--output", type=Path, default=OUTPUT); parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--steps-per-epoch", type=int, default=24); parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args(); names = load_cases(args.work, args.split)
    if args.mode == "check":
        if not torch.cuda.is_available() and not args.allow_cpu:
            raise RuntimeError("CUDA is unavailable. Add --allow-cpu only for a slow local wiring check.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = TransUNet3D().to(device).eval()
        with torch.inference_mode(): output = model(torch.zeros((1, 1, *PATCH), device=device))
        print(f"[CHECK OK] {len(sum(names.values(), []))} cases; device={device}; output={tuple(output.shape)}")
        print("Next: run --mode smoke, then --mode train"); return
    train(names, args.work, args.output, args.mode, args.epochs, args.steps_per_epoch, args.lr, args.allow_cpu)


if __name__ == "__main__":
    main()
