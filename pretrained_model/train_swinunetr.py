"""Offline-friendly IMPACT SwinUNETR preparation, training and evaluation.

The test split is created during ``prepare`` but is never read by ``check``,
``smoke`` or ``train``. Run ``test`` only once the model choice is final.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_SUFFIXES = (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd")
LABEL_SUFFIXES = (
    ".first scan.seg",
    "_first_scan_seg",
    "_mask",
    "-mask",
    "_label",
    "-label",
    "_seg",
    "-seg",
    ".seg",
    "_annotation",
)
DEFAULT_SEED = 20261110
IMPACT_CASE_ID_PATTERN = re.compile(r"^(\d{6}-\d{6})")


def strip_medical_suffix(name: str) -> str:
    lower = name.lower()
    for suffix in SUPPORTED_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def normalise_case_id(path: Path, is_label: bool = False) -> str:
    case_id = strip_medical_suffix(path.name).strip()
    # IMPACT filenames are not consistent after the numeric scan identifier
    # (for example, " first scan", ". first scan", or ".first scan.seg").
    # Pair on the stable leading identifier and ignore all later description.
    impact_match = IMPACT_CASE_ID_PATTERN.match(case_id)
    if impact_match:
        return impact_match.group(1)
    if is_label:
        lowered = case_id.lower()
        for suffix in LABEL_SUFFIXES:
            if lowered.endswith(suffix):
                case_id = case_id[: -len(suffix)]
                break
    return case_id


def discover(folder: Path, is_label: bool = False) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    result: dict[str, Path] = {}
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if not any(path.name.lower().endswith(s) for s in SUPPORTED_SUFFIXES):
            continue
        case_id = normalise_case_id(path, is_label=is_label)
        key = case_id.casefold()
        if key in result:
            raise ValueError(
                f"Duplicate case ID '{case_id}' from:\n  {result[key]}\n  {path}\n"
                "Rename one file so each case has a unique filename."
            )
        result[key] = path.resolve()
    if not result:
        raise ValueError(f"No supported medical images found in {folder}")
    return result


def pair_cases(images_dir: Path, labels_dir: Path) -> list[dict[str, str]]:
    images = discover(images_dir)
    labels = discover(labels_dir, is_label=True)
    missing_images = sorted(set(labels) - set(images))
    if missing_images:
        raise ValueError(
            "Annotations without matching original scans: " + ", ".join(missing_images[:20])
        )
    ignored = len(images) - len(labels)
    if ignored:
        print(f"[PAIRING] Ignoring {ignored} original scans that do not yet have annotations")
    return [
        {
            "case_id": normalise_case_id(images[key]),
            "image": str(images[key]),
            "label": str(labels[key]),
        }
        for key in sorted(labels)
    ]


def patient_id(case_id: str, patient_regex: str | None) -> str:
    if not patient_regex:
        return case_id
    match = re.search(patient_regex, case_id)
    if not match:
        raise ValueError(f"Case '{case_id}' does not match --patient-regex {patient_regex!r}")
    if "patient" in match.groupdict():
        return match.group("patient")
    if match.groups():
        return match.group(1)
    return match.group(0)


def split_cases(
    cases: list[dict[str, str]],
    seed: int,
    train_fraction: float,
    val_fraction: float,
    patient_regex: str | None,
) -> list[dict[str, str]]:
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1):
        raise ValueError("Train and validation fractions must be between 0 and 1")
    if train_fraction + val_fraction >= 1:
        raise ValueError("Train + validation fractions must be less than 1")
    groups: dict[str, list[dict[str, str]]] = {}
    for case in cases:
        pid = patient_id(case["case_id"], patient_regex)
        case["patient_id"] = pid
        groups.setdefault(pid, []).append(case)
    patients = sorted(groups)
    if len(patients) < 3:
        raise ValueError("At least three distinct patients are required for train/val/test")
    random.Random(seed).shuffle(patients)
    n = len(patients)
    n_train = min(n - 2, max(1, round(n * train_fraction)))
    n_val = min(n - n_train - 1, max(1, round(n * val_fraction)))
    phase_by_patient = {p: "train" for p in patients[:n_train]}
    phase_by_patient.update({p: "val" for p in patients[n_train : n_train + n_val]})
    phase_by_patient.update({p: "test" for p in patients[n_train + n_val :]})
    output = []
    for pid in patients:
        for case in groups[pid]:
            case["split"] = phase_by_patient[pid]
            output.append(case)
    return sorted(output, key=lambda x: x["case_id"].casefold())


def same_geometry(a: Any, b: Any, tolerance: float = 1e-4) -> bool:
    attrs = ("GetSize", "GetSpacing", "GetOrigin", "GetDirection")
    for attr in attrs:
        av, bv = np.asarray(getattr(a, attr)()), np.asarray(getattr(b, attr)())
        if av.shape != bv.shape or not np.allclose(av, bv, atol=tolerance, rtol=0):
            return False
    return True


def preprocess_case(case: dict[str, str], cache_dir: Path, spacing: float) -> dict[str, Any]:
    import SimpleITK as sitk

    image = sitk.ReadImage(case["image"], sitk.sitkFloat32)
    label = sitk.ReadImage(case["label"])
    if image.GetDimension() != 3 or label.GetDimension() != 3:
        raise ValueError(f"{case['case_id']}: image and label must both be 3D")
    image = sitk.DICOMOrient(image, "LPS")
    label = sitk.DICOMOrient(label, "LPS")
    if not same_geometry(image, label):
        label = sitk.Resample(label, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    reference = make_resampling_reference(image, spacing, sitk.sitkFloat32)
    image = sitk.Resample(image, reference, sitk.Transform(), sitk.sitkLinear, -1000.0)
    label = sitk.Resample(label, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    image_array = sitk.GetArrayFromImage(image).astype(np.float32)
    image_array = np.clip(image_array, -1000.0, 500.0)
    image_array = (image_array + 1000.0) / 1500.0
    label_array = (sitk.GetArrayFromImage(label) > 0).astype(np.uint8)
    if image_array.shape != label_array.shape or not np.isfinite(image_array).all():
        raise ValueError(f"{case['case_id']}: invalid preprocessed arrays")
    destination = cache_dir / f"{case['case_id']}.npz"
    np.savez_compressed(destination, image=image_array, label=label_array)
    updated = dict(case)
    updated.update(
        {
            "cache": str(destination.resolve()),
            "shape_zyx": list(image_array.shape),
            "positive_voxels": int(label_array.sum()),
        }
    )
    return updated


def make_resampling_reference(image: Any, spacing: float, pixel_id: int):
    import SimpleITK as sitk

    old_size = np.asarray(image.GetSize(), dtype=float)
    old_spacing = np.asarray(image.GetSpacing(), dtype=float)
    new_spacing = np.asarray([spacing] * 3, dtype=float)
    new_size = np.maximum(1, np.rint(old_size * old_spacing / new_spacing)).astype(int)
    reference = sitk.Image([int(value) for value in new_size], pixel_id)
    reference.SetSpacing(tuple(float(value) for value in new_spacing))
    reference.SetOrigin(image.GetOrigin())
    reference.SetDirection(image.GetDirection())
    return reference


def save_prediction_nrrd(
    prediction: np.ndarray,
    original_image_path: str,
    destination: Path,
    spacing: float,
) -> None:
    """Write a cached-space prediction on the original CT voxel grid."""
    import SimpleITK as sitk

    original = sitk.ReadImage(original_image_path)
    oriented = sitk.DICOMOrient(original, "LPS")
    reference = make_resampling_reference(oriented, spacing, sitk.sitkUInt8)
    if tuple(reversed(reference.GetSize())) != prediction.shape:
        raise ValueError(
            f"Prediction shape {prediction.shape} does not match preprocessing grid "
            f"{tuple(reversed(reference.GetSize()))}"
        )
    prediction_image = sitk.GetImageFromArray(prediction.astype(np.uint8))
    prediction_image.CopyInformation(reference)
    restored = sitk.Resample(
        prediction_image,
        original,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(restored, str(destination), True)


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def command_prepare(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / "cache_2p5mm"
    cache_dir.mkdir(exist_ok=True)
    cases = pair_cases(args.images, args.labels)
    cases = split_cases(cases, args.seed, args.train_fraction, args.val_fraction, args.patient_regex)
    print(f"[PAIRING] {len(cases)} image/label pairs")
    prepared = []
    for index, case in enumerate(cases, 1):
        print(f"[PREPARE {index}/{len(cases)}] {case['case_id']}", flush=True)
        prepared.append(preprocess_case(case, cache_dir, args.spacing))
    payload = {
        "format_version": 1,
        "created_by": "IMPACT pretrained_model/train_swinunetr.py",
        "seed": args.seed,
        "spacing_mm": [args.spacing] * 3,
        "intensity_window_hu": [-1000, 500],
        "patient_regex": args.patient_regex,
        "cases": prepared,
    }
    manifest = output / "dataset_manifest.json"
    write_manifest(manifest, payload)
    print_split_summary(payload)
    print(f"[READY] {manifest}")


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format_version") != 1 or not isinstance(payload.get("cases"), list):
        raise ValueError("Unsupported or malformed dataset manifest")
    return payload


def print_split_summary(payload: dict[str, Any]) -> None:
    for phase in ("train", "val", "test"):
        selected = [c for c in payload["cases"] if c["split"] == phase]
        patients = {c["patient_id"] for c in selected}
        positive = sum(int(c.get("positive_voxels", 0) > 0) for c in selected)
        print(f"[SPLIT] {phase}: {len(selected)} cases, {len(patients)} patients, {positive} positive masks")


class NPZCache:
    def __init__(self, limit: int = 3):
        self.limit = limit
        self.items: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        key = case["case_id"]
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        path = Path(case["cache"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing cache for {key}: {path}")
        with np.load(path) as data:
            image = data["image"].astype(np.float32)
            label = data["label"].astype(np.uint8)
        if image.ndim != 3 or image.shape != label.shape or not np.isfinite(image).all():
            raise ValueError(f"Invalid cache arrays for {key}")
        if not np.isin(np.unique(label), (0, 1)).all():
            raise ValueError(f"Non-binary label in {key}")
        self.items[key] = (image, label)
        if len(self.items) > self.limit:
            self.items.popitem(last=False)
        return image, label


def sample_patch(
    image: np.ndarray, label: np.ndarray, patch_size: tuple[int, int, int], rng: random.Random
):
    import torch

    size = np.asarray(patch_size)
    pads = [(0, max(0, int(wanted - current))) for current, wanted in zip(image.shape, size)]
    if any(pad[1] for pad in pads):
        image = np.pad(image, pads, mode="constant", constant_values=0)
        label = np.pad(label, pads, mode="constant", constant_values=0)
    shape = np.asarray(image.shape)
    if label.any() and rng.random() < 0.75:
        foreground = np.argwhere(label > 0)
        centre = foreground[rng.randrange(len(foreground))]
        starts = [
            int(np.clip(centre[d] - rng.randrange(int(size[d])), 0, shape[d] - size[d]))
            for d in range(3)
        ]
    else:
        starts = [rng.randrange(int(shape[d] - size[d]) + 1) for d in range(3)]
    slices = tuple(slice(start, start + int(width)) for start, width in zip(starts, size))
    x, y = image[slices].copy(), label[slices].copy()
    for dimension in range(3):
        if rng.random() < 0.5:
            x, y = np.flip(x, dimension).copy(), np.flip(y, dimension).copy()
    if rng.random() < 0.5:
        x = np.clip(x * rng.uniform(0.9, 1.1) + rng.uniform(-0.03, 0.03), 0, 1)
    x_tensor = torch.from_numpy(np.ascontiguousarray(x))[None, None].float()
    y_tensor = torch.from_numpy(np.ascontiguousarray(y))[None, None].float()
    return x_tensor, y_tensor


def make_model(feature_size: int = 48):
    from monai.networks.nets import SwinUNETR

    return SwinUNETR(
        img_size=(64, 64, 64),
        in_channels=1,
        out_channels=1,
        feature_size=feature_size,
        use_checkpoint=True,
        spatial_dims=3,
    )


def load_pretrained_encoder(model: Any, checkpoint_path: Path) -> dict[str, int]:
    import torch

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a state dictionary")
    target = model.state_dict()
    compatible = {}
    for raw_key, value in state.items():
        key = raw_key.removeprefix("module.")
        key = key.replace("swin_vit.", "swinViT.")
        if not key.startswith("swinViT."):
            key = "swinViT." + key
        # MONAI renamed the MLP sublayers after the original SSL release.
        key = key.replace(".mlp.fc1.", ".mlp.linear1.")
        key = key.replace(".mlp.fc2.", ".mlp.linear2.")
        if key in target and getattr(value, "shape", None) == target[key].shape:
            compatible[key] = value
    encoder_keys = [key for key in compatible if key.startswith("swinViT.")]
    if not encoder_keys or "swinViT.patch_embed.proj.weight" not in compatible:
        raise RuntimeError("Checkpoint is not compatible with this SwinUNETR encoder")
    before = model.swinViT.patch_embed.proj.weight.detach().clone()
    model.load_state_dict(compatible, strict=False)
    after = model.swinViT.patch_embed.proj.weight.detach()
    if torch.equal(before, after):
        raise RuntimeError("Pretrained encoder verification failed: patch embedding did not change")
    return {"matched_tensors": len(compatible), "encoder_tensors": len(encoder_keys)}


def validate_environment(args: argparse.Namespace, payload: dict[str, Any], include_test: bool = False):
    import torch
    import monai
    import SimpleITK

    phases = ("train", "val", "test") if include_test else ("train", "val")
    selected = [case for case in payload["cases"] if case["split"] in phases]
    if not selected:
        raise ValueError("Manifest has no usable cases")
    patients = {phase: {c["patient_id"] for c in payload["cases"] if c["split"] == phase} for phase in phases}
    for left in phases:
        for right in phases:
            if left < right and patients[left] & patients[right]:
                raise ValueError(f"Patient leakage between {left} and {right}")
    for case in selected:
        if not Path(case["cache"]).is_file():
            raise FileNotFoundError(f"Missing cache: {case['cache']}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available to PyTorch")
    model = make_model(args.feature_size)
    result = load_pretrained_encoder(model, args.weights)
    print(f"[VERSIONS] torch={torch.__version__}, MONAI={monai.__version__}, SimpleITK={SimpleITK.Version_VersionString()}")
    print(f"[GPU] {torch.cuda.get_device_name(0)}")
    print(f"[PRETRAINED] matched {result['encoder_tensors']} encoder tensors ({result['matched_tensors']} total)")
    return model


def evaluate(
    model: Any,
    cases: list[dict[str, Any]],
    cache: NPZCache,
    device: Any,
    patch_size,
    limit=None,
    prediction_dir: Path | None = None,
    prediction_spacing: float = 2.5,
):
    import torch
    from monai.inferers import sliding_window_inference

    model.eval()
    rows = []
    selected = cases if limit is None else cases[:limit]
    with torch.inference_mode():
        for index, case in enumerate(selected, 1):
            image, label = cache.get(case)
            x = torch.from_numpy(image)[None, None]
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = sliding_window_inference(
                    x, patch_size, 1, model, overlap=0.5, sw_device=device, device=torch.device("cpu")
                )
            prediction = torch.sigmoid(logits[0, 0].float()).numpy() >= 0.5
            truth = label.astype(bool)
            denominator = int(prediction.sum()) + int(truth.sum())
            dice = 2 * int(np.logical_and(prediction, truth).sum()) / denominator if denominator else 1.0
            row = {
                "case_id": case["case_id"],
                "dice": round(dice, 6),
                "gt_voxels": int(truth.sum()),
                "pred_voxels": int(prediction.sum()),
            }
            if prediction_dir is not None:
                prediction_path = prediction_dir / f"{case['case_id']}.pred.seg.nrrd"
                save_prediction_nrrd(
                    prediction,
                    case["image"],
                    prediction_path,
                    prediction_spacing,
                )
                row["prediction_nrrd"] = str(prediction_path.resolve())
            rows.append(row)
            print(f"[EVAL {index}/{len(selected)}] {case['case_id']} Dice={dice:.4f}", flush=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not append or handle.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def command_check(args: argparse.Namespace) -> None:
    payload = load_manifest(args.manifest)
    print_split_summary(payload)
    validate_environment(args, payload)
    print("[CHECK OK] Data, split, GPU and pretrained encoder are ready. Next run RUN_2_SMOKE_TEST.bat")


def command_train(args: argparse.Namespace) -> None:
    import torch
    from monai.losses import DiceCELoss

    payload = load_manifest(args.manifest)
    model = validate_environment(args, payload)
    cases = {phase: [c for c in payload["cases"] if c["split"] == phase] for phase in ("train", "val")}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    model = model.to(device)
    patch_size = tuple(args.patch_size)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = NPZCache()
    criterion = DiceCELoss(sigmoid=True, lambda_dice=1.0, lambda_ce=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    epochs, steps = (1, 2) if args.smoke else (args.epochs, args.steps_per_epoch)
    latest, best_path = output / "latest_model.pt", output / "best_model.pt"
    start_epoch, best = 1, -1.0
    if not args.smoke and latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best = int(state["epoch"]) + 1, float(state["best_val_dice"])
        rng.setstate(state["rng_state"])
        print(f"[RESUME] epoch={start_epoch}, best validation Dice={best:.4f}")
    for epoch in range(start_epoch, epochs + 1):
        freeze = epoch <= args.freeze_encoder_epochs
        for parameter in model.swinViT.parameters():
            parameter.requires_grad = not freeze
        model.train()
        losses = []
        started = time.time()
        for step in range(steps):
            case = rng.choice(cases["train"])
            x, y = sample_patch(*cache.get(case), patch_size, rng)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            if args.smoke or (step + 1) % 5 == 0:
                print(f"[TRAIN {epoch}:{step + 1}/{steps}] loss={losses[-1]:.4f}", flush=True)
        rows = evaluate(model, cases["val"], cache, device, patch_size, limit=1 if args.smoke else None)
        mean_dice = float(np.mean([row["dice"] for row in rows]))
        mean_loss = float(np.mean(losses))
        print(f"[EPOCH {epoch}/{epochs}] loss={mean_loss:.4f} val_dice={mean_dice:.4f} sec={time.time()-started:.0f}")
        if args.smoke:
            continue
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_dice": max(best, mean_dice),
            "rng_state": rng.getstate(),
            "manifest": str(args.manifest.resolve()),
        }
        torch.save(state, latest)
        write_csv(
            output / "training_history.csv",
            [{"epoch": epoch, "train_loss": round(mean_loss, 6), "val_dice": round(mean_dice, 6)}],
            append=True,
        )
        if mean_dice > best:
            best = mean_dice
            torch.save({"epoch": epoch, "model": model.state_dict(), "val_dice": best}, best_path)
            write_csv(output / "best_validation_cases.csv", rows)
            print(f"[BEST] saved {best_path}")
    if args.smoke:
        print("[SMOKE OK] Forward, backward and validation inference completed; no model was saved.")
    else:
        print("[TRAINING COMPLETE] Test cases were not accessed.")


def command_test(args: argparse.Namespace) -> None:
    import torch

    payload = load_manifest(args.manifest)
    model = validate_environment(args, payload, include_test=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda")
    model = model.to(device)
    test_cases = [case for case in payload["cases"] if case["split"] == "test"]
    output = args.output.resolve()
    rows = evaluate(
        model,
        test_cases,
        NPZCache(),
        device,
        tuple(args.patch_size),
        prediction_dir=output / "predicted_nrrd",
        prediction_spacing=float(payload["spacing_mm"][0]),
    )
    write_csv(output / "held_out_test_cases.csv", rows)
    summary = {"mean_test_dice": float(np.mean([row["dice"] for row in rows])), "cases": len(rows)}
    (output / "held_out_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[TEST] mean Dice={summary['mean_test_dice']:.4f}; results saved to {output}")


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    default_weights = Path(__file__).resolve().parent / "weights" / "model_swinvit.pt"
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--feature-size", type=int, default=48)
    parser.add_argument("--patch-size", type=int, nargs=3, default=(64, 64, 64), metavar=("Z", "Y", "X"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Pair, split and preprocess image/label folders")
    prepare.add_argument("--images", type=Path, required=True)
    prepare.add_argument("--labels", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--patient-regex", help="Regex with patient in group 1 or named group 'patient'")
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--train-fraction", type=float, default=0.70)
    prepare.add_argument("--val-fraction", type=float, default=0.15)
    prepare.add_argument("--spacing", type=float, default=2.5)
    prepare.set_defaults(func=command_prepare)
    check = subparsers.add_parser("check", help="Validate cached data, GPU and pretrained weights")
    add_runtime_arguments(check)
    check.set_defaults(func=command_check)
    train = subparsers.add_parser("train", help="Fine-tune without touching the held-out test split")
    add_runtime_arguments(train)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=80)
    train.add_argument("--steps-per-epoch", type=int, default=24)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--freeze-encoder-epochs", type=int, default=5)
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--smoke", action="store_true")
    train.set_defaults(func=command_train)
    test = subparsers.add_parser("test", help="Evaluate the final model once on held-out test cases")
    add_runtime_arguments(test)
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    test.set_defaults(func=command_test)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except Exception as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
