"""IMPACT EXP-004: official nnU-Net v2 workflow for pneumothorax CT.

Converts the IMPACT 2.5-mm ``.npz`` cache into the official nnU-Net layout,
runs fingerprinting/planning/preprocessing, trains one 3D full-resolution
fold, and scores external validation inference. The test split is never
converted or evaluated.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

WORK = Path(r"D:\IMPACT_PT\cache_2p5mm")
SPLIT = Path(r"Z:\Model_data\PT_model_experiments\EXP001_SegResNet\patient_split.json")
DATASET_ROOT = Path(r"D:\IMPACT_PT\nnUNet")
DATASET_ID = 999
DATASET_NAME = "Dataset999_IMPACT_PT"


def load_cases(work: Path, split: Path) -> dict[str, list[str]]:
    if not split.is_file():
        raise FileNotFoundError(f"Missing patient split: {split}")
    pairs = json.loads(split.read_text(encoding="utf-8"))
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError("Unexpected or empty patient split JSON")
    names = {phase: sorted(k for k, v in pairs.items() if v == phase) for phase in ("train", "val", "test")}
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


def layout(root: Path) -> tuple[Path, Path, Path, Path]:
    raw = root / "nnUNet_raw" / DATASET_NAME
    return raw, root / "nnUNet_preprocessed", root / "nnUNet_results", raw / "imagesTs"


def write_nifti(array: np.ndarray, path: Path, label: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(array.astype(np.uint8 if label else np.float32), np.diag((2.5, 2.5, 2.5, 1.0)))
    image.set_data_dtype(np.uint8 if label else np.float32)
    nib.save(image, str(path))


def prepare_dataset(work: Path, split: Path, root: Path):
    names = load_cases(work, split)
    raw, preprocessed, results, external_val = layout(root)
    external_val_labels = root / "validation_labels"
    images_tr, labels_tr = raw / "imagesTr", raw / "labelsTr"
    for folder in (images_tr, labels_tr, external_val, external_val_labels):
        folder.mkdir(parents=True, exist_ok=True)
    for case in names["train"]:
        with np.load(work / f"{case}.npz") as data:
            write_nifti(data["image"], images_tr / f"{case}_0000.nii.gz")
            write_nifti(data["label"], labels_tr / f"{case}.nii.gz", label=True)
    for case in names["val"]:
        with np.load(work / f"{case}.npz") as data:
            write_nifti(data["image"], external_val / f"{case}_0000.nii.gz")
            write_nifti(data["label"], external_val_labels / f"{case}.nii.gz", label=True)
    dataset_json = {"channel_names": {"0": "CT"}, "labels": {"background": 0, "pneumothorax": 1},
                    "numTraining": len(names["train"]), "file_ending": ".nii.gz"}
    (raw / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n", encoding="utf-8")
    return names, raw, preprocessed, results, external_val_labels


def tool(name: str) -> list[str]:
    resolved = shutil.which(name)
    if resolved:
        return [resolved]
    modules = {"nnUNetv2_plan_and_preprocess": "nnunetv2.experiment_planning.plan_and_preprocess_entrypoints",
               "nnUNetv2_train": "nnunetv2.run.run_training",
               "nnUNetv2_predict": "nnunetv2.inference.predict_from_raw_data"}
    if name not in modules:
        raise FileNotFoundError(f"Could not locate {name}")
    return [sys.executable, "-m", modules[name]]


def run_tool(name: str, args: list[str], env: dict[str, str]):
    command = tool(name) + args
    print("[RUN]", " ".join(command), flush=True)
    subprocess.run(command, env=env, check=True)


def evaluate(prediction_dir: Path, labels_dir: Path, cases: list[str]):
    rows = []
    for case in cases:
        prediction = prediction_dir / f"{case}.nii.gz"
        if not prediction.is_file():
            raise FileNotFoundError(f"Missing prediction: {prediction}")
        pred = np.asanyarray(nib.load(str(prediction)).dataobj) > 0
        gt = np.asanyarray(nib.load(str(labels_dir / f"{case}.nii.gz")).dataobj) > 0
        denom = int(pred.sum()) + int(gt.sum())
        dice = 2 * int(np.logical_and(pred, gt).sum()) / denom if denom else 1.0
        rows.append({"case": case, "dice": round(dice, 6), "gt_voxels": int(gt.sum()), "pred_voxels": int(pred.sum())})
        print(f"[VAL] {case} Dice={dice:.4f}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "smoke", "train"), default="check")
    parser.add_argument("--work", type=Path, default=WORK); parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT); parser.add_argument("--fold", default="0")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.mode == "check":
        names = load_cases(args.work, args.split)
        import torch
        if not torch.cuda.is_available() and not args.allow_cpu:
            raise RuntimeError("CUDA is unavailable. Add --allow-cpu only for a local setup check.")
        import nnunetv2
        print(f"[CHECK OK] nnU-Net {getattr(nnunetv2, '__version__', 'installed')}; "
              f"device={'cuda' if torch.cuda.is_available() else 'cpu'}; "
              f"train={len(names['train'])}, val={len(names['val'])}, test={len(names['test'])} (held out)")
        return
    names, raw, preprocessed, results, external_val_labels = prepare_dataset(args.work, args.split, args.dataset_root)
    env = os.environ.copy(); env["nnUNet_raw"] = str(raw.parent)
    env["nnUNet_preprocessed"] = str(preprocessed); env["nnUNet_results"] = str(results); env["nnUNet_n_proc_DA"] = "2"
    run_tool("nnUNetv2_plan_and_preprocess", ["-d", str(DATASET_ID), "--verify_dataset_integrity"], env)
    if args.mode == "smoke":
        print("[SUCCESS] nnU-Net dataset conversion, fingerprinting, planning and preprocessing passed.")
        print("Next: run --mode train on the GPU VM."); return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; nnU-Net training is intentionally GPU-only here.")
    run_tool("nnUNetv2_train", [str(DATASET_ID), "3d_fullres", args.fold, "--npz"], env)
    prediction_dir = args.dataset_root / "validation_predictions"
    run_tool("nnUNetv2_predict", ["-i", str(raw / "imagesTs"), "-o", str(prediction_dir), "-d", str(DATASET_ID),
                                   "-c", "3d_fullres", "-f", args.fold], env)
    rows = evaluate(prediction_dir, external_val_labels, names["val"])
    (args.dataset_root / "validation_dice.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Outputs: {args.dataset_root}")


if __name__ == "__main__":
    main()
