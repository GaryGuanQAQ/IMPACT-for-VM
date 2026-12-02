# IMPACT pretrained SwinUNETR (offline Windows VM)

This folder fine-tunes the official MONAI self-supervised SwinUNETR CT encoder for binary 3D pneumothorax segmentation. The encoder checkpoint was pretrained on 5,050 CT scans. The workflow is designed for a Windows VM without internet access.

## What is included

- `weights/model_swinvit.pt`: official MONAI self-supervised CT encoder.
- `wheels/`: pinned Python 3.12 Windows CUDA wheels for offline installation. The 2.45 GB PyTorch wheel is stored as three verified parts because GitHub LFS has a per-file size limit; installation reassembles it automatically.
- `INSTALL_OFFLINE.bat`: creates an isolated environment and installs only from `wheels`.
- `RUN_1_SELECT_AND_PREPARE.bat`: graphical folder selection, pairing, patient-safe split and 2.5 mm cache creation.
- `RUN_2_SMOKE_TEST.bat`: checks the GPU/checkpoint and runs two training steps plus one validation case.
- `RUN_3_TRAIN.bat`: resumes or starts the 80-epoch fine-tuning run.
- `RUN_4_FINAL_TEST.bat`: evaluates the held-out test split after model selection is complete.

## Expected data

Use two folders containing matching 3D volumes. Supported formats are `.nrrd`, `.nii.gz`, `.nii`, `.mha` and `.mhd`.

```text
original_images/CASE001.nrrd
annotations/CASE001.nrrd
```

Annotation suffixes such as `CASE001_mask.nrrd`, `CASE001_label.nrrd` and `CASE001_seg.nrrd` are also recognised. Labels are converted to binary (`value > 0`). Preparation stops on missing or duplicate pairs instead of silently training on the wrong annotation.

If one patient has multiple scans, enter a patient-ID regular expression when prompted. For example, cases `P012_scan1` and `P012_scan2` can use `^(P\d+)_`. This keeps every scan from a patient in one split and prevents leakage.

## VM instructions

1. Pull the repository with Git LFS enabled. Confirm that `weights/model_swinvit.pt` is about 411 MB, not a tiny text pointer.
2. Install Python with the repository's `python-3.12.9-amd64.exe` if Python 3.12 is absent.
3. Double-click `INSTALL_OFFLINE.bat`.
4. Double-click `RUN_1_SELECT_AND_PREPARE.bat` and choose the original images, annotations and a preparation output folder.
5. Review `dataset_manifest.json`. It records the exact train/validation/test assignment. Do not regenerate it between experiments.
6. Run `RUN_2_SMOKE_TEST.bat`. Continue only after `[SMOKE OK]`.
7. Run `RUN_3_TRAIN.bat`. Re-running it resumes from `latest_model.pt`.
8. Keep the test set untouched while changing settings. Run `RUN_4_FINAL_TEST.bat` once the final approach is chosen.

## IMPACT FirstScans GPU VM configuration

The configured launchers use these paths:

```text
Original scans:  Z:\Model_data\thorax_data_nrrd_converted_FirstScans
Annotations:     Z:\Model_data\Segmentation_firstscans_20261110
Experiment:      Z:\Model_data\EXP003_SwinUNETR_Pretrained_FirstScans
```

Pairing uses only the leading twelve-digit scan identifier: six digits, a
hyphen, and six digits (`000297-000002`). Everything after that identifier is
ignored, so annotation names such as `000297-000002.first scan.seg.nrrd`,
`000297-000002 first scan.nrrd`, and `000297-000002. first scan.nrrd` all pair
with `000297-000002.nrrd`. Original scans without an annotation are ignored.
The first six digits are used as the patient group, so all scans from the same
patient remain in one split.

For this VM, run the following files in order:

1. `INSTALL_OFFLINE.bat` once.
2. `RUN_VM_1_PREPARE_AND_SMOKE.bat` to create the fixed split and run a short GPU test.
3. `RUN_VM_2_TRAIN.bat` to train or resume the model.
4. `RUN_VM_3_FINAL_TEST.bat` only after training/model choices are final.

Final held-out predictions are written to:

```text
Z:\Model_data\EXP003_SwinUNETR_Pretrained_FirstScans\test_results\predicted_nrrd
```

Each predicted segmentation uses the original CT's size, spacing, origin and
direction and is named like `000297-000002.pred.seg.nrrd`.

The default patient split is 70% training, 15% validation and 15% held-out test, using a fixed seed. With only about 40 labelled scans, results will have high variance; after the first end-to-end run, grouped cross-validation should be considered for a more stable estimate.

## Training choices for the small dataset

- Loads and verifies the pretrained Swin transformer encoder rather than trusting a success message.
- Freezes the encoder for the first five epochs to reduce early destruction of pretrained features.
- Samples 75% of training patches around foreground annotation voxels.
- Uses flips and mild intensity augmentation.
- Uses mixed precision, gradient checkpointing and 64 x 64 x 64 patches for a 12 GB-class GPU.
- Selects checkpoints using validation Dice; training never reads the test cases.

## Command-line use

All batch files call `train_swinunetr.py`; the same operations can be scripted:

```bat
.venv\Scripts\python.exe train_swinunetr.py prepare --images D:\images --labels D:\labels --output D:\IMPACT_prepared
.venv\Scripts\python.exe train_swinunetr.py check --manifest D:\IMPACT_prepared\dataset_manifest.json
.venv\Scripts\python.exe train_swinunetr.py train --manifest D:\IMPACT_prepared\dataset_manifest.json --output D:\IMPACT_model --epochs 80
```

The preprocessing cache clips CT values to -1000..500 HU, rescales them to 0..1 and resamples image/label pairs to 2.5 mm isotropic spacing. Original image and label paths remain recorded in the manifest.

## Important limitation

The current preparation workflow assumes that each annotation is already geometrically registered to its CT. A mismatched annotation is nearest-neighbour resampled onto the CT grid. Visual QC of overlays is still required before training. Once the final IMPACT folder and filename conventions are agreed, the pairing and patient-ID rules can be specialised further.
