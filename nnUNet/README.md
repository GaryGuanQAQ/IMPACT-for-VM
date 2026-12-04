# nnU-Net v2 — IMPACT pneumothorax baseline

This folder runs the official nnU-Net v2 workflow on the same 2.5-mm `.npz` cache and `patient_split.json` used by `SwinUNETR`.

1. Run `INSTALL_OFFLINE.bat` once.
2. Run `RUN_CHECK.bat`.
3. Run `RUN_SMOKE.bat` to convert the cache and let nnU-Net fingerprint, plan, and preprocess the dataset.
4. Run `RUN_TRAIN.bat` for fold 0 training and validation inference.

Defaults match the existing IMPACT VM layout:

- cache: `D:\IMPACT_PT\cache_2p5mm`
- split: `Z:\Model_data\PT_model_experiments\EXP001_SegResNet\patient_split.json`
- outputs: `D:\IMPACT_PT\nnUNet`

Override paths when needed:

```powershell
python impact_nnunet.py --mode smoke --work D:\IMPACT_PT\cache_2p5mm --split Z:\path\patient_split.json --dataset-root D:\IMPACT_PT\nnUNet
```

The runner exposes training cases to nnU-Net and uses validation cases only as external inference inputs. The test split is never converted or evaluated. The source paper is Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods (2021).

The wheel bundle contains the Python dependencies for Python 3.12. PyTorch is intentionally handled separately because the CUDA build is several gigabytes and must match the VM's installed NVIDIA driver/CUDA runtime. The existing repository CUDA wheel parts are CPython 3.14 and do not install into Python 3.12.
