# 3D TransUNet — IMPACT pneumothorax segmentation

This folder adds a 3D TransUNet experiment alongside SwinUNETR. It follows the published 3D design: a multi-scale CNN encoder, a ViT bottleneck for global context, and a U-Net decoder.

1. Run `INSTALL_OFFLINE.bat` once.
2. Run `RUN_CHECK.bat`.
3. Run `RUN_SMOKE.bat` for a one-epoch, two-step wiring test.
4. Run `RUN_TRAIN.bat` for the full training run.

Defaults match the existing IMPACT VM layout:

- cache: `D:\IMPACT_PT\cache_2p5mm`
- split: `Z:\Model_data\PT_model_experiments\EXP001_SegResNet\patient_split.json`
- outputs: `Z:\Model_data\PT_model_experiments\EXP003_TransUNet`

Override paths and run from PowerShell when needed:

```powershell
python impact_pt_transunet.py --mode smoke --work D:\IMPACT_PT\cache_2p5mm --split Z:\path\patient_split.json
```

Validation is evaluated after each epoch. The test split is checked for patient overlap but is never read. The model is initialized from scratch because the public ImageNet ViT checkpoint is 2D and is not a valid drop-in for this 3D CT input.

Reference: Chen et al., *TransUNet: Rethinking the U-Net architecture design for medical image segmentation through the lens of transformers*, Medical Image Analysis 103280 (2024), and the authors' 3D implementation.
