# IMPACT-for-VM

# IMPACT-for-VM

Windows GPU VM bundles for the IMPACT pneumothorax segmentation experiments.

## Pretrained 3D segmentation

The offline, pretrained MONAI SwinUNETR workflow is in [`pretrained_model`](pretrained_model/README.md). It includes Windows launchers for selecting original images and annotations, creating a patient-safe train/validation/test split, fine-tuning the pretrained CT encoder, and evaluating the final held-out test set.

## Model folders

- `SwinUNETR/` - pretrained MONAI SwinUNETR experiment.
- `nnUNet/` - official nnU-Net v2 dataset conversion, planning, preprocessing, training and validation inference.
- `TransUNet/` - 3D TransUNet-style CNN encoder + ViT bottleneck + U-Net decoder.

Each new model folder contains click-to-run setup, check, smoke-test and training batch files. Both use the same `D:\IMPACT_PT\cache_2p5mm` cache and patient split defaults as SwinUNETR and keep the test split held out.

The repository contains shared Python dependency wheels and a model-specific nnU-Net wheel bundle. PyTorch must be installed as a CUDA-enabled build matching the VM's Python version and NVIDIA driver; the existing tracked CUDA wheel parts are CPython 3.14, while the bundled Python installer and model-specific wheels target Python 3.12.
