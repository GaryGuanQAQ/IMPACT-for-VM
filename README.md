# IMPACT-for-VM

Impact project coding.

## Pretrained 3D segmentation

The offline, pretrained MONAI SwinUNETR workflow is in [`pretrained_model`](pretrained_model/README.md). It includes Windows launchers for selecting original images and annotations, creating a patient-safe train/validation/test split, fine-tuning the pretrained CT encoder, and evaluating the final held-out test set.
