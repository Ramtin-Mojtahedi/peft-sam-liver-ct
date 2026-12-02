# Segment Anything Model in Medical Imaging

Companion to the chapter by Ramtin Mojtahedi. Start here for the box-prompted MedSAM example. All commands below run from this folder, independently of the training scripts elsewhere in the repository.

## Demo data

[synthetic_ct.nii](data/synthetic_ct.nii) is a seven-slice, signed 16-bit CT phantom. It contains an ellipsoid with lower attenuation than the surrounding tissue and a nearby high-attenuation structure. The [prompt table](data/boxes.csv) gives one box on each of the three target slices. Coordinates use native, zero-based pixels: x follows columns and y follows rows. The slice index follows the SimpleITK array order. The phantom and prompts contain no patient information.

| Property | Value |
|---|---|
| Width × height × slices | 96 × 72 × 7 |
| Voxel spacing (x, y, z) | 0.8 × 0.9 × 2.5 mm |
| Origin in SimpleITK patient coordinates | (12, −20, 35) mm |
| Target slices | 2, 3, 4 |
| CT display window | −160 to 240 HU |

## Install and run

Use Python 3.10 and Git in an isolated environment. From the repository root, change to `chapter-demo`. Install the dependencies and run the independent file and geometry checks:

```bash
python -m pip install -r requirements.txt
python check_example.py
```

The check uses known test masks. It places 6, 9 and 12 foreground voxels on slices 2, 3 and 4 and verifies the position after reopening the volume. Those counts describe the test masks only.

For CPU inference, install the following PyTorch pair and check out the version of [MedSAM](https://github.com/bowang-lab/MedSAM) used by the example:

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/bowang-lab/MedSAM.git
git -C MedSAM checkout d71e8a1a99ad751840a22a7fa3ecfb4166fb1488
```

Download [medsam_vit_b.pth from the authors’ Zenodo record](https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1) into this folder. Zenodo lists MD5 `3bb6db55bd0c9ca30b61248bca72f8d6` and the file is 375,049,145 bytes. Verify the checksum before loading the weights.

```bash
python workflow.py prepare --ct data/synthetic_ct.nii --boxes data/boxes.csv --out inputs
python workflow.py infer --inputs inputs --medsam MedSAM --checkpoint medsam_vit_b.pth --out masks --device cpu
```

Inspect the three `overlay_ct_z*.png` files beside their original slices. Blue marks the box and yellow marks the prediction. The underlying `seg_ct_z*.png` masks use 0 for background and 1 for foreground. Check the extent and the nearby high-attenuation structure. A synthetic image can give a poor or empty prediction. The output records the checkpoint SHA-256 and upstream commit.

To export, open `masks/review.json` and change the status of each satisfactory slice from `pending` to `accepted`. If a box needs revision, preserve the original run, edit a copy of the prompt CSV and use fresh input and prediction directories. After review, put the chosen masks under the review directory and record their relative filenames. Confirm the slices outside the declared target extent can be assigned to background.

```bash
python workflow.py export --ct data/synthetic_ct.nii --review masks/review.json --out reviewed_mask.nii.gz
```

Reopen the result beside the CT in a viewer and check it in three planes. The script checks source identity, native dimensions, binary labels, voxel values and physical geometry. It leaves contour quality to the reader.

## CT teaching cases

For a patient example, obtain a de-identified study from the [Colorectal-Liver-Metastases collection](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/) and cite the [dataset paper](https://doi.org/10.1038/s41597-024-02981-2). Select the portal venous CT, check its geometry and HU values as described in the chapter, and convert the selected series to a regular 3D NIfTI volume. Supply that volume and independently drawn boxes in the same CSV format. PET is optional for localization and is not passed to MedSAM. The phantom demonstrates software operation; clinical accuracy requires independently reviewed patient contours.

Model and weights: Ma J, He Y, Li F, et al. [Segment anything in medical images](https://doi.org/10.1038/s41467-024-44824-z). *Nature Communications*. 2024;15:654.
