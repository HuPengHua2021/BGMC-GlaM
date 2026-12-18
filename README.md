# BGMC-GlaM

Official PyTorch implementation of *Boundary-Guided Multi-Scale Compensation for Automated Glacier Mapping across China*.

BGMC-GlaM uses a four-stage Swin encoder with multi-scale compensation, two Frequency-Guided Cross-Scale Alignment (FGCA) stages, and full-resolution boundary refinement. The model takes ten spectral features per pixel and predicts a binary glacier mask.

---

## Setup

Use Python 3.10 or newer. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA environment, then install the remaining dependencies:

```sh
python -m pip install -r requirements.txt
```

---

## Dataset

The companion glacier segmentation dataset (54,174 non-overlapping `256 × 256` multi-band TIFF patches with spatially contiguous train/test splits) is available on Zenodo:

- **Dataset DOI / Link**: https://doi.org/10.5281/zenodo.24563491

Each split directory (`train/`, `test/` ) contains `img/` and `label/` subdirectories with matching numeric filenames (`1.tif`, `2.tif`, ...; `.tiff` and `.npy` are also supported):

- **Images**: 6-band integer arrays of shape `(6, H, W)` in band order `Blue, Green, Red, NIR, SWIR1, SWIR2`, scaled by `10000.0`.
- **Labels**: binary masks (`0` = background, `1` = glacier) of shape `(H, W)` or `(1, H, W)`.

---

## Train

Create a spatially separate validation split from the dataset's training portion before training. Keep the published test split for final evaluation.

```sh
python train_model.py --train-dir data/train --val-dir data/val --save-dir runs/bgmc-glam
```

The default recipe uses `256 × 256` patches, batch size `12`, and learning rate `1e-4`. The input pipeline appends NDSI, normalized NIR–SWIR1 difference, NDVI, and NDWI to the six reflectance bands (10 channels total). The default reflectance divisor is `10000.0`; keep the same value for training and inference.

Training optimizes focal loss and batch soft Dice for segmentation, plus an explicit boundary F1 loss and deep supervision. `best.pth` is selected by glacier IoU pooled over validation pixels. Resume training by passing `--resume runs/bgmc-glam/checkpoints/last.pth` with the same data and run directory.

---

## Evaluate on the test split

Point `--test-dir` to the `test/` directory containing the paired `img/` and `label/` patches. TIFF (`.tif` or `.tiff`) and NumPy arrays (`.npy`) follow the same input format described above. Place one file per numeric ID in each subdirectory, for example `img/1.npy` and `label/1.npy`.

```sh
python test_model.py --test-dir data/test --checkpoint runs/bgmc-glam/checkpoints/best.pth
```

The test script uses the same preprocessing, loss, and metrics as validation, with data augmentation disabled. It prints `test_*` metrics, including glacier IoU (`test_iou`), mean IoU, F1, precision, recall, overall accuracy, and confusion counts. The main scores pool pixels across the entire test split. Separate scores cover patches with glacier pixels.

Both full checkpoints and standalone `state_dict` files are supported. When available, checkpoint settings provide the default batch size, precision, reflectance divisor, and epoch for the boundary-loss schedule. Standalone weights use the full boundary-loss weight. Use `--device cpu` for FP32 evaluation on a CPU.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Citation

If you use BGMC-GlaM or its dataset, please cite the EarthArXiv preprint.

Xie, J., Hu, P., Tang, X., Yang, Y., Mo, F., Yang, X., Zhao, L., Li, J., 2026. Boundary-Guided Multi-Scale Compensation for Automated Glacier Mapping across China. EarthArXiv preprint. [https://doi.org/10.31223/X5SF9F](https://doi.org/10.31223/X5SF9F)

```bibtex
@misc{bgmc_glam_2026,
  author       = {Xie, Junfeng and Hu, Penghua and Tang, Xinming and Yang, Yingbao and Mo, Fan and Yang, Xiaomeng and Zhao, Liping and Li, Junjie},
  title        = {Boundary-Guided Multi-Scale Compensation for Automated Glacier Mapping across China},
  year         = {2026},
  howpublished = {EarthArXiv preprint},
  doi          = {10.31223/X5SF9F},
  url          = {https://doi.org/10.31223/X5SF9F}
}
```
