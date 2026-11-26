# BGMC-GlaM

Official PyTorch implementation of *Boundary-Guided Multi-Scale Compensation for Automated Glacier Mapping across China*.

BGMC-GlaM uses a four-stage Swin encoder with axial strip and Sobel gates, two boundary-guided frequency alignment stages (FGCA), and full-resolution boundary refinement. The model takes ten spectral features per pixel and predicts a binary glacier mask.

---

## Setup

Use Python 3.10 or newer. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA environment, then install the remaining dependencies:

```sh
python -m pip install -r requirements.txt
```

---

## Dataset

The companion glacier segmentation dataset (54,174 non-overlapping `256 × 256` multi-band TIFF patches with spatially contiguous train/test splits) is available on Zenodo:

- **Dataset DOI / Link**: `<Add Zenodo DOI or URL here>`

Each split directory (`train/`, `test/` or `val/`) contains `img/` and `label/` subdirectories with matching numeric filenames (`1.tif`, `2.tif`, ...; `.tiff` and `.npy` are also supported):

- **Images**: 6-band integer arrays of shape `(6, H, W)` in band order `Blue, Green, Red, NIR, SWIR1, SWIR2`, scaled by `10000.0`.
- **Labels**: binary masks (`0` = background, `1` = glacier) of shape `(H, W)` or `(1, H, W)`.

---

## Train

```sh
python train_model.py --train-dir data/train --val-dir data/test --save-dir runs/bgmc-glam
```

The default recipe uses `256 × 256` patches, batch size `12`, and learning rate `1e-4`. The input pipeline appends NDSI, normalized NIR–SWIR1 difference, NDVI, and NDWI to the six reflectance bands (10 channels total). The default reflectance divisor is `10000.0`; keep the same value for training and inference.

Training optimizes focal loss and batch soft Dice for segmentation, plus an explicit boundary F1 loss and deep supervision. `best.pth` is selected by glacier IoU pooled over validation pixels. Resume training by passing `--resume runs/bgmc-glam/checkpoints/last.pth` with the same data and run directory.

---

## Predict

Provide six-band `Int16` GeoTIFFs in the same band order and reflectance encoding:

```sh
python test_model.py --input-dir images --checkpoint runs/bgmc-glam/checkpoints/best.pth --output-dir predictions
```

Prediction uses overlapping `256 × 256` sliding windows with cosine-weighted probability fusion and writes georeferenced `0/1` masks with the `_predict.tif` suffix. Both full checkpoints and standalone `state_dict` files are supported.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Citation

If you find this code or dataset useful in your research, please cite:

```bibtex
@article{bgmc_glam_2026,
  title   = {Boundary-Guided Multi-Scale Compensation for Automated Glacier Mapping across China},
  author  = {<Authors>},
  journal = {<Journal>},
  year    = {2026}
}
```
