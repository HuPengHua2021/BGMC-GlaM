import os
import warnings

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
import torch
from torch.utils.data import Dataset


# Input order of the six reflectance bands.
BAND_NAMES = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")

# Four spectral indices bring the model input to ten channels.
FEATURE_NAMES = BAND_NAMES + (
    "NDSI",
    "NIR_SWIR1_ND",
    "NDVI",
    "NDWI",
)


def safe_divide(numerator, denominator, eps=1e-6):
    """Divide finite pixels while masking near-zero denominators."""
    numerator = np.asarray(numerator, dtype=np.float32)
    denominator = np.asarray(denominator, dtype=np.float32)
    output = np.zeros_like(numerator, dtype=np.float32)
    np.divide(
        numerator,
        denominator,
        out=output,
        where=np.abs(denominator) > eps,
    )
    return output


def derived_indices(reflectance, eps=1e-6):
    """Compute NDSI, normalized NIR–SWIR1 difference, NDVI and NDWI."""
    reflectance = np.asarray(reflectance, dtype=np.float32)
    green = reflectance[1]
    red = reflectance[2]
    nir = reflectance[3]
    swir1 = reflectance[4]

    # Normalized Difference Snow Index
    ndsi = safe_divide(green - swir1, green + swir1, eps)

    # The normalized NIR–SWIR1 difference is more stable than a raw ratio.
    nir_swir1_nd = safe_divide(nir - swir1, nir + swir1, eps)

    # Normalized Difference Vegetation Index
    ndvi = safe_divide(nir - red, nir + red, eps)

    # McFeeters NDWI
    ndwi = safe_divide(green - nir, green + nir, eps)

    return np.stack((ndsi, nir_swir1_nd, ndvi, ndwi), axis=0).astype(
        np.float32, copy=False
    )


def build_glacier_features(image, reflectance_scale=10000.0, eps=1e-6):
    """Convert six scaled reflectance bands to ten float32 optical features."""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(
            "img must be a three-dimensional array with shape (C, H, W). Got {}.".format(
                image.shape
            )
        )
    if image.shape[0] != 6:
        raise ValueError(
            "img must contain six bands in (C, H, W) order. Got shape {}."
            .format(image.shape)
        )
    if not np.issubdtype(image.dtype, np.integer):
        raise TypeError(
            "Raw img must contain scaled integer values. Got dtype {}.".format(image.dtype)
        )
    if reflectance_scale <= 0:
        raise ValueError("reflectance_scale must be positive.")

    # Cast before scaling to keep the features in float32.
    reflectance = image.astype(np.float32) / np.float32(reflectance_scale)

    features = np.concatenate(
        (reflectance, derived_indices(reflectance, eps)), axis=0
    )
    # Replace any remaining non-finite values before converting to a tensor.
    features = np.nan_to_num(
        features,
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return np.ascontiguousarray(features, dtype=np.float32)


def prepare_label(label):
    """Validate and convert a binary mask to an int64 (H, W) array."""
    label = np.asarray(label)
    if label.ndim == 3:
        if label.shape[0] != 1:
            raise ValueError(
                "A three-dimensional label must have exactly one channel. Got shape {}.".format(label.shape)
            )
        label = label[0]
    elif label.ndim != 2:
        raise ValueError(
            "label must have shape (H, W) or (1, H, W). Got {}.".format(
                label.shape
            )
        )

    unique_values = np.unique(label)
    if not np.all(np.isin(unique_values, (0, 1))):
        raise ValueError(
            "label may only contain 0 and 1. Found {}.".format(
                unique_values.tolist()
            )
        )
    return np.ascontiguousarray(label, dtype=np.int64)


def random_spatial_augmentation(image, label, rng=None):
    """Apply the same flips and quarter turns to features and labels."""
    if rng is None:
        rng = np.random

    # Flip horizontally along the width axis.
    if rng.random() < 0.5:
        image = np.flip(image, axis=2)
        label = np.flip(label, axis=1)

    # Flip vertically along the height axis.
    if rng.random() < 0.5:
        image = np.flip(image, axis=1)
        label = np.flip(label, axis=0)

    # Rotate by a randomly chosen multiple of 90 degrees.
    rotate_k = int(rng.randint(0, 4))
    if rotate_k:
        image = np.rot90(image, k=rotate_k, axes=(1, 2))
        label = np.rot90(label, k=rotate_k, axes=(0, 1))

    # Flips and rotations can produce negative strides. Make both arrays contiguous.
    image = np.ascontiguousarray(image, dtype=np.float32)
    label = np.ascontiguousarray(label, dtype=np.int64)
    return image, label


SUPPORTED_EXTENSIONS = (".tif", ".tiff", ".npy")


def _load_sample_array(path):
    """Load an image or label array from .tif/.tiff or .npy."""
    extension = os.path.splitext(path)[1].lower()
    if extension == ".npy":
        return np.load(path, allow_pickle=False)
    if extension in (".tif", ".tiff"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(path) as source:
                return source.read()
    raise ValueError("Unsupported sample format: {}".format(path))


def _numeric_sample_index(directory):
    """Map integer sample IDs to TIFF/NPY paths for pairing and numeric sorting."""
    if not os.path.isdir(directory):
        raise NotADirectoryError("Directory does not exist: {}".format(directory))

    file_index = {}
    non_numeric_files = []
    for filename in os.listdir(directory):
        stem, extension = os.path.splitext(filename)
        if extension.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if not stem.isdigit():
            non_numeric_files.append(filename)
            continue

        sample_id = int(stem)
        if sample_id in file_index:
            raise RuntimeError(
                "Duplicate sample ID {} in {}".format(sample_id, directory)
            )
        file_index[sample_id] = os.path.join(directory, filename)

    if non_numeric_files:
        print(
            "Warning: Skipped sample files in {} because their names were not numeric. Files skipped: {}.".format(
                directory, len(non_numeric_files)
            )
        )
    if not file_index:
        raise RuntimeError(
            "No TIFF or NPY files with numeric names found in {}".format(directory)
        )
    return file_index


def fit_to_patch_size(image, label, patch_size, random_offset=False):
    """Crop or pad a pair to one patch; padded labels use ignore_index=-100."""
    target = int(patch_size)
    if target <= 0:
        raise ValueError("patch_size must be positive.")
    height, width = image.shape[1:]
    if (height, width) == (target, target):
        return image, label

    # Pad undersized axes before cropping oversized axes.
    pad_height = max(target - height, 0)
    pad_width = max(target - width, 0)
    if pad_height > 0 or pad_width > 0:
        image = np.pad(
            image,
            ((0, 0), (0, pad_height), (0, pad_width)),
            mode="constant",
            constant_values=0.0,
        )
        label = np.pad(
            label,
            ((0, pad_height), (0, pad_width)),
            mode="constant",
            constant_values=-100,
        )
        height += pad_height
        width += pad_width

    if height > target or width > target:
        if random_offset:
            top = int(np.random.randint(0, height - target + 1))
            left = int(np.random.randint(0, width - target + 1))
        else:
            top = (height - target) // 2
            left = (width - target) // 2
        image = image[:, top:top + target, left:left + target]
        label = label[top:top + target, left:left + target]
    return (
        np.ascontiguousarray(image, dtype=np.float32),
        np.ascontiguousarray(label, dtype=np.int64),
    )


class GlacierDataset(Dataset):
    """Paired numeric TIFF (.tif/.tiff) or NPY (.npy) files in img/ and label/ folders."""

    def __init__(
        self,
        data_dir,
        augment=False,
        reflectance_scale=10000.0,
        eps=1e-6,
        patch_size=None,
    ):
        super().__init__()
        self.data_dir = os.path.abspath(data_dir)
        self.img_dir = os.path.join(self.data_dir, "img")
        self.label_dir = os.path.join(self.data_dir, "label")
        self.augment = bool(augment)
        self.reflectance_scale = float(reflectance_scale)
        self.eps = float(eps)
        if patch_size is None:
            self.patch_size = None
        else:
            self.patch_size = int(patch_size)
            if self.patch_size < 32:
                raise ValueError(
                    "patch_size must be at least 32, the model's minimum input size."
                )

        image_index = _numeric_sample_index(self.img_dir)
        label_index = _numeric_sample_index(self.label_dir)

        image_ids = set(image_index)
        label_ids = set(label_index)
        missing_labels = sorted(image_ids - label_ids)
        missing_images = sorted(label_ids - image_ids)
        if missing_labels or missing_images:
            message_parts = []
            if missing_labels:
                message_parts.append(
                    "Sample IDs missing labels: {}".format(missing_labels[:20])
                )
            if missing_images:
                message_parts.append(
                    "Sample IDs missing images: {}".format(missing_images[:20])
                )
            raise RuntimeError("Incomplete img/label pairs. " + ". ".join(message_parts))

        self.sample_ids = sorted(image_ids)
        self.image_paths = [image_index[i] for i in self.sample_ids]
        self.label_paths = [label_index[i] for i in self.sample_ids]

        print("GlacierDataset matched {} image-label pairs.".format(len(self.sample_ids)))
        print("Model input channels: {}.".format(len(FEATURE_NAMES)))
        print("Channel order: {}".format(", ".join(FEATURE_NAMES)))
        if self.patch_size is not None:
            print("All samples use {} x {} patches.".format(
                self.patch_size, self.patch_size
            ))

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        image = _load_sample_array(self.image_paths[index])
        label = _load_sample_array(self.label_paths[index])

        image = build_glacier_features(
            image,
            reflectance_scale=self.reflectance_scale,
            eps=self.eps,
        )
        label = prepare_label(label)

        if image.shape[1:] != label.shape:
            raise ValueError(
                "Image and label dimensions differ for sample {} (img={}, label={}).".format(
                    self.sample_ids[index], image.shape, label.shape
                )
            )

        if self.patch_size is not None and image.shape[1:] != (
            self.patch_size,
            self.patch_size,
        ):
            image, label = fit_to_patch_size(
                image,
                label,
                self.patch_size,
                random_offset=bool(self.augment),
            )

        if self.augment:
            image, label = random_spatial_augmentation(image, label)

        # Use float32 inputs and int64 labels for training.
        image_tensor = torch.from_numpy(image).to(dtype=torch.float32)
        label_tensor = torch.from_numpy(label).to(dtype=torch.long)
        return image_tensor, label_tensor
