"""Predict glacier masks from six-band GeoTIFFs using overlapping windows."""

import argparse
import contextlib
import os
import re
import shutil
import tempfile

import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from tqdm import tqdm

from dataset import build_glacier_features
from base_model import PATCH_SIZE, build_glacier_model, load_model_weights


def get_args_parser():
    parser = argparse.ArgumentParser(description="Run BGMC-GlaM on six-band GeoTIFFs.")
    parser.add_argument("--input-dir", required=True, help="Directory of input GeoTIFFs.")
    parser.add_argument("--checkpoint", required=True, help="BGMC-GlaM checkpoint or state dict.")
    parser.add_argument("--output-dir", required=True, help="Directory for predicted masks.")
    parser.add_argument(
        "--stride",
        default=128,
        type=int,
        help="Sliding window stride. The default of 128 gives 50%% overlap for 256-pixel windows.",
    )
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--reflectance-scale", default=10000.0, type=float)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument(
        "--weight-floor",
        default=0.05,
        type=float,
        help="Minimum blending weight at window edges. Must be between 0 and 1, exclusive.",
    )
    
    parser.add_argument(
        "--max-ram-mb",
        default=2048,
        type=int,
        help="Maximum RAM for the probability accumulators. Larger arrays use temporary memory-mapped files.",
    )
    parser.add_argument(
        "--temp-dir",
        default="",
        help="Parent directory for temporary memory-mapped files. Defaults to the system temporary directory.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=("cuda", "cpu"),
    )
    parser.add_argument(
        "--precision",
        default="fp32",
        choices=("fp32", "bf16", "fp16"),
        help="Precision used for the model forward pass.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing _predict.tif files. By default, existing outputs are skipped.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first failed TIF. By default, process the remaining files and summarize failures at the end.",
    )
    return parser


def validate_arguments(args):
    if not os.path.isdir(args.input_dir):
        raise NotADirectoryError(
            "Input directory does not exist: {}".format(args.input_dir)
        )
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError("Model checkpoint does not exist: {}".format(args.checkpoint))
    if args.stride <= 0 or args.stride >= PATCH_SIZE:
        raise ValueError(
            "stride must be greater than 0 and less than patch-size for overlapping windows."
        )
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")
    if args.reflectance_scale <= 0:
        raise ValueError("reflectance-scale must be positive.")
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1, exclusive.")
    if not 0.0 < args.weight_floor < 1.0:
        raise ValueError("weight-floor must be between 0 and 1, exclusive.")
    if args.max_ram_mb <= 0:
        raise ValueError("max-ram-mb must be positive.")
    if args.temp_dir and not os.path.isdir(args.temp_dir):
        raise NotADirectoryError("temp-dir does not exist: {}".format(args.temp_dir))

    input_directory = os.path.abspath(args.input_dir)
    output_directory = os.path.abspath(args.output_dir)
    try:
        output_inside_input = (
            os.path.commonpath((input_directory, output_directory))
            == input_directory
        )
    except ValueError:
        # Paths on different Windows drives have no common path, so the directories cannot be nested.
        output_inside_input = False
    if output_inside_input:
        raise ValueError(
            "Use an output-dir outside input-dir to avoid reading generated results as inputs."
        )


def natural_sort_key(value):
    """Sort numeric parts by value so 2.tif comes before 10.tif."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def discover_tif_files(input_directory):
    """Find TIF and TIFF files recursively and sort their relative paths naturally."""
    tif_files = []
    for current_directory, subdirectories, filenames in os.walk(
        input_directory
    ):
        subdirectories.sort(key=natural_sort_key)
        for filename in sorted(filenames, key=natural_sort_key):
            extension = os.path.splitext(filename)[1].lower()
            if extension in (".tif", ".tiff"):
                tif_files.append(os.path.join(current_directory, filename))

    tif_files.sort(
        key=lambda path: natural_sort_key(
            os.path.relpath(path, input_directory)
        )
    )
    return tif_files


def build_output_path(input_path, input_directory, output_directory):
    """Mirror the relative directory and append _predict to the input filename stem."""
    relative_path = os.path.relpath(input_path, input_directory)
    relative_directory = os.path.dirname(relative_path)
    input_name = os.path.basename(relative_path)
    stem = os.path.splitext(input_name)[0]
    output_name = stem + "_predict.tif"
    return os.path.join(output_directory, relative_directory, output_name)


def choose_device(device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA is unavailable. Running inference on CPU.")
        return torch.device("cpu")
    return torch.device(device_name)


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_glacier_model()
    load_model_weights(model, checkpoint)
    return model.to(device).eval()


def sliding_positions(length, patch_size, stride):
    """Compute sliding window starts to cover the axis, aligning the last window with the end."""
    if length <= patch_size:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    last_position = length - patch_size
    if positions[-1] != last_position:
        positions.append(last_position)
    return positions


def cosine_weight(patch_size, floor=0.05):
    """Build positive 2D cosine blending weights that taper from center to edges."""
    one_dimensional = np.hanning(patch_size).astype(np.float32)
    weight = np.outer(one_dimensional, one_dimensional).astype(np.float32)
    maximum = float(weight.max())
    if maximum > 0:
        weight /= maximum
    weight = floor + (1.0 - floor) * weight
    return np.ascontiguousarray(weight, dtype=np.float32)


def pad_patch(array, patch_size, fill_value=0):
    """Pad the bottom and right edges only where the image is smaller than patch_size."""
    height, width = array.shape[-2:]
    pad_height = patch_size - height
    pad_width = patch_size - width
    if pad_height < 0 or pad_width < 0:
        raise ValueError("Input window dimensions cannot exceed patch-size.")
    if pad_height == 0 and pad_width == 0:
        return array

    pad_widths = [(0, 0)] * array.ndim
    pad_widths[-2] = (0, pad_height)
    pad_widths[-1] = (0, pad_width)
    return np.pad(
        array,
        pad_widths,
        mode="constant",
        constant_values=fill_value,
    )


class ProbabilityAccumulator(object):
    """Use in-memory or memory-mapped arrays depending on image size."""

    def __init__(self, height, width, max_ram_mb, temp_parent=""):
        self.height = int(height)
        self.width = int(width)
        self.temp_directory = None
        required_bytes = self.height * self.width * 2 * 4
        memory_limit = int(max_ram_mb) * 1024 * 1024

        if required_bytes <= memory_limit:
            self.probability_sum = np.zeros(
                (self.height, self.width), dtype=np.float32
            )
            self.weight_sum = np.zeros(
                (self.height, self.width), dtype=np.float32
            )
            self.storage_type = "RAM"
        else:
            parent = temp_parent if temp_parent else None
            self.temp_directory = tempfile.mkdtemp(
                prefix="glacier_prediction_",
                dir=parent,
            )
            probability_path = os.path.join(
                self.temp_directory, "probability_sum.dat"
            )
            weight_path = os.path.join(
                self.temp_directory, "weight_sum.dat"
            )
            self.probability_sum = np.memmap(
                probability_path,
                dtype=np.float32,
                mode="w+",
                shape=(self.height, self.width),
            )
            self.weight_sum = np.memmap(
                weight_path,
                dtype=np.float32,
                mode="w+",
                shape=(self.height, self.width),
            )
            self.probability_sum[:] = 0.0
            self.weight_sum[:] = 0.0
            self.storage_type = "memory-mapped disk"

    def add(self, row, column, probability, valid_mask, weight):
        height, width = probability.shape
        local_weight = weight[:height, :width] * valid_mask.astype(
            np.float32,
            copy=False,
        )
        row_slice = slice(row, row + height)
        column_slice = slice(column, column + width)
        self.probability_sum[row_slice, column_slice] += (
            probability * local_weight
        )
        self.weight_sum[row_slice, column_slice] += local_weight

    def flush(self):
        if isinstance(self.probability_sum, np.memmap):
            self.probability_sum.flush()
            self.weight_sum.flush()

    def close(self):
        self.flush()
        probability_sum = self.probability_sum
        weight_sum = self.weight_sum
        self.probability_sum = None
        self.weight_sum = None
        del probability_sum
        del weight_sum
        if self.temp_directory and os.path.isdir(self.temp_directory):
            shutil.rmtree(self.temp_directory)
            self.temp_directory = None


def read_prediction_patch(source, row, column, patch_size, reflectance_scale):
    """Read one window and build the same ten input channels used in training."""
    read_height = min(patch_size, source.height - row)
    read_width = min(patch_size, source.width - column)
    window = Window(column, row, read_width, read_height)

    image = source.read(window=window)
    if image.dtype != np.int16:
        raise TypeError(
            "The input window must have dtype int16. Got {}.".format(image.dtype)
        )

    # Use dataset_mask for GeoTIFF nodata and mask pixels. Pixels outside the national
    # boundary with all bands set to zero also skip blending and stay zero in the output.
    raster_valid = source.dataset_mask(window=window) > 0
    nonzero_valid = np.any(image != 0, axis=0)
    valid_mask = raster_valid & nonzero_valid

    image = pad_patch(image, patch_size, fill_value=0)
    valid_mask = pad_patch(valid_mask, patch_size, fill_value=False)

    features = build_glacier_features(
        image,
        reflectance_scale=reflectance_scale,
    )
    features[:, ~valid_mask] = 0.0
    return features, valid_mask, read_height, read_width


AMP_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": None,
}


def resolve_amp_dtype(precision, device):
    """Map CLI precision to an autocast dtype. Return None for CPU or fp32."""
    precision = str(precision)
    if precision not in AMP_DTYPES:
        raise ValueError("Unsupported precision: {}.".format(precision))
    amp_dtype = AMP_DTYPES[precision]
    if amp_dtype is not None and device.type != "cuda":
        print("Warning: Mixed precision requires CUDA. Falling back to fp32.")
        return None
    return amp_dtype


def autocast_context(amp_dtype):
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def run_model_batch(model, device, feature_batch, patch_size, amp_dtype=None):
    """Run a batch and return glacier foreground probabilities."""
    batch_array = np.stack(feature_batch, axis=0)
    batch_tensor = torch.from_numpy(batch_array).to(
        device=device,
        dtype=torch.float32,
        non_blocking=device.type == "cuda",
    )

    with torch.no_grad():
        with autocast_context(amp_dtype):
            logits = model(batch_tensor)["logits"]
        logits = logits.float()
        if logits.ndim != 4 or logits.shape[1] != 2:
            raise ValueError(
                "Model output must have shape (B, 2, H, W). Got {}.".format(
                    tuple(logits.shape)
                )
            )
        if logits.shape[-2:] != (patch_size, patch_size):
            raise ValueError(
                "Model output must match the input dimensions. Got {}, expected {}.".format(
                    tuple(logits.shape[-2:]), (patch_size, patch_size)
                )
            )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Inference stopped because the model output contained NaN or Inf.")
        probability = torch.softmax(logits, dim=1)[:, 1]
    return probability.cpu().numpy().astype(np.float32, copy=False)


def write_prediction(
    source,
    output_path,
    accumulator,
    threshold,
    block_rows=1024,
):
    """Write an int8 GeoTIFF in row blocks, then atomically replace the destination."""
    output_directory = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_directory, exist_ok=True)

    # Copy only the spatial metadata to avoid incompatible multiband creation
    # options such as photometric interpretation, interleave, and block size.
    profile = {
        "driver": "GTiff",
        "width": source.width,
        "height": source.height,
        "count": 1,
        "dtype": "int8",
        "crs": source.crs,
        "transform": source.transform,
        "compress": "LZW",
        "nodata": None,
        "BIGTIFF": "IF_SAFER",
    }
    # Small images cannot use 256-pixel internal tiles.
    if source.width >= 256 and source.height >= 256:
        profile.update(
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
    else:
        profile.pop("tiled", None)
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)

    file_descriptor, temporary_output = tempfile.mkstemp(
        prefix="." + os.path.basename(output_path) + ".",
        suffix=".tmp.tif",
        dir=output_directory,
    )
    os.close(file_descriptor)

    covered_pixels = 0
    try:
        with rasterio.open(temporary_output, "w", **profile) as destination:
            destination.set_band_description(1, "glacier_label")
            destination.update_tags(
                classes="0=background,1=glacier",
                prediction_threshold=str(threshold),
            )

            for row in range(0, source.height, block_rows):
                height = min(block_rows, source.height - row)
                probability_sum = np.asarray(
                    accumulator.probability_sum[row:row + height, :]
                )
                weight_sum = np.asarray(
                    accumulator.weight_sum[row:row + height, :]
                )

                valid = weight_sum > 0
                label = np.zeros((height, source.width), dtype=np.int8)
                label[valid] = (
                    probability_sum[valid] / weight_sum[valid] >= threshold
                ).astype(np.int8)
                covered_pixels += int(valid.sum())

                destination.write(
                    label,
                    indexes=1,
                    window=Window(0, row, source.width, height),
                )
        os.replace(temporary_output, output_path)
    finally:
        if os.path.exists(temporary_output):
            os.remove(temporary_output)
    return covered_pixels


def predict_single_tif(
    input_path,
    output_path,
    model,
    device,
    blend_weight,
    args,
    amp_dtype=None,
):
    """Predict one TIF using the model and blend weights shared by the directory runner."""
    if os.path.abspath(output_path) == os.path.abspath(input_path):
        raise ValueError("Use an output path different from the input image path.")

    accumulator = None
    try:
        with rasterio.open(input_path) as source:
            if source.count != 6:
                raise ValueError(
                    "The input GeoTIFF must have exactly six bands. Got {}.".format(
                        source.count
                    )
                )
            if any(dtype != "int16" for dtype in source.dtypes):
                raise TypeError(
                    "All six input bands must have dtype int16. Got {}.".format(
                        source.dtypes
                    )
                )

            rows = sliding_positions(
                source.height,
                PATCH_SIZE,
                args.stride,
            )
            columns = sliding_positions(
                source.width,
                PATCH_SIZE,
                args.stride,
            )
            total_windows = len(rows) * len(columns)

            accumulator = ProbabilityAccumulator(
                height=source.height,
                width=source.width,
                max_ram_mb=args.max_ram_mb,
                temp_parent=args.temp_dir,
            )

            print("Device: {}".format(device))
            print("Input: {}".format(input_path))
            print("Image dimensions: {} x {}".format(source.width, source.height))
            print("Sliding windows: {}".format(total_windows))
            print("Accumulator storage: {}".format(accumulator.storage_type))

            feature_batch = []
            metadata_batch = []

            progress = tqdm(total=total_windows, desc="Predict")
            for row in rows:
                for column in columns:
                    features, valid_mask, read_height, read_width = (
                        read_prediction_patch(
                            source=source,
                            row=row,
                            column=column,
                            patch_size=PATCH_SIZE,
                            reflectance_scale=args.reflectance_scale,
                        )
                    )

                    # Skip model inference for windows with no valid pixels.
                    if not np.any(valid_mask):
                        progress.update(1)
                        continue

                    feature_batch.append(features)
                    metadata_batch.append(
                        (
                            row,
                            column,
                            read_height,
                            read_width,
                            valid_mask,
                        )
                    )

                    is_full_batch = len(feature_batch) >= args.batch_size
                    is_last_window = (
                        row == rows[-1] and column == columns[-1]
                    )
                    if is_full_batch or is_last_window:
                        probabilities = run_model_batch(
                            model=model,
                            device=device,
                            feature_batch=feature_batch,
                            patch_size=PATCH_SIZE,
                            amp_dtype=amp_dtype,
                        )
                        for probability, metadata in zip(
                            probabilities,
                            metadata_batch,
                        ):
                            (
                                patch_row,
                                patch_column,
                                patch_height,
                                patch_width,
                                patch_valid,
                            ) = metadata
                            accumulator.add(
                                row=patch_row,
                                column=patch_column,
                                probability=probability[
                                    :patch_height,
                                    :patch_width,
                                ],
                                valid_mask=patch_valid[
                                    :patch_height,
                                    :patch_width,
                                ],
                                weight=blend_weight,
                            )
                        progress.update(len(feature_batch))
                        feature_batch = []
                        metadata_batch = []

            # If the last window is invalid, run any valid windows still in the partial batch.
            if feature_batch:
                probabilities = run_model_batch(
                    model=model,
                    device=device,
                    feature_batch=feature_batch,
                    patch_size=PATCH_SIZE,
                    amp_dtype=amp_dtype,
                )
                for probability, metadata in zip(
                    probabilities,
                    metadata_batch,
                ):
                    (
                        patch_row,
                        patch_column,
                        patch_height,
                        patch_width,
                        patch_valid,
                    ) = metadata
                    accumulator.add(
                        row=patch_row,
                        column=patch_column,
                        probability=probability[:patch_height, :patch_width],
                        valid_mask=patch_valid[:patch_height, :patch_width],
                        weight=blend_weight,
                    )
                progress.update(len(feature_batch))
            progress.close()

            accumulator.flush()
            covered_pixels = write_prediction(
                source=source,
                output_path=output_path,
                accumulator=accumulator,
                threshold=args.threshold,
            )

            total_pixels = source.height * source.width
            print("Valid predicted pixels: {}/{}.".format(
                covered_pixels, total_pixels
            ))
            print("Prediction complete: {}".format(output_path))
            return covered_pixels, total_pixels
    finally:
        if accumulator is not None:
            accumulator.close()


def predict_folder(args):
    """Process inputs in a fixed order and mirror their directory structure in the output."""
    validate_arguments(args)
    device = choose_device(args.device)
    amp_dtype = resolve_amp_dtype(args.precision, device)
    input_directory = os.path.abspath(args.input_dir)
    output_directory = os.path.abspath(args.output_dir)

    tif_files = discover_tif_files(input_directory)
    if not tif_files:
        raise RuntimeError(
            "No TIF or TIFF files found in the input directory or its subdirectories: {}".format(
                input_directory
            )
        )

    model = load_model(args.checkpoint, device)
    blend_weight = cosine_weight(
        patch_size=PATCH_SIZE,
        floor=args.weight_floor,
    )
    os.makedirs(output_directory, exist_ok=True)

    succeeded = 0
    skipped = 0
    failures = []
    total_files = len(tif_files)

    print("Found {} TIF files. Processing in relative path order.".format(total_files))
    for file_index, input_path in enumerate(tif_files, start=1):
        output_path = build_output_path(
            input_path=input_path,
            input_directory=input_directory,
            output_directory=output_directory,
        )
        print("\n[{}/{}] {}".format(
            file_index,
            total_files,
            os.path.relpath(input_path, input_directory),
        ))

        if os.path.exists(output_path) and not args.overwrite:
            print("Skipping existing output: {}".format(output_path))
            skipped += 1
            continue

        try:
            predict_single_tif(
                input_path=input_path,
                output_path=output_path,
                model=model,
                device=device,
                blend_weight=blend_weight,
                args=args,
                amp_dtype=amp_dtype,
            )
            succeeded += 1
        except Exception as error:
            failures.append((input_path, str(error)))
            print("Prediction failed: {}".format(error))
            if args.fail_fast:
                raise

    print("\nBatch prediction complete. Succeeded: {}. Skipped: {}. Failed: {}.".format(
        succeeded,
        skipped,
        len(failures),
    ))
    if failures:
        print("Failed files:")
        for input_path, message in failures:
            print("  {}：{}".format(
                os.path.relpath(input_path, input_directory),
                message,
            ))
        raise RuntimeError("Prediction failed for {} TIF files.".format(len(failures)))


if __name__ == "__main__":
    arguments = get_args_parser().parse_args()
    predict_folder(arguments)
