import argparse
import json
from pathlib import Path

import numpy as np

import utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True, type=Path)
    parser.add_argument("--output_json", required=True, type=Path)
    parser.add_argument("--channels", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args()

    image_paths = sorted(
        path
        for path in args.dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No TIFF images found under {args.dataset_dir}")

    channel_sums = np.zeros(len(args.channels), dtype=np.float64)
    channel_sums_sq = np.zeros(len(args.channels), dtype=np.float64)
    pixel_count = 0

    for image_path in image_paths:
        image = utils.load_multichannel_tiff(image_path, args.channels).astype(np.float64)
        image = utils.normalize_numpy_0_to_1(image)
        if not np.isfinite(image).all():
            continue

        channel_sums += image.sum(axis=(0, 1))
        channel_sums_sq += np.square(image).sum(axis=(0, 1))
        pixel_count += image.shape[0] * image.shape[1]

    if pixel_count == 0:
        raise ValueError("No valid images were available to calculate normalization stats")

    means = channel_sums / pixel_count
    variances = np.maximum(channel_sums_sq / pixel_count - np.square(means), 0)
    standard_deviations = np.sqrt(variances)
    if np.any(standard_deviations == 0):
        raise ValueError(f"At least one channel has zero variance: {standard_deviations}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as output_file:
        json.dump(
            {"mean": means.tolist(), "std": standard_deviations.tolist()},
            output_file,
            indent=2,
        )

    print(f"Images included: {len(image_paths)}")
    print(f"Channel means: {means.tolist()}")
    print(f"Channel standard deviations: {standard_deviations.tolist()}")
    print(f"Wrote stats to {args.output_json}")


if __name__ == "__main__":
    main()