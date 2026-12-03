#!/usr/bin/env python3
"""Plot a UMAP embedding of extracted LC test-data features."""

import argparse
import csv
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap


PROJECT_DIR = Path("/scratch/lcanto/scDINO")
OUTPUT_DIR = Path(
    "/shares/prbour.biovision.uzh/2_research/out/lcanto/"
    "scDINO_data/lc_testdata_50ep_features/lc_testdata_50ep"
)
CLS_DIR = OUTPUT_DIR / "CLS_features"
DEFAULT_FEATURES = CLS_DIR / (
    "channelHoechst_NucFix_model_checkpoint_features.csv"
)
DEFAULT_DATASET = Path(
    "/shares/prbour.biovision.uzh/2_research/out/lcanto/"
    "scDINO_data/LC_testdata"
)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".pgm", ".png", ".ppm", ".tif", ".tiff", ".webp"}


def load_labels(labels_file, dataset_dir, expected_count):
    if labels_file is not None and labels_file.is_file():
        with labels_file.open(newline="") as handle:
            labels = [row[0] for row in csv.reader(handle) if row]
        label_source = labels_file
    else:
        if not dataset_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found for label reconstruction: {dataset_dir}"
            )
        class_names = sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())
        labels = []
        for class_name in class_names:
            class_dir = dataset_dir / class_name
            for root, directories, filenames in os.walk(class_dir):
                directories.sort()
                labels.extend(
                    class_name
                    for filename in sorted(filenames)
                    if Path(filename).suffix.lower() in IMAGE_EXTENSIONS
                )
        label_source = dataset_dir

    if len(labels) != expected_count:
        raise ValueError(
            f"Found {len(labels)} labels but the feature matrix has "
            f"{expected_count} rows. Labels came from {label_source}."
        )
    return labels, label_source


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a labeled UMAP plot from scDINO feature vectors."
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--labels-file", type=Path, default=CLS_DIR / "class_labels.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "embedding_plots")
    parser.add_argument("--n-neighbors", type=int, default=30)
    parser.add_argument("--min-dist", type=float, default=0.4)
    parser.add_argument("--metric", default="euclidean")
    parser.add_argument("--spread", type=float, default=1.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()

    if not args.features.is_file():
        raise FileNotFoundError(
            f"Feature CSV not found: {args.features}\n"
            "Pass the actual path with --features."
        )

    features = np.atleast_2d(np.loadtxt(args.features, delimiter=","))
    if features.shape[0] < 3:
        raise ValueError("UMAP needs at least three feature rows to make a plot.")
    if not np.isfinite(features).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")

    labels, label_source = load_labels(
        args.labels_file if args.labels_file.is_file() else None,
        args.dataset_dir,
        features.shape[0],
    )
    n_neighbors = min(args.n_neighbors, features.shape[0] - 1)
    if n_neighbors != args.n_neighbors:
        logging.info(
            "Reducing n_neighbors from %d to %d for this dataset.",
            args.n_neighbors,
            n_neighbors,
        )

    embedding = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=args.min_dist,
        metric=args.metric,
        spread=args.spread,
        n_components=2,
        n_epochs=args.epochs,
        random_state=args.seed,
    ).fit_transform(features)

    class_order = sorted(set(labels))
    palette = dict(zip(class_order, sns.color_palette("hls", len(class_order))))
    plot_data = pd.DataFrame(
        {"UMAP 1": embedding[:, 0], "UMAP 2": embedding[:, 1], "Class": labels}
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(14, 10), constrained_layout=True)
    sns.scatterplot(
        data=plot_data,
        x="UMAP 1",
        y="UMAP 2",
        hue="Class",
        hue_order=class_order,
        palette=palette,
        s=14,
        linewidth=0,
        alpha=0.9,
        ax=axis,
    )
    axis.set_title(
        f"LC test data: UMAP of {len(labels):,} cells "
        f"({features.shape[1]}-dimensional CLS features)\n"
        f"n_neighbors={n_neighbors}, min_dist={args.min_dist}, "
        f"metric={args.metric}, spread={args.spread}, epochs={args.epochs}"
    )
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.legend(title="Class", loc="best", markerscale=1.5)

    png_path = args.output_dir / "lc_testdata_50ep_umap.png"
    pdf_path = args.output_dir / "lc_testdata_50ep_umap.pdf"
    figure.savefig(png_path, dpi=325)
    figure.savefig(pdf_path)
    plt.close(figure)

    logging.info("Loaded features: %s (%d rows x %d columns)", args.features, *features.shape)
    logging.info("Loaded labels from: %s", label_source)
    logging.info("Saved PNG: %s", png_path)
    logging.info("Saved PDF: %s", pdf_path)


if __name__ == "__main__":
    main()
