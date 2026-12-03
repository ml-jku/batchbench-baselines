"""Encode a JUMPCP image array with a registered DeepCellMorpho DINOv2 model."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import v2

from data_loading import TransformedImageDataset, make_data_loader
from image_transforms import create_image_transform
from model import DINO_ENCODERS, NUM_INPUT_CHANNELS, create_dinov2_encoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Encode an image .npy file into DINOv2 features while preserving "
            "input-row order."
        )
    )
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--arch",
        choices=DINO_ENCODERS,
        default="vit_b16",
        help="Architecture of the supplied checkpoint (default: vit_b16).",
    )
    parser.add_argument("--output", required=True, type=Path)
    source_filter = parser.add_mutually_exclusive_group()
    source_filter.add_argument(
        "--include-source", help="Encode only rows from this source_id."
    )
    source_filter.add_argument(
        "--exclude-source",
        help="Encode every row except those from this source_id.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing output file.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def selected_indices(
    source_ids: np.ndarray,
    include_source: str | None,
    exclude_source: str | None,
) -> np.ndarray:
    if include_source is not None:
        return np.flatnonzero(source_ids == include_source)
    if exclude_source is not None:
        return np.flatnonzero(source_ids != exclude_source)
    return np.arange(len(source_ids), dtype=np.int64)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    spec = DINO_ENCODERS[args.arch]
    images_path = args.images.expanduser().resolve()
    metadata_path = args.metadata.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    for path in (images_path, metadata_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")
    if output_path.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists at {output_path}; pass --force to "
            "replace it."
        )
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers nonnegative.")

    images = np.load(images_path, mmap_mode="r", allow_pickle=False)
    if images.ndim != 4 or images.shape[-1] != NUM_INPUT_CHANNELS:
        raise ValueError(
            f"Expected images shaped (N,H,W,{NUM_INPUT_CHANNELS}); got {images.shape}."
        )
    with np.load(metadata_path, allow_pickle=False) as metadata:
        source_ids = metadata["source_id"].astype(str)
        batch_ids = metadata["batch_id"].astype(str)
        plate_ids = metadata["plate_id"].astype(str)
    if len(images) != len(source_ids):
        raise ValueError("Image and metadata files contain different row counts.")
    indices = selected_indices(
        source_ids, args.include_source, args.exclude_source
    )
    if not len(indices):
        raise ValueError("The requested source filter selected no rows.")
    rows = [
        (source_ids[index], batch_ids[index], plate_ids[index])
        for index in indices
    ]
    transform = v2.Compose(
        [
            create_image_transform(training=False),
            v2.CenterCrop(spec.image_size),
        ]
    )
    dataset = TransformedImageDataset(
        images_path,
        indices,
        np.arange(len(indices), dtype=np.int64),
        transform,
        rows,
    )
    loader = make_data_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        workers=args.workers,
        prefetch_factor=args.prefetch_factor,
    )

    device = resolve_device(args.device)
    model = create_dinov2_encoder(args.arch, checkpoint_path).to(device)
    checkpoint_hash = checkpoint_sha256(checkpoint_path)
    print(
        f"Encoding {len(indices):,} images with {args.arch} on {device} "
        f"into {output_path}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f"{output_path.stem}.incomplete{output_path.suffix}"
    )
    output = np.lib.format.open_memmap(
        temporary_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(indices), spec.feature_dim),
    )
    started = time.monotonic()
    offset = 0
    for batch_number, (inputs, _, _) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            features = model(inputs)
        features = features.float().cpu().numpy()
        output[offset : offset + len(features)] = features
        offset += len(features)
        if batch_number % 100 == 0 or batch_number == len(loader):
            elapsed = time.monotonic() - started
            print(
                f"{offset:,}/{len(indices):,} images "
                f"({offset / elapsed:.2f} images/s)"
            )
    if offset != len(indices):
        raise RuntimeError(f"Encoded {offset} rows; expected {len(indices)}.")
    output.flush()
    del output
    temporary_path.replace(output_path)

    manifest = {
        "images": str(images_path),
        "metadata": str(metadata_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "architecture": args.arch,
        "output": str(output_path),
        "samples": len(indices),
        "feature_dim": spec.feature_dim,
        "patch_size": spec.patch_size,
        "preprocessing": {
            "input_channels": NUM_INPUT_CHANNELS,
            "center_crop": [spec.image_size, spec.image_size],
            "rescale_integer_pixels_to_float32": True,
        },
        "include_source": args.include_source,
        "exclude_source": args.exclude_source,
    }
    with output_path.with_suffix(".json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    print(f"Feature file ready at {output_path}")


if __name__ == "__main__":
    main()
