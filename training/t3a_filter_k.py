"""Select T3A's filter size M and warmup labelling on the validation source.

Iwasawa & Matsuo (NeurIPS 2021) select M from {1, 5, 20, 50, 100, -1} on
validation data; -1 keeps all supports. The backbone is fixed, so features of
the validation images are computed once per checkpoint, and T3A is then run
on them for every M and both warmup labellings ("argmax" as in the official
code, "index" labelling row c as class c), streamed in the same order and
batch size as ``submissions/submission_t3a.py``. The setting with the highest
mean validation accuracy over the given checkpoints is selected.

Run from the repository root:

    python -m training.t3a_filter_k \
        --data-dir ../jumpcp-dataset/data/2k/500x500/final \
        --checkpoints models/resnet18-acc/resnet18-acc_{0,42,645}.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from data_loading import TransformedImageDataset, make_data_loader
from image_transforms import create_image_transform
from model import create_resnet
from submissions.submission_t3a import BATCH_SIZE, T3A
from training.data.dataset import load_raw_dataset


FILTER_K_VALUES = (1, 5, 20, 50, 100, -1)
WARMUP_LABELS_VALUES = ("argmax", "index")


@torch.no_grad()
def validation_features(
    checkpoint_path: Path,
    dataset: TransformedImageDataset,
    device: torch.device,
    workers: int,
) -> tuple[torch.Tensor, torch.nn.Linear]:
    """Return pre-logit features of the validation images, in order."""
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model = create_resnet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    loader = make_data_loader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, workers=workers
    )
    features = []
    for inputs, _, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        features.append(
            model.forward_head(model.forward_features(inputs), pre_logits=True)
        )
    return torch.cat(features), model.get_classifier()


@torch.no_grad()
def t3a_accuracy(
    features: torch.Tensor,
    labels: torch.Tensor,
    classifier: torch.nn.Linear,
    filter_k: int,
    warmup_labels: str,
) -> float:
    t3a = T3A(classifier, filter_k, warmup_labels)
    predictions = torch.cat(
        [
            t3a(batch).argmax(dim=1)
            for batch in features.split(BATCH_SIZE)
        ]
    )
    return (predictions == labels).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset-prefix", default="train_data")
    parser.add_argument("--validation-source", default="source_2")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_raw_dataset(args.data_dir.expanduser().resolve(), args.dataset_prefix)
    indices = np.flatnonzero(raw.source_ids == args.validation_source)
    targets = np.asarray(raw.labels[indices])
    dataset = TransformedImageDataset(
        raw.images_path,
        indices,
        targets,
        create_image_transform(training=False),
        np.zeros(len(indices), dtype=np.int64),
    )
    labels = torch.as_tensor(targets, device=device)
    print(f"{len(indices)} validation images from {args.validation_source}")

    settings = [
        (warmup_labels, filter_k)
        for warmup_labels in WARMUP_LABELS_VALUES
        for filter_k in FILTER_K_VALUES
    ]
    accuracies = {setting: [] for setting in settings}
    for checkpoint_path in args.checkpoints:
        features, classifier = validation_features(
            checkpoint_path, dataset, device, args.workers
        )
        print(checkpoint_path)
        for warmup_labels, filter_k in settings:
            accuracy = t3a_accuracy(
                features, labels, classifier, filter_k, warmup_labels
            )
            accuracies[warmup_labels, filter_k].append(accuracy)
            print(f"  {warmup_labels:>6} M={filter_k:>4}: {accuracy:.4f}")

    print("\nmean validation accuracy over checkpoints")
    for (warmup_labels, filter_k), values in accuracies.items():
        print(f"  {warmup_labels:>6} M={filter_k:>4}: {np.mean(values):.4f}")
    best_labels, best_k = max(settings, key=lambda s: np.mean(accuracies[s]))
    print(
        f"\nselected WARMUP_LABELS = {best_labels!r}, "
        f"M (FILTER_K) = {best_k}"
    )


if __name__ == "__main__":
    main()
