# submission file using T3A (test-time classifier adjustment) during inference
#
# Iwasawa & Matsuo, "Test-Time Classifier Adjustment Module for Model-Agnostic
# Domain Generalization", NeurIPS 2021. The backbone is never changed and no
# gradients are computed: the final linear layer is replaced by class
# prototypes built from the features of confidently pseudo-labelled test
# images.

from __future__ import annotations

from pathlib import Path
import sys

SUBMISSION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SUBMISSION_DIR))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data_loading import TransformedImageDataset, make_data_loader
from image_transforms import create_image_transform
from model import NUM_CLASSES, create_resnet


CHECKPOINT_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "resnet18-acc"
    / "resnet18-acc_0.pt"
)

BATCH_SIZE = 256
NUM_WORKERS = 4
PREFETCH_FACTOR = 2
INFERENCE_GROUP_BY: str | None = None

# Per class, keep only the FILTER_K lowest-entropy supports (-1 keeps all).
# The paper searches over {1, 5, 20, 50, 100, -1}; -1 had the highest mean
# accuracy on source_2 over the three resnet18-acc seeds
# (training/t3a_filter_k.py).
FILTER_K = -1

# How the warmup supports (the classifier's weight rows) are labelled:
# "argmax" labels each row by argmax(classifier(row)) as in the official
# code; "index" labels row c as class c. With 2000 classes, rows with a large
# norm win most other rows' argmax under "argmax", so most classes start
# without a support. "index" had the higher mean accuracy on source_2 for
# every FILTER_K and every seed (training/t3a_filter_k.py).
WARMUP_LABELS = "index"


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1)


class T3A:
    """Prototype classifier that replaces a trained linear layer.

    Supports start as the classifier's weight rows, labelled as set by
    ``warmup_labels``. Every test feature is added as a support of its
    predicted class; per class only the ``filter_k`` lowest-entropy
    supports are kept. Logits are the features dotted with the normalized
    mean of each class's normalized supports.
    Supports accumulate over the whole test stream.
    """

    def __init__(
        self,
        classifier: nn.Linear,
        filter_k: int,
        warmup_labels: str = WARMUP_LABELS,
    ) -> None:
        self.classifier = classifier
        self.num_classes = classifier.out_features
        self.filter_k = filter_k
        with torch.no_grad():
            self.supports = classifier.weight.detach().clone()
            logits = classifier(self.supports)
        if warmup_labels == "argmax":
            self.labels = logits.argmax(dim=1)
        elif warmup_labels == "index":
            self.labels = torch.arange(
                self.num_classes, device=self.supports.device
            )
        else:
            raise ValueError(
                f"warmup_labels must be 'argmax' or 'index'; "
                f"got {warmup_labels!r}."
            )
        self.entropy = softmax_entropy(logits)

    def select_supports(self) -> None:
        if self.filter_k < 0:
            return
        keep = []
        for c in range(self.num_classes):
            members = torch.nonzero(self.labels == c).squeeze(1)
            order = torch.argsort(self.entropy[members])
            keep.append(members[order[: self.filter_k]])
        keep = torch.cat(keep)
        self.supports = self.supports[keep]
        self.labels = self.labels[keep]
        self.entropy = self.entropy[keep]

    @torch.no_grad()
    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """Add this batch to the supports, then classify it."""
        logits = self.classifier(features)
        self.supports = torch.cat([self.supports, features])
        self.labels = torch.cat([self.labels, logits.argmax(dim=1)])
        self.entropy = torch.cat([self.entropy, softmax_entropy(logits)])
        self.select_supports()

        one_hot = F.one_hot(self.labels, self.num_classes).to(features.dtype)
        prototypes = F.normalize(self.supports, dim=1).T @ one_hot
        return features @ F.normalize(prototypes, dim=0)


class Submission:
    def __init__(self, group_by: str | None = INFERENCE_GROUP_BY):
        torch.manual_seed(0)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = create_resnet()
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                f"Trained checkpoint not found at {CHECKPOINT_PATH}. "
                "Run the training utilities in training/ before building "
                "the submission image."
            )
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()

        self.t3a = T3A(
            self.model.get_classifier(), FILTER_K, WARMUP_LABELS
        )
        self.transform = create_image_transform(training=False)
        self.group_by = group_by

    def adapt(self, test_images, test_metadata, *args, **kwargs) -> None:
        # T3A adapts online during predict().
        return None

    @torch.no_grad()
    def predict(self, test_images, test_metadata, *args, **kwargs) -> np.ndarray:
        if len(test_images) != len(test_metadata):
            raise ValueError(
                "test_images and test_metadata must have equal length."
            )

        if not len(test_images):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)

        row_indices = np.arange(len(test_images), dtype=np.int64)
        dataset = TransformedImageDataset(
            test_images,
            row_indices,
            row_indices,
            self.transform,
            test_metadata,
        )
        loader = make_data_loader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            workers=NUM_WORKERS,
            prefetch_factor=PREFETCH_FACTOR,
            metadata=test_metadata,
            group_by=self.group_by,
        )

        logits = torch.empty(
            (len(dataset), NUM_CLASSES),
            dtype=torch.float32,
        )

        for inputs, indices, _ in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            features = self.model.forward_head(
                self.model.forward_features(inputs), pre_logits=True
            )
            logits[indices] = self.t3a(features).cpu()

        probabilities = torch.softmax(logits, dim=1)
        return probabilities.numpy().astype(np.float32, copy=False)
