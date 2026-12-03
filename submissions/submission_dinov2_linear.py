"""Frozen DINOv2 ViT-B16 with a trainable PyTorch linear head."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2

from data_loading import TransformedImageDataset, make_data_loader
from feature_normalization import (
    harmony_correct_experimental_batch,
    mad_normalize_by_group,
    metadata_plate_group_ids,
)
from image_transforms import create_image_transform
from model import DINO_ENCODERS, NUM_CLASSES, create_dinov2_encoder

ENCODER_ARCH = "vit_b16"
ENCODER_SPEC = DINO_ENCODERS[ENCODER_ARCH]
CHECKPOINT_PATH = Path("/submission/models/pre_trained_DINOv2_ViT_B16.pth")
TRAINING_DATA_DIR = Path("/submission/training_data")
VALIDATION_SOURCE = "source_2"

IMAGE_BATCH_SIZE = 4
FEATURE_BATCH_SIZE = 512
NUM_WORKERS = 4
PREFETCH_FACTOR = 2
MAD_EPSILON = 1e-6
TRAINING_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 3
TRAINING_BATCH_SIZE = 1024
TRAINING_LEARNING_RATE = 1e-3
RANDOM_SEED = 42
MAX_VALIDATION_LOG_LOSS = -math.log(1e-12)

FeatureSplit = tuple[np.ndarray, np.ndarray, list[tuple[str, str, str]]]


class Submission:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                f"DINOv2 backbone checkpoint not found at {CHECKPOINT_PATH}."
            )
        self.encoder = create_dinov2_encoder(ENCODER_ARCH, CHECKPOINT_PATH).to(self.device)
        self.feature_splits = self._load_feature_splits()
        self.transform = v2.Compose(
            [
                create_image_transform(training=False),
                v2.CenterCrop(ENCODER_SPEC.image_size),
            ]
        )

    def _load_feature_splits(self) -> tuple[FeatureSplit, FeatureSplit]:
        features = np.load(
            TRAINING_DATA_DIR / "train_features.npy", mmap_mode="r", allow_pickle=False
        )
        labels = np.load(
            TRAINING_DATA_DIR / "train_labels.npy", mmap_mode="r", allow_pickle=False
        )
        if (
            labels.ndim != 1
            or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < 0) | (labels >= NUM_CLASSES))
        ):
            raise ValueError("Expected bundled labels in the benchmark class range.")
        metadata_path = TRAINING_DATA_DIR / "train_data_metadata.npz"
        with np.load(metadata_path, allow_pickle=False) as data:
            sources = data["source_id"].astype(str)
            batches = data["batch_id"].astype(str)
            plates = data["plate_id"].astype(str)

        if features.shape != (len(labels), ENCODER_SPEC.feature_dim):
            raise ValueError(f"Invalid bundled feature shape {features.shape}.")
        if not len(sources) == len(batches) == len(plates) == len(labels):
            raise ValueError("Bundled metadata and labels have different lengths.")

        metadata = list(zip(sources, batches, plates))
        groups = metadata_plate_group_ids(metadata)
        is_validation = sources == VALIDATION_SOURCE
        validation_ids = np.flatnonzero(is_validation)
        if not validation_ids.size:
            raise ValueError(f"Bundled features contain no {VALIDATION_SOURCE} rows.")
        print(f"Holding out {len(validation_ids)} {VALIDATION_SOURCE} rows.")

        is_singleton = np.bincount(groups)[groups] == 1
        dropped = np.count_nonzero(~is_validation & is_singleton)
        if dropped:
            print(f"Dropping {dropped} training rows from singleton plates.")
        training_ids = np.flatnonzero(~is_validation & ~is_singleton)
        if not training_ids.size:
            raise ValueError("No training rows remain after filtering.")

        # Plate keys include the source, so no MAD group straddles the split.
        row_ids = np.concatenate((training_ids, validation_ids))
        normalized = features[row_ids].astype(np.float32, copy=False)
        mad_normalize_by_group(
            normalized, groups[row_ids], epsilon=MAD_EPSILON, output=normalized
        )
        train_size = len(training_ids)
        training_metadata = [metadata[i] for i in training_ids]
        validation_metadata = [metadata[i] for i in validation_ids]
        return (
            (normalized[:train_size], labels[training_ids], training_metadata),
            (normalized[train_size:], labels[validation_ids], validation_metadata),
        )

    def _encode(self, images, metadata) -> np.ndarray:
        indices = np.arange(len(images), dtype=np.int64)
        dataset = TransformedImageDataset(images, indices, indices, self.transform, metadata)
        loader = make_data_loader(
            dataset,
            batch_size=IMAGE_BATCH_SIZE,
            shuffle=False,
            workers=NUM_WORKERS,
            prefetch_factor=PREFETCH_FACTOR,
        )
        features = np.empty((len(dataset), ENCODER_SPEC.feature_dim), dtype=np.float32)
        for inputs, row_indices, _ in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            with torch.inference_mode(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                batch_features = self.encoder(inputs)
            features[row_indices.numpy()] = batch_features.float().cpu().numpy()
        return features

    def adapt(
        self, test_images, test_metadata, negative_control_images, negative_control_metadata
    ) -> None:
        return None

    def predict(
        self,
        test_images,
        test_metadata,
        negative_control_images=None,
        negative_control_metadata=None,
    ) -> np.ndarray:
        if len(test_images) != len(test_metadata):
            raise ValueError("test_images and test_metadata must have equal length.")
        if not len(test_images):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        if self.feature_splits is None:
            raise RuntimeError("predict() may only be called once.")

        features = self._encode(test_images, test_metadata)
        groups = metadata_plate_group_ids(test_metadata)
        mad_normalize_by_group(features, groups, epsilon=MAD_EPSILON, output=features)

        (
            (training_features, training_labels, training_metadata),
            (validation_features, validation_labels, validation_metadata),
        ) = self.feature_splits
        train_size = len(training_features)
        validation_end = train_size + len(validation_features)
        joint_features = np.concatenate((training_features, validation_features, features))
        joint_metadata = training_metadata + validation_metadata + list(test_metadata)

        self.feature_splits = None
        del training_features, validation_features, features

        # Correct batch effects independently within each source.
        rows_by_source: dict[str, list[int]] = {}
        for row, (source, _, _) in enumerate(joint_metadata):
            rows_by_source.setdefault(source, []).append(row)
        for rows in rows_by_source.values():
            source_features = joint_features[rows]
            source_metadata = [joint_metadata[row] for row in rows]
            joint_features[rows] = harmony_correct_experimental_batch(
                source_features, source_metadata, random_state=RANDOM_SEED, output=source_features
            )
        train, validation, test = np.split(joint_features, (train_size, validation_end))
        return self._predict_from_corrected_features(
            train, training_labels, validation, validation_labels, test
        )

    def _predict_from_corrected_features(
        self,
        training_features: np.ndarray,
        training_labels: np.ndarray,
        validation_features: np.ndarray,
        validation_labels: np.ndarray,
        features: np.ndarray,
    ) -> np.ndarray:
        classes = np.unique(training_labels)
        if (
            not len(classes)
            or not np.issubdtype(classes.dtype, np.integer)
            or classes[0] < 0
            or classes[-1] >= NUM_CLASSES
        ):
            raise ValueError("Expected training labels in the benchmark class range.")

        # The evaluator expects columns for every benchmark class.
        probabilities = np.zeros((len(features), NUM_CLASSES), dtype=np.float32)
        if len(classes) == 1:
            probabilities[:, classes[0]] = 1.0
            return probabilities

        torch.manual_seed(RANDOM_SEED)
        classifier = nn.Linear(training_features.shape[1], len(classes)).to(self.device)
        optimizer = torch.optim.AdamW(
            classifier.parameters(), lr=TRAINING_LEARNING_RATE, weight_decay=0.0
        )
        # Map benchmark labels to the fitted columns. A missing class maps to -1.
        class_indices = np.full(NUM_CLASSES, -1, dtype=np.int64)
        class_indices[classes] = np.arange(len(classes))

        train = torch.from_numpy(training_features)
        targets = torch.from_numpy(class_indices[training_labels])
        validation = torch.from_numpy(validation_features)
        validation_targets = torch.from_numpy(class_indices[validation_labels])

        generator = torch.Generator().manual_seed(RANDOM_SEED)
        print(f"Training PyTorch linear probe on {self.device.type} ({len(classes)} classes).")

        best_loss = math.inf
        best_epoch = 0
        best_state = None
        for epoch in range(1, TRAINING_EPOCHS + 1):
            classifier.train()
            permutation = torch.randperm(len(train), generator=generator)
            cumulative_loss = torch.zeros((), device=self.device)
            for rows in permutation.split(TRAINING_BATCH_SIZE):
                batch = train[rows].to(self.device)
                labels = targets[rows].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(classifier(batch), labels)
                loss.backward()
                optimizer.step()
                cumulative_loss += loss.detach() * len(rows)
            validation_loss, validation_accuracy = self._validation_metrics(
                classifier, validation, validation_targets
            )
            print(
                f"linear-probe epoch {epoch}/{TRAINING_EPOCHS} "
                f"train_loss={cumulative_loss.item() / len(train):.6f} "
                f"{VALIDATION_SOURCE}_val_log_loss={validation_loss:.6f} "
                f"{VALIDATION_SOURCE}_val_accuracy={validation_accuracy:.2%}"
            )
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_epoch = epoch
                best_state = deepcopy(classifier.state_dict())
            if epoch - best_epoch >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch}.")
                break

        if best_state is None:
            raise RuntimeError("The probe never achieved a finite validation loss.")
        classifier.load_state_dict(best_state)
        print(f"Using epoch {best_epoch} (validation log loss={best_loss:.6f}).")
        classifier.eval()
        with torch.inference_mode():
            for start in range(0, len(features), FEATURE_BATCH_SIZE):
                stop = min(start + FEATURE_BATCH_SIZE, len(features))
                batch = torch.from_numpy(features[start:stop]).to(self.device)
                probabilities[start:stop, classes] = classifier(batch).softmax(dim=1).cpu().numpy()
        return probabilities

    @torch.inference_mode()
    def _validation_metrics(
        self, classifier: nn.Linear, features: torch.Tensor, targets: torch.Tensor
    ) -> tuple[float, float]:
        classifier.eval()
        loss_sum = torch.zeros((), device=self.device)
        correct = torch.zeros((), dtype=torch.int64, device=self.device)
        for batch, labels in zip(
            features.split(FEATURE_BATCH_SIZE), targets.split(FEATURE_BATCH_SIZE)
        ):
            logits = classifier(batch.to(self.device))
            labels = labels.to(self.device)
            losses = F.cross_entropy(logits, labels, reduction="none", ignore_index=-1)
            losses = losses.masked_fill(labels == -1, MAX_VALIDATION_LOG_LOSS)
            loss_sum += losses.clamp_max(MAX_VALIDATION_LOG_LOSS).sum()
            correct += (logits.argmax(dim=1) == labels).sum()
        return loss_sum.item() / len(features), correct.item() / len(features)
