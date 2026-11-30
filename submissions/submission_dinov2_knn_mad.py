from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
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
CHECKPOINT_PATH = Path("/submission") / "models" / "pre_trained_DINOv2_ViT_B16.pth"
TRAINING_DATA_DIR = Path("/submission/training_data")
TRAINING_METADATA_PATH = TRAINING_DATA_DIR / "train_data_metadata.npz"

IMAGE_BATCH_SIZE = 4
FEATURE_BATCH_SIZE = 1024
NUM_WORKERS = 4
PREFETCH_FACTOR = 2
MAD_EPSILON = 1e-6


class Submission:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                "DINOv2 backbone checkpoint not found at "
                f"{CHECKPOINT_PATH}."
            )
        self.encoder = create_dinov2_encoder(ENCODER_ARCH, CHECKPOINT_PATH)

        (
            self.training_features,
            self.training_labels,
            self.training_metadata,
        ) = self._prepare_training_data()
        self.encoder.to(self.device)
        self.transform = v2.Compose(
            [
                create_image_transform(training=False),
                v2.CenterCrop(ENCODER_SPEC.image_size),
            ]
        )

    def _prepare_training_data(
        self,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str, str]]]:
        features_path = TRAINING_DATA_DIR / "train_features.npy"
        labels_path = TRAINING_DATA_DIR / "train_labels.npy"

        features = np.load(features_path, mmap_mode="r", allow_pickle=False)
        labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)

        with np.load(TRAINING_METADATA_PATH, allow_pickle=False) as metadata:
            source_ids = metadata["source_id"].astype(str)
            batch_ids = metadata["batch_id"].astype(str)
            plate_ids = metadata["plate_id"].astype(str)

        training_metadata = list(zip(source_ids, batch_ids, plate_ids, strict=True))
        if features.shape != (len(labels), ENCODER_SPEC.feature_dim):
            raise ValueError(
                f"Invalid bundled feature shape {features.shape}."
            )
        if len(training_metadata) != len(labels):
            raise ValueError("Bundled metadata and labels have different lengths.")

        plate_group_ids = metadata_plate_group_ids(training_metadata)
        plate_group_sizes = np.bincount(plate_group_ids)
        keep_non_singletons = plate_group_sizes[plate_group_ids] > 1
        if not keep_non_singletons.all():
            print(
                f"Dropping {(~keep_non_singletons).sum()} training rows "
                "from singleton plates."
            )
        training_metadata = [
            row_metadata
            for row_metadata, keep_row in zip(
                training_metadata, keep_non_singletons
            )
            if keep_row
        ]
        labels = labels[keep_non_singletons]
        normalized = features[keep_non_singletons].astype(np.float32, copy=False)

        mad_normalize_by_group(
            normalized,
            plate_group_ids[keep_non_singletons],
            epsilon=MAD_EPSILON,
            output=normalized,
        )
        return normalized, labels, training_metadata

    def _encode(self, images, metadata) -> np.ndarray:
        indices = np.arange(len(images), dtype=np.int64)
        dataset = TransformedImageDataset(
            images,
            indices,
            indices,
            self.transform,
            metadata,
        )
        loader = make_data_loader(
            dataset,
            batch_size=IMAGE_BATCH_SIZE,
            shuffle=False,
            workers=NUM_WORKERS,
            prefetch_factor=PREFETCH_FACTOR,
        )
        features = np.empty(
            (len(dataset), ENCODER_SPEC.feature_dim), dtype=np.float32
        )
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
        self,
        test_images,
        test_metadata,
        negative_control_images,
        negative_control_metadata,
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
            raise ValueError(
                "test_images and test_metadata must have equal length."
            )
        if not len(test_images):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        if self.training_features is None:
            raise RuntimeError("predict() may only be called once.")

        features = self._encode(test_images, test_metadata)
        group_ids = metadata_plate_group_ids(test_metadata)

        mad_normalize_by_group(
            features,
            group_ids,
            epsilon=MAD_EPSILON,
            output=features,
        )

        training_features = self.training_features
        training_labels = self.training_labels
        training_metadata = self.training_metadata
        train_size = len(training_features)
        joint_features = np.empty(
            (train_size + len(features), ENCODER_SPEC.feature_dim),
            dtype=np.float32,
        )
        joint_features[:train_size] = training_features
        joint_features[train_size:] = features
        joint_metadata = training_metadata + list(test_metadata)

        # Release the separate arrays before Harmony creates its working
        # buffers. The corrected train and test rows remain together in one
        # shared coordinate system until classifier fitting and prediction finish.
        self.training_features = None
        self.training_labels = None
        self.training_metadata = None
        del training_features, training_metadata, features

        harmony_correct_experimental_batch(
            joint_features,
            joint_metadata,
            random_state=42,
            output=joint_features,
        )
        del joint_metadata
        return self._predict_from_corrected_features(
            joint_features[:train_size],
            training_labels,
            joint_features[train_size:],
        )

    def _predict_from_corrected_features(
        self,
        training_features: np.ndarray,
        training_labels: np.ndarray,
        features: np.ndarray,
    ) -> np.ndarray:
        classifier = KNeighborsClassifier(
            n_neighbors=1, algorithm="brute", metric="cosine"
        )
        classifier.fit(training_features, training_labels)

        # Keep the full benchmark class axis, even if fitting sees fewer classes.
        probabilities = np.zeros((len(features), NUM_CLASSES), dtype=np.float32)
        for start in range(0, len(features), FEATURE_BATCH_SIZE):
            stop = min(start + FEATURE_BATCH_SIZE, len(features))
            labels = classifier.predict(features[start:stop])
            probabilities[np.arange(start, stop), labels] = 1.0
        return probabilities
