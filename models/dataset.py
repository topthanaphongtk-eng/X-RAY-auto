import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from core.roi_detector import ROIDetector
from config.settings import CNN_INPUT_SIZE, AUGMENT_ROTATION_RANGE, AUGMENT_BRIGHTNESS_RANGE, AUGMENT_NOISE_SIGMA


class XRayDataset(Dataset):
    """PyTorch dataset for X-ray IC package images."""

    def __init__(self, images: list, labels: list, label_to_id: dict,
                 augment: bool = False, roi_detector: ROIDetector = None,
                 target_size: int = None):
        self.images = images
        self.labels = labels
        self.label_to_id = label_to_id
        self.augment = augment
        self.roi_detector = roi_detector or ROIDetector()
        self.target_size = target_size or CNN_INPUT_SIZE

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]

        # Crop to package
        pkg = self.roi_detector.extract_package(img)

        # Resize
        pkg = cv2.resize(pkg, (self.target_size, self.target_size),
                         interpolation=cv2.INTER_LINEAR)

        # Augmentation
        if self.augment:
            pkg = self._augment(pkg)

        # Normalize to [0, 1] float
        pkg = pkg.astype(np.float32) / 255.0

        # Convert to tensor [1, H, W]
        tensor = torch.from_numpy(pkg).unsqueeze(0)

        label_id = self.label_to_id[label]
        return tensor, label_id

    def _augment(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]

        # Random horizontal flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)

        # Random vertical flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 0)

        # Random rotation
        angle = np.random.uniform(-AUGMENT_ROTATION_RANGE, AUGMENT_ROTATION_RANGE)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Random brightness
        delta = np.random.randint(-AUGMENT_BRIGHTNESS_RANGE, AUGMENT_BRIGHTNESS_RANGE + 1)
        img = np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)

        # Random noise
        if np.random.rand() > 0.5:
            noise = np.random.normal(0, AUGMENT_NOISE_SIGMA, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img
