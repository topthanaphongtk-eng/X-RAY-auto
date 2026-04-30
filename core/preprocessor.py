import cv2
import numpy as np
from config.settings import (
    CNN_INPUT_SIZE, AUGMENT_ROTATION_RANGE,
    AUGMENT_BRIGHTNESS_RANGE, AUGMENT_NOISE_SIGMA,
)


class Preprocessor:
    """Image normalization and augmentation."""

    def normalize_intensity(self, img: np.ndarray, method: str = "minmax") -> np.ndarray:
        """Normalize image to float [0, 1]."""
        img_f = img.astype(np.float32)
        if method == "minmax":
            mn, mx = img_f.min(), img_f.max()
            if mx - mn > 0:
                return (img_f - mn) / (mx - mn)
            return np.zeros_like(img_f)
        elif method == "zscore":
            mean, std = img_f.mean(), img_f.std()
            if std > 0:
                return (img_f - mean) / std
            return np.zeros_like(img_f)
        elif method == "divide255":
            return img_f / 255.0
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def apply_clahe(self, img: np.ndarray, clip_limit: float = 2.0,
                    tile_size: int = 8) -> np.ndarray:
        """Contrast-limited adaptive histogram equalization."""
        if img.dtype != np.uint8:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                tileGridSize=(tile_size, tile_size))
        return clahe.apply(img)

    def resize_for_cnn(self, img: np.ndarray, target_size: int = None) -> np.ndarray:
        """Resize for CNN input."""
        target_size = target_size or CNN_INPUT_SIZE
        return cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    def augment_single(self, img: np.ndarray, seed: int = None) -> np.ndarray:
        """Apply random augmentation to a single image."""
        rng = np.random.RandomState(seed)
        result = img.copy()

        # Random horizontal flip
        if rng.rand() > 0.5:
            result = cv2.flip(result, 1)

        # Random vertical flip
        if rng.rand() > 0.5:
            result = cv2.flip(result, 0)

        # Random rotation
        angle = rng.uniform(-AUGMENT_ROTATION_RANGE, AUGMENT_ROTATION_RANGE)
        h, w = result.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        result = cv2.warpAffine(result, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Random brightness
        if result.dtype == np.uint8:
            delta = rng.randint(-AUGMENT_BRIGHTNESS_RANGE, AUGMENT_BRIGHTNESS_RANGE + 1)
            result = np.clip(result.astype(np.int16) + delta, 0, 255).astype(np.uint8)

        # Random Gaussian noise
        if rng.rand() > 0.5:
            noise = rng.normal(0, AUGMENT_NOISE_SIGMA, result.shape).astype(np.float32)
            if result.dtype == np.uint8:
                result = np.clip(result.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            else:
                result = result + noise

        return result

    def augment_batch(self, img: np.ndarray, count: int) -> list:
        """Generate multiple augmented copies of an image."""
        augmented = []
        for i in range(count):
            augmented.append(self.augment_single(img, seed=i * 7 + 13))
        return augmented
