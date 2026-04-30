import os
import cv2
import numpy as np
from config.class_labels import FOLDER_TO_LABEL
from config.settings import DATASET_ROOT


class ImageLoader:
    """Loads and validates X-ray BMP images from the dataset."""

    def __init__(self, dataset_root: str = None):
        self.dataset_root = dataset_root or DATASET_ROOT

    def load_image(self, filepath: str) -> np.ndarray:
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {filepath}")
        return img

    def validate_image(self, img: np.ndarray) -> bool:
        if img is None or img.ndim != 2:
            return False
        h, w = img.shape
        if h < 100 or w < 100:
            return False
        return True

    def load_dataset(self) -> list:
        """Load all images from dataset folders.
        Returns list of (image, label, filepath) tuples.
        """
        dataset = []
        for folder_name, label in FOLDER_TO_LABEL.items():
            folder_path = os.path.join(self.dataset_root, folder_name)
            if not os.path.isdir(folder_path):
                print(f"Warning: folder not found: {folder_path}")
                continue
            for fname in sorted(os.listdir(folder_path)):
                if not fname.lower().endswith(".bmp"):
                    continue
                fpath = os.path.join(folder_path, fname)
                try:
                    img = self.load_image(fpath)
                    if self.validate_image(img):
                        dataset.append((img, label, fpath))
                    else:
                        print(f"Warning: invalid image skipped: {fpath}")
                except Exception as e:
                    print(f"Warning: error loading {fpath}: {e}")
        return dataset

    def get_class_distribution(self) -> dict:
        dist = {}
        for folder_name, label in FOLDER_TO_LABEL.items():
            folder_path = os.path.join(self.dataset_root, folder_name)
            if os.path.isdir(folder_path):
                count = len([f for f in os.listdir(folder_path) if f.lower().endswith(".bmp")])
                dist[label] = count
        return dist
