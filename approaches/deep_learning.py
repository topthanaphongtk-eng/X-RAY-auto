import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from approaches.base_classifier import BaseClassifier, ClassificationResult
from core.roi_detector import ROIDetector
from models.cnn_architectures import XRayMobileNetV2, SimpleCustomCNN, FocalLoss
from models.dataset import XRayDataset
from config.settings import (
    CNN_INPUT_SIZE, CNN_BATCH_SIZE, CNN_EPOCHS, CNN_LEARNING_RATE,
    CNN_WEIGHT_DECAY, CNN_EARLY_STOPPING_PATIENCE, CNN_FREEZE_EPOCHS,
    CNN_UNFREEZE_LR_MULTIPLIER, FOCAL_LOSS_GAMMA, RANDOM_SEED,
)
from config.class_labels import LABEL_TO_ID_4CLASS, ID_TO_LABEL_4CLASS, LABEL_COLORS


class DeepLearningClassifier(BaseClassifier):
    """CNN-based classification for X-ray IC inspection."""

    def __init__(self, model_type: str = "mobilenet", num_classes: int = 4,
                 label_to_id: dict = None, id_to_label: dict = None):
        self.model_type = model_type
        self.num_classes = num_classes
        self.label_to_id = label_to_id or LABEL_TO_ID_4CLASS
        self.id_to_label = id_to_label or ID_TO_LABEL_4CLASS
        self.roi_detector = ROIDetector()
        self.device = torch.device("cpu")
        self.model = None
        self.is_trained = False

    def get_name(self) -> str:
        return f"CNN ({self.model_type})"

    def _create_model(self) -> nn.Module:
        if self.model_type == "mobilenet":
            return XRayMobileNetV2(num_classes=self.num_classes, pretrained=True)
        elif self.model_type == "custom":
            return SimpleCustomCNN(num_classes=self.num_classes)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, images: list, labels: list, val_images: list = None,
              val_labels: list = None, verbose: bool = True):
        """Train the CNN."""
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

        self.model = self._create_model().to(self.device)

        # Training dataset with augmentation
        train_ds = XRayDataset(images, labels, self.label_to_id,
                               augment=True, target_size=CNN_INPUT_SIZE)

        # Weighted sampler for class imbalance
        class_counts = {}
        for l in labels:
            class_counts[l] = class_counts.get(l, 0) + 1
        weights = [1.0 / class_counts[l] for l in labels]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

        train_loader = DataLoader(train_ds, batch_size=CNN_BATCH_SIZE,
                                  sampler=sampler, num_workers=0)

        # Validation
        val_loader = None
        if val_images and val_labels:
            val_ds = XRayDataset(val_images, val_labels, self.label_to_id,
                                 augment=False, target_size=CNN_INPUT_SIZE)
            val_loader = DataLoader(val_ds, batch_size=CNN_BATCH_SIZE,
                                    shuffle=False, num_workers=0)

        # Class weights for focal loss
        total = sum(class_counts.values())
        class_weight_vals = []
        for i in range(self.num_classes):
            label = self.id_to_label[i]
            count = class_counts.get(label, 1)
            class_weight_vals.append(total / (self.num_classes * count))
        class_weights = torch.FloatTensor(class_weight_vals).to(self.device)
        criterion = FocalLoss(gamma=FOCAL_LOSS_GAMMA, weight=class_weights)

        # Phase 1: Freeze backbone, train classifier only
        if self.model_type == "mobilenet":
            for param in self.model.backbone.features.parameters():
                param.requires_grad = False
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=CNN_LEARNING_RATE, weight_decay=CNN_WEIGHT_DECAY,
            )
        else:
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=CNN_LEARNING_RATE, weight_decay=CNN_WEIGHT_DECAY,
            )

        best_val_f1 = 0
        patience_counter = 0
        best_state = None

        for epoch in range(CNN_EPOCHS):
            # Unfreeze backbone after freeze epochs
            if epoch == CNN_FREEZE_EPOCHS and self.model_type == "mobilenet":
                for param in self.model.backbone.features.parameters():
                    param.requires_grad = True
                optimizer = torch.optim.AdamW([
                    {"params": self.model.backbone.features.parameters(),
                     "lr": CNN_LEARNING_RATE * CNN_UNFREEZE_LR_MULTIPLIER},
                    {"params": self.model.backbone.classifier.parameters(),
                     "lr": CNN_LEARNING_RATE},
                ], weight_decay=CNN_WEIGHT_DECAY)

            # Train
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += batch_y.size(0)
                train_correct += predicted.eq(batch_y).sum().item()

            train_acc = train_correct / train_total if train_total > 0 else 0

            # Validate
            val_f1 = 0
            if val_loader:
                val_f1, val_acc = self._evaluate(val_loader)
                if verbose and (epoch + 1) % 5 == 0:
                    print(f"  Epoch {epoch+1}/{CNN_EPOCHS}: "
                          f"train_loss={train_loss/len(train_loader):.4f} "
                          f"train_acc={train_acc:.3f} val_f1={val_f1:.4f} val_acc={val_acc:.3f}")

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= CNN_EARLY_STOPPING_PATIENCE:
                        if verbose:
                            print(f"  Early stopping at epoch {epoch+1}")
                        break
            elif verbose and (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{CNN_EPOCHS}: "
                      f"train_loss={train_loss/len(train_loader):.4f} "
                      f"train_acc={train_acc:.3f}")

        if best_state:
            self.model.load_state_dict(best_state)

        self.model.eval()
        self.is_trained = True

    def _evaluate(self, dataloader) -> tuple:
        """Evaluate model on a dataloader. Returns (macro_f1, accuracy)."""
        self.model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device)
                outputs = self.model(batch_x)
                _, predicted = outputs.max(1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(batch_y.numpy())

        from evaluation.metrics import MetricsCalculator
        metrics = MetricsCalculator()
        pred_labels = [self.id_to_label[p] for p in all_preds]
        true_labels = [self.id_to_label[t] for t in all_labels]
        class_labels = [self.id_to_label[i] for i in range(self.num_classes)]
        f1 = metrics.macro_f1(true_labels, pred_labels, class_labels)
        acc = metrics.accuracy(true_labels, pred_labels)
        return f1, acc

    def classify(self, img: np.ndarray) -> ClassificationResult:
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Extract package and regions (for wall/die detection + features)
        pkg, regions = self.roi_detector.extract_package_and_regions(img)

        resized = cv2.resize(pkg, (CNN_INPUT_SIZE, CNN_INPUT_SIZE),
                             interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(self.device)

        self.model.eval()
        with torch.no_grad():
            output = self.model(tensor)
            probs = torch.softmax(output, dim=1)[0]

        pred_id = probs.argmax().item()
        pred_label = self.id_to_label[pred_id]
        confidence = probs[pred_id].item()
        prob_dict = {self.id_to_label[i]: probs[i].item() for i in range(self.num_classes)}

        overlay = self._generate_overlay(pkg, pred_label)
        explanation = f"CNN prediction: {pred_label} ({confidence:.1%})"

        # Store for visualization
        self._last_pkg = pkg
        self._last_regions = regions
        self._last_features = {}

        return ClassificationResult(pred_label, confidence, prob_dict, explanation, overlay)

    def _generate_overlay(self, pkg: np.ndarray, label: str) -> np.ndarray:
        overlay = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
        color = LABEL_COLORS.get(label, (255, 255, 255))

        # Draw wall (yellow) and die (orange) if available
        wall = self.roi_detector.detected_wall_coords
        die = self.roi_detector.detected_die_coords
        if wall:
            wt, wb = wall["wall_top"], wall["wall_bottom"]
            wl, wr = wall["wall_left"], wall["wall_right"]
            cv2.rectangle(overlay, (wl, wt), (wr, wb), (0, 255, 255), 1)
        if die:
            dr1, dr2, dc1, dc2 = die
            cv2.rectangle(overlay, (dc1, dr1), (dc2, dr2), (0, 140, 255), 1)

        cv2.putText(overlay, f"CNN: {label}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return overlay

    def save(self, filepath: str):
        torch.save({
            "model_state": self.model.state_dict(),
            "model_type": self.model_type,
            "num_classes": self.num_classes,
            "label_to_id": self.label_to_id,
            "id_to_label": self.id_to_label,
        }, filepath)

    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model_type = checkpoint["model_type"]
        self.num_classes = checkpoint["num_classes"]
        self.label_to_id = checkpoint["label_to_id"]
        self.id_to_label = checkpoint["id_to_label"]
        self.model = self._create_model().to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.is_trained = True
