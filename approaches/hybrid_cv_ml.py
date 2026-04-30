import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from approaches.base_classifier import BaseClassifier, ClassificationResult
from core.roi_detector import ROIDetector
from core.feature_extractor import FeatureExtractor
from config.settings import (
    RANDOM_SEED, CV_N_SPLITS,
    HYBRID_RF_N_ESTIMATORS, HYBRID_RF_MAX_DEPTH,
    HYBRID_SVM_C, HYBRID_SVM_GAMMA,
)
from config.class_labels import LABEL_COLORS


class HybridClassifier(BaseClassifier):
    """CV feature extraction + ML classifier."""

    def __init__(self, classifier_type: str = "random_forest",
                 selected_features: list = None):
        self.classifier_type = classifier_type
        self.roi_detector = ROIDetector()
        self.feature_extractor = FeatureExtractor()
        self.pipeline = None
        all_features = self.feature_extractor.get_feature_names()
        # Use only selected features if specified
        if selected_features:
            self.feature_names = [f for f in all_features if f in selected_features]
        else:
            self.feature_names = all_features
        self.is_trained = False

    def get_name(self) -> str:
        return f"Hybrid ({self.classifier_type})"

    def _build_pipeline(self) -> Pipeline:
        if self.classifier_type == "random_forest":
            clf = RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            )
        elif self.classifier_type == "svm":
            clf = SVC(
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_SEED,
            )
        elif self.classifier_type == "gradient_boosting":
            clf = GradientBoostingClassifier(
                random_state=RANDOM_SEED,
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ])

    def _get_param_grid(self) -> dict:
        if self.classifier_type == "random_forest":
            return {
                "classifier__n_estimators": HYBRID_RF_N_ESTIMATORS,
                "classifier__max_depth": HYBRID_RF_MAX_DEPTH,
                "classifier__min_samples_leaf": [1, 3, 5],
            }
        elif self.classifier_type == "svm":
            return {
                "classifier__C": HYBRID_SVM_C,
                "classifier__gamma": HYBRID_SVM_GAMMA,
            }
        elif self.classifier_type == "gradient_boosting":
            return {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
            }
        return {}

    def extract_features(self, img: np.ndarray) -> np.ndarray:
        """Extract feature vector from a single image."""
        pkg, regions = self.roi_detector.extract_package_and_regions(img)
        feat_dict = self.feature_extractor.extract_all(pkg, regions)
        return np.array([feat_dict[name] for name in self.feature_names], dtype=np.float64)

    def extract_features_batch(self, images: list) -> np.ndarray:
        """Extract features from multiple images."""
        X = np.zeros((len(images), len(self.feature_names)), dtype=np.float64)
        for i, img in enumerate(images):
            X[i] = self.extract_features(img)
        return X

    def train(self, images: list, labels: list, tune_hyperparams: bool = True):
        """Train the classifier on images with labels."""
        print(f"  Extracting features from {len(images)} images...")
        X = self.extract_features_batch(images)
        y = np.array(labels)

        self.pipeline = self._build_pipeline()

        if tune_hyperparams:
            param_grid = self._get_param_grid()
            cv = StratifiedKFold(n_splits=min(CV_N_SPLITS, min(np.bincount(
                [list(set(y)).index(l) for l in y]))),
                shuffle=True, random_state=RANDOM_SEED)
            grid = GridSearchCV(
                self.pipeline, param_grid,
                cv=cv, scoring="f1_macro",
                n_jobs=-1, refit=True,
            )
            print(f"  Running GridSearchCV ({self.classifier_type})...")
            grid.fit(X, y)
            self.pipeline = grid.best_estimator_
            print(f"  Best params: {grid.best_params_}")
            print(f"  Best CV F1 macro: {grid.best_score_:.4f}")
        else:
            self.pipeline.fit(X, y)

        self.is_trained = True

    def classify(self, img: np.ndarray) -> ClassificationResult:
        if not self.is_trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X = self.extract_features(img).reshape(1, -1)
        pred = self.pipeline.predict(X)[0]
        proba = {}
        if hasattr(self.pipeline, "predict_proba"):
            prob_arr = self.pipeline.predict_proba(X)[0]
            classes = self.pipeline.classes_
            proba = {c: float(p) for c, p in zip(classes, prob_arr)}
        confidence = proba.get(pred, 0.5)

        # Generate overlay
        pkg, regions = self.roi_detector.extract_package_and_regions(img)
        features = self.feature_extractor.extract_all(pkg, regions)
        overlay = self._generate_overlay(pkg, pred, features)

        # Store for visualization
        self._last_pkg = pkg
        self._last_regions = regions
        self._last_features = features

        explanation = self._generate_explanation(features, pred, proba)
        return ClassificationResult(pred, confidence, proba, explanation, overlay)

    def _generate_explanation(self, features: dict, pred: str, proba: dict) -> str:
        top_features = self.get_feature_importance()
        parts = [f"Predicted: {pred}"]
        if proba:
            parts.append(f"Probabilities: {proba}")
        if top_features:
            top3 = list(top_features.items())[:3]
            parts.append("Top features: " + ", ".join(
                f"{n}={features.get(n, 0):.4f} (imp={v:.3f})" for n, v in top3))
        return " | ".join(parts)

    def _generate_overlay(self, pkg: np.ndarray, label: str,
                          features: dict) -> np.ndarray:
        import cv2
        overlay = cv2.cvtColor(pkg, cv2.COLOR_GRAY2BGR)
        color = LABEL_COLORS.get(label, (255, 255, 255))

        # Draw wall (lead tips) — cyan
        wall = self.roi_detector.detected_wall_coords
        if wall:
            wt, wb = wall["wall_top"], wall["wall_bottom"]
            wl, wr = wall["wall_left"], wall["wall_right"]
            cv2.rectangle(overlay, (wl, wt), (wr, wb), (255, 255, 0), 1)

        # Draw die — orange
        die = self.roi_detector.detected_die_coords
        if die:
            dr1, dr2, dc1, dc2 = die
            cv2.rectangle(overlay, (dc1, dr1), (dc2, dr2), (0, 140, 255), 2)

        # Label + ratio
        cv2.putText(overlay, label, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        ratio = features.get("gap_die_ratio", 0)
        cv2.putText(overlay, f"ratio={ratio:.4f}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show top 3 feature importances
        importances = self.get_feature_importance()
        if importances:
            top3 = list(importances.items())[:3]
            for i, (name, imp) in enumerate(top3):
                val = features.get(name, 0)
                cv2.putText(overlay, f"{name}={val:.2f} (imp={imp:.3f})",
                            (10, 70 + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return overlay

    def get_feature_importance(self) -> dict:
        """Get feature importances (only for tree-based classifiers)."""
        if not self.is_trained:
            return {}
        clf = self.pipeline.named_steps["classifier"]
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            pairs = sorted(zip(self.feature_names, importances),
                           key=lambda x: x[1], reverse=True)
            return dict(pairs)
        return {}

    def save(self, filepath: str):
        with open(filepath, "wb") as f:
            pickle.dump({"pipeline": self.pipeline,
                         "classifier_type": self.classifier_type,
                         "feature_names": self.feature_names}, f)

    def load(self, filepath: str):
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.pipeline = data["pipeline"]
        self.classifier_type = data["classifier_type"]
        self.feature_names = data["feature_names"]
        self.is_trained = True
