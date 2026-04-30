import numpy as np
from sklearn.model_selection import StratifiedKFold
from evaluation.metrics import MetricsCalculator
from config.settings import CV_N_SPLITS, RANDOM_SEED


class CrossValidator:
    """Stratified K-Fold cross-validation for all approaches."""

    def __init__(self, n_splits: int = None, random_seed: int = None):
        self.n_splits = n_splits or CV_N_SPLITS
        self.random_seed = random_seed or RANDOM_SEED
        self.metrics = MetricsCalculator()

    def get_folds(self, labels: list) -> list:
        """Return list of (train_indices, val_indices) tuples."""
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                              random_state=self.random_seed)
        y = np.array(labels)
        return list(skf.split(np.zeros(len(y)), y))

    def cross_validate_hybrid(self, images: list, labels: list,
                              classifier_factory, class_labels: list = None,
                              tune_hyperparams: bool = True) -> dict:
        """Run cross-validation for Hybrid classifier.
        classifier_factory: callable that returns a new HybridClassifier instance.
        """
        folds = self.get_folds(labels)
        all_y_true = []
        all_y_pred = []
        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            print(f"\n--- Fold {fold_idx + 1}/{self.n_splits} ---")
            train_images = [images[i] for i in train_idx]
            train_labels = [labels[i] for i in train_idx]
            val_images = [images[i] for i in val_idx]
            val_labels = [labels[i] for i in val_idx]

            clf = classifier_factory()
            clf.train(train_images, train_labels, tune_hyperparams=tune_hyperparams)

            y_pred = []
            for img in val_images:
                result = clf.classify(img)
                y_pred.append(result.label)

            all_y_true.extend(val_labels)
            all_y_pred.extend(y_pred)

            f1 = self.metrics.macro_f1(val_labels, y_pred, class_labels)
            acc = self.metrics.accuracy(val_labels, y_pred)
            fold_metrics.append({"fold": fold_idx + 1, "macro_f1": f1, "accuracy": acc})
            print(f"  Fold {fold_idx + 1}: macro_f1={f1:.4f}, accuracy={acc:.4f}")

        # Overall metrics
        overall_f1 = self.metrics.macro_f1(all_y_true, all_y_pred, class_labels)
        overall_acc = self.metrics.accuracy(all_y_true, all_y_pred)
        f1_scores = [fm["macro_f1"] for fm in fold_metrics]

        report = self.metrics.classification_report(all_y_true, all_y_pred, class_labels)
        cm = self.metrics.confusion_matrix(all_y_true, all_y_pred, class_labels)

        return {
            "fold_metrics": fold_metrics,
            "overall_macro_f1": overall_f1,
            "overall_accuracy": overall_acc,
            "f1_mean": float(np.mean(f1_scores)),
            "f1_std": float(np.std(f1_scores)),
            "report": report,
            "confusion_matrix": cm,
            "y_true": all_y_true,
            "y_pred": all_y_pred,
        }

    def cross_validate_traditional(self, images: list, labels: list,
                                   classifier_factory,
                                   class_labels: list = None) -> dict:
        """Run cross-validation for Traditional CV (no training needed,
        but evaluates on same folds for fair comparison)."""
        folds = self.get_folds(labels)
        all_y_true = []
        all_y_pred = []
        fold_metrics = []

        clf = classifier_factory()
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            val_labels = [labels[i] for i in val_idx]
            y_pred = []
            for i in val_idx:
                result = clf.classify(images[i])
                y_pred.append(result.label)

            all_y_true.extend(val_labels)
            all_y_pred.extend(y_pred)

            f1 = self.metrics.macro_f1(val_labels, y_pred, class_labels)
            acc = self.metrics.accuracy(val_labels, y_pred)
            fold_metrics.append({"fold": fold_idx + 1, "macro_f1": f1, "accuracy": acc})

        overall_f1 = self.metrics.macro_f1(all_y_true, all_y_pred, class_labels)
        f1_scores = [fm["macro_f1"] for fm in fold_metrics]
        report = self.metrics.classification_report(all_y_true, all_y_pred, class_labels)
        cm = self.metrics.confusion_matrix(all_y_true, all_y_pred, class_labels)

        return {
            "fold_metrics": fold_metrics,
            "overall_macro_f1": overall_f1,
            "overall_accuracy": self.metrics.accuracy(all_y_true, all_y_pred),
            "f1_mean": float(np.mean(f1_scores)),
            "f1_std": float(np.std(f1_scores)),
            "report": report,
            "confusion_matrix": cm,
            "y_true": all_y_true,
            "y_pred": all_y_pred,
        }
