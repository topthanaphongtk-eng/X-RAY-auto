import numpy as np
from collections import defaultdict


class MetricsCalculator:
    """Classification evaluation metrics."""

    def confusion_matrix(self, y_true: list, y_pred: list,
                         labels: list = None) -> np.ndarray:
        if labels is None:
            labels = sorted(set(y_true) | set(y_pred))
        n = len(labels)
        label_to_idx = {l: i for i, l in enumerate(labels)}
        cm = np.zeros((n, n), dtype=int)
        for t, p in zip(y_true, y_pred):
            if t in label_to_idx and p in label_to_idx:
                cm[label_to_idx[t], label_to_idx[p]] += 1
        return cm

    def per_class_metrics(self, y_true: list, y_pred: list,
                          labels: list = None) -> dict:
        if labels is None:
            labels = sorted(set(y_true) | set(y_pred))
        cm = self.confusion_matrix(y_true, y_pred, labels)
        metrics = {}
        for i, label in enumerate(labels):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                   if (precision + recall) > 0 else 0.0)
            support = cm[i, :].sum()
            metrics[label] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(support),
            }
        return metrics

    def macro_f1(self, y_true: list, y_pred: list, labels: list = None) -> float:
        pcm = self.per_class_metrics(y_true, y_pred, labels)
        f1s = [v["f1"] for v in pcm.values()]
        return float(np.mean(f1s)) if f1s else 0.0

    def weighted_f1(self, y_true: list, y_pred: list, labels: list = None) -> float:
        pcm = self.per_class_metrics(y_true, y_pred, labels)
        total = sum(v["support"] for v in pcm.values())
        if total == 0:
            return 0.0
        return sum(v["f1"] * v["support"] for v in pcm.values()) / total

    def accuracy(self, y_true: list, y_pred: list) -> float:
        if len(y_true) == 0:
            return 0.0
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        return correct / len(y_true)

    def classification_report(self, y_true: list, y_pred: list,
                              labels: list = None) -> str:
        if labels is None:
            labels = sorted(set(y_true) | set(y_pred))
        pcm = self.per_class_metrics(y_true, y_pred, labels)
        lines = []
        lines.append(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
        lines.append("-" * 62)
        for label in labels:
            m = pcm[label]
            lines.append(f"{label:<20} {m['precision']:>10.3f} {m['recall']:>10.3f} "
                         f"{m['f1']:>10.3f} {m['support']:>10d}")
        lines.append("-" * 62)
        lines.append(f"{'Macro F1':<20} {'':>10} {'':>10} {self.macro_f1(y_true, y_pred, labels):>10.3f} "
                     f"{len(y_true):>10d}")
        lines.append(f"{'Weighted F1':<20} {'':>10} {'':>10} {self.weighted_f1(y_true, y_pred, labels):>10.3f}")
        lines.append(f"{'Accuracy':<20} {'':>10} {'':>10} {self.accuracy(y_true, y_pred):>10.3f}")
        return "\n".join(lines)

    def format_confusion_matrix(self, cm: np.ndarray, labels: list) -> str:
        lines = []
        header = f"{'Actual \\ Pred':<20}" + "".join(f"{l:>15}" for l in labels)
        lines.append(header)
        lines.append("-" * len(header))
        for i, label in enumerate(labels):
            row = f"{label:<20}" + "".join(f"{cm[i, j]:>15d}" for j in range(len(labels)))
            lines.append(row)
        return "\n".join(lines)
