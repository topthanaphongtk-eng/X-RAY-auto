import numpy as np
from evaluation.metrics import MetricsCalculator


class ApproachComparator:
    """Compare all classification approaches side by side."""

    def __init__(self):
        self.metrics = MetricsCalculator()

    def compare(self, results: dict, class_labels: list = None) -> dict:
        """Compare results from multiple approaches.
        results: {approach_name: {"y_true": [...], "y_pred": [...]}}
        """
        comparison = {}
        for name, data in results.items():
            y_true = data["y_true"]
            y_pred = data["y_pred"]
            pcm = self.metrics.per_class_metrics(y_true, y_pred, class_labels)
            comparison[name] = {
                "macro_f1": self.metrics.macro_f1(y_true, y_pred, class_labels),
                "weighted_f1": self.metrics.weighted_f1(y_true, y_pred, class_labels),
                "accuracy": self.metrics.accuracy(y_true, y_pred),
                "per_class": pcm,
                "confusion_matrix": self.metrics.confusion_matrix(y_true, y_pred, class_labels),
            }
        return comparison

    def format_comparison(self, comparison: dict, class_labels: list = None) -> str:
        lines = []
        lines.append("=" * 80)
        lines.append("APPROACH COMPARISON")
        lines.append("=" * 80)

        # Overall metrics table
        lines.append(f"\n{'Approach':<25} {'Macro F1':>10} {'Wtd F1':>10} {'Accuracy':>10}")
        lines.append("-" * 57)
        for name, data in comparison.items():
            lines.append(f"{name:<25} {data['macro_f1']:>10.4f} {data['weighted_f1']:>10.4f} "
                         f"{data['accuracy']:>10.4f}")

        # Per-class comparison
        if class_labels:
            for cl in class_labels:
                lines.append(f"\n--- {cl} ---")
                lines.append(f"{'Approach':<25} {'Precision':>10} {'Recall':>10} {'F1':>10}")
                lines.append("-" * 57)
                for name, data in comparison.items():
                    if cl in data["per_class"]:
                        m = data["per_class"][cl]
                        lines.append(f"{name:<25} {m['precision']:>10.3f} {m['recall']:>10.3f} "
                                     f"{m['f1']:>10.3f}")

        return "\n".join(lines)

    def consensus_analysis(self, predictions: dict) -> dict:
        """Analyze agreement between approaches.
        predictions: {approach_name: [pred_labels]}
        """
        names = list(predictions.keys())
        n_samples = len(predictions[names[0]])

        all_agree = 0
        majority_counts = {2: 0, 3: 0}  # how many approaches agree
        disagreements = []

        for i in range(n_samples):
            preds = [predictions[name][i] for name in names]
            unique = set(preds)
            if len(unique) == 1:
                all_agree += 1
            else:
                # Find majority
                from collections import Counter
                counts = Counter(preds)
                max_count = max(counts.values())
                majority_counts[max_count] = majority_counts.get(max_count, 0) + 1
                disagreements.append({"index": i, "predictions": dict(zip(names, preds))})

        return {
            "total_samples": n_samples,
            "all_agree": all_agree,
            "agreement_rate": all_agree / n_samples if n_samples > 0 else 0,
            "majority_counts": majority_counts,
            "disagreements": disagreements[:20],  # limit for display
        }
