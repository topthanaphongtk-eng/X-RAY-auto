"""Calibrate Traditional CV thresholds using actual feature distributions."""
import sys
import json
import numpy as np

sys.path.insert(0, ".")
from core.image_loader import ImageLoader
from core.roi_detector import ROIDetector
from core.feature_extractor import FeatureExtractor
from evaluation.metrics import MetricsCalculator


def extract_all_features(dataset):
    """Extract features from entire dataset."""
    roi = ROIDetector()
    fe = FeatureExtractor()
    all_features = []
    all_labels = []
    for img, label, path in dataset:
        pkg, regions = roi.extract_package_and_regions(img)
        features = fe.extract_all(pkg, regions)
        all_features.append(features)
        all_labels.append(label)
    return all_features, all_labels


def find_best_thresholds(features_list, labels):
    """Find optimal thresholds by grid search on key features."""
    metrics = MetricsCalculator()

    # Convert to arrays for easy analysis
    gap_die_ratios = np.array([f["gap_die_ratio"] for f in features_list])
    die_means = np.array([f["die_mean"] for f in features_list])
    global_means = np.array([f["global_mean"] for f in features_list])
    seal_means = np.array([f["seal_mean"] for f in features_list])
    dark_blobs = np.array([f["dark_blob_max"] for f in features_list])
    gap_die_ratio_mins = np.array([f["gap_die_ratio_min"] for f in features_list])
    labels_arr = np.array(labels)

    # Print feature distributions per class
    class_labels = ["Good", "Reject_Epoxy", "Reject_Marginal", "Reject_SealVoid"]
    print("=== Feature Distributions ===")
    for feat_name, feat_vals in [("gap_die_ratio", gap_die_ratios),
                                  ("gap_die_ratio_min", gap_die_ratio_mins),
                                  ("die_mean", die_means),
                                  ("global_mean", global_means),
                                  ("seal_mean", seal_means)]:
        print(f"\n{feat_name}:")
        for cl in class_labels:
            mask = labels_arr == cl
            if mask.sum() > 0:
                vals = feat_vals[mask]
                print(f"  {cl:20s}: mean={vals.mean():.3f} std={vals.std():.3f} "
                      f"min={vals.min():.3f} max={vals.max():.3f} "
                      f"p10={np.percentile(vals, 10):.3f} p90={np.percentile(vals, 90):.3f}")

    # Grid search for best thresholds
    best_f1 = 0
    best_params = {}

    # Seal void thresholds (these work well already, keep searching for fine-tuning)
    sv_global_thresholds = [195, 200, 205]
    sv_seal_thresholds = [180, 185, 190]

    # Epoxy thresholds - search more broadly
    ep_reject_thresholds = np.arange(0.90, 1.10, 0.01)
    ep_marginal_thresholds = np.arange(0.95, 1.15, 0.01)

    print("\n=== Grid Search ===")
    for sv_g in sv_global_thresholds:
        for sv_s in sv_seal_thresholds:
            for ep_r in ep_reject_thresholds:
                for ep_m in ep_marginal_thresholds:
                    if ep_m <= ep_r:
                        continue
                    y_pred = []
                    for i in range(len(labels)):
                        pred = _classify_with_params(
                            features_list[i], sv_g, sv_s, ep_r, ep_m
                        )
                        y_pred.append(pred)
                    f1 = metrics.macro_f1(labels, y_pred, class_labels)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_params = {
                            "sv_global_mean": sv_g,
                            "sv_seal_mean": sv_s,
                            "ep_ratio_reject": round(float(ep_r), 3),
                            "ep_ratio_marginal": round(float(ep_m), 3),
                        }

    print(f"\nBest Macro F1: {best_f1:.4f}")
    print(f"Best params: {best_params}")

    # Show results with best params
    y_pred = []
    for i in range(len(labels)):
        pred = _classify_with_params(
            features_list[i],
            best_params["sv_global_mean"],
            best_params["sv_seal_mean"],
            best_params["ep_ratio_reject"],
            best_params["ep_ratio_marginal"],
        )
        y_pred.append(pred)

    print(f"\n=== Results with Calibrated Thresholds ===")
    print(metrics.classification_report(labels, y_pred, class_labels))
    cm = metrics.confusion_matrix(labels, y_pred, class_labels)
    print()
    print(metrics.format_confusion_matrix(cm, class_labels))

    return best_params


def _classify_with_params(f, sv_global, sv_seal, ep_reject, ep_marginal):
    # Seal void
    if f["global_mean"] < sv_global and f["seal_mean"] < sv_seal:
        return "Reject_SealVoid"
    # Epoxy
    if f["gap_die_ratio"] < ep_reject:
        return "Reject_Epoxy"
    # Marginal
    if f["gap_die_ratio"] < ep_marginal:
        return "Reject_Marginal"
    return "Good"


if __name__ == "__main__":
    print("Loading dataset...")
    loader = ImageLoader()
    dataset = loader.load_dataset()
    print(f"Loaded {len(dataset)} images")

    print("\nExtracting features...")
    features_list, labels = extract_all_features(dataset)
    print(f"Extracted {len(features_list)} feature vectors")

    print("\nCalibrating thresholds...")
    best = find_best_thresholds(features_list, labels)

    # Save calibrated thresholds
    save_path = "saved_models/traditional_thresholds.json"
    with open(save_path, "w") as f:
        json.dump(best, f, indent=2)
    print(f"\nSaved to {save_path}")
