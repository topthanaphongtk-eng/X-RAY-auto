"""Train and evaluate Hybrid CV+ML classifiers."""
import sys
sys.path.insert(0, ".")

from core.image_loader import ImageLoader
from approaches.hybrid_cv_ml import HybridClassifier
from evaluation.cross_validator import CrossValidator
from evaluation.metrics import MetricsCalculator


CLASS_LABELS = ["Good", "Reject_Epoxy", "Reject_Marginal", "Reject_SealVoid"]


def main():
    print("Loading dataset...")
    loader = ImageLoader()
    dataset = loader.load_dataset()
    images = [d[0] for d in dataset]
    labels = [d[1] for d in dataset]
    print(f"Loaded {len(images)} images")

    cv = CrossValidator()

    for clf_type in ["random_forest", "svm", "gradient_boosting"]:
        print(f"\n{'='*60}")
        print(f"Training Hybrid ({clf_type})")
        print(f"{'='*60}")

        factory = lambda ct=clf_type: HybridClassifier(classifier_type=ct)
        results = cv.cross_validate_hybrid(
            images, labels, factory,
            class_labels=CLASS_LABELS,
            tune_hyperparams=True,
        )

        print(f"\n--- Overall Results ({clf_type}) ---")
        print(f"Macro F1: {results['f1_mean']:.4f} +/- {results['f1_std']:.4f}")
        print(f"Accuracy: {results['overall_accuracy']:.4f}")
        print()
        print(results["report"])

    # Train final model on all data with best approach
    print(f"\n{'='*60}")
    print("Training final Random Forest on all data...")
    print(f"{'='*60}")
    final_clf = HybridClassifier(classifier_type="random_forest")
    final_clf.train(images, labels, tune_hyperparams=True)
    final_clf.save("saved_models/hybrid_rf.pkl")
    print("Saved to saved_models/hybrid_rf.pkl")

    # Feature importance
    importance = final_clf.get_feature_importance()
    print("\nTop 10 Feature Importances:")
    for name, imp in list(importance.items())[:10]:
        print(f"  {name:30s}: {imp:.4f}")


if __name__ == "__main__":
    main()
