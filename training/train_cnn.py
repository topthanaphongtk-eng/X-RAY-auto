"""Train and evaluate CNN classifiers with cross-validation."""
import sys
import numpy as np

sys.path.insert(0, ".")
from core.image_loader import ImageLoader
from approaches.deep_learning import DeepLearningClassifier
from evaluation.cross_validator import CrossValidator
from evaluation.metrics import MetricsCalculator
from config.class_labels import LABEL_TO_ID_4CLASS, ID_TO_LABEL_4CLASS
from config.settings import RANDOM_SEED


CLASS_LABELS = ["Good", "Reject_Epoxy", "Reject_Marginal", "Reject_SealVoid"]


def main():
    print("Loading dataset...")
    loader = ImageLoader()
    dataset = loader.load_dataset()
    images = [d[0] for d in dataset]
    labels = [d[1] for d in dataset]
    print(f"Loaded {len(images)} images")

    cv = CrossValidator()
    folds = cv.get_folds(labels)
    metrics = MetricsCalculator()

    for model_type in ["mobilenet", "custom"]:
        print(f"\n{'='*60}")
        print(f"CNN: {model_type}")
        print(f"{'='*60}")

        all_y_true = []
        all_y_pred = []
        fold_f1s = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            print(f"\n--- Fold {fold_idx + 1}/{cv.n_splits} ---")
            train_images = [images[i] for i in train_idx]
            train_labels = [labels[i] for i in train_idx]
            val_images = [images[i] for i in val_idx]
            val_labels = [labels[i] for i in val_idx]

            clf = DeepLearningClassifier(
                model_type=model_type, num_classes=4,
                label_to_id=LABEL_TO_ID_4CLASS, id_to_label=ID_TO_LABEL_4CLASS,
            )
            clf.train(train_images, train_labels, val_images, val_labels, verbose=True)

            y_pred = []
            for img in val_images:
                result = clf.classify(img)
                y_pred.append(result.label)

            all_y_true.extend(val_labels)
            all_y_pred.extend(y_pred)

            f1 = metrics.macro_f1(val_labels, y_pred, CLASS_LABELS)
            fold_f1s.append(f1)
            print(f"  Fold {fold_idx + 1} macro_f1: {f1:.4f}")

        print(f"\n--- Overall Results ({model_type}) ---")
        print(f"Macro F1: {np.mean(fold_f1s):.4f} +/- {np.std(fold_f1s):.4f}")
        print(f"Accuracy: {metrics.accuracy(all_y_true, all_y_pred):.4f}")
        print()
        print(metrics.classification_report(all_y_true, all_y_pred, CLASS_LABELS))
        cm = metrics.confusion_matrix(all_y_true, all_y_pred, CLASS_LABELS)
        print()
        print(metrics.format_confusion_matrix(cm, CLASS_LABELS))

    # Train final model
    print(f"\n{'='*60}")
    print("Training final MobileNetV2 on all data...")
    print(f"{'='*60}")
    final_clf = DeepLearningClassifier(
        model_type="mobilenet", num_classes=4,
        label_to_id=LABEL_TO_ID_4CLASS, id_to_label=ID_TO_LABEL_4CLASS,
    )
    final_clf.train(images, labels, verbose=True)
    final_clf.save("saved_models/cnn_best.pth")
    print("Saved to saved_models/cnn_best.pth")


if __name__ == "__main__":
    main()
