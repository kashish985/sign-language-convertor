"""Train and evaluate sign language landmark classifiers and save the best model."""

from typing import Dict, List, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")  # Non-interactive backend for saving plots without a display
import matplotlib.pyplot as plt

from config import (
    CONFUSION_MATRIX_PATH,
    LABEL_ENCODER_PATH,
    LANDMARKS_CSV_PATH,
    MODEL_PATH,
    NUM_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
)
from utils import ensure_directories


def load_dataset(csv_path=LANDMARKS_CSV_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Load and validate normalized landmark features and labels from CSV."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Run collect_data.py first to record samples."
        )

    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column.")

    feature_cols = [col for col in df.columns if col != "label"]
    if len(feature_cols) != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} feature columns, found {len(feature_cols)}."
        )

    df = df.dropna()
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].astype(str).to_numpy()

    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError("Need at least 2 distinct classes to train a classifier.")
    if np.min(counts) < 5:
        low_classes = [f"{cls} ({cnt})" for cls, cnt in zip(unique_classes, counts) if cnt < 5]
        raise ValueError(
            f"Each class needs at least 5 samples for stratified splitting. Too few samples for: {', '.join(low_classes)}"
        )

    return X, y


def build_candidate_models() -> Dict[str, object]:
    """Create candidate classifiers that all support predict_proba."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "MLP Neural Net": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=500,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    output_path=CONFUSION_MATRIX_PATH,
) -> None:
    """Save a labeled confusion matrix heatmap as a PNG image."""
    n_classes = len(class_names)
    fig_size = max(8.0, n_classes * 0.48)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Sign Language Classifier Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(n_classes):
        for j in range(n_classes):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=8,
                )

    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def print_most_confused_letters(cm: np.ndarray, class_names: List[str], top_k: int = 10) -> None:
    """Report the most frequently confused letter pairs and lowest-accuracy classes."""
    confusions: List[Tuple[int, str, str]] = []
    n_classes = len(class_names)

    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                confusions.append((int(cm[i, j]), class_names[i], class_names[j]))

    print("\n--- Most Confused Letters (Collect more varied data for these!) ---")
    if not confusions:
        print("None! 0 misclassifications on the test set.")
        return

    confusions.sort(key=lambda item: item[0], reverse=True)
    for count, true_lbl, pred_lbl in confusions[:top_k]:
        print(f"  True '{true_lbl}' misclassified as '{pred_lbl}': {count} time(s)")

    # Per-class recall summary for classes with errors
    row_totals = cm.sum(axis=1)
    class_recalls: List[Tuple[float, str, int, int]] = []
    for idx, label in enumerate(class_names):
        total = int(row_totals[idx])
        correct = int(cm[idx, idx])
        if total > 0 and correct < total:
            class_recalls.append((correct / total, label, correct, total))

    if class_recalls:
        class_recalls.sort(key=lambda item: item[0])
        print("\nClasses needing more training samples (lowest test recall):")
        for recall, label, correct, total in class_recalls[:8]:
            print(f"  '{label}': {recall * 100:.1f}% ({correct}/{total} correct)")


def train_and_evaluate(csv_path=LANDMARKS_CSV_PATH) -> Tuple[str, float]:
    """Load data, train candidate classifiers, pick best by test accuracy, and save artifacts."""
    ensure_directories()
    X, y = load_dataset(csv_path)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = [str(c) for c in label_encoder.classes_]

    print(f"Loaded {len(X)} samples across {len(class_names)} classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        stratify=y_encoded,
        random_state=RANDOM_STATE,
    )
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    candidates = build_candidate_models()
    best_name = ""
    best_model = None
    best_accuracy = -1.0
    best_preds = None

    print("\n--- Training & Comparing Models ---")
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        print(f"  {name:16s} -> Test Accuracy: {acc * 100:.2f}%")

        if acc > best_accuracy:
            best_accuracy = acc
            best_name = name
            best_model = model
            best_preds = preds

    print(f"\nSelected Best Model: {best_name} (Test Accuracy: {best_accuracy * 100:.2f}%)")
    print("\n--- Classification Report ---")
    print(
        classification_report(
            y_test,
            best_preds,
            target_names=class_names,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, best_preds)
    save_confusion_matrix_plot(cm, class_names, CONFUSION_MATRIX_PATH)
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")

    print_most_confused_letters(cm, class_names)

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    print(f"\nSaved best model to: {MODEL_PATH}")
    print(f"Saved label encoder to: {LABEL_ENCODER_PATH}")

    return best_name, best_accuracy


if __name__ == "__main__":
    train_and_evaluate()
