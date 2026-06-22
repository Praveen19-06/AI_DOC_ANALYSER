"""Standalone evaluation script for the trained classifier."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, load_config
from src.data_loader import load_training_dataset
from src.preprocess import preprocess_texts
from src.train import build_classifier, build_vectorizer


def main() -> int:
    """Evaluate the current training data split with the default pipeline."""

    config = load_config()
    frame = load_training_dataset()
    if frame.empty:
        print("No data available for evaluation.")
        return 1

    texts = preprocess_texts(frame["text"].tolist())
    labels = frame["label"].tolist()
    class_count = frame["label"].nunique()
    total_count = len(frame)
    suggested_test_count = max(class_count, int(round(total_count * config.test_size)))
    suggested_test_count = min(suggested_test_count, total_count - class_count)
    if suggested_test_count < class_count:
        suggested_test_count = class_count

    if total_count - suggested_test_count < class_count:
        suggested_test_count = total_count - class_count

    test_size: float | int
    if suggested_test_count <= 0:
        test_size = config.test_size
    else:
        test_size = suggested_test_count

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=config.random_state,
        stratify=labels if len(set(labels)) > 1 else None,
    )

    vectorizer = build_vectorizer(config)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = build_classifier()
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)

    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print(f"F1 Score : {f1_score(y_test, predictions, average='weighted', zero_division=0):.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion Matrix:\n")
    print(confusion_matrix(y_test, predictions))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "evaluate_model.joblib")
    joblib.dump(vectorizer, MODELS_DIR / "evaluate_vectorizer.joblib")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
