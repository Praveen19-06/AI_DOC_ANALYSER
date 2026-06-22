"""Train the default TF-IDF + Logistic Regression resume classifier."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, load_config
from src.data_loader import load_training_dataset
from src.preprocess import preprocess_texts
from src.utils import ensure_directory, save_json, setup_logging, timestamp


def build_vectorizer(config) -> TfidfVectorizer:
    """Create the TF-IDF feature extractor."""

    return TfidfVectorizer(
        max_features=config.max_features,
        ngram_range=(config.ngram_min, config.ngram_max),
        min_df=1,
    )


def build_classifier() -> LogisticRegression:
    """Create the default multi-class classifier."""

    return LogisticRegression(max_iter=2000, class_weight="balanced")


def save_artifacts(model, vectorizer, metrics: dict[str, float], labels: list[str]) -> tuple[Path, Path]:
    """Save the latest and versioned model artifacts."""

    ensure_directory(MODELS_DIR)
    version = timestamp()
    model_path = MODELS_DIR / f"resume_classifier_{version}.joblib"
    vectorizer_path = MODELS_DIR / f"tfidf_vectorizer_{version}.joblib"
    latest_model = MODELS_DIR / "latest_model.joblib"
    latest_vectorizer = MODELS_DIR / "latest_vectorizer.joblib"

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(model, latest_model)
    joblib.dump(vectorizer, latest_vectorizer)

    save_json(MODELS_DIR / "latest_metrics.json", metrics)
    save_json(MODELS_DIR / "latest_labels.json", {"labels": labels, "version": version})

    return model_path, vectorizer_path


def plot_confusion_matrix(y_true, y_pred, labels: list[str]) -> Path:
    """Save a confusion matrix image for quick inspection when plotting is available."""

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        path = MODELS_DIR / "confusion_matrix.txt"
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        ensure_directory(MODELS_DIR)
        with path.open("w", encoding="utf-8") as handle:
            handle.write("Confusion matrix plotting dependencies are not available.\n")
            handle.write(str(cm))
        return path

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Resume Classifier Confusion Matrix")
    path = MODELS_DIR / "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    return path


def main() -> int:
    """Train the model and print evaluation metrics."""

    logger = setup_logging()
    config = load_config()
    frame = load_training_dataset()

    if frame.empty:
        logger.error("No training data found. Add PDF resumes into data/resumes/<Category>/")
        return 1

    if frame["label"].nunique() < 2:
        logger.error("Need at least two categories to train a multi-class classifier.")
        return 1

    logger.info("Loaded %d resumes across %d categories.", len(frame), frame["label"].nunique())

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

    stratify = labels if len(set(labels)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=config.random_state,
        stratify=stratify,
    )

    vectorizer = build_vectorizer(config)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = build_classifier()
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
    recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
    f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "category_count": frame["label"].nunique(),
    }

    print("\nTraining complete")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, zero_division=0))

    cm_path = plot_confusion_matrix(y_test, predictions, sorted(frame["label"].unique().tolist()))
    logger.info("Confusion matrix saved to %s", cm_path)

    model_path, vectorizer_path = save_artifacts(model, vectorizer, metrics, sorted(frame["label"].unique().tolist()))
    logger.info("Model saved to %s", model_path)
    logger.info("Vectorizer saved to %s", vectorizer_path)
    logger.info("Metrics saved to %s", MODELS_DIR / "latest_metrics.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
