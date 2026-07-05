"""
Train and evaluate the phishing email classifier.

Pipeline:
    text --> [ TF-IDF (word n-grams) + structural URL/keyword features ]
         --> LogisticRegression --> Phishing / Safe

Outputs:
    - models/phishing_model.joblib      (the fitted pipeline)
    - outputs/confusion_matrix.png      (confusion-matrix plot)
    - outputs/metrics.txt               (accuracy + classification report)
    - console report with accuracy and confusion matrix
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless: save figures without a display
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from features import StructuralFeatures

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "emails.csv"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
LABELS = ["Safe", "Phishing"]


def load_data() -> pd.DataFrame:
    if not DATA.exists():
        raise SystemExit(
            f"No dataset at {DATA}. Run `python make_dataset.py` first, "
            "or drop your own CSV with `text,label` columns there."
        )
    df = pd.read_csv(DATA).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return df


def build_pipeline() -> Pipeline:
    # The email text column feeds two branches in parallel.
    text_col = "text"
    features = ColumnTransformer(
        transformers=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
                text_col,
            ),
            ("structural", StructuralFeatures(), text_col),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ]
    )


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)

    df = load_data()
    X = df[["text"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cv = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    report = classification_report(y_test, y_pred, target_names=LABELS)
    cm = confusion_matrix(y_test, y_pred)

    # --- console ----------------------------------------------------------
    print("=" * 60)
    print("PHISHING EMAIL DETECTION - EVALUATION")
    print("=" * 60)
    print(f"Training samples: {len(X_train)}   Test samples: {len(X_test)}")
    print(f"\nTest accuracy      : {acc:.4f}")
    print(f"5-fold CV accuracy : {cv.mean():.4f} (+/- {cv.std():.4f})")
    print("\nClassification report:")
    print(report)
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"                 pred:Safe  pred:Phishing")
    print(f"  actual:Safe        {cm[0, 0]:>4}       {cm[0, 1]:>4}")
    print(f"  actual:Phishing    {cm[1, 0]:>4}       {cm[1, 1]:>4}")

    # --- artefacts --------------------------------------------------------
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Phishing Detection - Confusion Matrix")
    plt.tight_layout()
    cm_path = OUTPUTS / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=120)
    plt.close()

    metrics_path = OUTPUTS / "metrics.txt"
    metrics_path.write_text(
        f"Test accuracy: {acc:.4f}\n"
        f"5-fold CV accuracy: {cv.mean():.4f} (+/- {cv.std():.4f})\n\n"
        f"{report}\n"
        f"Confusion matrix [[TN, FP], [FN, TP]]:\n{cm}\n"
    )

    model_path = MODELS / "phishing_model.joblib"
    joblib.dump(pipe, model_path)

    print(f"\nSaved model            -> {model_path}")
    print(f"Saved confusion matrix -> {cm_path}")
    print(f"Saved metrics          -> {metrics_path}")


if __name__ == "__main__":
    main()
