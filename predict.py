"""
Classify new emails with the trained model.

Usage:
    python predict.py                       # runs a few built-in demo emails
    python predict.py path/to/email.txt     # classify a single .txt file
    echo "Subject: ..." | python predict.py -   # classify from stdin
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

from features import StructuralFeatures  # noqa: F401 (needed for unpickling)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "phishing_model.joblib"
LABELS = {0: "Safe", 1: "Phishing"}

DEMO_EMAILS = [
    "Subject: URGENT: verify your account\n\nYour account has been suspended. "
    "Confirm your password now at http://secure-verify-account.ru/login or it will be closed!",
    "Subject: Lunch on Friday?\n\nHi! Friday works for me, let's grab lunch at noon. "
    "See you then.",
    "Subject: You won a prize!\n\nCongratulations, you have been selected for a free "
    "$1,000 gift card. Claim now: https://bit.ly/3xPhsh9",
]


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"No model at {MODEL_PATH}. Train it first: python train.py"
        )
    return joblib.load(MODEL_PATH)


def classify(model, text: str) -> tuple[str, float]:
    row = pd.DataFrame({"text": [text]})  # pipeline expects a `text` column
    pred = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])  # P(phishing)
    return LABELS[pred], proba


def _emails_from_args() -> list[str]:
    if len(sys.argv) < 2:
        return DEMO_EMAILS
    arg = sys.argv[1]
    if arg == "-":
        return [sys.stdin.read()]
    return [Path(arg).read_text(encoding="utf-8")]


def main() -> None:
    model = load_model()
    for text in _emails_from_args():
        label, p = classify(model, text)
        preview = text.replace("\n", " ")[:70]
        print(f"[{label:>8}]  P(phishing)={p:0.2f}  | {preview}...")


if __name__ == "__main__":
    main()
