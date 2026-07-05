"""
Feature extraction for phishing detection.

Two complementary signal groups are combined into one feature matrix:

1. TF-IDF over the email text  -> captures phishing language
   ("verify", "urgent", "suspended", "click here", ...).
2. Hand-crafted structural features -> captures URL / formatting red flags
   (number of links, use of IP-address URLs, url shorteners, '@' in URL,
   count of urgent keywords, uppercase ratio, ...).

Both are wired together with a scikit-learn ColumnTransformer / FeatureUnion so
the whole thing lives inside a single Pipeline and can be pickled and reused.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"https?://[^\s\"'>)]+", re.IGNORECASE)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
SHORTENER_RE = re.compile(r"(bit\.ly|goo\.gl|tinyurl|t\.co|ow\.ly)", re.IGNORECASE)

URGENT_WORDS = [
    "urgent", "immediately", "verify", "suspended", "account", "password",
    "click", "confirm", "update", "alert", "expire", "expired", "final notice",
    "act now", "won", "winner", "free", "prize", "reward", "refund",
    "security", "limited", "required", "failure", "closed",
]

# Domains that look like a trusted brand but are subtly wrong -- classic phishing.
LOOKALIKE_RE = re.compile(
    r"(paypa1|g00gle|amaz0n|appleid\.apple\.com\.[a-z]|micros0ft|faceb00k)",
    re.IGNORECASE,
)

FEATURE_NAMES = [
    "num_urls",
    "has_ip_url",
    "has_shortener",
    "has_at_symbol_in_url",
    "has_lookalike_domain",
    "num_urgent_keywords",
    "uppercase_ratio",
    "num_exclamations",
    "text_length",
    "has_dollar_amount",
]


def _url_has_at(text: str) -> int:
    return int(any("@" in u for u in URL_RE.findall(text)))


def _uppercase_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isupper() for c in letters) / len(letters)


def extract_row(text: str) -> list[float]:
    lower = text.lower()
    urls = URL_RE.findall(text)
    return [
        float(len(urls)),
        float(bool(IP_URL_RE.search(text))),
        float(bool(SHORTENER_RE.search(text))),
        float(_url_has_at(text)),
        float(bool(LOOKALIKE_RE.search(text))),
        float(sum(lower.count(w) for w in URGENT_WORDS)),
        _uppercase_ratio(text),
        float(text.count("!")),
        float(len(text)),
        float(bool(re.search(r"\$\s?\d", text))),
    ]


class StructuralFeatures(BaseEstimator, TransformerMixin):
    """Turns a list of raw email strings into the hand-crafted feature matrix."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([extract_row(t) for t in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)
