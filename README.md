# Phishing Email Detection

A machine-learning model built with **scikit-learn** that classifies emails as
**Phishing** or **Safe** based on their textual content and URL features.

## How it works

The classifier combines two complementary feature groups inside a single
scikit-learn `Pipeline`:

1. **TF-IDF** over the email text (word uni- & bi-grams) — learns phishing
   language such as *"verify"*, *"urgent"*, *"account suspended"*, *"click here"*.
2. **Structural features** (`features.py`) — hand-crafted URL / formatting red
   flags:
   - number of URLs, IP-address URLs, URL shorteners, `@` inside a URL
   - look-alike brand domains (`paypa1`, `g00gle`, `amaz0n`, …)
   - count of urgency keywords, uppercase ratio, exclamation marks, `$` amounts

Both are fed to a `LogisticRegression` classifier.

```
email text ──► [ TF-IDF  +  URL/keyword structural features ] ──► LogisticRegression ──► Phishing / Safe
```

## Project layout

```
phishing-detector/
├── make_dataset.py   # generates a labelled synthetic email corpus -> data/emails.csv
├── features.py       # structural URL/keyword feature extractor (sklearn transformer)
├── train.py          # trains, evaluates (accuracy + confusion matrix), saves model
├── predict.py        # classify new emails with the trained model
├── requirements.txt
├── data/             # emails.csv (text,label)
├── models/           # phishing_model.joblib (fitted pipeline)
└── outputs/          # confusion_matrix.png, metrics.txt
```

## Quick start

```bash
# 1. install dependencies (use a virtualenv)
pip install -r requirements.txt

# 2. generate the dataset (or drop your own data/emails.csv with text,label columns)
python make_dataset.py

# 3. train + evaluate  (prints accuracy and confusion matrix, saves artefacts)
python train.py

# 4. classify new emails
python predict.py                    # built-in demo emails
python predict.py path/to/email.txt  # a single email file
echo "Subject: ..." | python predict.py -   # from stdin
```

## Results

On the held-out test set (25% split, balanced classes):

| Metric              | Score   |
|---------------------|---------|
| Test accuracy       | ~0.99   |
| 5-fold CV accuracy  | ~1.00   |

Confusion matrix and full classification report are written to
`outputs/confusion_matrix.png` and `outputs/metrics.txt`.

```
                 pred:Safe  pred:Phishing
  actual:Safe        100          0
  actual:Phishing      1         99
```

## Using your own data

Replace `data/emails.csv` with a CSV containing two columns:

| column | meaning                         |
|--------|---------------------------------|
| `text` | the raw email (subject + body)  |
| `label`| `1` = phishing, `0` = safe      |

Then re-run `python train.py`. No other changes are needed — the pipeline learns
the vocabulary and structural feature weights from whatever corpus is provided.

> **Note:** the bundled dataset is synthetically generated so the project runs
> end-to-end out of the box. The near-perfect accuracy reflects that clean,
> well-separated data — expect more realistic (still strong) numbers on a noisy
> real-world corpus.
