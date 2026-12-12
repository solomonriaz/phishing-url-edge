"""Train and evaluate the phishing hostname model, then export it.

    python scripts/download.py && python train.py

Writes metrics.json (every number in the README comes from it),
model/model.json (what the Worker loads) and worker/test/fixture.json
(Python scores the Worker must reproduce).
"""

import base64
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.features import BUCKETS, NGRAMS, feature_slots, fnv1a, normalize, tokens

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 7


def matrix(rows: list[list[int]]) -> csr_matrix:
    indptr = np.cumsum([0] + [len(r) for r in rows])
    indices = np.fromiter((i for r in rows for i in r), dtype=np.int32)
    data = np.ones(len(indices), dtype=np.float32)
    return csr_matrix((data, indices, indptr), shape=(len(rows), BUCKETS))


def raw_slots(url: str) -> list[int]:
    """Same hashing on the untouched URL: the shortcut-prone version."""
    return sorted({fnv1a(t.encode()) % BUCKETS for t in tokens(url.strip().lower())})


def report(y: np.ndarray, score: np.ndarray) -> dict:
    pred = score >= 0.5
    fpr, tpr, _ = roc_curve(y, score)
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "recall_at_1pct_fpr": round(float(np.interp(0.01, fpr, tpr)), 4),
    }


def site(host: str) -> str:
    """Rough registered domain (last two labels), used to group the split
    so subdomains of one site never land on both sides."""
    return ".".join(host.split(".")[-2:])


def main() -> None:
    df = pd.read_csv(
        ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv",
        encoding="utf-8-sig",
        usecols=["URL", "label"],
    )
    # In the source file 1 means legitimate; here phishing is the positive class.
    df["phishing"] = 1 - df["label"]
    df["host"] = df["URL"].map(normalize)
    df = df[df["host"] != ""]
    rows_before = len(df)
    # A hostname labelled both ways cannot be learned from the name alone.
    mixed = df.groupby("host")["phishing"].nunique()
    df = df[~df["host"].isin(mixed[mixed > 1].index)]
    df = df.drop_duplicates("host")
    y = df["phishing"].to_numpy()

    metrics: dict = {
        "dataset": {
            "rows": int(rows_before),
            "unique_hosts": int(len(df)),
            "hosts_with_both_labels_dropped": int((mixed > 1).sum()),
            "phishing_share": round(float(y.mean()), 4),
        }
    }

    # 1. The shortcut: legitimate rows are all bare https://www. homepages.
    urls = df["URL"].str.strip().str.lower()
    bare_www = urls.str.match(r"^https://www\.[^/?#]+/?$")
    metrics["shortcut_rule"] = {
        "rule": "phishing unless the URL is a bare https://www. homepage",
        **report(y, (~bare_www).astype(float).to_numpy()),
    }

    # 2. A model on the raw URL with an ordinary random row split.
    raw = matrix([raw_slots(u) for u in df["URL"]])
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=y)
    naive = LogisticRegression(max_iter=2000).fit(raw[tr], y[tr])
    metrics["raw_url_random_split"] = report(y[te], naive.predict_proba(raw[te])[:, 1])

    # 3. The honest setup: hostname only, split by site.
    hosts = df["host"].tolist()
    X = matrix([feature_slots(h) for h in hosts])
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(split.split(X, y, groups=[site(h) for h in hosts]))

    metrics["baseline_majority"] = report(y[te], np.full(len(te), y[tr].mean()))
    simple = np.array(
        [[len(h), sum(c in "0123456789" for c in h), h.count("-"), h.count(".")] for h in hosts],
        dtype=float,
    )
    lengths = LogisticRegression(max_iter=1000).fit(simple[tr], y[tr])
    metrics["baseline_length_digits_hyphens_dots"] = report(
        y[te], lengths.predict_proba(simple[te])[:, 1]
    )

    model = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    weights = model.coef_[0]
    bias = float(model.intercept_[0])

    # Quantize to int8 so the Worker bundle stays small, then score with
    # the quantized weights so the reported numbers are the shipped model's.
    scale = float(np.abs(weights).max() / 127)
    q = np.clip(np.round(weights / scale), -127, 127).astype(np.int8)
    shipped = 1 / (1 + np.exp(-(X[te] @ (q.astype(np.float64) * scale) + bias)))
    metrics["hostname_model_site_split"] = report(y[te], shipped)
    metrics["hostname_model_site_split"]["test_hosts"] = int(len(te))

    (ROOT / "model").mkdir(exist_ok=True)
    (ROOT / "model" / "model.json").write_text(
        json.dumps(
            {
                "buckets": BUCKETS,
                "ngrams": list(NGRAMS),
                "bias": bias,
                "scale": scale,
                "weights_int8_base64": base64.b64encode(q.tobytes()).decode(),
            }
        )
    )
    sample = np.random.default_rng(SEED).choice(te, size=500, replace=False)
    fixture = [
        {"url": df["URL"].iloc[i], "score": float(shipped[np.where(te == i)[0][0]])}
        for i in sample
    ]
    (ROOT / "worker" / "test" / "fixture.json").write_text(json.dumps(fixture, indent=1))
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
