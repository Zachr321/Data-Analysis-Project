"""
Does rule e (the edit-distance `_guess` tokens) help TF-IDF + LR?
Trains LR on folds 1-4 twice, with and without the `_guess` tokens, using the tuned C per label,
and reports ROC-AUC on fold 0 (validation) and on the test set.

Usage:  python guess_ablation.py --data out --preds preds
Writes: results/guess_ablation.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from preprocess import build_tfidf, LABELS


def strip_guess(s):
    return s.fillna("").str.replace(r"\S+_guess\b", "", regex=True).str.replace(r"\s+", " ", regex=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="out")
    ap.add_argument("--preds", default="preds")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    tr = pd.read_csv(Path(a.data) / "train_clean.csv").merge(pd.read_csv(Path(a.data) / "folds.csv"), on="id")
    te = pd.read_csv(Path(a.data) / "test_clean.csv")
    C = json.load(open(Path(a.preds) / "best_c.json"))["lr"]
    fit, val = tr[tr.fold != 0], tr[tr.fold == 0]
    rows = []
    for name, f in [("with _guess", lambda s: s.fillna("")), ("without _guess", strip_guess)]:
        w, c = build_tfidf(f(fit.text_tfidf))
        X = lambda s: sp.hstack([w.transform(f(s)), c.transform(f(s))]).tocsr()
        Xf, Xv, Xt = X(fit.text_tfidf), X(val.text_tfidf), X(te.text_tfidf)
        for l in LABELS:
            m = LogisticRegression(C=C[l], solver="liblinear", max_iter=1000).fit(Xf, fit[l])
            rows.append({"version": name, "label": l,
                         "val_auc": roc_auc_score(val[l], m.predict_proba(Xv)[:, 1]),
                         "test_auc": roc_auc_score(te[l], m.predict_proba(Xt)[:, 1])})
        print(name, "done", flush=True)
    t = pd.DataFrame(rows).pivot(index="label", columns="version", values=["val_auc", "test_auc"]).loc[LABELS]
    t.loc["mean"] = t.mean()
    t.columns = [f"{v} ({k.replace('_auc', '')})" for k, v in t.columns]
    print(t.round(4).to_string())
    Path(a.results).mkdir(exist_ok=True)
    t.round(4).to_csv(Path(a.results) / "guess_ablation.csv")


if __name__ == "__main__":
    main()
