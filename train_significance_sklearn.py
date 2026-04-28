"""
Train a proxy significance classifier from synthetic (or real) pairs.

Labels: weak — 1 if event matches any pipeline-flagged anomaly (until incident labels exist).

Usage:
  python train_significance_sklearn.py --data-dir "data 2/synthetic_training_pairs/synthetic_pairs" --max-pairs 400 --out significance_lr.joblib
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline import run_pipeline
from significance_events import extract_atomic_events_pairwise
from event_features import stack_event_features, FEATURE_DIM
from significance_scorer import weak_label_from_anomalies


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("significance_lr.joblib"))
    args = ap.parse_args()

    paths = sorted(args.data_dir.glob("pair_*.json"))[: args.max_pairs]
    X_list, y_list = [], []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        t1, t2 = data.get("t1"), data.get("t2")
        if not t1 or not t2:
            continue
        out, g1, g2, nd, ed = run_pipeline(t1, t2, use_oid_key=False)
        evs = extract_atomic_events_pairwise(nd, ed, t2_raw=t2, pair_id=p.stem)
        if not evs:
            continue
        Xb = stack_event_features(evs, g1=g1, g2=g2, pipeline_output=out)
        yb = weak_label_from_anomalies(evs, out)
        X_list.append(Xb)
        y_list.append(yb)

    if not X_list:
        raise SystemExit("No training rows")
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=200, class_weight="balanced")
    clf.fit(X, y)

    import joblib

    joblib.dump({"model": clf, "feature_dim": FEATURE_DIM}, args.out)
    print(f"Saved {args.out}  rows={X.shape[0]}  pos_rate={y.mean():.3f}")


if __name__ == "__main__":
    main()
