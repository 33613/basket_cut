"""Fit and evaluate referee review evidence on official E-BARD YOLO-format annotations."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reid_light.role_context import role_features, context_probability


def load_frames(dataset, *, feature_version=1):
    frames = {}
    for split in ("train", "valid", "test"):
        for row in json.loads((dataset / f"{split}_grounding_dataset_yolo.json").read_text()):
            name = Path(row["image"]).stem
            labels = json.loads(row["conversations"][-1]["value"])
            people = [p for p in labels if p["label"] in {"player", "referee"}]
            X = role_features([p["bbox_2d"] for p in people], version=feature_version)
            if X is not None:
                frames[name] = (X, [p["label"] == "referee" for p in people], name.rsplit("_", 1)[0])
    return frames


def evaluate(y, prob, threshold):
    pred = prob >= threshold
    tp = int((pred & y).sum())
    return dict(people=len(y), referees=int(y.sum()), flagged=int(pred.sum()), correct=tp,
                precision=tp/int(pred.sum()) if pred.any() else None, recall=tp/int(y.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--feature-version", type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames = load_frames(args.dataset, feature_version=args.feature_version)
    matches = sorted({v[2] for v in frames.values()}, key=lambda m: hashlib.sha256(m.encode()).digest())
    # Hold complete games apart, including when the official frame splits share games.
    groups = {"train":matches[::5]+matches[1::5]+matches[2::5],
              "validation":matches[3::5], "test":matches[4::5]}
    arrays = {}
    for key, group in groups.items():
        rows = [v for v in frames.values() if v[2] in group]
        arrays[key] = (np.concatenate([v[0] for v in rows]), np.concatenate([v[1] for v in rows]))
    X, y = arrays["train"]
    scaler = StandardScaler().fit(X)
    clf = MLPClassifier(hidden_layer_sizes=(40, 20), random_state=17, max_iter=220, alpha=0.03)
    clf.fit(scaler.transform(X), y)
    weights = {"mean":scaler.mean_, "scale":scaler.scale_}
    for i, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        weights[f"W{i}"] = w
        weights[f"b{i}"] = b
    Xv, yv = arrays["validation"]
    pv = context_probability(Xv, weights)
    assert np.allclose(pv, clf.predict_proba(scaler.transform(Xv))[:, 1])
    feasible = [t for t in np.unique(pv) if (accepted := pv >= t).sum() >= 15
                and yv[accepted].mean() >= .96]
    threshold = float(min(feasible)) if feasible else 1.0
    result = {"threshold":threshold, "matches":groups, "input":"ground-truth boxes, role labels hidden",
              "feature_version":args.feature_version}
    for key,(X,y) in arrays.items():
        result[key] = evaluate(y,context_probability(X,weights),threshold)
    np.savez_compressed(args.output/"role_context.npz", **weights,
                        threshold=threshold, feature_version=args.feature_version)
    (args.output/"role_context_metrics.json").write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!="matches"})


if __name__=="__main__":
    main()
