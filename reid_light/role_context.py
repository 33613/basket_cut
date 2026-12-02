"""Screen-space role evidence for review. Input boxes are normalized (cx, cy, w, h)."""

import numpy as np


def role_features(boxes, *, version=1):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if len(boxes) < 2:
        return None
    x, y, w, h = boxes.T
    foot = y + h / 2
    coords = np.column_stack([x, foot])
    delta = coords[:, None] - coords[None, :]
    dist = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(dist, np.inf)
    nearest = np.sort(dist, axis=1)[:, :min(3, len(boxes)-1)]
    baseline = np.column_stack([x, abs(x-.5), y, foot, w, h, w/np.maximum(h, .01),
                            foot-np.median(foot), abs(x-np.median(x)), h/np.maximum(.01,np.median(h)),
                            nearest[:, 0], nearest.mean(axis=1), (dist < .16).sum(axis=1),
                            (foot[:, None] > foot).mean(axis=1), np.full(len(boxes),len(boxes))])
    if version == 1:
        return baseline
    if version != 2:
        raise ValueError(f"Unsupported role context feature version {version}")

    distances = np.hypot(delta[:, :, 0], 1.6 * delta[:, :, 1])
    np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1)[:, : min(4, len(boxes)-1)]
    nearest_distances = np.take_along_axis(distances, neighbors, axis=1)
    size_ratios = h[neighbors] / np.maximum(.02, h[:, None])
    x_quantiles = np.quantile(x, (.25, .5, .75))
    foot_quantiles = np.quantile(foot, (.25, .5, .75))
    left, right = x - .5 * w, x + .5 * w
    top, bottom = y - .5 * h, y + .5 * h
    overlap_w = np.maximum(0, np.minimum(right[:, None], right) - np.maximum(left[:, None], left))
    overlap_h = np.maximum(0, np.minimum(bottom[:, None], bottom) - np.maximum(top[:, None], top))
    overlap = overlap_w * overlap_h / np.maximum((w * h)[:, None], .0001)
    np.fill_diagonal(overlap, 0)
    return np.column_stack([
        baseline, np.minimum(x, 1 - x), np.minimum(foot, 1 - foot), (x[:, None] > x).mean(1),
        x[:, None] - x_quantiles, foot[:, None] - foot_quantiles,
        np.full(len(boxes), np.ptp(x_quantiles)), np.full(len(boxes), np.ptp(foot_quantiles)),
        distances.min(1), nearest_distances[:, -1], nearest_distances.mean(1),
        (distances < .14).sum(1), (distances < .25).sum(1),
        overlap.max(1), (overlap > .10).sum(1), size_ratios.mean(1), size_ratios.max(1),
        abs(foot - foot_quantiles[1]) / np.maximum(h, .02), h / np.maximum(.1, foot),
        w * h, np.hypot(x - x.mean(), foot - foot.mean()),
    ])


def context_probability(features, weights):
    hidden = (features - weights["mean"]) / weights["scale"]
    for i in range(2):
        hidden = np.maximum(0, hidden @ weights[f"W{i}"] + weights[f"b{i}"])
    logits = (hidden @ weights["W2"] + weights["b2"]).ravel()
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def annotate_role_context(tracklets, image_size, weights):
    """Add a review hint from repeated high-scoring frames; leave detector roles intact."""
    from collections import defaultdict
    width, height = image_size
    if width <= 0 or height <= 0:
        return
    version = int(weights.get("feature_version", 1))
    frames = defaultdict(list)
    for track in tracklets:
        for obs in track.observations:
            x1, y1, x2, y2 = obs.bbox_xyxy
            box = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
            frames[obs.frame_idx].append((track.track_uid, box))
    scores = defaultdict(list)
    for people in frames.values():
        features = role_features([box for _, box in people], version=version)
        if features is not None:
            for (uid, _), prob in zip(people, context_probability(features, weights)):
                scores[uid].append(float(prob))
    for track in tracklets:
        values = scores[track.track_uid]
        if len(values) >= 3:
            score = float(np.median(values))
            track.metadata["referee_context_median"] = score
            track.metadata["review_referee"] = score >= float(weights["threshold"])
