"""Selection policy experiments using saved shot evidence."""

def stronger_earlier_control(link):
    """Find a stronger removed candidate on the selected ball path using cached evidence alone."""
    original = link["shooter_track_id"]
    chosen = next((c for c in link.get("candidates", [])
                   if c.get("track_id") == original and c.get("ball_evidence")), None)
    if chosen is None:
        return None
    ball = chosen["ball_evidence"]
    path, rim = ball.get("ball_track_id"), ball.get("rim_anchor_source_s")
    control, score = ball.get("control_interval_source_s"), chosen.get("score")
    if path is None or rim is None or not control or score is None:
        return None

    eligible = []
    for candidate in link.get("earlier_ball_controls", []):
        evidence = candidate.get("ball_evidence") or {}
        interval, value = candidate.get("action_interval_source_s"), candidate.get("score")
        if (evidence.get("ball_track_id") == path and evidence.get("rim_anchor_source_s") == rim
                and interval and control[0] > interval[-1] + .025
                and value is not None and value > score):
            eligible.append(candidate)
    return max(eligible, key=lambda c: (c["score"], -c["track_id"]), default=None)


def _ball_samples(rows):
    from collections import defaultdict

    paths = defaultdict(list)
    for row in rows:
        ball = row.get("ball_track") or {}
        if not ball.get("observed") or not ball.get("confirmed") or not row.get("rims"):
            continue
        x, y = ball["center_xy"]

        def rim_distance(rim):
            a, b, c, d = rim["bbox_xyxy"]
            width = max(1.0, c - a)
            return ((x - (a + c) / 2) ** 2 + (y - (b + d) / 2) ** 2) / width ** 2

        rim = min(row["rims"], key=rim_distance)
        a, b, c, d = rim["bbox_xyxy"]
        center = ((a + c) / 2, (b + d) / 2)
        width = max(1.0, c - a)
        dx, dy = (x - center[0]) / width, (y - center[1]) / width
        if abs(dx) > .75 or abs(dy) > 1.0:
            continue
        supported = any(
            det["label"] == "ball-in-basket" and det["score"] >= .30 and rim_distance(det) <= 1.
            for det in row.get("detections", [])
        )
        paths[ball["ball_track_id"]].append(
            (float(row["source_timestamp_s"]), dx, dy, center, width, supported)
        )
    return paths


def infer_rim_crossing(rows):
    """Estimate a single downward rim crossing from confirmed, observed ball points."""
    from math import hypot

    crossings = []
    for samples in _ball_samples(rows).values():
        samples.sort()
        for i, mid in enumerate(samples):
            t, _, y, center, width, has_role = mid
            if not 0 <= y <= .6:
                continue
            before = [p for p in samples[max(i - 8, 0):i] if 0 < t - p[0] <= .12 and p[2] <= -.10]
            after = [p for p in samples[i + 1:i + 9] if 0 < p[0] - t <= .12 and p[2] >= max(.10, y)]
            if not before or not after:
                continue
            first, last = before[-1], after[0]
            if any(hypot(p[3][0] - center[0], p[3][1] - center[1]) > .25 * width for p in (first, last)):
                continue
            # Interpolate the instant the ball center moves below the rim plane.
            crossing = first[0] + (t - first[0]) * (-first[2]) / (y - first[2])
            crossings.append((crossing, has_role or first[-1] or last[-1]))
    episodes = []
    for crossing in sorted(crossings):
        if not episodes or crossing[0] - episodes[-1][-1][0] > .24:
            episodes.append([])
        episodes[-1].append(crossing)
    if len(episodes) > 1:
        episodes = [episode for episode in episodes if any(supported for _, supported in episode)]
    if len(episodes) != 1:
        return None
    first_supported = next((t for t, supported in episodes[0] if supported), episodes[0][0][0])
    return first_supported
