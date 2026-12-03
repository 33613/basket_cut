"""Selection policy experiments using saved shot evidence."""

from collections import defaultdict
from math import hypot
from statistics import median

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


def rim_crossing_path(rows):
    """Return the time and ball-track ID for a single observed downward rim crossing."""
    crossings = []
    for track_id, samples in _ball_samples(rows).items():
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
            crossings.append((crossing, has_role or first[-1] or last[-1], track_id))
    episodes = []
    for crossing in sorted(crossings):
        if not episodes or crossing[0] - episodes[-1][-1][0] > .24:
            episodes.append([])
        episodes[-1].append(crossing)
    if len(episodes) > 1:
        episodes = [episode for episode in episodes if any(p[1] for p in episode)]
    if len(episodes) != 1:
        return None
    time, _, track_id = next((p for p in episodes[0] if p[1]), episodes[0][0])
    return time, track_id


def infer_rim_crossing(rows):
    """Estimate a single downward rim crossing from confirmed, observed ball points."""
    crossing = rim_crossing_path(rows)
    return crossing[0] if crossing is not None else None


def _head_distance(box, x, y):
    left, top, right, bottom = box
    height = max(1., bottom - top)
    if not top - .38 * height <= y <= top + .42 * height:
        return float("inf")
    return hypot(x - (left + right) / 2, y - (top + .05 * height)) / height


def _foot_position(box):
    left, _, right, bottom = box
    return (left + right) / 2, bottom


def stationary_release_flight(tracks, ball_rows, crossing, window_start, fps):
    """Rank stationary, head-height launches that connect to a confirmed rim crossing.

    Motion and proximity are normalized by person height. This applies to all clips
    using observed ball and person boxes, including clips without a shot-action score.
    """
    if crossing is None:
        return [], "no_unique_rim_crossing"
    rim_time, ball_id = crossing
    points = []
    for row in ball_rows:
        t = row["source_timestamp_s"]
        ball = row.get("ball_track") or {}
        if (rim_time - 1.7 <= t <= rim_time + .06 and ball.get("ball_track_id") == ball_id
                and ball.get("confirmed") and ball.get("observed")):
            x, y = ball["center_xy"]
            points.append((t, row["source_frame_idx"] - window_start, x, y))
    points.sort()
    if not points or abs(points[-1][0] - rim_time) > .08:
        return [], "no_observed_rim_path"

    # Retain the connected observations leading into the crossing.
    breaks = [i for i in range(1, len(points)) if points[i][0] - points[i - 1][0] > .14]
    points = points[breaks[-1]:] if breaks else points
    near_rim = min(points, key=lambda p: abs(p[0] - rim_time))
    if rim_time - points[0][0] < .42:
        return [], "rim_path_does_not_reach_release_window"

    by_frame = defaultdict(dict)
    by_track = defaultdict(list)
    for row in tracks:
        if row.det_score >= .30:
            by_frame[row.frame_idx][row.track_id] = row.bbox_xyxy
            by_track[row.track_id].append(row)

    candidates = {}
    for i, (t, frame, x, y) in enumerate(points):
        flight_seconds = rim_time - t
        if not .42 <= flight_seconds <= 1.50:
            continue
        departure = [p for p in points[i + 1:] if .07 - 1e-6 <= p[0] - t <= .22]
        if len(departure) < 2:
            continue
        apex = min(points[i + 1:], key=lambda p: p[3])
        if not t + .14 <= apex[0] <= rim_time - .10:
            continue
        early_rise = y - median(p[3] for p in departure)
        lift, descent = y - apex[3], near_rim[3] - apex[3]
        for tid, box in by_frame[frame].items():
            height = max(1., box[3] - box[1])
            head = _head_distance(box, x, y)
            if head > .38 or early_rise < .14 * height or lift < .32 * height or descent < .10 * height:
                continue
            contact = [p for p in points[:i + 1]
                       if t - p[0] <= .20 and (other := by_frame[p[1]].get(tid)) is not None
                       and _head_distance(other, p[2], p[3]) <= .38]
            if len(contact) < 2 or t - contact[0][0] < .045:
                continue
            motion = [row for row in by_track[tid] if 0 <= (frame - row.frame_idx) / fps <= .28]
            if len(motion) < 3 or frame - min(row.frame_idx for row in motion) < .12 * fps:
                continue
            foot_x, foot_y = _foot_position(box)
            movement = max(hypot(fx - foot_x, fy - foot_y)
                           for fx, fy in (_foot_position(row.bbox_xyxy) for row in motion)) / height
            if movement > .20:
                continue
            score = .65 * (1 - head / .38) + .25 * min(1., early_rise / (.4 * height)) + .10 * (1 - movement / .20)
            candidate = dict(track_id=tid, score=score, peak_frame=frame, peak_source_time_s=t,
                             action_interval_source_s=[contact[0][0], t], support_count=len(contact),
                             ball_evidence=dict(ball_track_id=ball_id, rim_anchor_source_s=rim_time,
                                                mode="stationary_release_flight"))
            if tid not in candidates or score > candidates[tid]["score"]:
                candidates[tid] = candidate

    ranked = sorted(candidates.values(), key=lambda c: (-c["score"], c["track_id"]))
    if not ranked:
        return [], "no_supported_stationary_launch"
    if ranked[0]["score"] < .45:
        return ranked, "weak_launch_evidence"
    if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] < .12:
        return ranked, "ambiguous_launch_evidence"
    return ranked, "unique_stationary_launch"
