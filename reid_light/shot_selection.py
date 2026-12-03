"""Selection policy experiments using saved shot evidence."""

from collections import defaultdict
from math import hypot
from statistics import median

FREE_THROW_LABEL = "basketball_free_throw"
FIELD_SHOT_LABELS = ("basketball_2-point_shot", "basketball_3-point_shot")


def free_throw_action_rows(tracks, actions, goal_time_s, window_start, fps, options):
    """Keep observed, unpadded action samples where the free-throw class wins."""
    observed = {(row.track_id, row.frame_idx) for row in tracks}
    peaks = {label: {} for label in (FREE_THROW_LABEL, *FIELD_SHOT_LABELS)}
    filtered = []
    for row in actions:
        tid, frame = row["track_id"], row["frame_idx"]
        time = (window_start + frame) / fps
        if ((tid, frame) not in observed or row.get("proposal_frame_offset", 0) != 0
                or row.get("temporal_padding")
                or not goal_time_s - options.max_lookback_s <= time <= goal_time_s - options.min_flight_s):
            continue

        scores = {}
        for item in row.get("action_candidates", []) + row.get("selected_actions", []):
            label = item["label"]
            if label in peaks:
                scores[label] = max(scores.get(label, 0.), float(item["score"]))
        for label, score in scores.items():
            current = peaks[label].get(tid)
            if current is None or score > current["score"]:
                peaks[label][tid] = dict(track_id=tid, score=score, source_frame=window_start + frame)
        free_throw = scores.get(FREE_THROW_LABEL, 0.)
        field_shot = max(scores.get(label, 0.) for label in FIELD_SHOT_LABELS)
        if free_throw >= options.score_threshold and free_throw - field_shot >= .05 - 1e-9:
            filtered.append(dict(row, action_candidates=[dict(label=FREE_THROW_LABEL, score=free_throw)],
                                 selected_actions=[]))

    ranked_peaks = {label: sorted(values.values(), key=lambda p: (-p["score"], p["track_id"]))
                    for label, values in peaks.items()}
    return filtered, ranked_peaks


def rank_free_throw_candidates(link, action_candidates, *, action_weight, min_margin):
    """Fuse supported free-throw actions with time-aligned ball evidence."""
    if not action_candidates:
        return [], "no_supported_free_throw_action"

    actions = {c["track_id"]: c for c in action_candidates}
    balls = {c["track_id"]: c for c in link.get("candidates", []) if "ball_score" in (c.get("ball_evidence") or {})}
    ranked = []
    for tid in sorted(actions.keys() | balls.keys()):
        action, ball = actions.get(tid), balls.get(tid)
        if action and ball and abs(action["peak_source_time_s"] - ball["peak_source_time_s"]) > .50:
            # Separate episodes cannot corroborate one another, even for the same track.
            if action_weight * action["score"] > (1 - action_weight) * ball["ball_evidence"]["ball_score"]:
                ball = None
            else:
                action = None
        action_score = action["score"] if action else 0.
        ball_score = ball["ball_evidence"]["ball_score"] if ball else 0.
        item = dict(ball or action, score=action_weight * action_score + (1 - action_weight) * ball_score,
                    free_throw_action_score=action_score, free_throw_ball_score=ball_score)
        if action:
            item.update(action_label=FREE_THROW_LABEL, peak_score=action["peak_score"],
                        free_throw_support=action["support_count"])
        if ball:
            item["ball_evidence"] = dict(ball["ball_evidence"], free_throw_action_score=action_score)
        ranked.append(item)

    ranked.sort(key=lambda c: (-c["score"], c["track_id"]))
    if not ranked[0]["free_throw_action_score"]:
        return ranked, "ball_evidence_retained"
    if len(ranked) > 1 and ranked[0]["score"] - ranked[1]["score"] < min_margin - 1e-9:
        return ranked, "ambiguous_free_throw_scores"
    return ranked, "supported_free_throw_action"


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


def local_free_throw_ball_support(tracks, actions, ball_rows, rim_time, window_start, *, ball_threshold):
    """Find repeated raw ball observations uniquely associated with the actor's head band."""
    if rim_time is None or not actions:
        return []
    action_span = {c["track_id"]: c["action_interval_source_s"] for c in actions}
    people = defaultdict(list)
    for row in tracks:
        if row.det_score >= .30:
            people[row.frame_idx + window_start].append((row.track_id, row.bbox_xyxy))
    observed = defaultdict(dict)
    for row in ball_rows:
        frame, time = row["source_frame_idx"], row["source_timestamp_s"]
        if not .42 <= rim_time - time <= 1.50 or frame not in people:
            continue
        for ball in row.get("detections", []):
            if ball["label"] != "ball" or ball["score"] < ball_threshold:
                continue
            x1, y1, x2, y2 = ball["bbox_xyxy"]
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            nearest = sorted((_head_distance(box, x, y), tid) for tid, box in people[frame])
            distance, tid = nearest[0]
            if distance > .38 or tid not in action_span:
                continue
            if len(nearest) > 1 and nearest[1][0] - distance < .08:
                continue
            start, end = action_span[tid]
            if start - .35 <= time <= end + .35:
                observed[tid][frame] = time

    evidence = []
    for tid in action_span:
        runs = [[]]
        for frame, time in sorted(observed[tid].items()):
            if runs[-1] and time - runs[-1][-1][1] > .12 + 1e-9:
                runs.append([])
            runs[-1].append((frame, time))
        eligible = [run for run in runs if len(run) >= 3 and run[-1][1] - run[0][1] >= .06 - 1e-9]
        best = max(eligible, key=len, default=[])
        evidence.append(dict(track_id=tid, local_ball_frames=sorted(observed[tid]),
                             support_frames=[f for f, _ in best]))
    return evidence


def rank_locally_confirmed_free_throws(link, action_candidates, local_support, *, action_weight, min_margin):
    """Preserve the strong five-tier nomination or rerank locally corroborated actions."""
    chosen = link["shooter_track_id"]
    if link.get("selection_basis") == "selected_target" and any(
        c["track_id"] == chosen and c.get("ball_evidence") for c in link.get("candidates", [])
    ):
        return [], "protected_ball_selection"
    supported = {item["track_id"] for item in local_support if item["support_frames"]}
    eligible = [c for c in action_candidates if c["track_id"] in supported]
    if not eligible:
        return [], "no_local_ball_confirmation"
    return rank_free_throw_candidates(link, eligible, action_weight=action_weight, min_margin=min_margin)


def _foot_position(box):
    left, _, right, bottom = box
    return (left + right) / 2, bottom


def _observed_rim_tail(ball_rows, crossing):
    rim_time, ball_id = crossing
    rows = sorted((r for r in ball_rows
                   if rim_time - 1.7 <= r["source_timestamp_s"] <= rim_time + .06
                   and (ball := r.get("ball_track")) and ball.get("ball_track_id") == ball_id
                   and ball.get("confirmed") and ball.get("observed")),
                  key=lambda r: r["source_timestamp_s"])
    if not rows or abs(rows[-1]["source_timestamp_s"] - rim_time) > .08:
        return []
    start = max((i for i in range(1, len(rows))
                 if rows[i]["source_timestamp_s"] - rows[i-1]["source_timestamp_s"] > .14), default=0)
    return rows[start:]


def extend_ball_path_backward(ball_rows, crossing, frame_diagonal, ball_threshold):
    """Extend an observed rim path with locally consistent cached RF-DETR boxes."""
    if crossing is None:
        return {}
    tail = _observed_rim_tail(ball_rows, crossing)
    if len(tail) < 3:
        return {}

    def size(box):
        x1, y1, x2, y2 = box
        return hypot(x2 - x1, y2 - y1)

    rim_time, ball_id = crossing
    prefix = [(r["source_timestamp_s"], *r["ball_track"]["center_xy"], size(r["ball_track"]["bbox_xyxy"]))
              for r in reversed(tail[:4])]
    earlier = sorted((r for r in ball_rows if rim_time - 1.7 <= r["source_timestamp_s"] < prefix[-1][0]),
                     key=lambda r: r["source_timestamp_s"], reverse=True)
    added = {}
    for row in earlier:
        t = row["source_timestamp_s"]
        last_t, last_x, last_y, _ = prefix[-1]
        dt = last_t - t
        if dt > .13:
            break
        recent = prefix[-4:]
        speeds = [((a[1] - b[1]) / (a[0] - b[0]), (a[2] - b[2]) / (a[0] - b[0]))
                  for a, b in zip(recent, recent[1:])]
        vx = .5 * speeds[-1][0] + .5 * median(v[0] for v in speeds)
        vy = .5 * speeds[-1][1] + .5 * median(v[1] for v in speeds)
        diameter = median(p[3] for p in prefix[-5:])
        limit = .01 * frame_diagonal + .75 * diameter + .15 * hypot(vx, vy) * dt
        matches = []
        for detection in row.get("detections", []):
            if detection["label"] != "ball" or detection["score"] < ball_threshold:
                continue
            box = detection["bbox_xyxy"]
            measured = size(box)
            if not diameter / 2.5 <= measured <= 2.5 * diameter:
                continue
            x1, y1, x2, y2 = box
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            error = hypot(x - (last_x - vx * dt), y - (last_y - vy * dt))
            if error <= limit:
                matches.append((error, x, y, measured, detection))
        matches.sort(key=lambda m: m[0])
        if not matches:
            continue
        if len(matches) > 1 and matches[1][0] - matches[0][0] < .25 * diameter:
            break
        _, x, y, measured, detection = matches[0]
        prefix.append((t, x, y, measured))
        added[row["source_frame_idx"]] = dict(
            ball_track_id=ball_id, center_xy=[x, y], bbox_xyxy=detection["bbox_xyxy"],
            score=detection["score"], confirmed=True, observed=True, association_source="backward_rim",
        )
    return added if len(added) >= 3 else {}


def stationary_release_flight(tracks, ball_rows, crossing, window_start, fps):
    """Rank stationary, head-height launches that connect to a confirmed rim crossing.

    Motion and proximity are normalized by person height. This applies to all clips
    using observed ball and person boxes, including clips without a shot-action score.
    """
    if crossing is None:
        return [], "no_unique_rim_crossing"
    rim_time, ball_id = crossing
    points = [(r["source_timestamp_s"], r["source_frame_idx"] - window_start, *r["ball_track"]["center_xy"])
              for r in _observed_rim_tail(ball_rows, crossing)]
    if not points:
        return [], "no_observed_rim_path"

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
