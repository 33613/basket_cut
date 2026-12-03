"""Generate additional shooter contact candidates from cached real ball boxes."""

from collections import defaultdict
from math import hypot

from reid_light.shot_selection import _head_distance


def _near_rim(row, x, y):
    for rim in row.get("rims", []):
        x1, y1, x2, y2 = rim["bbox_xyxy"]
        distance = hypot(max(x1 - x, 0., x - x2), max(y1 - y, 0., y - y2))
        if distance <= .75 * max(1., x2 - x1):
            return True
    return False


def _contact_runs(observations):
    runs = []
    for point in sorted(observations.values()):
        if not runs or point[0] - runs[-1][-1][0] > .12 + 1e-9:
            runs.append([])
        runs[-1].append(point)
    for run in runs:
        if len(run) < 3 or run[-1][0] - run[0][0] < .06 - 1e-9:
            continue
        stable = any(
            .05 - 1e-9 <= b[0] - a[0] <= .20 + 1e-9 and hypot(b[2] - a[2], b[3] - a[3]) <= .18
            for i, a in enumerate(run) for b in run[i + 1:]
        )
        if stable:
            yield run


def collect_raw_shot_contacts(tracks, ball_rows, rim_time, window_start, *, ball_threshold):
    """Find stable, actor-local ball observations before a machine-anchored rim event."""
    if rim_time is None:
        return []
    people = defaultdict(list)
    for row in tracks:
        if row.det_score >= .30:
            people[row.frame_idx + window_start].append((row.track_id, row.bbox_xyxy))

    observations = defaultdict(dict)
    for row in ball_rows:
        frame, time = row["source_frame_idx"], row["source_timestamp_s"]
        lead = rim_time - time
        if frame not in people or not (.03 <= lead <= .35 or .42 <= lead <= 1.50):
            continue
        for ball in row.get("detections", []):
            if ball["label"] != "ball" or ball["score"] < ball_threshold:
                continue
            x1, y1, x2, y2 = ball["bbox_xyxy"]
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            if lead <= .35 and not _near_rim(row, x, y):
                continue
            ranked = sorted((_head_distance(box, x, y), tid, box) for tid, box in people[frame])
            distance, tid, box = ranked[0]
            if distance > .38 or (len(ranked) > 1 and ranked[1][0] - distance < .08):
                continue
            route = "near_rim" if lead <= .35 else "earlier_contact"
            x1, y1, x2, y2 = box
            height = max(1., y2 - y1)
            point = (time, frame, (x - (x1 + x2) / 2) / height, (y - y1) / height, distance)
            current = observations[tid, route].get(frame)
            if current is None or distance < current[-1]:
                observations[tid, route][frame] = point

    contacts = []
    for (tid, route), points in sorted(observations.items()):
        for run in _contact_runs(points):
            contacts.append(dict(track_id=tid, route=route, start_s=run[0][0], end_s=run[-1][0],
                                 source_frames=[point[1] for point in run]))
    return contacts


def _action_near_contact(time, contact):
    return contact["start_s"] - .40 <= time <= contact["end_s"] + .18


def contact_backed_action_rows(actions, contacts, window_start, fps):
    """Keep the cached shot sampling near that same actor's local ball contact."""
    by_track = defaultdict(list)
    for contact in contacts:
        by_track[contact["track_id"]].append(contact)
    offset = window_start / fps
    filtered = []
    for action in actions:
        if action.get("temporal_padding") or action.get("proposal_frame_offset", 0) != 0:
            continue
        time = offset + action["frame_idx"] / fps
        if any(_action_near_contact(time, c) for c in by_track[action["track_id"]]):
            filtered.append(action)
    return filtered


def choose_contact_backed_shooter(link, contacts, actions, window_start, *, min_margin):
    """Keep accepted ball-path nominations and require a clear action winner for a recovery."""
    chosen = link["shooter_track_id"]
    if link["selection_basis"] == "selected_target" and any(
        c["track_id"] == chosen and c.get("ball_evidence") for c in link.get("candidates", [])
    ):
        return None, "protected_ball_selection"
    if not actions:
        return None, "no_contact_backed_action"
    if len(actions) > 1 and actions[0]["score"] - actions[1]["score"] < min_margin - 1e-9:
        return None, "ambiguous_contact_backed_actions"

    best = actions[0]
    peak = best["peak_source_time_s"]
    contact = min((c for c in contacts if c["track_id"] == best["track_id"] and _action_near_contact(peak, c)),
                  key=lambda c: (abs(c["end_s"] - peak), -len(c["source_frames"])))
    candidate = dict(best, local_contact=contact, peak_frame=contact["source_frames"][-1] - window_start,
                     peak_source_time_s=contact["end_s"], action_interval_source_s=[contact["start_s"], contact["end_s"]])
    return candidate, "contact_backed_action"
