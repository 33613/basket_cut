"""Distinguish observed free flight from close-rim contact using frozen evidence."""

import numpy as np

from reid_light.shot_selection import _observed_rim_tail


def projected_free_flight(path, release, rim_time, height):
    """Verify an observed ascending and descending arc in image coordinates."""
    duration = rim_time - release
    if not .42 <= duration <= 1.70:
        return None
    samples = [p for p in path if release - 1e-6 <= p[0] <= rim_time + .04]
    if len(samples) < 8 or abs(samples[0][0] - release) > .02 or abs(samples[-1][0] - rim_time) > .08:
        return None
    t, x, y = np.asarray(samples, dtype=float).T
    apex = int(np.argmin(y))
    lift = (y[0] - y[apex]) / height
    drop = (y[-1] - y[apex]) / height
    travel = abs(x[-1] - x[0]) / height
    if not release + .14 <= t[apex] <= rim_time - .10 or lift < .30 or drop < .10:
        return None
    if travel < .35 and (duration < .65 or lift < .45):
        return None

    u = (t - release) / duration
    fit_x = np.polyval(np.polyfit(u, x, 1), u)
    curve_y = np.polyfit(u, y, 2)
    if curve_y[0] <= 0 or not .15 <= -curve_y[1] / (2 * curve_y[0]) <= .80:
        return None
    error = np.hypot(x - fit_x, y - np.polyval(curve_y, u)) / height
    if np.quantile(error, .90) > .16 or np.max(error) > .26:
        return None
    return dict(flight_seconds=duration, apex_source_time_s=float(t[apex]), projected_travel=travel,
                rise_relative_to_height=lift, trajectory_max_error=float(np.max(error)))


def choose_shot_by_mechanism(link, tracks, ball_rows, crossing):
    """Shadow rerank existing ball candidates, including previously removed controls."""
    primary = link.get("candidates", [])
    near = [c for c in primary if (b := c.get("ball_evidence")) and b.get("mode") == "hand_to_rim_candidate"
            and (crossing is None or (b["ball_track_id"] == crossing[1]
                                      and abs(c["peak_source_time_s"] - crossing[0]) <= .24))]
    airborne = {}
    if crossing is not None:
        rim_time, ball_id = crossing
        path = [(r["source_timestamp_s"], *r["ball_track"]["center_xy"])
                for r in _observed_rim_tail(ball_rows, crossing)]
        people = {(r.track_id, r.frame_idx): r.bbox_xyxy for r in tracks}
        for c in [*primary, *link.get("earlier_ball_controls", [])]:
            ball = c.get("ball_evidence") or {}
            if ball.get("mode") != "separation_then_rim" or ball.get("ball_track_id") != ball_id:
                continue
            tid = c["track_id"]
            box = people.get((tid, c["peak_frame"]))
            if box is None:
                continue
            shape = projected_free_flight(path, c["peak_source_time_s"], rim_time, max(1., box[3] - box[1]))
            if shape and (tid not in airborne or c["score"] > airborne[tid]["score"]):
                airborne[tid] = dict(c, projected_flight=shape)

    diagnostics = dict(near_rim_track_ids=sorted({c["track_id"] for c in near}),
                       airborne_candidates=[dict(track_id=c["track_id"], **c["projected_flight"])
                                            for c in airborne.values()])
    if len(airborne) > 1:
        return None, dict(diagnostics, mechanism="uncertain", reason="multiple_airborne_launchers")
    if not airborne:
        mechanism, reason = ("near_rim", "supported_near_rim_contact") if near else ("uncertain", "no_verified_release")
        return None, dict(diagnostics, mechanism=mechanism, reason=reason)

    candidate = next(iter(airborne.values()))
    apex = candidate["projected_flight"]["apex_source_time_s"]
    release = candidate["peak_source_time_s"]

    def overlaps_verified_flight(other):
        ball = other["ball_evidence"]
        holder = (other.get("role_evidence") or {}).get("holder") or {}
        start, end = ball["contact_interval_source_s"]
        return (ball["ball_track_id"] == crossing[1] and start > release + .18 and end > apex
                and not holder.get("supported"))

    if any(c["track_id"] != candidate["track_id"] and not overlaps_verified_flight(c) for c in near):
        return None, dict(diagnostics, mechanism="uncertain", reason="conflicting_near_rim_contact")
    if candidate["track_id"] == link["shooter_track_id"]:
        return None, dict(diagnostics, mechanism="airborne", reason="existing_airborne_launcher")
    selected_ball = next((c for c in primary if c["track_id"] == link["shooter_track_id"]
                          and c.get("ball_evidence")), None)
    if selected_ball is not None and not overlaps_verified_flight(selected_ball):
        return None, dict(diagnostics, mechanism="airborne", reason="alternative_ball_control_retained")
    reason = "airborne_launcher_overrides_flight_overlap" if selected_ball else "airborne_launcher_overrides_fallback"
    return candidate, dict(diagnostics, mechanism="airborne", reason=reason)
