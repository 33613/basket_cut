"""Review gates for the precision-first scorer experiment, using machine evidence only."""

from math import isfinite

from reid_light.schemas import Tracklet


def shooter_review_reason(link: dict, track: Tracklet) -> str | None:
    """Require corroborated shot evidence to survive the ReID segment cleanup."""
    if link.get("status") != "candidate" or link.get("shooter_track_id") != track.raw_track_id:
        return "shooter_unverified_nomination"

    basis = link.get("selection_basis")
    candidate = next((c for c in link.get("candidates", []) if c["track_id"] == track.raw_track_id), {})
    ball = candidate.get("ball_evidence") or {}
    local = candidate.get("local_contact") or {}
    if basis == "selected_target" and ball:
        ambiguous = {"ambiguous_ball_actor_evidence", "conflicting_stable_holder_and_ball_action_evidence"}
        if ambiguous.intersection(link.get("diagnostics", [])):
            return "shooter_conflicting_ball_evidence"
        holder = (candidate.get("role_evidence") or {}).get("holder") or {}
        if not holder.get("supported") and (ball.get("action_score") or 0.0) < 0.35:
            return "shooter_ball_contact_without_corroboration"
        contact_frames = {point["source_frame_idx"] for point in candidate.get("evidence", [])
                          if "source_frame_idx" in point}
        rim = ball.get("rim_anchor_source_s")
    elif basis == "local_ball_contact_action" and local.get("track_id") == track.raw_track_id:
        # Replay already required an action winner and a stable, unique local ball contact.
        contact_frames = set(local.get("source_frames", []))
        rim = link.get("inferred_rim_time_s")
    else:
        return "shooter_unverified_nomination"

    if len(contact_frames & track.frame_set) < 3:
        return "shooter_contact_lost_after_cleanup"
    if any(track.start_frame < frame <= track.end_frame for frame in track.metadata.get("shot_cut_frames", ())):
        return "shooter_segment_crosses_camera_cut"
    if not isinstance(rim, (int, float)) or not isfinite(rim):
        return "shooter_rim_time_missing"
    near_rim = [o.timestamp_s for o in track.clean_observations(fallback_to_all=False)
                if rim - 1.25 <= o.timestamp_s <= rim + 0.25]
    if len(near_rim) < 3 or max(near_rim) - min(near_rim) < 0.12 - 1e-9:
        return "shooter_insufficient_clean_frames_near_rim"
    return None
