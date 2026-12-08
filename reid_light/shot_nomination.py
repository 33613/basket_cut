"""Select a scorer from local track, ball, and action evidence."""

from collections import defaultdict


def nominate(event, source, tracks, actions, ball, threshold, options, *, audit=None):
    """Re-anchor, apply contact rescue, then run the frozen visual promotion gate."""
    from cli.replay_m01_selection import apply_release_flight
    from cli.replay_shot_candidates import action_peaks, visual_candidates, visual_promotion
    from pipeline.player_link.ball_evidence import rank_with_ball
    from pipeline.player_link.evidence import rank_shooters, track_segment
    from pipeline.player_link.proposals import force_target
    from pipeline.player_link.roles import match_roles, role_support
    from reid_light.shot_contact import (
        choose_contact_backed_shooter, collect_raw_shot_contacts, contact_backed_action_rows,
    )
    from reid_light.shot_selection import rim_crossing_path

    fps = source["fps"]
    start = event["window_start_frame"]
    crossing = rim_crossing_path(ball)
    rim = round(crossing[0] * fps) / fps if crossing else None
    shifted = event
    if rim is not None:
        if event["window_start_s"] <= rim < event["window_end_s"]:
            shifted = dict(event, goal_time_s=rim,
                           partial_pre_context=rim - options.max_lookback_s < event["window_start_s"],
                           partial_post_context=rim + options.post_roll_s > event["window_end_s"])
        else:
            rim = None

    def select(timeline):
        return force_target(rank_with_ball(timeline, source, tracks, actions, ball, options),
                            timeline, source, tracks, actions, options)

    link = select(shifted)
    if audit is not None:
        audit["original_track_id"] = (select(event) if shifted is not event else link)["shooter_track_id"]
        audit["reanchored_track_id"] = link["shooter_track_id"]

    def use_candidate(candidate, basis):
        span = track_segment(candidate, tracks, fps, shifted, options)
        return apply_release_flight(link, candidate, span, start, basis=basis)

    contacts = collect_raw_shot_contacts(tracks, ball, rim, start, ball_threshold=threshold)
    filtered = contact_backed_action_rows(actions, contacts, start, fps)
    backed = rank_shooters(shifted, source, tracks, filtered, options)["candidates"] if filtered else []
    candidate, _ = choose_contact_backed_shooter(link, contacts, backed, start, min_margin=options.min_margin)
    if candidate and candidate["track_id"] != link["shooter_track_id"]:
        link = use_candidate(candidate, "local_ball_contact_action")
    if audit is not None:
        audit["contact_rescue_track_id"] = link["shooter_track_id"]

    if rim is not None:
        by_frame = defaultdict(list)
        for track in tracks:
            by_frame[track.frame_idx].append(track)
        peaks, _ = action_peaks(actions, tracks, start_frame=start, fps=fps, rim=rim,
                                score_floor=options.score_threshold)
        roles = match_roles(ball, by_frame, shifted, fps, {t.track_id for t in tracks}, lookback_s=1.75)
        support = {tid: role_support(roles, tid, rim - 1.75, rim) for tid in sorted({tid for tid, _ in roles})}
        existing = {link["shooter_track_id"], *(c["track_id"] for c in link.get("review_candidates", []))}
        visual = visual_candidates(contacts, support, roles, role_support, peaks, rim=rim, existing=existing, limit=3)
        promotion = visual_promotion(link, visual, support, peaks, allow_scorer=True)
        if promotion is not None:
            tid, frames, basis = promotion
            promoted = dict(track_id=tid, peak_frame=frames[-1] - start, peak_source_time_s=frames[-1] / fps,
                            action_interval_source_s=[frames[0] / fps, frames[-1] / fps],
                            visual_support_frames=frames)
            if basis == "visual_contact_role":
                promoted["role_contact_evidence"] = visual["paired_evidence"][tid]
            link = use_candidate(promoted, basis)
    return link, rim
