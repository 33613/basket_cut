"""Replay M01 shooter selection on frozen tracks, action scores, and ball detections."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from math import hypot
from pathlib import Path
from statistics import mean
import subprocess
import sys

from reid_light.shot_contact import choose_contact_backed_shooter, collect_raw_shot_contacts, contact_backed_action_rows
from reid_light.shot_mechanism import choose_shot_by_mechanism
from reid_light.shot_selection import (
    FREE_THROW_LABEL,
    extend_ball_path_backward,
    free_throw_action_rows,
    local_free_throw_ball_support,
    rank_free_throw_candidates,
    rank_locally_confirmed_free_throws,
    rim_crossing_path,
    stationary_release_flight,
    stronger_earlier_control,
)


def apply_release_flight(link, candidate, trajectory, window_start, *, basis="stationary_release_flight"):
    tid = candidate["track_id"]
    proposal = dict(candidate, track_uid=f"{link['event_id']}:T{tid:04d}",
                    peak_source_frame=window_start + candidate["peak_frame"], trajectory=trajectory,
                    basis=basis, verified=False)
    candidates = [c for c in link.get("candidates", []) if c["track_id"] != tid]
    review = [c for c in link.get("review_candidates", []) if c["track_id"] != tid]
    return dict(link, shooter_track_id=tid, track_uid=proposal["track_uid"], status="candidate",
                selection_basis=basis, trajectory=trajectory,
                candidate_track_id=tid, candidate_basis=proposal["basis"], candidate_trajectory=trajectory,
                candidates=[proposal, *candidates[:4]], review_candidates=[proposal, *review[:4]])


def verify_cached_selector(cache, upstream, revision):
    provenance = json.loads((cache / "cache_key.json").read_text())
    if provenance["commit"] != revision:
        raise ValueError(f"{cache}: cached selector is {provenance['commit']}, checkout is {revision}")
    for filename, expected in provenance["selector"].items():
        actual = hashlib.sha256((upstream / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{filename}: checkout differs from the selector used by the cache")


def replay_backward_ball(tracks, ball, crossing, window_start, source, original_reason, *, ball_threshold):
    if original_reason not in {"no_supported_stationary_launch", "rim_path_does_not_reach_release_window"}:
        return [], "existing_path_unchanged", []
    recovered = extend_ball_path_backward(ball, crossing, hypot(source["width"], source["height"]), ball_threshold)
    if not recovered:
        return [], "no_recoverable_prefix", []

    repaired = [dict(row, ball_track=recovered[row["source_frame_idx"]])
                if row["source_frame_idx"] in recovered else row for row in ball]
    ranked, reason = stationary_release_flight(tracks, repaired, crossing, window_start, source["fps"])
    if reason == "unique_stationary_launch":
        start, end = ranked[0]["action_interval_source_s"]
        if not any(start - 1e-6 <= frame / source["fps"] <= end + 1e-6 for frame in recovered):
            reason = "chosen_launch_does_not_use_recovered_frames"
    return ranked, reason, sorted(recovered)


def gate_free_throw_action(ranked, reason, min_score):
    """Apply an absolute SlowFast score floor to the corroborated winner."""
    if reason == "supported_free_throw_action" and ranked[0]["free_throw_action_score"] < min_score:
        return "below_free_throw_action_threshold"
    return reason


def run_replay(cache_dir, upstream, *, compare_release_flight=False, compare_backward_ball=False,
               free_throw_action_weight=None, compare_free_throw_local_ball=False,
               free_throw_min_action_score=0., free_throw_action_thresholds=(), compare_shot_mechanisms=False,
               compare_contact_rescue=False):
    # Use the exact upstream checkout that produced the cache, without importing GPU models.
    sys.path.insert(0, str(upstream))
    from contracts.schema import read_jsonl
    from contracts.tracks import load_tracks
    from pipeline.media import sha256_file
    from pipeline.player_link.ball_evidence import rank_with_ball
    from pipeline.player_link.evidence import rank_shooters, track_segment
    from pipeline.player_link.events import LinkOptions
    from pipeline.player_link.proposals import force_target

    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    predictions = {}
    handoff = {}
    release_handoff = {}
    backward_handoff = {}
    free_throw_handoff = {}
    free_throw_local_handoff = {}
    mechanism_handoff = {}
    contact_handoff = {}
    for protocol_path in sorted((cache_dir / "link").glob("[0-9]*-[0-9]*/protocol.json")):
        root = protocol_path.parent
        verify_cached_selector(root, upstream, revision)
        protocol = json.loads(protocol_path.read_text())
        options = LinkOptions(**protocol["options"]).validate()
        if options.min_track_observed_s:
            raise ValueError(f"{root}: cached track-quality outputs required for replay")
        for event in protocol["events"]:
            clip = event["event_id"]
            if clip in predictions:
                raise ValueError(f"Duplicate cache event {clip}")
            if "goal_interval_start_s" in event:
                raise ValueError(f"{clip}: this experiment expects nominal point timestamps")
            event_dir = root / "events" / clip
            source = protocol["sources"][event["video_id"]]
            meta = json.loads((event_dir / "video_meta.json").read_text())
            tracks = [r for group in load_tracks(event_dir / "tracks.jsonl", meta).values() for r in group]
            actions = list(read_jsonl(event_dir / "actions.jsonl"))
            ball = list(read_jsonl(event_dir / "ball/ball.jsonl"))
            saved = json.loads((event_dir / "link.json").read_text())
            hint = event["goal_time_s"]

            def nominate(event_options):
                result = rank_with_ball(event_options, source, tracks, actions, ball, options)
                return force_target(result, event_options, source, tracks, actions, options)

            original = nominate(event)
            keys = ("shooter_track_id", "selection_basis", "status")
            if any(original.get(key) != saved.get(key) for key in keys):
                raise ValueError(f"{clip}: original policy does not reproduce stored Link Player output")

            def shadow(result):
                candidate = stronger_earlier_control(result)
                return candidate["track_id"] if candidate is not None else result["shooter_track_id"]

            crossing = rim_crossing_path(ball)
            inferred = crossing[0] if crossing is not None else None
            shifted_event = event
            shifted = original
            if inferred is not None:
                actual_frame_time = round(inferred * source["fps"]) / source["fps"]
                if event["window_start_s"] <= actual_frame_time < event["window_end_s"]:
                    inferred = actual_frame_time
                    shifted_event = dict(
                        event, goal_time_s=inferred,
                        partial_pre_context=inferred - options.max_lookback_s < event["window_start_s"],
                        partial_post_context=inferred + options.post_roll_s > event["window_end_s"],
                    )
                    shifted = nominate(shifted_event)
                else:
                    inferred = None
                    crossing = None
            predictions[clip] = dict(
                nominal_goal_time_s=hint, inferred_rim_time_s=inferred, fps=source["fps"],
                original=original["shooter_track_id"], stronger_earlier_control=shadow(original),
                reanchored=shifted["shooter_track_id"], combined=shadow(shifted),
                original_basis=original["selection_basis"], reanchored_basis=shifted["selection_basis"],
            )
            handoff[clip] = dict(
                source_video_sha256=source["sha256"],
                window_start_frame=event["window_start_frame"],
                window_end_frame_exclusive=event["window_end_frame_exclusive"],
                original_link_sha256=sha256_file(event_dir / "link.json"),
                tracks_sha256=sha256_file(event_dir / "tracks.jsonl"),
                inferred_rim_time_s=inferred, link=shifted,
            )
            if compare_contact_rescue:
                ball_options = json.loads((event_dir / "ball/summary.json").read_text())["options"]
                contacts = collect_raw_shot_contacts(
                    tracks, ball, inferred, event["window_start_frame"], ball_threshold=ball_options["ball_threshold"],
                )
                filtered = contact_backed_action_rows(actions, contacts, event["window_start_frame"], source["fps"])
                backed = rank_shooters(shifted_event, source, tracks, filtered, options)["candidates"] if filtered else []
                candidate, reason = choose_contact_backed_shooter(
                    shifted, contacts, backed, event["window_start_frame"], min_margin=options.min_margin,
                )
                alternative = shifted
                if candidate and candidate["track_id"] != shifted["shooter_track_id"]:
                    span = track_segment(candidate, tracks, source["fps"], shifted_event, options)
                    alternative = apply_release_flight(shifted, candidate, span, event["window_start_frame"],
                                                       basis="local_ball_contact_action")
                contact_handoff[clip] = dict(handoff[clip], link=alternative)
                paths = shifted.get("ball_path_audits", [])
                predictions[clip].update(
                    contact_rescue=alternative["shooter_track_id"], contact_rescue_reason=reason,
                    contact_rescue_contacts=contacts, contact_rescue_action_candidates=backed,
                    contact_rescue_review_ids=[c["track_id"] for c in alternative.get("review_candidates", [])],
                    reanchored_review_ids=[c["track_id"] for c in shifted.get("review_candidates", [])],
                    reanchored_ball_contacts=sorted({tid for path in paths for tid in path["contact_track_ids"]}),
                    reanchored_ball_eligible=sorted({tid for path in paths for tid in path["eligible_hypothesis_track_ids"]}),
                )
            if compare_shot_mechanisms:
                candidate, mechanism = choose_shot_by_mechanism(shifted, tracks, ball, crossing)
                alternative = shifted
                if candidate is not None:
                    span = track_segment(candidate, tracks, source["fps"], shifted_event, options)
                    alternative = apply_release_flight(shifted, candidate, span, event["window_start_frame"],
                                                       basis="verified_airborne_release")
                mechanism_handoff[clip] = dict(handoff[clip], link=alternative, shot_mechanism=mechanism)
                predictions[clip].update(
                    shot_mechanism=alternative["shooter_track_id"], shot_mechanism_evidence=mechanism,
                    shot_mechanism_review_ids=[c["track_id"] for c in alternative.get("review_candidates", [])],
                    reanchored_review_ids=[c["track_id"] for c in shifted.get("review_candidates", [])],
                )
            if free_throw_action_weight is not None:
                ft_rows, class_peaks = free_throw_action_rows(
                    tracks, actions, shifted_event["goal_time_s"], event["window_start_frame"], source["fps"], options,
                )
                ft_candidates = rank_shooters(shifted_event, source, tracks, ft_rows, options)["candidates"] if ft_rows else []
                ft_ranked, reason = rank_free_throw_candidates(
                    shifted, ft_candidates, action_weight=free_throw_action_weight, min_margin=options.min_margin,
                )
                alternative = shifted
                if reason == "supported_free_throw_action" and ft_ranked[0]["track_id"] != shifted["shooter_track_id"]:
                    span = track_segment(ft_ranked[0], tracks, source["fps"], shifted_event, options)
                    alternative = apply_release_flight(shifted, ft_ranked[0], span, event["window_start_frame"],
                                                       basis="weighted_free_throw_action")
                free_throw_handoff[clip] = dict(handoff[clip], link=alternative)
                predictions[clip].update(
                    free_throw_actions=alternative["shooter_track_id"], free_throw_actions_reason=reason,
                    free_throw_action_candidates=ft_candidates,
                    free_throw_weighted_candidates=ft_ranked[:5], slowfast_shot_class_peaks=class_peaks,
                    free_throw_actions_review_ids=[c["track_id"] for c in alternative.get("review_candidates", [])],
                    reanchored_review_ids=[c["track_id"] for c in shifted.get("review_candidates", [])],
                )
                if compare_free_throw_local_ball:
                    ball_options = json.loads((event_dir / "ball/summary.json").read_text())["options"]
                    local_support = local_free_throw_ball_support(
                        tracks, ft_candidates, ball, inferred, event["window_start_frame"],
                        ball_threshold=ball_options["ball_threshold"],
                    )
                    local_ranked, local_reason = rank_locally_confirmed_free_throws(
                        shifted, ft_candidates, local_support,
                        action_weight=free_throw_action_weight, min_margin=options.min_margin,
                    )
                    ungated_reason = local_reason
                    local_reason = gate_free_throw_action(local_ranked, local_reason, free_throw_min_action_score)
                    alternative = shifted
                    if local_reason == "supported_free_throw_action" and local_ranked[0]["track_id"] != shifted["shooter_track_id"]:
                        span = track_segment(local_ranked[0], tracks, source["fps"], shifted_event, options)
                        alternative = apply_release_flight(shifted, local_ranked[0], span, event["window_start_frame"],
                                                           basis="locally_confirmed_free_throw_action")
                    free_throw_local_handoff[clip] = dict(handoff[clip], link=alternative)
                    predictions[clip].update(
                        free_throw_local_ball=alternative["shooter_track_id"], free_throw_local_ball_reason=local_reason,
                        free_throw_local_ball_support=local_support, free_throw_local_ball_candidates=local_ranked[:5],
                        free_throw_local_ball_review_ids=[c["track_id"] for c in alternative.get("review_candidates", [])],
                    )
                    if free_throw_action_thresholds:
                        predictions[clip]["free_throw_action_threshold_nominations"] = {
                            str(threshold): local_ranked[0]["track_id"] if gate_free_throw_action(
                                local_ranked, ungated_reason, threshold,
                            ) == "supported_free_throw_action" else shifted["shooter_track_id"]
                            for threshold in free_throw_action_thresholds
                        }
            if compare_release_flight or compare_backward_ball:
                ranked, reason = stationary_release_flight(
                    tracks, ball, crossing, event["window_start_frame"], source["fps"],
                )
                alternative = shifted
                if reason == "unique_stationary_launch" and ranked[0]["track_id"] != shifted["shooter_track_id"]:
                    span = track_segment(ranked[0], tracks, source["fps"], shifted_event, options)
                    alternative = apply_release_flight(shifted, ranked[0], span, event["window_start_frame"])
                release_handoff[clip] = dict(handoff[clip], link=alternative)
                predictions[clip].update(
                    release_flight=alternative["shooter_track_id"], release_flight_reason=reason,
                    release_flight_candidates=ranked[:5],
                    reanchored_review_ids=[c["track_id"] for c in shifted.get("review_candidates", [])],
                    release_flight_review_ids=[c["track_id"] for c in alternative.get("review_candidates", [])],
                    reanchored_ball_contacts=sorted({
                        tid for p in shifted.get("ball_path_audits", []) for tid in p["contact_track_ids"]
                    }),
                    reanchored_ball_eligible=sorted({
                        tid for p in shifted.get("ball_path_audits", []) for tid in p["eligible_hypothesis_track_ids"]
                    }),
                    reanchored_earlier_controls=sorted({c["track_id"] for c in shifted.get("earlier_ball_controls", [])}),
                )
                if compare_backward_ball:
                    ball_options = json.loads((event_dir / "ball/summary.json").read_text())["options"]
                    backward, backward_reason, frames = replay_backward_ball(
                        tracks, ball, crossing, event["window_start_frame"], source, reason,
                        ball_threshold=ball_options["ball_threshold"],
                    )
                    alternative = shifted
                    if backward_reason == "unique_stationary_launch" and backward[0]["track_id"] != shifted["shooter_track_id"]:
                        span = track_segment(backward[0], tracks, source["fps"], shifted_event, options)
                        alternative = apply_release_flight(shifted, backward[0], span, event["window_start_frame"],
                                                           basis="backward_ball_release")
                    backward_handoff[clip] = dict(handoff[clip], link=alternative)
                    predictions[clip].update(
                        backward_ball=alternative["shooter_track_id"], backward_ball_reason=backward_reason,
                        backward_ball_candidates=backward[:5], backward_ball_recovered_frames=frames,
                        backward_ball_review_ids=[c["track_id"] for c in alternative.get("review_candidates", [])],
                    )
    if not predictions:
        raise ValueError("No saved Link Player events in the selected run")
    return (revision, predictions, handoff, release_handoff, backward_handoff,
            free_throw_handoff, free_throw_local_handoff, mechanism_handoff, contact_handoff)


def median_iou_sweep(clips, truth, strict_matches, predictions, variants):
    supported = {
        clip: {int(tid): value for tid, value in json.loads(truth[clip]["supported_raw_track_median_ious"]).items()}
        for clip in clips
    }
    report = {}
    for threshold in (.50, .45, .40, .35):
        matches = {clip: {tid for tid, value in values.items() if value >= threshold}
                   for clip, values in supported.items()}
        if threshold == .50 and matches != {clip: strict_matches[clip] for clip in clips}:
            raise ValueError("Track-level IoU diagnostics do not reproduce the strict baseline")
        report[f"{threshold:.2f}"] = dict(
            motip_found=sum(bool(ids) for ids in matches.values()),
            newly_matched=sorted(c for c in clips if matches[c] and not strict_matches[c]),
            multiple_matching_ids=sorted(c for c in clips if len(matches[c]) > 1),
            additional_matching_ids={c: sorted(matches[c] - strict_matches[c])
                                     for c in clips if matches[c] - strict_matches[c]},
            top1_correct={variant: sum(predictions[c][variant] in matches[c] for c in clips)
                          for variant in variants},
        )
    return report


def summarize_free_throw_thresholds(predictions, source_clips, matched):
    thresholds = next(iter(predictions.values()))["free_throw_action_threshold_nominations"]
    baseline = {c for c in source_clips if predictions[c]["reanchored"] in matched.get(c, ())}
    report = {}
    for threshold in thresholds:
        selected = {c: predictions[c]["free_throw_action_threshold_nominations"][threshold] for c in source_clips}
        correct = {c for c, tid in selected.items() if tid in matched.get(c, ())}
        report[threshold] = dict(
            correct=len(correct), gained=sorted(correct - baseline), lost=sorted(baseline - correct),
            changed_clips=sorted(c for c, tid in selected.items() if tid != predictions[c]["reanchored"]),
        )
    return report


def evaluate(predictions, evaluation_csv):
    with evaluation_csv.open(encoding="utf-8-sig", newline="") as f:
        truth = {r["clip"]: r for r in csv.DictReader(f)}
    if truth.keys() != predictions.keys():
        raise ValueError("Audit CSV events do not match the saved predictions")
    scorable = [clip for clip, r in truth.items() if r["gt_scorable"] == "True"]
    matched = {clip: set(ast.literal_eval(truth[clip]["strict_matching_raw_track_ids"])) for clip in scorable}
    variants = dict(original="original", stronger_earlier_control="original",
                    reanchored="original", combined="stronger_earlier_control")
    prediction_fields = next(iter(predictions.values()))
    compare_release_flight = "release_flight" in prediction_fields
    if compare_release_flight:
        variants["release_flight"] = "reanchored"
    compare_backward_ball = "backward_ball" in prediction_fields
    if compare_backward_ball:
        variants["backward_ball"] = "reanchored"
    compare_free_throw_actions = "free_throw_actions" in prediction_fields
    if compare_free_throw_actions:
        variants["free_throw_actions"] = "reanchored"
    compare_free_throw_local_ball = "free_throw_local_ball" in prediction_fields
    if compare_free_throw_local_ball:
        variants["free_throw_local_ball"] = "reanchored"
    compare_shot_mechanisms = "shot_mechanism" in prediction_fields
    if compare_shot_mechanisms:
        variants["shot_mechanism"] = "reanchored"
    compare_contact_rescue = "contact_rescue" in prediction_fields
    if compare_contact_rescue:
        variants["contact_rescue"] = "reanchored"
    cohorts = {
        "all": scorable,
        "field_goals": [clip for clip in scorable if truth[clip]["action"] != "Free Throw"],
        "free_throws": [clip for clip in scorable if truth[clip]["action"] == "Free Throw"],
    }
    results = {}
    for name, clips in cohorts.items():
        source_clips = [clip for clip in truth if name == "all" or
                        (truth[clip]["action"] == "Free Throw") == (name == "free_throws")]
        usable = [clip for clip in source_clips if predictions[clip]["inferred_rim_time_s"] is not None]
        errors = {}
        for key in ("nominal_goal_time_s", "inferred_rim_time_s"):
            offset = [abs(predictions[c][key] - int(truth[c]["goal_frame"]) / predictions[c]["fps"]) for c in usable]
            errors[key + "_mae"] = mean(offset) if offset else None
        group = dict(scorable=len(clips), motip_found=sum(bool(matched[c]) for c in clips),
                     inferred_rim_events=len(usable), timing_errors_on_events_with_rim_estimate=errors)
        for variant, reference in variants.items():
            hits = {c for c in clips if predictions[c][variant] in matched[c]}
            old_hits = {c for c in clips if predictions[c][reference] in matched[c]}
            group[variant] = dict(
                correct=len(hits), reference=reference,
                changed=sum(predictions[c][variant] != predictions[c][reference] for c in source_clips),
                gained=sorted(hits - old_hits), lost=sorted(old_hits - hits),
            )
            if f"{variant}_review_ids" in prediction_fields:
                group[variant]["top3_correct"] = sum(
                    bool(matched[c].intersection(predictions[c][f"{variant}_review_ids"][:3]))
                    for c in clips
                )
        if compare_shot_mechanisms:
            changed = {c: predictions[c]["shot_mechanism_evidence"]["reason"] for c in source_clips
                       if predictions[c]["shot_mechanism"] != predictions[c]["reanchored"]}
            group["shot_mechanism"].update(
                routes=dict(Counter(predictions[c]["shot_mechanism_evidence"]["mechanism"] for c in source_clips)),
                changed_clips=changed,
            )
        if compare_contact_rescue:
            group["contact_rescue"].update(summarize_contact_rescue(predictions, clips, source_clips, matched))
        if compare_free_throw_actions:
            group["free_throw_actions"].update(
                clips_with_supported_free_throw_action=[c for c in source_clips
                                                        if predictions[c]["free_throw_action_candidates"]],
                used_weighted_free_throw_rule=[c for c in source_clips
                                              if predictions[c]["free_throw_actions_reason"] == "supported_free_throw_action"],
            )
            if compare_free_throw_local_ball:
                group["free_throw_local_ball"].update(
                    protected_ball_selections=[c for c in source_clips
                                               if predictions[c]["free_throw_local_ball_reason"] == "protected_ball_selection"],
                    clips_with_local_ball_support=[c for c in source_clips if any(
                        item["support_frames"] for item in predictions[c]["free_throw_local_ball_support"]
                    )],
                )
            if name == "free_throws":
                group["free_throw_action_diagnostics"] = {
                    c: free_throw_case_diagnostics(predictions[c], matched.get(c, set())) for c in source_clips
                }
        if all("supported_raw_track_median_ious" in row for row in truth.values()):
            group["median_iou_sweep"] = median_iou_sweep(clips, truth, matched, predictions, variants)
        if "free_throw_action_threshold_nominations" in prediction_fields:
            group["free_throw_action_threshold_sweep"] = summarize_free_throw_thresholds(predictions, source_clips, matched)
        if name == "free_throws" and compare_release_flight:
            group["case_diagnostics"] = {
                c: dict(
                    gt_track_ids=sorted(matched[c]), original=predictions[c]["reanchored"],
                    experimental=predictions[c]["release_flight"], reason=predictions[c]["release_flight_reason"],
                    gt_contact=bool(matched[c].intersection(predictions[c]["reanchored_ball_contacts"])),
                    gt_ball_eligible=bool(matched[c].intersection(predictions[c]["reanchored_ball_eligible"])),
                    gt_removed_as_earlier_control=bool(matched[c].intersection(predictions[c]["reanchored_earlier_controls"])),
                    gt_in_release_candidates=any(p["track_id"] in matched[c]
                                                 for p in predictions[c]["release_flight_candidates"]),
                ) for c in clips
            }
            if compare_backward_ball:
                for c, case in group["case_diagnostics"].items():
                    p = predictions[c]
                    case.update(
                        backward_ball=p["backward_ball"], backward_reason=p["backward_ball_reason"],
                        recovered_ball_frames=len(p["backward_ball_recovered_frames"]),
                        gt_in_backward_candidates=any(item["track_id"] in matched[c]
                                                      for item in p["backward_ball_candidates"]),
                    )
        results[name] = group
    return results


def summarize_contact_rescue(predictions, clips, source_clips, matched):
    misses = [c for c in clips if matched[c] and predictions[c]["reanchored"] not in matched[c]]
    newly_contacted, newly_eligible = [], []
    for c in misses:
        p = predictions[c]
        baseline_contacts = matched[c].intersection(p["reanchored_ball_contacts"])
        baseline_eligible = matched[c].intersection(p["reanchored_ball_eligible"])
        local_tracks = {item["track_id"] for item in p["contact_rescue_contacts"]}
        action_tracks = {item["track_id"] for item in p["contact_rescue_action_candidates"]}
        if not baseline_contacts and matched[c].intersection(local_tracks):
            newly_contacted.append(c)
        if not baseline_eligible and matched[c].intersection(action_tracks):
            newly_eligible.append(c)
    return dict(
        baseline_missed_with_motip=len(misses),
        newly_contacted_shooters=newly_contacted,
        newly_eligible_shooters=newly_eligible,
        route_counts=dict(Counter(c["route"] for clip in source_clips for c in predictions[clip]["contact_rescue_contacts"])),
        changed_clips={clip: dict(original=predictions[clip]["reanchored"], selected=predictions[clip]["contact_rescue"])
                       for clip in source_clips if predictions[clip]["contact_rescue"] != predictions[clip]["reanchored"]},
    )


def free_throw_case_diagnostics(prediction, matched):
    peaks = prediction["slowfast_shot_class_peaks"]
    candidates = prediction["free_throw_action_candidates"]
    weighted = prediction["free_throw_weighted_candidates"]
    result = dict(
        matched_track_ids=sorted(matched), baseline_track=prediction["reanchored"],
        selected_track=prediction["free_throw_actions"], reason=prediction["free_throw_actions_reason"],
        strongest_by_class={label: rows[0] if rows else None for label, rows in peaks.items()},
        matching_tracks_free_throw_peaks=[r for r in peaks[FREE_THROW_LABEL] if r["track_id"] in matched],
        matching_track_free_throw_rank=next((i for i, c in enumerate(candidates, 1) if c["track_id"] in matched), None),
        weighted_top=[dict(track_id=c["track_id"], score=c["score"], action=c["free_throw_action_score"],
                           ball=c["free_throw_ball_score"]) for c in weighted[:2]],
    )
    if "free_throw_local_ball" in prediction:
        support = prediction["free_throw_local_ball_support"]
        ranked = prediction["free_throw_local_ball_candidates"]
        result["local_ball"] = dict(
            selected_track=prediction["free_throw_local_ball"], reason=prediction["free_throw_local_ball_reason"],
            top_candidate_track=ranked[0]["track_id"] if ranked else None,
            top_candidate_free_throw_score=ranked[0]["free_throw_action_score"] if ranked else None,
            confirmed_tracks=[item["track_id"] for item in support if item["support_frames"]],
            matching_track_support=[item for item in support if item["track_id"] in matched],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-link-run", required=True, type=Path)
    parser.add_argument("--upstream-repo", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path,
                        help="M01 data root for the post-prediction median IoU sweep")
    parser.add_argument("--compare-release-flight", action="store_true",
                        help="Compare stationary rising launches to the reanchored five-tier baseline")
    parser.add_argument("--compare-backward-ball", action="store_true",
                        help="Compare rim-seeded backward association of cached RF-DETR detections")
    parser.add_argument("--compare-shot-mechanisms", action="store_true",
                        help="Compare verified airborne launches against the original near-rim and fallback selection")
    parser.add_argument("--compare-contact-rescue", action="store_true",
                        help="Test additional local contact candidates from raw ball detections and aligned shot actions")
    parser.add_argument("--compare-free-throw-actions", action="store_true",
                        help="Compare class-specific SlowFast action weighting on machine-detected free throws")
    parser.add_argument("--compare-free-throw-local-ball", action="store_true",
                        help="Also require repeated actor-local RF-DETR ball detections and preserve strong ball selections")
    parser.add_argument("--free-throw-action-weight", default=.60, type=float,
                        help="SlowFast weight for the free-throw comparison, with the remainder for the ball score")
    parser.add_argument("--free-throw-min-action-score", default=0., type=float,
                        help="Minimum multi-frame SlowFast free-throw score for a locally corroborated override")
    parser.add_argument("--sweep-free-throw-action-thresholds", nargs="+", type=float, default=[],
                        help="Score floors to compare on the same frozen candidates without reranking")
    args = parser.parse_args()
    if not 0 < args.free_throw_action_weight <= 1:
        parser.error("--free-throw-action-weight must be in (0, 1]")
    if not all(0 <= value <= 1 for value in [args.free_throw_min_action_score, *args.sweep_free_throw_action_thresholds]):
        parser.error("Free-throw score thresholds must be in [0, 1]")
    if (args.free_throw_min_action_score or args.sweep_free_throw_action_thresholds) and not args.compare_free_throw_local_ball:
        parser.error("Free-throw score thresholds require --compare-free-throw-local-ball")
    cache = args.cached_link_run.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(cache):
        parser.error("Replay reports must be outside the frozen Link Player run")

    ft_weight = args.free_throw_action_weight if args.compare_free_throw_actions or args.compare_free_throw_local_ball else None
    (revision, predictions, handoff, release_handoff, backward_handoff,
     free_throw_handoff, free_throw_local_handoff, mechanism_handoff, contact_handoff) = run_replay(
        cache, args.upstream_repo.resolve(), compare_release_flight=args.compare_release_flight,
        compare_backward_ball=args.compare_backward_ball, free_throw_action_weight=ft_weight,
        compare_free_throw_local_ball=args.compare_free_throw_local_ball,
        free_throw_min_action_score=args.free_throw_min_action_score,
        free_throw_action_thresholds=tuple(sorted(set(args.sweep_free_throw_action_thresholds))),
        compare_shot_mechanisms=args.compare_shot_mechanisms, compare_contact_rescue=args.compare_contact_rescue,
    )
    from pipeline.media import atomic_json

    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "predictions.json", predictions)
    atomic_json(out / "reanchored_links.json", dict(schema_version=1, selection_policy="reanchored",
                                                  upstream_commit=revision, events=handoff))
    if release_handoff:
        atomic_json(out / "release_flight_links.json", dict(schema_version=1, selection_policy="reanchored-release-flight",
                                                          upstream_commit=revision, events=release_handoff))
    if backward_handoff:
        atomic_json(out / "backward_ball_links.json", dict(schema_version=1, selection_policy="reanchored-backward-ball",
                                                          upstream_commit=revision, events=backward_handoff))
    if free_throw_handoff:
        atomic_json(out / "free_throw_action_links.json", dict(schema_version=1, selection_policy="reanchored-free-throw-actions",
                                                               upstream_commit=revision, free_throw_action_weight=ft_weight,
                                                               events=free_throw_handoff))
    if free_throw_local_handoff:
        atomic_json(out / "free_throw_local_ball_links.json", dict(
            schema_version=1, selection_policy="reanchored-free-throw-local-ball", upstream_commit=revision,
            free_throw_action_weight=ft_weight, free_throw_min_action_score=args.free_throw_min_action_score,
            events=free_throw_local_handoff,
        ))
    if mechanism_handoff:
        atomic_json(out / "shot_mechanism_links.json", dict(
            schema_version=1, selection_policy="reanchored-shot-mechanism", upstream_commit=revision,
            events=mechanism_handoff,
        ))
    if contact_handoff:
        atomic_json(out / "contact_rescue_links.json", dict(
            schema_version=1, selection_policy="reanchored-contact-rescue", upstream_commit=revision, events=contact_handoff,
        ))
    # Evaluation labels are read after all variants' nominations have been saved.
    audit = cache / "m01_audit.csv"
    if args.data_dir is not None:
        audit = out / "audit" / "m01_audit.csv"
        subprocess.run([
            sys.executable, "-m", "cli.audit_shot_m01", "--data-dir", str(args.data_dir.resolve()),
            "--run-dir", str(cache), "--output-dir", str(audit.parent),
        ], check=True, stdout=subprocess.DEVNULL)
    summary = {"upstream_commit": revision, **evaluate(predictions, audit)}
    if ft_weight is not None:
        summary["free_throw_action_weight"] = ft_weight
    if args.compare_free_throw_local_ball:
        summary["free_throw_min_action_score"] = args.free_throw_min_action_score
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
