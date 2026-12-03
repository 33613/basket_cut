"""Replay M01 shooter selection on frozen tracks, action scores, and ball detections."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from reid_light.shot_selection import infer_rim_crossing, stronger_earlier_control


def verify_cached_selector(cache, upstream, revision):
    provenance = json.loads((cache / "cache_key.json").read_text())
    if provenance["commit"] != revision:
        raise ValueError(f"{cache}: cached selector is {provenance['commit']}, checkout is {revision}")
    for filename, expected in provenance["selector"].items():
        actual = hashlib.sha256((upstream / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{filename}: checkout differs from the selector used by the cache")


def run_replay(cache_dir, upstream):
    # Use the exact upstream checkout that produced the cache, without importing GPU models.
    sys.path.insert(0, str(upstream))
    from contracts.schema import read_jsonl
    from contracts.tracks import load_tracks
    from pipeline.media import sha256_file
    from pipeline.player_link.ball_evidence import rank_with_ball
    from pipeline.player_link.events import LinkOptions
    from pipeline.player_link.proposals import force_target

    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    predictions = {}
    handoff = {}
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

            inferred = infer_rim_crossing(ball)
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
    if not predictions:
        raise ValueError("No saved Link Player events in the selected run")
    return revision, predictions, handoff


def evaluate(predictions, evaluation_csv):
    with evaluation_csv.open(encoding="utf-8-sig", newline="") as f:
        truth = {r["clip"]: r for r in csv.DictReader(f)}
    if truth.keys() != predictions.keys():
        raise ValueError("Audit CSV events do not match the saved predictions")
    scorable = [clip for clip, r in truth.items() if r["gt_scorable"] == "True"]
    matched = {clip: set(ast.literal_eval(truth[clip]["strict_matching_raw_track_ids"])) for clip in scorable}
    variants = dict(original="original", stronger_earlier_control="original",
                    reanchored="original", combined="stronger_earlier_control")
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
        results[name] = group
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-link-run", required=True, type=Path)
    parser.add_argument("--upstream-repo", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    cache = args.cached_link_run.resolve()
    out = args.output_dir.resolve()
    if out.is_relative_to(cache):
        parser.error("Replay reports must be outside the frozen Link Player run")

    revision, predictions, handoff = run_replay(cache, args.upstream_repo.resolve())
    from pipeline.media import atomic_json

    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "predictions.json", predictions)
    atomic_json(out / "reanchored_links.json", dict(schema_version=1, selection_policy="reanchored",
                                                  upstream_commit=revision, events=handoff))
    # Evaluation labels are read after all variants' nominations have been saved.
    summary = {"upstream_commit": revision, **evaluate(predictions, cache / "m01_audit.csv")}
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
