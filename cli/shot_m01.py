"""Evaluate Link Player shooter selections with scorer-only Shot ReID on M01."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from cli.shot_reid import configure_local_models
from pipeline.media import atomic_json, sha256_file
from reid_light.config import load_config
from reid_light.eval.m01_gallery import _tube_overlap, _visible_boxes_near_goal, load_m01_events
from reid_light.jersey_comparison import compare_jersey_readers, read_padded_jerseys
from reid_light.kpr import KPRSubprocessExtractor
from reid_light.pipeline import LightHighlightIdentityPipeline
from reid_light.review_model import EBARDReviewModel
from reid_light.schemas import NumberPrediction, VALID_JERSEY_SET
from reid_light.shot_precision import shooter_review_reason
from reid_light.shot_selection import stronger_earlier_control
from reid_light.step0_detector_tracker import load_motip_tracks_jsonl
from reid_light.step4_appearance_reid import TrackletAppearanceExtractor
from reid_light.step5_matcher_gallery import MatchIdentityGallery


def read_inputs(clips_dir, goal_hint):
    """Build inputs solely from video files and the nominal offset of the cut."""
    clips = {}
    for video in sorted(clips_dir.glob("*.mp4")):
        match = re.fullmatch(r"(M01_\d{3})(?:_.*)?", video.stem)
        if not match:
            continue
        clip = match[1]
        if clip in clips:
            raise ValueError(f"Multiple videos for {clip}")
        clips[clip] = dict(event_id=clip, path=video, goal_time_s=goal_hint)
    expected = {f"M01_{i:03d}" for i in range(1, 75)}
    if clips.keys() != expected:
        raise ValueError(f"Expected M01_001–M01_074; missing {sorted(expected - clips.keys())}, "
                         f"unexpected {sorted(clips.keys() - expected)}")
    return list(clips.values())


def run_link_player(args, events, run_dir):
    """Run the chosen checkout unchanged and cache completed groups of evidence."""
    from shutil import copyfile

    upstream = args.upstream_repo.resolve()
    environment_root = args.env_root.resolve()
    env_file = upstream / ".env"
    # Resolve paths in the upstream checkout, as its normal launcher does.
    probe = """
import json
import os
import sys
from pathlib import Path
from cli.serve_web import load_environment
from contracts.execution import ExecutionSettings
overrides = {k: v for k, v in os.environ.items() if k.startswith("BASKET_")}
if Path(".env").is_file():
    load_environment(Path(".env"))
os.environ.update(overrides)
for component in ("motip", "action", "ball"):
    key = f"BASKET_{component.upper()}_PYTHON"
    if not Path(os.environ.get(key, "")).is_file():
        os.environ[key] = str(Path(sys.argv[1]) / component / "bin/python")
settings = ExecutionSettings()
print(json.dumps(dict(motip=str(settings.motip_checkpoint), action=str(settings.action_checkpoint),
                      ball=os.environ.get("BASKET_BALL_CHECKPOINT"),
                      env={k: os.environ[k] for k in ("BASKET_MOTIP_PYTHON", "BASKET_ACTION_PYTHON",
                                                      "BASKET_BALL_PYTHON")})))
"""
    settings = json.loads(subprocess.check_output(
        [args.python, "-c", probe, str(environment_root)], cwd=upstream, text=True,
    ))
    if args.ball_checkpoint:
        settings["ball"] = str(args.ball_checkpoint.resolve())
    for key, filename in (
        ("motip", "r50_deformable_detr_motip_sportsmot.pth"),
        ("action", "slowfast_multisports.pth"),
        ("ball", "rf-detr-basketball.pth"),
    ):
        configured = settings[key]
        if configured and Path(configured).is_file():
            continue
        candidates = set()
        for directory, dirs, files in os.walk(environment_root.parent):
            dirs[:] = [d for d in dirs if d not in {"env", "envs", "cache", "outputs", "data"}
                       and not d.startswith(".")]
            if filename in files:
                candidates.add(str((Path(directory) / filename).resolve()))
        if len(candidates) != 1:
            flag = "--ball-checkpoint" if key == "ball" else f"BASKET_{key.upper()}_CHECKPOINT"
            raise ValueError(f"Set {flag} to the original weight file; found {sorted(candidates)}")
        settings[key] = candidates.pop()
    model_env = dict(settings["env"], BASKET_MOTIP_CHECKPOINT=settings["motip"],
                     BASKET_ACTION_CHECKPOINT=settings["action"])
    env = dict(os.environ, **model_env)
    git = ["git", "-C", str(upstream)]
    revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    selector = {str(p.relative_to(upstream)): sha256_file(p)
                for p in sorted((upstream / "pipeline/player_link").glob("*.py"))}
    for name in ("cli/link_player.py", "workflows/link_player.py"):
        selector[name] = sha256_file(upstream / name)
    key = dict(repository=str(upstream), commit=revision, selector=selector,
               settings=settings,
               weights={k: sha256_file(Path(settings[k])) for k in ("motip", "action", "ball")},
               env_file=sha256_file(env_file) if env_file.is_file() else None)
    print(f"Link Player {upstream} @ {revision}", flush=True)
    cache = run_dir / "link"
    cache.mkdir(exist_ok=True)
    for index in range(0, len(events), args.batch_size):
        group = events[index:index + args.batch_size]
        labels = [
            dict(event_id=e["event_id"], filename=f"{e['event_id']}.mp4", goal_time_s=e["goal_time_s"],
                 annotation_source="nominal_clip_offset")
            for e in group
        ]
        provenance = dict(key, labels=labels,
                          videos={e["event_id"]: sha256_file(e["path"]) for e in group})
        handoff = cache / f"{index + 1:03d}-{index + len(group):03d}"
        if handoff.exists():
            if json.loads((handoff / "cache_key.json").read_text()) != provenance:
                raise ValueError(f"Upstream inputs changed for {handoff}; choose a new output directory")
            yield handoff
            continue

        with TemporaryDirectory(prefix="working-", dir=cache) as task:
            work = Path(task)
            videos_dir = work / "videos"
            videos_dir.mkdir()
            for event, row in zip(group, labels):
                target = videos_dir / row["filename"]
                try:
                    os.link(event["path"].resolve(), target)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    copyfile(event["path"], target)
            labels_path = work / "goals.csv"
            with labels_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=(
                    "event_id", "video_id", "filename", "goal_time_s", "annotation_source",
                ))
                writer.writeheader()
                for row in labels:
                    writer.writerow(dict(row, video_id=row["event_id"]))
            result = work / "run"
            cmd = [args.python, "-u", "-m", "cli.link_player", "--output-dir", str(result)]
            # Worker processes inherit the same environment, including settings loaded by the CLI.
            config_args = ["--env-file", str(env_file)] if env_file.is_file() else []
            # The effective settings printed in the provenance also apply to stage workers.
            if config_args:
                config = work / "effective.env"
                config.write_text(env_file.read_text() + "\n" + "".join(
                    f"{k}={json.dumps(v)}\n" for k, v in model_env.items()), encoding="utf-8")
                config_args = ["--env-file", str(config)]
            subprocess.run(cmd + config_args + [
                "--stage", "prepare", "--match-id", "M01", "--input-dir", str(videos_dir),
                "--annotations", str(labels_path), "--ball-python", model_env["BASKET_BALL_PYTHON"],
                "--ball-checkpoint", settings["ball"],
            ], cwd=upstream, env=env, check=True)
            for stage in ("track", "action", "ball", "link"):
                subprocess.run(cmd + config_args + ["--stage", stage], cwd=upstream, env=env, check=True)
            retained = work / "retained"
            retained.mkdir()
            copyfile(result / "protocol.json", retained / "protocol.json")
            for row in labels:
                clip = row["event_id"]
                for name in ("tracks.jsonl", "video_meta.json", "link.json", "actions.jsonl",
                             "window.json", "ball/ball.jsonl", "ball/summary.json"):
                    destination = retained / "events" / clip / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(result / "events" / clip / name, destination)
            atomic_json(retained / "cache_key.json", provenance)
            retained.rename(handoff)
        yield handoff


def shooter_observations(
    track, begin, end, *, extension_start=None, extension_end=None, max_tracking_gap_s=.25,
):
    """Extend a shooter segment only along continuous observations of the same MOTIP track."""
    selected = [obs for obs in track.observations if begin <= obs.frame_idx <= end]
    if not selected:
        return selected

    cuts = track.metadata.get("shot_cut_frames", ())

    def continuous(prev, obs):
        if (obs.timestamp_s - prev.timestamp_s > max_tracking_gap_s + 1e-9
                or any(prev.frame_idx < cut <= obs.frame_idx for cut in cuts)):
            return False
        a, b = prev.bbox_xyxy, obs.bbox_xyxy
        move = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2,
                          (a[1] + a[3] - b[1] - b[3]) / 2)
        scale = max(1, math.hypot(a[2] - a[0], a[3] - a[1]))
        return move / scale / (obs.frame_idx - prev.frame_idx) <= 1.5

    if extension_start is not None and extension_start < begin:
        prefix = []
        for obs in reversed(track.observations):
            if not extension_start <= obs.frame_idx < begin:
                continue
            next_obs = prefix[-1] if prefix else selected[0]
            if not continuous(obs, next_obs):
                break
            prefix.append(obs)
        selected = list(reversed(prefix)) + selected
    if extension_end is not None and extension_end > end:
        for obs in track.observations:
            if not end < obs.frame_idx <= extension_end:
                continue
            if not continuous(selected[-1], obs):
                break
            selected.append(obs)
    return selected


def load_link_event(run_dir, timeline, source_meta, event, dest, *, decode_crops=True,
                    selection_policy="upstream", segment_policy="original", segment_padding_s=.5,
                    max_tracking_gap_s=.25, replay=None):
    """Translate original Link Player window tracks to the M01 source frame clock."""
    clip = event["event_id"]
    directory = run_dir / "events" / clip
    link = json.loads((directory / "link.json").read_text())
    upstream_tid = link["shooter_track_id"]
    window_start = timeline["window_start_frame"]
    window_end = timeline["window_end_frame_exclusive"]
    if replay is not None:
        fingerprint = (
            source_meta["sha256"], window_start, window_end,
            sha256_file(directory / "link.json"), sha256_file(directory / "tracks.jsonl"),
        )
        replay_fingerprint = tuple(replay[k] for k in (
            "source_video_sha256", "window_start_frame", "window_end_frame_exclusive",
            "original_link_sha256", "tracks_sha256",
        ))
        if replay_fingerprint != fingerprint or replay["link"]["event_id"] != clip:
            raise ValueError(f"{clip}: replay does not match the original video and Link Player cache")
        link = dict(replay["link"], upstream_shooter_track_id=upstream_tid,
                    inferred_rim_time_s=replay["inferred_rim_time_s"])
    shadow = stronger_earlier_control(link) if selection_policy == "stronger-earlier-control" else None
    tid = shadow["track_id"] if shadow is not None else link["shooter_track_id"]
    if tid is not None and (type(tid) is not int or tid < 0):
        raise ValueError(f"{clip}: invalid shooter track ID {tid!r}")
    fps = float(source_meta["fps"])
    with (directory / "tracks.jsonl").open() as source, dest.open("w") as target:
        for line in source:
            row = json.loads(line)
            frame = row["frame_idx"] + window_start
            if not window_start <= frame < window_end <= int(source_meta["frame_count"]):
                raise ValueError(f"{clip}: invalid source frame mapping")
            row.update(video_id=clip, frame_idx=frame, timestamp_s=frame / fps)
            target.write(json.dumps(row) + "\n")

    if shadow is None:
        extent = link.get("trajectory") or {}
        if replay is not None and tid is not None and (
            "source_start_frame" not in extent or "source_end_frame_inclusive" not in extent
        ):
            raise ValueError(f"{clip}: replay nomination lacks a source-frame segment")
        begin = extent.get("source_start_frame", window_start)
        end = extent.get("source_end_frame_inclusive", window_end - 1)
        candidate = next((c for c in link.get("candidates", []) if c["track_id"] == tid), {})
    else:
        # The old trajectory belongs to the old shooter. Scope the new track to its
        # own touch/release interval and the configured post-release padding.
        start_s, end_s = shadow["action_interval_source_s"]
        begin = max(window_start, math.floor(start_s * fps + 1e-6))
        end = min(window_end - 1, math.ceil((end_s + segment_padding_s) * fps))
        candidate = shadow
        link = dict(link, upstream_shooter_track_id=upstream_tid, shooter_track_id=tid,
                    selection_basis="stronger_earlier_control")
    if not window_start <= begin <= end < window_end:
        raise ValueError(f"{clip}: invalid shooter segment {begin}–{end}")
    peak = candidate.get("peak_source_time_s")
    proposal = (link.get("review_candidates") or [{}])[0] if replay is not None else {}
    peak_frame = proposal.get("peak_source_frame") if proposal.get("track_id") == tid else None
    if peak_frame is None:
        peak_frame = round(peak * fps) if peak is not None else (begin + end) // 2
    anchor = min(end, max(begin, peak_frame))
    tracks = load_motip_tracks_jsonl(
        dest, match_id="M01", clip_id=clip, scorer_track_id=tid, event_frame_idx=anchor,
        video_path=event["path"] if tid is not None and decode_crops else None,
        crop_track_ids=frozenset({tid}),
    )
    # Keep full MOTIP box context for overlap and independent tracking evaluation.
    extension_start = None
    extension_end = None
    extension_source = None
    ball = candidate.get("ball_evidence") or {}
    if segment_policy in {"through-rim", "through-rim-contact", "through-rim-precontact"}:
        rim = ball.get("rim_anchor_source_s")
        extension_source = "candidate_rim_anchor"
        local_contact = candidate.get("local_contact") or {}
        if (rim is None and segment_policy == "through-rim-contact"
                and link.get("selection_basis") == "local_ball_contact_action" and local_contact.get("track_id") == tid):
            rim = link.get("inferred_rim_time_s")
            extension_source = "inferred_rim_after_local_contact"
        if isinstance(rim, (int, float)) and math.isfinite(rim) and peak is not None and rim >= peak:
            extension_end = min(window_end - 1, math.ceil((rim + segment_padding_s) * fps))
    if (segment_policy == "through-rim-precontact" and link.get("selection_basis") == "selected_target"
            and link.get("status") == "candidate"):
        contact = ball.get("contact_interval_source_s") or []
        if contact and isinstance(contact[0], (int, float)) and math.isfinite(contact[0]):
            extension_start = max(window_start, math.floor((contact[0] - segment_padding_s) * fps + 1e-6))
    scoped = []
    for track in tracks:
        if not track.is_target_scorer:
            scoped.append(track)
            continue
        observations = shooter_observations(
            track, begin, end, extension_start=extension_start, extension_end=extension_end,
            max_tracking_gap_s=max_tracking_gap_s,
        )
        if not observations:
            raise ValueError(f"{clip}: no MOTIP observations for the nominated shooter segment")
        if extension_start is not None:
            link["reid_input_precontact_extended"] = observations[0].frame_idx < begin
        link["reid_input_extended"] = observations[-1].frame_idx > end
        if link["reid_input_extended"]:
            link["reid_input_extension_source"] = extension_source
        scoped.append(replace(track, observations=observations))
    return link, tracks, scoped


def score_clip(event, link, raw_tracks, gallery, *, reid_input=None):
    clip = event["event_id"]
    gt_frame_count = len(_visible_boxes_near_goal(event))
    gt_scorable = gt_frame_count >= 3

    def overlap(track):
        iou, frames = _tube_overlap(track, event)
        return iou, frames, iou is not None and iou >= .5 and frames >= 3

    matches = [(t.raw_track_id, overlap(t)) for t in raw_tracks]
    best = max((m for m in matches if m[1][2]), key=lambda m: (m[1][1], m[1][0]), default=None)
    selected = next((t for t in gallery.tracklets.values()
                     if t.clip_id == clip and t.is_target_scorer), None)
    raw_selected = next((m[1] for m in matches if m[0] == link["shooter_track_id"]), None)
    input_match = overlap(reid_input) if reid_input is not None else (None, 0, False)
    segment = overlap(selected) if selected is not None else (None, 0, False)
    decision = gallery.decisions.get(selected.track_uid) if selected is not None else None
    jersey = gallery.numbers.get(selected.track_uid) if selected is not None else None
    profile = gallery.profiles.get(decision.player_id) if decision else None
    expected = (event["team_color"], event["jersey_number"])
    predicted = (profile.color_name, profile.jersey_number) if profile else None
    matching_profiles = {
        p.player_id for p in gallery.profiles.values() if (p.color_name, p.jersey_number) == expected
    }
    rankings = decision.candidate_rankings if decision else []
    expected_rank = next((i for i, (pid, _) in enumerate(rankings, 1) if pid in matching_profiles), None)
    return dict(
        clip=clip, action=event["action_label"], goal_frame=int(event["goal_frame"]),
        gt_visible_frames_near_goal=gt_frame_count, gt_scorable=gt_scorable,
        nominal_goal_time_s=event["nominal_goal_time_s"],
        inferred_rim_time_s=link.get("inferred_rim_time_s"),
        gt_player_id=event["player_id"], expected=" #".join(expected),
        gt_motip_track=best[0] if best else None, motip_found=(best is not None) if gt_scorable else None,
        link_status=link["status"], link_method=link.get("attribution_method"),
        selection_basis=link.get("selection_basis"),
        upstream_link_track=link.get("upstream_shooter_track_id", link["shooter_track_id"]),
        link_diagnostics=json.dumps(link.get("diagnostics", []), ensure_ascii=False),
        link_track=link["shooter_track_id"],
        link_track_correct=bool(raw_selected and raw_selected[2]) if gt_scorable else None,
        reid_input_correct=input_match[2] if gt_scorable else None,
        reid_input_iou=input_match[0], reid_input_matched_frames=input_match[1],
        reid_track=selected.track_uid if selected else None, reid_segment_iou=segment[0],
        reid_segment_matched_frames=segment[1],
        reid_segment_correct=segment[2] if gt_scorable else None,
        reid_input_extended=link.get("reid_input_extended", False),
        reid_input_precontact_extended=link.get("reid_input_precontact_extended", False),
        reid_segment_start_frame=selected.start_frame if selected else None,
        reid_segment_end_frame=selected.end_frame if selected else None,
        reid_status=decision.status if decision else None,
        reid_reason=decision.reason if decision else None,
        reid_appearance_distance=decision.best_distance if decision else None,
        reid_appearance_margin=decision.margin if decision else None,
        correct_identity_in_gallery=bool(matching_profiles),
        correct_identity_rank_in_exported_top5=expected_rank,
        direct_jersey_number=jersey.number if jersey else None,
        direct_jersey_abstain_reason=jersey.abstain_reason if jersey else None,
        direct_jersey_correct=(jersey is not None and jersey.number == expected[1]) if segment[2] else None,
        predicted=" #".join(predicted) if predicted else None,
        identity_assigned=predicted is not None,
        end_to_end_correct=(segment[2] and predicted == expected) if gt_scorable else None,
    )


def summarize(rows):
    scorable = [r for r in rows if r["gt_scorable"]]
    correct = sum(r["end_to_end_correct"] for r in scorable)
    segments = sum(r["reid_segment_correct"] for r in scorable)
    motip_found = sum(r["motip_found"] for r in scorable)
    link_correct = sum(r["link_track_correct"] for r in scorable)
    assigned = sum(r["identity_assigned"] for r in rows)
    assigned_on_correct_segment = sum(r["identity_assigned"] and r["reid_segment_correct"] for r in scorable)
    direct_read = sum(bool(r["direct_jersey_number"]) for r in scorable if r["reid_segment_correct"])
    direct_correct = sum(r["direct_jersey_correct"] is True for r in scorable)
    return dict(
        goals=len(rows), gt_scorable=len(scorable), gt_insufficient=len(rows) - len(scorable),
        motip_found=motip_found, motip_recall_among_scorable=motip_found / len(scorable) if scorable else None,
        link_nominated=sum(r["link_track"] is not None for r in rows),
        link_track_correct=link_correct, link_accuracy_given_motip_found=link_correct / motip_found if motip_found else None,
        reid_segment_correct=segments, identity_assigned=assigned, end_to_end_correct=correct,
        end_to_end_accuracy=correct / len(rows) if rows else None,
        end_to_end_accuracy_among_scorable=correct / len(scorable) if scorable else None,
        identity_accuracy_given_correct_segment=correct / segments if segments else None,
        identity_assigned_on_correct_segment=assigned_on_correct_segment,
        identity_unassigned_on_correct_segment=segments - assigned_on_correct_segment,
        identity_wrong_on_correct_segment=assigned_on_correct_segment - correct,
        assigned_on_wrong_segment=sum(r["identity_assigned"] and not r["reid_segment_correct"] for r in scorable),
        assigned_unscorable=sum(r["identity_assigned"] for r in rows if not r["gt_scorable"]),
        direct_numbers_read_on_correct_segment=direct_read,
        direct_numbers_correct_on_correct_segment=direct_correct,
        direct_numbers_wrong_on_correct_segment=direct_read - direct_correct,
        direct_number_abstentions_on_correct_segment=dict(Counter(
            r["direct_jersey_abstain_reason"] or "no_number_evidence" for r in scorable
            if r["reid_segment_correct"] and not r["direct_jersey_number"]
        )),
        identity_precision_given_correct_segment_and_assignment=(
            correct / assigned_on_correct_segment if assigned_on_correct_segment else None
        ),
        end_to_end_precision_given_assignment=correct / assigned if assigned else None,
        link_methods=dict(Counter(r["link_method"] or "unspecified" for r in rows)),
    )


def build_ocr_assisted_gallery(baseline):
    """Rescore the same observations with the existing OCR agreement policy."""
    alternative = MatchIdentityGallery(baseline.match_id, replace(baseline.cfg, use_ocr_assisted_reid=True))
    alternative.resolve_all(
        list(baseline.tracklets.values()), baseline.teams, baseline.numbers,
        baseline.appearances, cannot_link=baseline.cannot_link,
    )
    return alternative


def gallery_with_numbers(
    baseline, numbers, *, ebqwen=False, appearances=None, review_reasons=None,
    confirmation_appearances=None,
):
    alternative = MatchIdentityGallery(baseline.match_id, baseline.cfg)
    alternative.resolve_all(
        list(baseline.tracklets.values()), baseline.teams, numbers,
        baseline.appearances if appearances is None else appearances,
        cannot_link=baseline.cannot_link,
        review_reasons=review_reasons,
        confirmation_appearances=confirmation_appearances,
    )
    if ebqwen:
        for decision in alternative.decisions.values():
            if decision.status == "anchor":
                decision.reason = "ebqwen_two_frame_groups_agree"
    return alternative


def gallery_with_cached_ebqwen(baseline, trace, saved):
    """Replay accepted reads only when they refer to the exact recorded scorer segments."""
    numbers = {}
    for uid, track in baseline.tracklets.items():
        source = saved["track_sources"].get(uid)
        if source is None or (
            source["clip_id"], source["raw_track_id"], source["start_frame"], source["end_frame"],
            source["split_from_uid"],
        ) != (track.clip_id, track.raw_track_id, track.start_frame, track.end_frame, track.split_from_uid):
            raise ValueError(f"{uid}: clean track differs from the EBQwen run")
        read = trace[uid]
        number = read["number"]
        if number is not None:
            groups = read["frame_groups"]
            if (number not in VALID_JERSEY_SET or read["answers"] != [number, number]
                    or len(groups) != 2 or not all(groups) or set(groups[0]).intersection(groups[1])
                    or not (set(groups[0]) | set(groups[1])).issubset(track.frame_set)):
                raise ValueError(f"{uid}: invalid or mismatched EBQwen consensus")
        numbers[uid] = NumberPrediction(number, confidence=float(number is not None),
                                        abstain_reason=read["abstain_reason"])
    gallery = gallery_with_numbers(baseline, numbers, ebqwen=True)
    for uid, decision in gallery.decisions.items():
        expected = saved["decisions"][uid]
        if (decision.status, decision.player_id, decision.team_id) != (
            expected["status"], expected["player_id"], expected["team_id"],
        ):
            raise ValueError(f"{uid}: cached EBQwen baseline did not reproduce the saved identity decision")
    return gallery


def gallery_with_appearances(baseline, appearances):
    alternative = gallery_with_numbers(
        baseline, baseline.numbers, ebqwen=True, appearances=appearances,
    )
    if ({pid: p.anchor_track_uids for pid, p in baseline.profiles.items()}
            != {pid: p.anchor_track_uids for pid, p in alternative.profiles.items()}):
        raise ValueError("The appearance comparison changed the OCR anchors")
    return alternative


def gallery_with_osnet(baseline, extractor):
    tracks = [t for uid, t in baseline.tracklets.items()
              if uid in baseline.teams and not baseline.teams[uid].is_referee]
    return gallery_with_appearances(baseline, extractor.extract_tracklets(tracks))


def gallery_with_kpr(baseline, extractor):
    tracks = [t for uid, t in baseline.tracklets.items()
              if uid in baseline.teams and not baseline.teams[uid].is_referee]
    rep_none, rep_kp = extractor.extract_both_modes(tracks)
    return (
        gallery_with_appearances(baseline, rep_none),
        gallery_with_appearances(baseline, rep_kp) if rep_kp is not None else None,
    )


def precision_gallery_variants(baseline, kpr, padded_numbers, padded_trace, shooter_flags):
    """Compare progressively stricter changes against the same raw scorer nominations."""
    views = gallery_with_numbers(
        kpr, padded_numbers, ebqwen=True, review_reasons=shooter_flags,
    )
    final_flags = dict(shooter_flags)
    for uid in kpr.tracklets:
        team = kpr.teams.get(uid)
        if team is not None and team.team_id is not None and team.confidence < 0.60:
            final_flags.setdefault(uid, "team_color_uncertain")
        valid_reads = set(padded_trace.get(uid, {}).get("answers", [])) & VALID_JERSEY_SET
        original = kpr.numbers.get(uid)
        if original is not None and original.number is not None:
            valid_reads.add(original.number)
        if len(valid_reads) > 1:
            final_flags.setdefault(uid, "conflicting_jersey_evidence")
    return {
        "precision-shooter": gallery_with_numbers(
            kpr, kpr.numbers, ebqwen=True, review_reasons=shooter_flags,
        ),
        "precision-views": views,
        "precision-first": gallery_with_numbers(
            kpr, padded_numbers, ebqwen=True, review_reasons=final_flags,
            confirmation_appearances=baseline.appearances,
        ),
    }


def write_m01_scores(out, rows):
    with (out / "m01_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "all": summarize(rows),
        "field_goals": summarize([r for r in rows if r["action"] != "Free Throw"]),
        "free_throws": summarize([r for r in rows if r["action"] == "Free Throw"]),
    }


def compare_m01_scores(out, rows, variant_rows):
    summary = write_m01_scores(out, variant_rows)
    paired = list(zip(rows, variant_rows, strict=True))
    summary["gained_correct"] = [
        base["clip"] for base, variant in paired
        if variant["end_to_end_correct"] is True and base["end_to_end_correct"] is False
    ]
    summary["lost_correct"] = [
        base["clip"] for base, variant in paired
        if base["end_to_end_correct"] is True and variant["end_to_end_correct"] is False
    ]
    atomic_json(out / "m01_summary.json", summary)
    return summary


def compare_appearance_ranks(baseline_rows, variant_rows=None, **extra_variants):
    named = {}
    if variant_rows is not None:
        named["osnet"] = variant_rows
    named.update(extra_variants)
    unassigned_idx = [
        i for i, b in enumerate(baseline_rows)
        if b["reid_segment_correct"] and not b["identity_assigned"]
    ]
    eligible_idx = [i for i in unassigned_idx if baseline_rows[i]["correct_identity_in_gallery"]]
    result = {
        "baseline_unassigned_on_correct_segment": len(unassigned_idx),
        "with_correct_identity_in_gallery": len(eligible_idx),
        "siglip_rank1": sum(baseline_rows[i]["correct_identity_rank_in_exported_top5"] == 1 for i in eligible_idx),
        "siglip_top5": sum(baseline_rows[i]["correct_identity_rank_in_exported_top5"] is not None for i in eligible_idx),
    }
    for prefix, v_rows in named.items():
        if len(v_rows) != len(baseline_rows):
            raise ValueError(f"{prefix}: mismatched row count in appearance comparison")
        result[f"{prefix}_rank1"] = sum(
            v_rows[i]["correct_identity_rank_in_exported_top5"] == 1 for i in eligible_idx
        )
        result[f"{prefix}_top5"] = sum(
            v_rows[i]["correct_identity_rank_in_exported_top5"] is not None for i in eligible_idx
        )
    return result


def run_m01(args, events, out):
    by_id = {e["event_id"]: e for e in events}
    replay = None
    replay_policy = None
    if args.replayed_links:
        manifest = json.loads(args.replayed_links.read_text())
        replay_policy = manifest.get("selection_policy")
        supported_replays = {
            "reanchored", "reanchored-release-flight", "reanchored-backward-ball", "reanchored-free-throw-actions",
            "reanchored-free-throw-local-ball",
            "reanchored-shot-mechanism",
            "reanchored-contact-rescue",
            "reanchored-visual-contact-role",
            "reanchored-visual-contact-or-free-throw",
        }
        if manifest.get("schema_version") != 1 or replay_policy not in supported_replays:
            raise ValueError("Expected a link manifest from cli.replay_m01_selection")
        replay = manifest["events"]
        if by_id.keys() - replay.keys():
            raise ValueError("Replay does not contain every requested clip")
    cfg = load_config()
    configure_local_models(cfg, args.model_dir, None)
    if args.cached_ebqwen_run:
        cached_model = args.cached_ebqwen_run / "ebqwen"
        trace = json.loads((cached_model / "jersey_reads.json").read_text())
        saved_ebqwen = json.loads((cached_model / "gallery_report.json").read_text())
        if args.osnet_weights and not args.osnet_weights.is_file():
            raise FileNotFoundError(f"Missing local OSNet-AIN weights: {args.osnet_weights}")
        if args.kpr_checkpoint:
            if not args.kpr_python.is_file():
                raise FileNotFoundError(f"Missing KPR Python executable: {args.kpr_python}")
            if not args.kpr_root.is_dir():
                raise FileNotFoundError(f"Missing KPR repository directory: {args.kpr_root}")
            if not args.kpr_checkpoint.is_file():
                raise FileNotFoundError(f"Missing KPR checkpoint: {args.kpr_checkpoint}")
    if args.cached_link_run:
        link_runs = (p.parent for p in sorted(
            (args.cached_link_run / "link").glob("[0-9]*-[0-9]*/protocol.json")
        ))
    else:
        link_runs = run_link_player(args, events, out)
    found = {}
    with TemporaryDirectory(prefix="shot-input-", dir=out) as scratch:
        for root in link_runs:
            protocol = json.loads((root / "protocol.json").read_text())
            for timeline in protocol["events"]:
                clip = timeline["event_id"]
                if clip not in by_id:
                    continue
                if clip in found:
                    raise ValueError(f"Duplicate Link Player event: {clip}")
                event = by_id[clip]
                if float(timeline["goal_time_s"]) != event["goal_time_s"]:
                    raise ValueError(f"{clip}: cached goal hint differs from the requested hint")
                source = protocol["sources"][timeline["video_id"]]
                if source["sha256"] != sha256_file(event["path"]):
                    raise ValueError(f"{clip}: Link Player source differs from the M01 video")
                found[clip] = load_link_event(
                    root, timeline, source, event, Path(scratch) / f"{clip}.jsonl",
                    selection_policy=args.selection_policy,
                    segment_policy=args.segment_policy,
                    segment_padding_s=protocol["options"]["segment_padding_s"],
                    max_tracking_gap_s=protocol["options"].get("tracking_gap_s", .25),
                    replay=replay[clip] if replay is not None else None,
                )
    if found.keys() != by_id.keys():
        raise ValueError("Missing Link Player events: " + ", ".join(sorted(by_id.keys() - found.keys())))

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    pipe = LightHighlightIdentityPipeline(cfg, device=args.device)
    gallery = pipe.process_match_tracklets(
        "M01", {k: v[2] for k, v in found.items()}, scorers_only=True,
    )
    pipe.export_gallery_report(gallery, out / "gallery_report.json", scorer_clip_ids=by_id)
    variants = {}
    kpr_prompt = None
    if args.compare_ocr_assistance:
        variants["ocr-assisted"] = build_ocr_assisted_gallery(gallery)
    if args.compare_ebqwen is not None and not args.compare_precision_first:
        model = EBARDReviewModel(
            model_path=args.compare_ebqwen, processor_path=args.ebqwen_processor, device=args.device,
        )
        matched_parseq, ebqwen, trace = compare_jersey_readers(
            gallery.tracklets.values(), gallery.numbers, cfg.step3_jnr, model,
        )
        variants["parseq-same-views"] = gallery_with_numbers(gallery, matched_parseq)
        variants["ebqwen"] = gallery_with_numbers(gallery, ebqwen, ebqwen=True)
        atomic_json(out / "ebqwen" / "jersey_reads.json", trace)
    if args.cached_ebqwen_run:
        variants["ebqwen"] = gallery_with_cached_ebqwen(gallery, trace, saved_ebqwen)
        if args.osnet_weights:
            osnet_cfg = replace(cfg.step4_reid, backend="osnet_ain", osnet_weights=str(args.osnet_weights.resolve()))
            encoder = TrackletAppearanceExtractor(osnet_cfg, weights_dir=args.model_dir, device=args.device)
            variants["ebqwen-osnet"] = gallery_with_osnet(variants["ebqwen"], encoder)
        if args.kpr_checkpoint:
            kpr_extractor = KPRSubprocessExtractor(
                kpr_python=args.kpr_python,
                kpr_root=args.kpr_root,
                checkpoint_path=args.kpr_checkpoint,
                top_k_frames=cfg.step4_reid.top_k_frames,
                keypoint_conf_threshold=cfg.step1_clean.keypoint_conf_threshold,
                device=args.device,
            )
            variants["ebqwen-kpr"], prompted_gallery = gallery_with_kpr(variants["ebqwen"], kpr_extractor)
            kpr_prompt = kpr_extractor.prompt_diagnostics
            if prompted_gallery is not None:
                variants["ebqwen-kpr-kp"] = prompted_gallery
    if args.compare_precision_first:
        shooter_flags = {
            uid: reason for uid, track in gallery.tracklets.items()
            if (reason := shooter_review_reason(found[track.clip_id][0], track)) is not None
        }
        ocr_tracks = [t for uid, t in gallery.tracklets.items()
                      if uid not in shooter_flags and uid in gallery.teams and not gallery.teams[uid].is_referee]
        model = EBARDReviewModel(
            model_path=args.compare_ebqwen, processor_path=args.ebqwen_processor, device=args.device,
        )
        padded_numbers, padded_trace = read_padded_jerseys(
            ocr_tracks, model, keypoint_conf_threshold=cfg.step1_clean.keypoint_conf_threshold,
        )
        atomic_json(out / "precision-views" / "jersey_reads.json", padded_trace)
        variants.update(precision_gallery_variants(
            gallery, variants["ebqwen-kpr"], padded_numbers, padded_trace, shooter_flags,
        ))
    for name, variant in variants.items():
        pipe.export_gallery_report(variant, out / name / "gallery_report.json", scorer_clip_ids=by_id)
    nominations = {clip: dict(
        upstream=link.get("upstream_shooter_track_id", link["shooter_track_id"]),
        selected=link["shooter_track_id"], basis=link.get("selection_basis"),
        inferred_rim_time_s=link.get("inferred_rim_time_s"),
        reid_input_extended=link.get("reid_input_extended", False),
        reid_input_precontact_extended=link.get("reid_input_precontact_extended", False),
        reid_input_extension_source=link.get("reid_input_extension_source"),
    ) for clip, (link, _, _) in found.items()}
    atomic_json(out / "m01_nominations.json", nominations)

    # Open evaluation labels only after the predictions have been written.
    data = args.data_dir.resolve()
    truth = load_m01_events(data / "trajectories/final/M01", data / "clips/M01", include_free_throws=True)
    if len({e["event_id"] for e in truth}) != len(truth):
        raise ValueError("M01 annotations contain repeated event IDs")
    labels = {e["event_id"]: e for e in truth}
    rows = []
    variant_rows = {name: [] for name in variants}
    for clip, entry in by_id.items():
        event = labels[clip]
        if event["path"] != entry["path"]:
            raise ValueError(f"{clip}: the evaluation filename differs from the input file")
        evaluation_event = dict(event, nominal_goal_time_s=entry["goal_time_s"])
        link, raw_tracks, scoped = found[clip]
        reid_input = next((track for track in scoped if track.is_target_scorer), None)
        rows.append(score_clip(evaluation_event, link, raw_tracks, gallery, reid_input=reid_input))
        for name, variant in variants.items():
            variant_rows[name].append(score_clip(evaluation_event, link, raw_tracks, variant, reid_input=reid_input))
    summary = {
        "selection_policy": replay_policy or args.selection_policy,
        "replayed_links": str(args.replayed_links.resolve()) if args.replayed_links else None,
        "segment_policy": args.segment_policy,
        "extended_reid_inputs": sum(n["reid_input_extended"] for n in nominations.values()),
        "extended_precontact_clips": [clip for clip, n in nominations.items()
                                      if n["reid_input_precontact_extended"]],
        "extended_local_contact_clips": [clip for clip, n in nominations.items()
                                         if n["reid_input_extension_source"] == "inferred_rim_after_local_contact"],
        "cached_link_run": str(args.cached_link_run.resolve()) if args.cached_link_run else None,
        "changed_nominations": sum(n["upstream"] != n["selected"] for n in nominations.values()),
        "correct_nominations_missing_matching_reid_segment": [
            r["clip"] for r in rows if r["link_track_correct"] and not r["reid_segment_correct"]
        ],
        "correct_nominations_missing_matching_reid_input": [
            r["clip"] for r in rows if r["link_track_correct"] and not r["reid_input_correct"]
        ],
        "matching_reid_inputs_missing_final_segment": [
            r["clip"] for r in rows if r["reid_input_correct"] and not r["reid_segment_correct"]
        ],
        **write_m01_scores(out, rows),
    }
    ebqwen_variants = {"ebqwen-osnet", "ebqwen-kpr", "ebqwen-kpr-kp"}
    for name, key in (("ocr-assisted", "ocr_assistance_comparison"),
                      ("parseq-same-views", "parseq_same_views"),
                      ("ebqwen", "ebqwen_comparison"),
                      ("ebqwen-osnet", "ebqwen_osnet_comparison"),
                      ("ebqwen-kpr", "ebqwen_kpr_comparison"),
                      ("ebqwen-kpr-kp", "ebqwen_kpr_keypoints_comparison")):
        if name in variants:
            if name in ebqwen_variants:
                reference = variant_rows["ebqwen"]
            elif name == "ebqwen" and "parseq-same-views" in variants:
                reference = variant_rows["parseq-same-views"]
            else:
                reference = rows
            summary[key] = compare_m01_scores(out / name, reference, variant_rows[name])
    if args.cached_ebqwen_run:
        summary["cached_ebqwen_run"] = str(args.cached_ebqwen_run.resolve())
        extra = {}
        if "ebqwen-kpr" in variant_rows:
            extra["kpr"] = variant_rows["ebqwen-kpr"]
        if "ebqwen-kpr-kp" in variant_rows:
            extra["kpr_kp"] = variant_rows["ebqwen-kpr-kp"]
        summary["appearance_comparison"] = compare_appearance_ranks(
            variant_rows["ebqwen"],
            variant_rows.get("ebqwen-osnet"),
            **extra,
        )
    if args.compare_precision_first:
        summary["precision_first_comparison"] = {}
        reference_name = "ebqwen-kpr"
        for name in ("precision-shooter", "precision-views", "precision-first"):
            comparison = compare_m01_scores(out / name, variant_rows[reference_name], variant_rows[name])
            comparison["reference"] = reference_name
            comparison["pending_reasons"] = dict(Counter(
                r["reid_reason"] for r in variant_rows[name] if r["reid_status"] == "pending_review"
            ))
            new_rows = {r["clip"]: r for r in variant_rows[name]}
            comparison["gained_wrong"] = [
                r["clip"] for r in variant_rows[reference_name]
                if new_rows[r["clip"]]["end_to_end_correct"] is False
                and new_rows[r["clip"]]["identity_assigned"]
                and (not r["identity_assigned"] or r["end_to_end_correct"])
            ]
            summary["precision_first_comparison"][name] = comparison
            reference_name = name
    if kpr_prompt is not None:
        summary["kpr_prompt"] = kpr_prompt
    atomic_json(out / "m01_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    upstream = parser.add_mutually_exclusive_group(required=True)
    upstream.add_argument("--upstream-repo", type=Path)
    upstream.add_argument("--cached-link-run", type=Path,
                          help="Reuse saved Link Player inference without loading its models")
    parser.add_argument("--selection-policy", choices=("upstream", "stronger-earlier-control"),
                        default="upstream")
    parser.add_argument("--replayed-links", type=Path,
                        help="Use nominations and their exact windows from offline rim re-anchoring")
    parser.add_argument("--segment-policy", choices=("original", "through-rim", "through-rim-contact",
                                                    "through-rim-precontact"), default="original",
                        help="Extend continuous tracks around the rim or contact evidence")
    parser.add_argument("--compare-precision-first", action="store_true",
                        help="Compare shooter review gates, padded jersey views and dual-encoder confirmation")
    parser.add_argument("--compare-ocr-assistance", action="store_true",
                        help="Compare OCR-assisted matching using the same extracted track evidence")
    parser.add_argument("--compare-ebqwen", type=Path,
                        help="Local EBQwen weights to test a replacement jersey reader")
    parser.add_argument("--ebqwen-processor", type=Path,
                        help="Local Qwen2.5-VL-3B-Instruct processor files")
    parser.add_argument("--cached-ebqwen-run", type=Path,
                        help="Freeze an EBQwen run's saved numbers for an appearance encoder comparison")
    parser.add_argument("--osnet-weights", type=Path, help="Local OSNet-AIN checkpoint")
    parser.add_argument("--kpr-python", type=Path, help="Isolated KPR environment Python executable")
    parser.add_argument("--kpr-root", type=Path, help="Local upstream KPR repository root")
    parser.add_argument("--kpr-checkpoint", type=Path, help="Local KPR sports checkpoint (.pth.tar)")
    parser.add_argument("--goal-hint", type=float, default=6.0,
                        help="Nominal cut offset in seconds, independent of the evaluation annotations")
    parser.add_argument("--env-root", type=Path, default=Path("/root/autodl-tmp/env"))
    parser.add_argument("--ball-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    args.python = sys.executable
    if args.batch_size < 1 or args.limit is not None and args.limit < 1:
        parser.error("--batch-size and --limit must be positive")
    if not math.isfinite(args.goal_hint) or args.goal_hint <= 0:
        parser.error("--goal-hint must be finite and positive")
    if args.selection_policy != "upstream" and not args.cached_link_run:
        parser.error("Experimental selection requires --cached-link-run")
    if args.replayed_links and (not args.cached_link_run or args.selection_policy != "upstream"):
        parser.error("--replayed-links requires the original --cached-link-run and default --selection-policy")
    if (args.compare_ebqwen is None) != (args.ebqwen_processor is None):
        parser.error("--compare-ebqwen and --ebqwen-processor are used together")
    kpr_flags = (args.kpr_python is not None, args.kpr_root is not None, args.kpr_checkpoint is not None)
    if any(kpr_flags) and not all(kpr_flags):
        parser.error("--kpr-python, --kpr-root, and --kpr-checkpoint are used together")
    has_alt_encoder = args.osnet_weights is not None or args.kpr_checkpoint is not None
    if (args.cached_ebqwen_run is not None) != has_alt_encoder:
        parser.error("--cached-ebqwen-run requires --osnet-weights and/or --kpr-checkpoint")
    if args.compare_precision_first:
        if not (args.replayed_links and args.cached_ebqwen_run and args.kpr_checkpoint and args.compare_ebqwen):
            parser.error("Precision comparison requires replayed links, cached EBQwen, KPR, and local EBQwen")
    elif args.cached_ebqwen_run and args.compare_ebqwen is not None:
        parser.error("Choose either new EBQwen inference or cached EBQwen reads")
    if args.compare_ebqwen is not None:
        for path in (args.compare_ebqwen, args.ebqwen_processor):
            if not (path / "config.json").is_file():
                parser.error(f"Missing local model or processor config.json: {path}")

    data = args.data_dir.resolve()
    events = read_inputs(data / "clips/M01", args.goal_hint)
    out = args.output_dir.resolve()
    if args.cached_link_run and out.is_relative_to(args.cached_link_run.resolve()):
        parser.error("Replay output must be outside the original Link Player run")
    if args.cached_ebqwen_run and out.is_relative_to(args.cached_ebqwen_run.resolve()):
        parser.error("Comparison output must be outside the frozen EBQwen run")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"An M01 run is already writing to {out}")
        run_m01(args, events[:args.limit], out)


if __name__ == "__main__":
    main()
