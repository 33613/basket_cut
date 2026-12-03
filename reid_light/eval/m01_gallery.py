"""M01 reference-bank calibration on distinct clips, with optional end-to-end scorer evaluation."""

from collections import Counter, defaultdict
import csv
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from reid_light.schemas import FrameObservation, Tracklet
from reid_light.step0_detector_tracker import load_motip_match_exports
from reid_light.step5_matcher_gallery import MatchIdentityGallery


def load_m01_events(gt_dir, clips_dir, require_all=True, include_free_throws=False):
    gt_dir, clips_dir = Path(gt_dir), Path(clips_dir)
    csv_name = "M01_eval_gt.csv" if include_free_throws else "M01_fg_only_eval_gt.csv"
    with (gt_dir / csv_name).open(encoding="utf-8-sig") as stream:
        events = list(csv.DictReader(stream))
    events.sort(key=lambda row: float(row["raw_goal_time_s"]))
    expected = 74 if include_free_throws else 63
    if require_all and len(events) != expected:
        raise ValueError(f"Expected {expected} events, got {len(events)}")
    boxes = defaultdict(dict)
    with (gt_dir / "M01_all_trajectories.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if not row["occluded"]:
                boxes[row["event_id"]][row["frame_idx"]] = row["bbox_xyxy"]
    for event in events:
        event["path"] = clips_dir / event["filename"]
        event["visible_boxes"] = boxes[event["event_id"]]
    missing = [row["event_id"] for row in events if not row["path"].is_file()]
    if require_all and missing:
        raise FileNotFoundError(f"Missing M01 clips: {', '.join(missing)}")
    return [row for row in events if row["path"].is_file()]


def read_shooter_tube(event):
    """Sample human-verified boxes across the annotated trajectory, at original frame indices."""
    frames = sorted(event["visible_boxes"])
    if not frames:
        raise ValueError(f"No visible bounding boxes for {event['event_id']}")
    frames = [frames[i] for i in np.linspace(0, len(frames)-1, min(16,len(frames)), dtype=int)]
    capture = cv2.VideoCapture(str(event["path"]))
    observations = []
    idx = -1
    try:
        meta = tuple(round(capture.get(k)) for k in (3, 4, 7, 5))
        expected = tuple(round(float(event[k])) for k in ("width", "height", "frame_count", "fps"))
        if meta != expected:
            raise ValueError(f"{event['event_id']} video metadata {meta} does not match annotations {expected}")
        for frame in frames:
            while idx < frame:
                if not capture.grab():
                    raise OSError(f"{event['event_id']} cannot read frame {frame}")
                idx += 1
            ok, image = capture.retrieve()
            if not ok:
                raise OSError(f"{event['event_id']} cannot retrieve frame {frame}")
            bbox = event["visible_boxes"][frame]
            x1, y1, x2, y2 = np.rint(bbox).astype(int)
            crop = cv2.cvtColor(image[y1:y2,x1:x2], cv2.COLOR_BGR2RGB)
            observations.append(FrameObservation(frame, frame/float(event["fps"]), tuple(bbox), crop_rgb=crop))
    finally:
        capture.release()
    clip_id = event["event_id"]
    return Tracklet(f"{clip_id}:CVAT", "M01", clip_id, 0, observations)


def _visible_boxes_near_goal(event):
    goal, fps = int(event["goal_frame"]), float(event["fps"])
    return {frame: bbox for frame, bbox in event["visible_boxes"].items()
            if goal-1.5*fps <= frame <= goal+.25*fps}


def _tube_frame_ious(track, visible_boxes):
    scores = {}
    for obs in track.observations:
        if obs.frame_idx not in visible_boxes:
            continue
        a = np.asarray(obs.bbox_xyxy)
        b = np.asarray(visible_boxes[obs.frame_idx])
        overlap = np.maximum(0, np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
        union = (a[2:]-a[:2]).prod() + (b[2:]-b[:2]).prod() - overlap
        scores[obs.frame_idx] = float(overlap/max(1,union))
    return scores


def _tube_overlap(track, event):
    """Measure overlap and count supported frames around the shot on shared frames."""
    scores = list(_tube_frame_ious(track, _visible_boxes_near_goal(event)).values())
    supported = sum(score >= .50 for score in scores)
    return (float(np.median(scores)) if len(scores) >= 3 else None), supported


def evaluate_m01(pipe, events, *, mode="annotated_boxes", stride=5,
                 initial_references=None, extra_references=(), motip_root=None,
                 motip_scorer_track_ids=None):
    """Compare reference coverage and acceptance rules on one fixed set of queries."""
    if mode not in {"annotated_boxes", "blind_video", "motip_tracks"}:
        raise ValueError(mode)
    tracked_video = mode != "annotated_boxes"
    if initial_references is None:
        counts = Counter(e["player_id"] for e in events)
        references, added = [], []
        seen = Counter()
        for event in events:
            player = event["player_id"]
            # Keep at least one query per represented identity.
            if seen[player] < min(2, counts[player]-1):
                (references if seen[player] == 0 else added).append(event)
                seen[player] += 1
        added.extend(extra_references)
        reserved = {e["event_id"] for e in references + added}
        queries = [e for e in events if e["event_id"] not in reserved]
    else:
        references, added, queries = list(initial_references), list(extra_references), list(events)

    ids = [e["event_id"] for e in references + added + queries]
    if len(ids) != len(set(ids)):
        raise ValueError("Reference and query clips must be distinct")
    if not references or not queries:
        raise ValueError("Need reference clips and separate query clips")
    tracks = {}
    if mode == "motip_tracks":
        if motip_root is None:
            raise ValueError("motip_root is required for evaluation on existing tracker outputs")
        tracks = load_motip_match_exports(
            motip_root, {q["event_id"]: q["path"] for q in queries},
            match_id="M01", scorer_track_ids=motip_scorer_track_ids,
        )
    verified = {}
    for event in references + added:
        tube = read_shooter_tube(event)
        tracks[event["event_id"]] = [tube]
        verified[tube.track_uid] = event["team_color"], event["jersey_number"]
    for event in queries:
        clip_id = event["event_id"]
        if mode == "annotated_boxes":
            tube = read_shooter_tube(event)
            tube.is_target_scorer = True
            tracks[clip_id] = [tube]
        elif mode == "blind_video":
            tracks[clip_id], _ = pipe.detector.track_video_window(
                event["path"], match_id="M01", clip_id=clip_id, frame_stride=stride
            )

    evidence = pipe.process_match_tracklets(
        "M01", tracks, allowed_match_colors=("yellow","black"), verified_identities=verified
    )
    rows, track_counts = [], {}
    query_clips = {q["event_id"] for q in queries}
    located_shooter_tracks = {}
    if tracked_video:
        by_clip = defaultdict(list)
        for track in evidence.tracklets.values():
            if track.clip_id in query_clips:
                by_clip[track.clip_id].append(track)
        for q in queries:
            candidates = []
            for track in by_clip[q["event_id"]]:
                overlap, supported = _tube_overlap(track, q)
                if overlap is not None and overlap >= .50 and supported >= 3:
                    candidates.append((supported, overlap, track.track_uid))
            if candidates:
                located_shooter_tracks[q["event_id"]] = max(candidates)
    first_refs = {f"{e['event_id']}:CVAT" for e in references}
    variants = (
        ("without_reference_bank", set(), False, False, False),
        ("one_reference", first_refs, False, False, False),
        ("expanded_reference_bank", set(verified), False, False, False),
        ("expanded_reference_with_ocr", set(verified), True, False, False),
        ("expanded_reference_multiclip", set(verified), True, True, False),
    )
    if tracked_video:
        variants += (("expanded_reference_with_continuity", set(verified), True, True, True),)
    for name, selected_refs, assist, multiclip, continuity in variants:
        gallery = MatchIdentityGallery("M01", replace(
            pipe.cfg.step5_gallery, use_ocr_assisted_reid=assist, use_verified_multiclip_reid=multiclip,
            use_same_shot_continuity=continuity,
        ))
        d = gallery.resolve_all(
            [t for uid, t in evidence.tracklets.items() if uid not in verified or uid in selected_refs],
            evidence.teams, evidence.numbers, evidence.appearances, cannot_link=evidence.cannot_link,
            verified_track_uids=frozenset(selected_refs),
        )
        query_decisions = [item for uid, item in d.items()
                           if gallery.tracklets[uid].clip_id in query_clips
                           and item.status != "referee_filtered"]
        track_counts[name] = {
            "query_player_tracks": len(query_decisions),
            "query_tracks_auto_archived": sum(item.status in {"anchor", "auto_reid"} for item in query_decisions),
            "query_tracks_from_continuity": sum(
                item.reason.startswith("same_shot_continuation_from:") for item in query_decisions
            ),
        }
        eligible = {(color, num) for uid, (color,num) in verified.items() if uid in selected_refs}
        scorers = {t.clip_id:t for t in gallery.tracklets.values() if t.is_target_scorer}
        for q in queries:
            track = scorers.get(q["event_id"])
            dec = d.get(track.track_uid) if track else None
            prof = gallery.profiles.get(dec.player_id) if dec and dec.player_id else None
            overlap, supported = _tube_overlap(track, q) if track and tracked_video else (None, 0)
            located = track is not None and (
                mode == "annotated_boxes" or (overlap is not None and overlap >= .50 and supported >= 3)
            )
            assigned = prof is not None
            identity_ok = assigned and (prof.color_name,prof.jersey_number)==(q["team_color"],q["jersey_number"])
            gt_track = located_shooter_tracks.get(q["event_id"])
            gt_decision = d[gt_track[2]] if gt_track is not None else None
            gt_profile = gallery.profiles.get(gt_decision.player_id) if gt_decision is not None else None
            gt_track_correct = gt_profile is not None and (
                gt_profile.color_name, gt_profile.jersey_number
            ) == (q["team_color"], q["jersey_number"])
            rows.append(dict(mode=mode, variant=name, event=q["event_id"], seen=(q["team_color"], q["jersey_number"]) in eligible,
                             expected=f'{q["team_color"]} #{q["jersey_number"]}',
                             predicted=f"{prof.color_name} #{prof.jersey_number}" if prof else None,
                             selected=track.track_uid if track else None,
                             reason=dec.reason if dec else ("no_upstream_scorer" if mode == "motip_tracks" else "scorer_not_found"),
                             tube_iou=overlap,
                             located=located, assigned=assigned, correct=located and identity_ok,
                             detected_shooter_track=gt_track[2] if gt_track is not None else None,
                             detected_shooter_iou=gt_track[1] if gt_track is not None else None,
                             detected_shooter_matched_frames=gt_track[0] if gt_track is not None else None,
                             detected_shooter_assigned=gt_profile is not None if gt_track is not None else None,
                             detected_shooter_correct=gt_track_correct if gt_track is not None else None))
    summary = []
    for name in dict.fromkeys(r["variant"] for r in rows):
        group = [r for r in rows if r["variant"]==name]
        assigned, correct = sum(r["assigned"] for r in group), sum(r["correct"] for r in group)
        detected = [r for r in group if r["detected_shooter_track"] is not None]
        summary.append(dict(mode=mode, variant=name, references=next(len(v[1]) for v in variants if v[0] == name), queries=len(group),
                            seen_queries=sum(r["seen"] for r in group), located=sum(r["located"] for r in group),
                            assigned=assigned, correct=correct, wrong=assigned-correct, coverage=assigned/len(group),
                            precision=correct/assigned if assigned else None,
                            correct_coverage=correct/len(group),
                            shooter_tracks_detected=len(detected) if tracked_video else None,
                            detected_shooter_assigned=sum(r["detected_shooter_assigned"] for r in detected)
                            if tracked_video else None,
                            detected_shooter_correct=sum(r["detected_shooter_correct"] for r in detected)
                            if tracked_video else None,
                            **track_counts[name]))
    return summary, rows
