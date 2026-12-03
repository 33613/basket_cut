"""Audit saved M01 shooter results with annotations, without invoking any models."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from cli.shot_m01 import load_link_event
from pipeline.media import atomic_json
from reid_light.eval.m01_gallery import (
    _tube_frame_ious,
    _visible_boxes_near_goal,
    load_m01_events,
)


def audit_selection(event, link, tracks):
    visible = _visible_boxes_near_goal(event)
    any_supported_frames = set()
    per_track = {}
    for track in tracks:
        ious = _tube_frame_ious(track, visible)
        good = {frame for frame, iou in ious.items() if iou >= .5}
        any_supported_frames.update(good)
        per_track[track.raw_track_id] = (len(good), median(ious.values()) if ious else None, len(ious))

    qualified = {tid for tid, (good, iou, _) in per_track.items() if good >= 3 and iou >= .5}
    best = max(per_track, key=lambda tid: (per_track[tid][0], per_track[tid][1] or 0,
                                          per_track[tid][2]), default=None)
    best_good, best_iou, best_shared = per_track.get(best, (0, None, 0))
    scorable = len(visible) >= 3
    if not scorable:
        tracking_reason = "insufficient_visible_gt_frames"
    elif qualified:
        tracking_reason = "matched"
    elif not best_shared:
        tracking_reason = "no_motip_boxes_on_gt_frames"
    elif best_good >= 3:
        tracking_reason = "best_supported_track_median_iou_below_threshold"
    elif len(any_supported_frames) >= 3:
        tracking_reason = "support_split_across_track_ids"
    elif best_good:
        tracking_reason = "one_or_two_supported_frames"
    else:
        tracking_reason = "no_box_reaches_iou_threshold"

    nom = link["shooter_track_id"]
    nom_good, nom_iou, nom_shared = per_track.get(nom, (0, None, 0))
    candidates = [c.get("track_id") for c in link.get("candidates", [])]
    action_candidates = [c.get("track_id") for c in (link.get("action_only_reference") or {}).get("candidates", [])]
    gt_rank = next((i for i, tid in enumerate(candidates, 1) if tid in qualified), None)
    gt_action_rank = next((i for i, tid in enumerate(action_candidates, 1) if tid in qualified), None)
    if not scorable:
        selection_reason = "insufficient_visible_gt_frames"
    elif not qualified:
        selection_reason = "no_strict_motip_match"
    elif nom in qualified:
        selection_reason = "matched"
    elif nom is None:
        selection_reason = "no_nomination"
    elif gt_rank is not None:
        selection_reason = "gt_track_exported_in_candidates_but_not_selected"
    elif gt_action_rank is not None:
        selection_reason = "gt_track_only_in_exported_action_candidates"
    else:
        selection_reason = "gt_track_absent_from_exported_shortlists"

    return dict(
        gt_scorable=scorable, gt_visible_frames_near_goal=len(visible),
        tracking_reason=tracking_reason, selection_reason=selection_reason,
        strict_matching_raw_track_ids=sorted(qualified),
        supported_raw_track_median_ious=json.dumps({
            tid: iou for tid, (good, iou, _) in sorted(per_track.items()) if good >= 3
        }),
        best_effort_raw_track=best, best_effort_supported_frames=best_good,
        best_effort_median_iou=best_iou, best_effort_shared_frames=best_shared,
        frames_supported_by_any_track=len(any_supported_frames),
        nominated_shared_frames=nom_shared, nominated_supported_frames=nom_good,
        nominated_median_iou=nom_iou, gt_rank_in_exported_candidates=gt_rank,
        gt_rank_in_exported_action_candidates=gt_action_rank,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Write the audit separately from the saved run")
    args = parser.parse_args()

    data = args.data_dir
    root = args.run_dir
    out = args.output_dir or root
    with (root / "m01_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        scores = {r["clip"]: r for r in csv.DictReader(f)}
    events = load_m01_events(data / "trajectories/final/M01", data / "clips/M01", include_free_throws=True)
    truth = {e["event_id"]: e for e in events}
    audited = {}
    groups = defaultdict(Counter)
    with TemporaryDirectory(prefix="m01-audit-") as temp:
        translated = Path(temp) / "tracks.jsonl"
        for path in sorted((root / "link").glob("[0-9]*-[0-9]*/protocol.json")):
            protocol = json.loads(path.read_text())
            for timeline in protocol["events"]:
                clip = timeline["event_id"]
                if clip not in scores:
                    continue
                if clip in audited:
                    raise ValueError(f"{clip}: repeated event in saved Link Player batches")
                e = truth[clip]
                row = scores[clip]
                source = protocol["sources"][timeline["video_id"]]
                if abs(float(e["fps"]) - source["fps"]) > .02 or int(e["frame_count"]) != source["frame_count"]:
                    raise ValueError(f"{clip}: source frame clock differs from the annotation")
                link, tracks, _ = load_link_event(path.parent, timeline, source, e, translated, decode_crops=False)
                info = audit_selection(e, link, tracks)
                nominated = link["shooter_track_id"]
                if row["link_track"] != ("" if nominated is None else str(nominated)):
                    raise ValueError(f"{clip}: saved nomination differs from m01_scores.csv")
                matched = info["strict_matching_raw_track_ids"]
                if (bool(matched) != (row["motip_found"] == "True") or
                        (nominated in matched) != (row["link_track_correct"] == "True")):
                    raise ValueError(f"{clip}: recomputed match differs from m01_scores.csv")
                if not info["gt_scorable"]:
                    row = dict(row, motip_found=None, link_track_correct=None,
                               reid_segment_correct=None, end_to_end_correct=None)
                audited[clip] = dict(row, **info)
                kind = "free_throws" if e["action_label"] == "Free Throw" else "field_goals"
                counts = groups[(kind, row["link_status"], row["selection_basis"])]
                counts["goals"] += 1
                counts["gt_scorable"] += info["gt_scorable"]
                counts["motip_matches"] += bool(matched)
                counts["correct_selections"] += nominated in matched
    if audited.keys() != scores.keys():
        raise ValueError(f"Missing cached events: {sorted(scores.keys() - audited.keys())}")

    rows = list(audited.values())
    out.mkdir(parents=True, exist_ok=True)
    with (out / "m01_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        goals=len(rows),
        gt_scorable=sum(r["gt_scorable"] for r in rows),
        gt_unscorable=[r["clip"] for r in rows if not r["gt_scorable"]],
        tracking_diagnostics=dict(Counter(r["tracking_reason"] for r in rows)),
        selection_diagnostics=dict(Counter(r["selection_reason"] for r in rows)),
        by_selection_basis=[
            dict(cohort=k[0], link_status=k[1], selection_basis=k[2], **v)
            for k, v in sorted(groups.items())
        ],
    )
    atomic_json(out / "m01_audit_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
