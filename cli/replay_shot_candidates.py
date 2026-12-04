"""Audit shooter candidate recall on frozen M01 tracks, actions and RF-DETR detections."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys

from cli.replay_m01_selection import apply_release_flight, verify_cached_selector
from reid_light.shot_contact import collect_raw_shot_contacts
from reid_light.shot_selection import FIELD_SHOT_LABELS, FREE_THROW_LABEL


def action_peaks(actions, tracks, *, start_frame, fps, rim, score_floor):
    """Keep observed, unpadded shot samples near the inferred rim event."""
    visible = {(r.track_id, r.frame_idx) for r in tracks if r.det_score >= .30}
    selected = defaultdict(list)
    peak = {}
    for row in actions:
        tid, frame = row["track_id"], row["frame_idx"]
        t = (start_frame + frame) / fps
        if ((tid, frame) not in visible or row.get("temporal_padding")
                or row.get("proposal_frame_offset", 0)
                or not rim - 1.75 <= t <= rim + .04):
            continue
        best = max((item for item in row.get("action_candidates", []) + row.get("selected_actions", [])
                    if item["label"] in (*FIELD_SHOT_LABELS, FREE_THROW_LABEL)),
                   key=lambda p: p["score"], default=None)
        if best is None:
            continue
        point = dict(t=t, frame=start_frame + frame, score=best["score"], label=best["label"])
        if tid not in peak or peak[tid]["score"] < point["score"]:
            peak[tid] = point
        if point["score"] >= score_floor:
            selected[tid].append(point)
    return peak, selected


def corroborated_candidates(actions, contacts, role_index, role_support, *, rim):
    contacts_by_tid = defaultdict(list)
    for contact in contacts:
        contacts_by_tid[contact["track_id"]].append(contact)
    routes = {"contact_action": {}, "role_action": {}}
    for tid, samples in actions.items():
        for sample in samples:
            t = sample["t"]
            contact = any(c["start_s"] - .40 <= t <= c["end_s"] + .18 for c in contacts_by_tid[tid])
            roles = role_support(role_index, tid, t - .40, min(rim, t + .18))
            supported = [name for name in ("holder", "scorer") if roles[name]["supported"]]
            if contact:
                current = routes["contact_action"].get(tid)
                if current is None or current["score"] < sample["score"]:
                    routes["contact_action"][tid] = sample
            if supported:
                current = routes["role_action"].get(tid)
                if current is None or current["score"] < sample["score"]:
                    routes["role_action"][tid] = dict(sample, roles=supported)
    return routes



VISUAL_MODE_NAMES = ("contact_and_role", "contact_or_scorer")


def visual_candidates(contacts, roles_by_track, role_index, role_support, peaks, *, rim, existing, limit):
    """Compare two ways to recover review candidates without an action score floor."""
    paired = {}
    for contact in contacts:
        tid = contact["track_id"]
        nearby = role_support(role_index, tid, contact["start_s"] - .15, min(rim, contact["end_s"] + .15))
        for label, support in nearby.items():
            if not support["supported"]:
                continue
            rank = (len(contact["source_frames"]), support["support_frames"], support["mean_score"])
            if tid not in paired or rank > paired[tid]["rank"]:
                paired[tid] = dict(rank=rank, role=label, contact_frames=contact["source_frames"],
                                   role_frames=[r["source_frame_idx"] for r in support["observations"]])

    scorer = {tid: roles["scorer"] for tid, roles in roles_by_track.items() if roles["scorer"]["supported"]}
    def tie_break(tid):
        return -peaks.get(tid, {}).get("score", 0.), tid

    first = sorted((tid for tid in paired if tid not in existing),
                   key=lambda tid: (*(-v for v in paired[tid]["rank"]), *tie_break(tid)))[:limit]
    fill = sorted((tid for tid in scorer if tid not in existing and tid not in paired),
                  key=lambda tid: (-scorer[tid]["support_frames"], -scorer[tid]["mean_score"], *tie_break(tid)))
    return dict(contact_and_role=first, contact_or_scorer=(first + fill)[:limit],
                paired_evidence=paired, scorer_tracks=sorted(scorer))


TOP1_MODES = ("visual_contact_role", "visual_contact_or_free_throw")
WEAK_NOMINATIONS = frozenset(("action_evidence", "action_reference", "weak_shot_action", "visible_track_only"))


def visual_promotion(link, visual, roles_by_track, peaks, *, allow_scorer):
    """Choose a unique supported alternative only when the incumbent is an action/visibility fallback."""
    if link.get("selection_basis") not in WEAK_NOMINATIONS:
        return None
    paired = visual["paired_evidence"]
    if len(paired) == 1:
        tid, support = next(iter(paired.items()))
        frames = support["contact_frames"]
        basis = "visual_contact_role"
    elif allow_scorer and not paired and len(visual["scorer_tracks"]) == 1:
        tid = visual["scorer_tracks"][0]
        if peaks.get(tid, {}).get("label") != FREE_THROW_LABEL:
            return None
        frames = [o["source_frame_idx"] for o in roles_by_track[tid]["scorer"]["observations"]]
        basis = "visual_free_throw_scorer"
    else:
        return None
    return (tid, frames, basis) if tid != link["shooter_track_id"] else None


def replay(cache, upstream, handoff, limit, *, compare_visual=False, compare_top1=False):
    sys.path.insert(0, str(upstream))
    from contracts.schema import read_jsonl
    from contracts.tracks import load_tracks
    from pipeline.media import sha256_file
    from pipeline.player_link.events import LinkOptions
    from pipeline.player_link.evidence import track_segment
    from pipeline.player_link.roles import match_roles, role_support

    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != handoff["upstream_commit"] or handoff["selection_policy"] != "reanchored-contact-rescue":
        raise ValueError("Expected the original upstream commit and frozen contact-rescue handoff")
    predictions = {}
    handoffs = {mode: {} for mode in TOP1_MODES} if compare_top1 else {}
    for path in sorted((cache / "link").glob("[0-9]*-[0-9]*/protocol.json")):
        verify_cached_selector(path.parent, upstream, revision)
        protocol = json.loads(path.read_text())
        options = LinkOptions(**protocol["options"]).validate()
        action_floor = options.score_threshold
        for event in protocol["events"]:
            clip = event["event_id"]
            if clip in predictions:
                raise ValueError(f"{clip}: duplicate event")
            frozen = handoff["events"][clip]
            source = protocol["sources"][event["video_id"]]
            folder = path.parent / "events" / clip
            start = event["window_start_frame"]
            fingerprint = (source["sha256"], start, event["window_end_frame_exclusive"],
                           sha256_file(folder / "link.json"), sha256_file(folder / "tracks.jsonl"))
            keys = ("source_video_sha256", "window_start_frame", "window_end_frame_exclusive",
                    "original_link_sha256", "tracks_sha256")
            if fingerprint != tuple(frozen[key] for key in keys):
                raise ValueError(f"{clip}: handoff and cached inputs differ")
            link, rim = frozen["link"], frozen["inferred_rim_time_s"]
            chosen = link["shooter_track_id"]
            current = list(dict.fromkeys(tid for tid in
                           [chosen, *(c["track_id"] for c in link.get("review_candidates", []))]
                           if tid is not None))
            row = dict(chosen=chosen, existing=current, inferred_rim_time_s=rim,
                       action_peaks={}, action_candidates=[], contacts=[], role_support={},
                       contact_action={}, role_action={}, added=[])
            predictions[clip] = row
            if compare_visual:
                row["visual"] = {name: [] for name in VISUAL_MODE_NAMES}
            if compare_top1:
                row["top1"] = {mode: chosen for mode in TOP1_MODES}
                for events in handoffs.values():
                    events[clip] = frozen
            if rim is None:
                continue

            metadata = json.loads((folder / "video_meta.json").read_text())
            by_track = load_tracks(folder / "tracks.jsonl", metadata)
            tracks = [track for rows in by_track.values() for track in rows]
            by_frame = defaultdict(list)
            for track in tracks:
                by_frame[track.frame_idx].append(track)
            actions = list(read_jsonl(folder / "actions.jsonl"))
            ball = list(read_jsonl(folder / "ball" / "ball.jsonl"))
            threshold = json.loads((folder / "ball" / "summary.json").read_text())["options"]["ball_threshold"]
            fps = source["fps"]
            peaks, usable = action_peaks(actions, tracks, start_frame=start, fps=fps, rim=rim,
                                         score_floor=action_floor)
            contacts = collect_raw_shot_contacts(tracks, ball, rim, start, ball_threshold=threshold)
            # Associate detections against all visible players before testing actions.
            role_index = match_roles(ball, by_frame, dict(event, goal_time_s=rim), fps,
                                     set(by_track), lookback_s=1.75)
            roles_by_track = {tid: role_support(role_index, tid, rim - 1.75, rim)
                              for tid in sorted({tid for tid, _ in role_index})}
            supported = {tid: [label for label, evidence in roles.items() if evidence["supported"]]
                         for tid, roles in roles_by_track.items()}
            routes = corroborated_candidates(usable, contacts, role_index, role_support, rim=rim)
            both = routes["contact_action"].keys() & routes["role_action"].keys()
            combined = {**routes["role_action"], **routes["contact_action"]}
            ordered = sorted(combined, key=lambda tid: (tid not in both, -combined[tid]["score"], tid))
            row.update(action_peaks=peaks, action_candidates=sorted(usable), contacts=contacts,
                       role_support=supported, **routes, added=[tid for tid in ordered if tid not in current][:limit])
            if compare_visual:
                row["visual"] = visual_candidates(
                    contacts, roles_by_track, role_index, role_support, peaks, rim=rim, existing=set(current),
                    limit=limit,
                )
            if compare_top1:
                for i, (mode, events) in enumerate(handoffs.items()):
                    proposal = visual_promotion(link, row["visual"], roles_by_track, peaks, allow_scorer=bool(i))
                    if proposal is None:
                        continue
                    tid, frames, basis = proposal
                    candidate = dict(track_id=tid, peak_frame=frames[-1] - start, peak_source_time_s=frames[-1] / fps,
                                     action_interval_source_s=[frames[0] / fps, frames[-1] / fps],
                                     visual_support_frames=frames)
                    if basis == "visual_contact_role":
                        candidate["role_contact_evidence"] = row["visual"]["paired_evidence"][tid]
                    span = track_segment(candidate, tracks, fps, dict(event, goal_time_s=rim), options)
                    promoted = apply_release_flight(link, candidate, span, start, basis=basis)
                    events[clip] = dict(frozen, link=promoted)
                    row["top1"][mode] = tid
    if not predictions or predictions.keys() != handoff["events"].keys():
        raise ValueError("Cache and handoff must contain the same non-empty clip set")
    return predictions, handoffs


def evaluate(predictions, audit):
    counts = defaultdict(Counter)
    focus = {}
    visual_counts = defaultdict(lambda: defaultdict(Counter))
    top1_counts = defaultdict(lambda: defaultdict(lambda: dict(correct=0, changed=0, gained=[], lost=[])))
    for clip, row in predictions.items():
        truth = audit[clip]
        if truth["gt_scorable"] != "True":
            continue
        ids = set(ast.literal_eval(truth["strict_matching_raw_track_ids"]))
        existing = bool(ids.intersection(row["existing"]))
        recovered = bool(ids.intersection(row["added"]))
        cohort = "free_throws" if truth["action"] == "Free Throw" else "field_goals"
        for key in ("all", cohort):
            c = counts[key]
            c["scorable"] += 1
            c["motip_found"] += bool(ids)
            c["top1_correct"] += row["chosen"] in ids
            c["existing_pool_correct"] += existing
            c["expanded_pool_correct"] += existing or recovered
            c["new_candidates"] += len(row["added"])
            c["still_missing_with_motip"] += bool(ids) and not (existing or recovered)
            for mode, selected in row.get("top1", {}).items():
                v = top1_counts[key][mode]
                v["correct"] += selected in ids
                v["changed"] += selected != row["chosen"]
                if selected in ids and row["chosen"] not in ids:
                    v["gained"].append(clip)
                elif selected not in ids and row["chosen"] in ids:
                    v["lost"].append(clip)
            if "visual" in row:
                pools = {"action_gated": row["added"], **{mode: row["visual"][mode] for mode in VISUAL_MODE_NAMES}}
                for mode, additions in pools.items():
                    v = visual_counts[key][mode]
                    hits = ids.intersection(additions)
                    v["expanded_pool_correct"] += existing or bool(hits)
                    v["newly_recovered_clips"] += not existing and bool(hits)
                    v["new_matching_candidates"] += len(hits)
                    v["new_nonmatching_candidates"] += len(additions) - len(hits)
        if ids and row["chosen"] not in ids:
            focus[clip] = dict(
                cohort=cohort, chosen=row["chosen"], matches=sorted(ids), in_existing=existing,
                in_added=recovered, added=row["added"], rim_found=row["inferred_rim_time_s"] is not None,
                matching_action_peaks={tid: row["action_peaks"][tid] for tid in ids if tid in row["action_peaks"]},
                matching_action_above_floor=sorted(ids.intersection(row["action_candidates"])),
                matching_contacts=sorted(ids.intersection(c["track_id"] for c in row["contacts"])),
                matching_supported_roles={tid: row["role_support"][tid] for tid in ids if row["role_support"].get(tid)},
                contact_action=sorted(ids.intersection(row["contact_action"])),
                role_action=sorted(ids.intersection(row["role_action"])),
            )
            if "visual" in row:
                focus[clip]["visual_comparison"] = {
                    mode: dict(added=row["visual"][mode], matched=sorted(ids.intersection(row["visual"][mode])))
                    for mode in VISUAL_MODE_NAMES
                }
    report = dict(counts=counts, missed_top1=focus)
    if visual_counts:
        report["visual_comparison"] = visual_counts
    if top1_counts:
        report["visual_top1_comparison"] = top1_counts
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-link-run", type=Path, required=True)
    parser.add_argument("--upstream-repo", type=Path, required=True)
    parser.add_argument("--replayed-links", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--max-added", type=int, default=3)
    parser.add_argument("--compare-visual-only", action="store_true",
                        help="Compare overlapping ball contact and roles, with an optional continuous scorer fallback")
    parser.add_argument("--compare-visual-top1", action="store_true",
                        help="Test guarded shooter promotion and export handoffs for shot_m01")
    args = parser.parse_args()
    if args.max_added < 1:
        parser.error("--max-added must be at least 1")
    out = args.output_dir.resolve()
    if out.is_relative_to(args.cached_link_run.resolve()):
        parser.error("Output must be outside the frozen Link Player run")
    handoff = json.loads(args.replayed_links.read_text())
    predictions, handoffs = replay(
        args.cached_link_run, args.upstream_repo.resolve(), handoff, args.max_added,
        compare_visual=args.compare_visual_only or args.compare_visual_top1, compare_top1=args.compare_visual_top1,
    )
    out.mkdir()
    (out / "candidate_predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")
    for mode, events in handoffs.items():
        variant = dict(handoff, events=events, selection_policy="reanchored-" + mode.replace("_", "-"))
        (out / f"{mode}_links.json").write_text(json.dumps(variant, indent=2) + "\n")
    with args.audit_csv.open(encoding="utf-8-sig", newline="") as stream:
        audit = {row["clip"]: row for row in csv.DictReader(stream)}
    if audit.keys() != predictions.keys():
        raise ValueError("Audit does not match the frozen prediction clips")
    summary = json.dumps(evaluate(predictions, audit), indent=2)
    (out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
