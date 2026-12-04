"""Compare conservative M01 archive decisions from saved prediction reports on CPU."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def scorer_rows(report):
    rows = {r["clip_id"]: r for r in report["scorer_assignments"]}
    if len(rows) != len(report["scorer_assignments"]):
        raise ValueError("Duplicate scorer clips")
    return rows


def archive_consensus(baseline, gated):
    """Retain identities supported by both galleries on the exact same scorer segment."""
    old, new = scorer_rows(baseline), scorer_rows(gated)
    if baseline["match_id"] != gated["match_id"] or old.keys() != new.keys():
        raise ValueError("Gallery reports must describe the same match and clip set")

    decisions = {}
    for clip, previous in sorted(old.items()):
        current = new[clip]
        uid = previous["track_uid"]
        if (uid != current["track_uid"] or (uid is not None
                and baseline["track_sources"][uid] != gated["track_sources"][uid])):
            raise ValueError(f"{clip}: scorer source differs between reports")

        identity = ("player_id", "team_id", "jersey_number")
        baseline_identity = tuple(previous[k] for k in identity)
        gated_identity = tuple(current[k] for k in identity)
        if None in gated_identity:
            reason = current["reason"] or "gated_gallery_abstained"
        elif None in baseline_identity:
            reason = "baseline_gallery_abstained"
        elif baseline_identity != gated_identity:
            reason = "gallery_identity_disagreement"
        else:
            reason = "same_archived_identity"
        decisions[clip] = {
            "track_uid": uid,
            "baseline_player_id": previous["player_id"],
            "gated_player_id": current["player_id"],
            "player_id": current["player_id"] if reason == "same_archived_identity" else None,
            "shared_number_anchor": previous["status"] == current["status"] == "anchor",
            "reason": reason,
        }
    # A retained appearance match must still have an agreed number anchor in the archive.
    anchors = {r["player_id"] for r in decisions.values() if r["shared_number_anchor"] and r["player_id"] is not None}
    for r in decisions.values():
        if r["player_id"] is not None and r["player_id"] not in anchors:
            r.update(player_id=None, reason="no_stable_number_anchor")
        r["anchor_only_player_id"] = r["player_id"] if r["shared_number_anchor"] else None
    return decisions


def evaluate(scores, decisions, key):
    assigned = [r for r in scores if decisions[r["clip"]][key] is not None]
    correct = sum(r["end_to_end_correct"] == "True" for r in assigned)
    wrong_track = sum(r["reid_segment_correct"] == "False" and r["gt_scorable"] == "True" for r in assigned)
    wrong_identity = sum(r["reid_segment_correct"] == "True" and r["end_to_end_correct"] == "False" for r in assigned)
    unscorable = sum(r["gt_scorable"] != "True" for r in assigned)
    return {
        "assigned": len(assigned), "correct": correct, "wrong_segment": wrong_track,
        "wrong_identity": wrong_identity, "unscorable_assigned": unscorable,
        "precision": correct / len(assigned) if assigned else None,
        "lost_baseline_correct": [r["clip"] for r in scores if r["end_to_end_correct"] == "True"
                                  and decisions[r["clip"]][key] is None],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    baseline_dir = args.run_dir / "ebqwen-kpr"
    gated_dir = args.run_dir / "precision-shooter"
    baseline, gated = (json.loads((d / "gallery_report.json").read_text(encoding="utf-8"))
                       for d in (baseline_dir, gated_dir))
    decisions = archive_consensus(baseline, gated)
    args.output_dir.mkdir()
    (args.output_dir / "predictions.json").write_text(json.dumps(decisions, indent=2) + "\n", encoding="utf-8")

    # The evaluation CSV remains unopened until all archive decisions have been written.
    with (baseline_dir / "m01_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        scores = list(csv.DictReader(stream))
    if len(scores) != len(decisions) or {r["clip"] for r in scores} != decisions.keys():
        raise ValueError("Evaluation CSV does not cover the exact prediction clip set")
    for row in scores:
        prediction = decisions[row["clip"]]
        if (row["identity_assigned"] == "True") != (prediction["baseline_player_id"] is not None):
            raise ValueError(f"{row['clip']}: scores do not correspond to the baseline predictions")
        if row["reid_track"] != (prediction["track_uid"] or ""):
            raise ValueError(f"{row['clip']}: scores use a different scorer segment")

    summary = {}
    for group, subset in (("all", scores),
                          ("field_goals", [r for r in scores if r["action"] != "Free Throw"]),
                          ("free_throws", [r for r in scores if r["action"] == "Free Throw"])):
        summary[group] = {
            "baseline": evaluate(subset, decisions, "baseline_player_id"),
            "stable_shooter": evaluate(subset, decisions, "player_id"),
            "anchor_only": evaluate(subset, decisions, "anchor_only_player_id"),
        }
    summary["pending_reasons"] = dict(Counter(r["reason"] for r in decisions.values() if r["player_id"] is None))
    summary["changed_gallery_identities"] = [
        {"clip": clip, "baseline": r["baseline_player_id"], "gated": r["gated_player_id"]}
        for clip, r in decisions.items() if r["reason"] in {"gallery_identity_disagreement", "baseline_gallery_abstained"}
    ]
    body = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(body + "\n", encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
