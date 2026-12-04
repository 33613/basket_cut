"""Compare confirming evidence for KPR-only M01 assignments on saved reports."""

import argparse
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path

from cli.replay_m01_archive import scorer_rows


MODES = ("ebqwen", "kpr", "kpr_with_siglip", "kpr_with_ocr", "kpr_with_both")
VALID_NUMBERS = frozenset({"00", *(str(i) for i in range(100))})


def profile_key(profile):
    return (profile["color_name"], profile["team_id"], profile["jersey_number"], sorted(profile["anchor_tracks"]))


def build_predictions(baseline, kpr, reads):
    old, alternative = scorer_rows(baseline), scorer_rows(kpr)
    if (baseline["match_id"] != kpr["match_id"] or old.keys() != alternative.keys()
            or baseline["track_sources"] != kpr["track_sources"]):
        raise ValueError("The two gallery reports must use the same cleaned scorer segments")
    profiles = {p["player_id"]: p for p in baseline["players"]}
    other_profiles = {p["player_id"]: p for p in kpr["players"]}
    if ({i: profile_key(p) for i, p in profiles.items()}
            != {i: profile_key(p) for i, p in other_profiles.items()}):
        raise ValueError("The two gallery reports must use the same numbered anchors")

    result = {}
    for clip, b in sorted(old.items()):
        k = alternative[clip]
        uid = b["track_uid"]
        if uid != k["track_uid"]:
            raise ValueError(f"{clip}: scorer track mismatch")
        current, proposal = b["player_id"], k["player_id"]
        if uid is not None and uid not in reads:
            raise ValueError(f"{clip}: missing EBQwen trace for the saved scorer")
        predictions = dict.fromkeys(MODES, current)
        predictions["kpr"] = proposal
        row = dict(track_uid=uid, player_ids=predictions)
        result[clip] = row
        if current is not None or proposal is None or k["status"] != "auto_reid":
            continue

        profile = profiles[proposal]
        if not profile["anchor_tracks"] or b["team_id"] != k["team_id"] or k["team_id"] != profile["team_id"]:
            raise ValueError(f"{clip}: KPR proposal is missing a compatible same-team anchor")

        ranking = baseline["decisions"][uid]["candidate_rankings"]
        siglip = (len(ranking) >= 2 and ranking[0][0] == proposal and all(isfinite(d) for _, d in ranking[:2])
                  and ranking[1][1] > ranking[0][1] + 1e-9)
        trace = reads[uid]
        answers = trace["answers"]
        votes = {answer for answer in answers if answer in VALID_NUMBERS}
        jersey = profile["jersey_number"]
        # A single valid read may support an existing identity, but never starts a new one.
        conflict = bool(votes - {jersey})
        groups = trace["frame_groups"]
        support = (len(answers) == 2 and len(groups) == 2 and all(groups)
                   and not set(groups[0]).intersection(groups[1])
                   and sum(answer == jersey for answer in answers) == 1)
        row.update(kpr_only=True, siglip_top3=ranking[:3], siglip_agrees=siglip,
                   ebqwen_answers=answers, ocr_agrees=support and not conflict, ocr_conflict=conflict)
        for mode, accepted in (("kpr_with_siglip", siglip), ("kpr_with_ocr", support),
                               ("kpr_with_both", siglip and support)):
            if accepted and not conflict:
                predictions[mode] = proposal
    return result, profiles


def evaluate(rows, predictions, profiles):
    stats = {}
    for mode in MODES:
        c = Counter(assigned=0, correct=0, wrong_segment=0, wrong_identity=0, unscorable_assigned=0)
        correct_clips = set()
        for clip, row in rows.items():
            pid = predictions[clip]["player_ids"][mode]
            if pid is None:
                continue
            c["assigned"] += 1
            if row["gt_scorable"] != "True":
                c["unscorable_assigned"] += 1
            elif row["reid_segment_correct"] != "True":
                c["wrong_segment"] += 1
            elif profiles[pid]["color_name"] + " #" + profiles[pid]["jersey_number"] != row["expected"]:
                c["wrong_identity"] += 1
            else:
                c["correct"] += 1
                correct_clips.add(clip)
        if mode == "ebqwen":
            original = correct_clips
        stats[mode] = dict(c, precision=c["correct"] / c["assigned"] if c["assigned"] else None,
                           gained=sorted(correct_clips - original), lost=sorted(original - correct_clips))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--jersey-reads", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()

    baseline = args.run_dir / "ebqwen"
    kpr = args.run_dir / "ebqwen-kpr"
    reports = [json.loads((d / "gallery_report.json").read_text()) for d in (baseline, kpr)]
    predictions, profiles = build_predictions(*reports, json.loads(args.jersey_reads.read_text()))
    args.output_dir.mkdir()
    (args.output_dir / "predictions.json").write_text(json.dumps(predictions, indent=2) + "\n")
    # Read human evaluation only after all variants have been written.
    with (baseline / "m01_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["clip"]: row for row in csv.DictReader(stream)}
    if rows.keys() != predictions.keys():
        raise ValueError("Evaluation CSV differs from the prediction clip set")
    for clip, row in rows.items():
        prediction = predictions[clip]
        pid = prediction["player_ids"]["ebqwen"]
        label = profiles[pid]["color_name"] + " #" + profiles[pid]["jersey_number"] if pid is not None else ""
        if row["reid_track"] != (prediction["track_uid"] or "") or row["predicted"] != label:
            raise ValueError(f"{clip}: evaluation CSV does not reproduce the baseline prediction")
    summary = evaluate(rows, predictions, profiles)
    cases = {clip: dict(row, segment_correct=rows[clip]["reid_segment_correct"], expected=rows[clip]["expected"])
             for clip, row in predictions.items() if row.get("kpr_only")}
    body = json.dumps(dict(all=summary, kpr_only_cases=cases), indent=2)
    (args.output_dir / "summary.json").write_text(body + "\n")
    print(body)


if __name__ == "__main__":
    main()
