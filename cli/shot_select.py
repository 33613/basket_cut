"""Run the visual Shot selector on local Link Player evidence without evaluation labels."""

import argparse
import json
from pathlib import Path

from contracts.schema import read_jsonl
from contracts.tracks import load_tracks
from pipeline.media import atomic_json, sha256_file
from pipeline.player_link.events import LinkOptions
from reid_light.shot_nomination import nominate


def select_run(run_dir, *, include_audit=False):
    protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    options = LinkOptions(**protocol["options"]).validate()
    result = {}
    for event in protocol["events"]:
        clip = event["event_id"]
        if not clip or Path(clip).name != clip or clip in {".", ".."} or clip in result:
            raise ValueError("Invalid or duplicate event ID")
        source = protocol["sources"][event["video_id"]]
        folder = run_dir / "events" / clip
        metadata = json.loads((folder / "video_meta.json").read_text(encoding="utf-8"))
        tracks_path = folder / "tracks.jsonl"
        tracks = [row for observations in load_tracks(tracks_path, metadata).values() for row in observations]
        actions = list(read_jsonl(folder / "actions.jsonl"))
        ball_dir = folder / "ball"
        ball = list(read_jsonl(ball_dir / "ball.jsonl"))
        threshold = json.loads((ball_dir / "summary.json").read_text(encoding="utf-8"))["options"]["ball_threshold"]
        audit = {} if include_audit else None
        link, rim = nominate(event, source, tracks, actions, ball, threshold, options, audit=audit)
        result[clip] = {
            "link": link, "inferred_rim_time_s": rim, "source_video_sha256": source["sha256"],
            "window_start_frame": event["window_start_frame"],
            "window_end_frame_exclusive": event["window_end_frame_exclusive"],
            "original_link_sha256": sha256_file(folder / "link.json"),
            "tracks_sha256": sha256_file(tracks_path),
        }
        if audit is not None:
            result[clip]["audit"] = audit
    if not result:
        raise ValueError("Run contains no events")
    return {"schema_version": 1, "selection_policy": "reanchored-visual-contact-or-free-throw", "events": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON path outside the source run")
    parser.add_argument("--include-audit", action="store_true")
    args = parser.parse_args()
    source, output = args.link_run.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        parser.error("Output must be a new file outside the source run")
    atomic_json(output, select_run(source, include_audit=args.include_audit))


if __name__ == "__main__":
    main()
