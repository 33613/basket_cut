"""Build a match gallery from existing MOTIP person tracks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contracts.paths import runtime_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--tracks-root", required=True, type=Path)
    parser.add_argument("--clips", required=True, type=Path, help="JSON object mapping clip IDs to original video paths")
    parser.add_argument("--output-dir", type=Path, help="Create a new directory for the gallery report")
    parser.add_argument("--config", type=Path, help="Override configs/shot_reid.yaml")
    parser.add_argument("--model-dir", type=Path, default=runtime_root() / "models/reid")
    parser.add_argument("--backend", choices=("siglip", "osnet_ain"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--team-colors", nargs=2, metavar=("COLOR_A", "COLOR_B"))
    parser.add_argument("--verified-identities", type=Path)
    parser.add_argument("--scorer-track-ids", type=Path)
    parser.add_argument("--check-input", action="store_true", help="Validate tracks and video alignment without loading models")
    return parser


def read_mapping(path: Path, *, optional: bool = False) -> dict:
    if optional and not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def read_clip_videos(path: Path) -> dict[str, Path]:
    result = {}
    for clip_id, video in read_mapping(path).items():
        if not clip_id.strip() or clip_id in {".", ".."} or any(c in clip_id for c in "/\\:"):
            raise ValueError(f"Invalid clip ID {clip_id!r} in {path}")
        if not isinstance(video, str) or not video.strip():
            raise ValueError(f"Missing video path for {clip_id} in {path}")
        video_path = (path.parent / Path(video).expanduser()).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video for {clip_id}: {video_path}")
        result[clip_id] = video_path
    if not result:
        raise ValueError(f"No clips listed in {path}")
    return result


def configure_local_models(cfg, model_dir: Path, backend: str | None) -> None:
    model_dir = model_dir.expanduser().resolve()
    cfg.paths.checkpoints_dir = str(model_dir)
    parseq_repo = Path(cfg.step3_jnr.parseq_repo).expanduser().resolve() if cfg.step3_jnr.parseq_repo else model_dir / "parseq"
    cfg.step3_jnr.parseq_repo = str(parseq_repo)
    required = [model_dir / "legibility_mbv3.pt", model_dir / "parseq_ebard_jnr.pt", parseq_repo / "hubconf.py"]
    if cfg.step1_clean.use_pose_keypoints:
        pose_path = model_dir / cfg.step1_clean.pose_model
        required.append(pose_path)
        cfg.step1_clean.pose_model = str(pose_path)
    if backend is not None:
        cfg.step4_reid.backend = backend
    if cfg.step4_reid.backend == "osnet_ain":
        required.append(model_dir / cfg.step4_reid.osnet_weights)
    for stage in (cfg.step2_team, cfg.step4_reid):
        if stage.backend == "siglip":
            snapshot = Path(stage.siglip_model)
            if not snapshot.is_dir():
                snapshot = model_dir / snapshot.name
            snapshot = snapshot.resolve()
            stage.siglip_model = str(snapshot)
            required.extend([snapshot / "config.json", snapshot / "preprocessor_config.json"])
            model_files = [*snapshot.glob("*.safetensors"), *snapshot.glob("pytorch_model*.bin")]
            if not model_files:
                raise FileNotFoundError(f"No local SigLIP weights in {snapshot}")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing local model files:\n" + "\n".join(missing))


def run(args: argparse.Namespace) -> dict:
    from reid_light.config import load_config
    from reid_light.pipeline import LightHighlightIdentityPipeline
    from reid_light.step0_detector_tracker import load_motip_match_exports

    if not args.check_input:
        if args.output_dir is None:
            raise ValueError("--output-dir is required for inference")
        if args.output_dir.exists():
            raise FileExistsError(f"Choose a new output directory: {args.output_dir}")
        import torch
        device = torch.device(args.device)
        if device.type == "cuda" and (
            not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count())
        ):
            raise ValueError(f"CUDA device {args.device} is unavailable")
        cfg = load_config(args.config)
        configure_local_models(cfg, args.model_dir, args.backend)

    clip_videos = read_clip_videos(args.clips)
    scorer_ids = read_mapping(
        args.scorer_track_ids or args.tracks_root / "scorer_track_ids.json",
        optional=args.scorer_track_ids is None,
    )
    verified = read_mapping(
        args.verified_identities or args.tracks_root / "verified_identities.json",
        optional=args.verified_identities is None,
    )
    verified = {uid: identity for uid, identity in verified.items() if uid.rpartition(":")[0] in clip_videos}
    scorer_ids = {clip: track_id for clip, track_id in scorer_ids.items() if clip in clip_videos}
    if any(type(track_id) is not int or track_id < 0 for track_id in scorer_ids.values()):
        raise ValueError("Scorer track IDs must be non-negative integers")
    if any(not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, str) for v in pair)
           for pair in verified.values()):
        raise ValueError("Each verified identity must be [team color, jersey number] with string values")

    tracks = load_motip_match_exports(
        args.tracks_root, clip_videos, match_id=args.match_id, scorer_track_ids=scorer_ids,
    )
    track_uids = {t.track_uid for group in tracks.values() for t in group}
    missing_verified = sorted(verified.keys() - track_uids)
    if missing_verified:
        raise ValueError(f"Verified identities refer to missing tracks: {', '.join(missing_verified)}")
    crop_count = sum(o.crop_rgb is not None for group in tracks.values() for t in group for o in t.observations)
    if not crop_count:
        raise ValueError("No valid player crops in the selected videos")
    if args.check_input:
        return {
            "status": "input_checked",
            "clips": {clip: len(group) for clip, group in tracks.items()},
            "tracks": len(track_uids),
            "crops": crop_count,
        }

    pipe = LightHighlightIdentityPipeline(cfg, device=args.device)
    gallery = pipe.process_match_tracklets(
        args.match_id, tracks, allowed_match_colors=args.team_colors, verified_identities=verified,
    )
    args.output_dir.mkdir(parents=True)
    destination = args.output_dir / "gallery_report.json"
    report = pipe.export_gallery_report(gallery, destination, scorer_clip_ids=clip_videos)
    (args.output_dir / "run_config.json").write_text(
        json.dumps({
            "match_id": args.match_id, "device": args.device, "appearance_backend": cfg.step4_reid.backend,
            "tracks_root": str(args.tracks_root.resolve()),
            "clips": {clip: str(path) for clip, path in clip_videos.items()},
            "model_dir": cfg.paths.checkpoints_dir,
        }, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return {"report": str(destination), **report["stats"]}


def main() -> None:
    parser = build_parser()
    try:
        result = run(parser.parse_args())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
