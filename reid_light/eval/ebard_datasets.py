"""Verified dataset loaders for E-BARD (TeamAttribution, ObjCls, JNR) and BARD game clips."""

from __future__ import annotations

import ast
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reid_light.schemas import FrameObservation, Tracklet, normalize_jersey_label


@dataclass
class TeamSample:
    image_path: Path
    color_label: str
    match_id: str
    frame_idx: int
    obj_id: str
    match_colors: tuple[str, ...]


def load_ebard_team_split(
    team_root: str | Path,
    split: str = "test",
) -> list[TeamSample]:
    """Load E-BARD-TeamAttribution split ('train' | 'valid' | 'test')."""
    root = Path(team_root)
    split_map = {"val": "valid", "valid": "valid", "train": "train", "test": "test"}
    csv_name = f"{split_map.get(split, split)}_labels.csv"
    csv_path = root / csv_name
    if not csv_path.is_file():
        raise FileNotFoundError(f"TeamAttribution CSV not found: {csv_path}")

    color_cache: dict[str, tuple[str, ...]] = {}
    colors_dir = root / "colors"

    samples: list[TeamSample] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rel = row["image_path"].strip().lstrip("./")
            img_path = root / rel
            label = row["label"].strip().lower()
            stem = img_path.stem  # e.g. nop-vs-uta-0022400872_003583_6
            parts = stem.split("_")
            match_id = parts[0]
            frame_idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            obj_id = parts[2] if len(parts) > 2 else "0"

            if match_id not in color_cache:
                cfile = colors_dir / f"{match_id}_color.json"
                if cfile.is_file():
                    cdata = json.loads(cfile.read_text(encoding="utf-8"))
                    color_cache[match_id] = tuple(sorted({v.strip().lower() for v in cdata.values()}))
                else:
                    color_cache[match_id] = ()

            samples.append(
                TeamSample(
                    image_path=img_path,
                    color_label=label,
                    match_id=match_id,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    match_colors=color_cache[match_id],
                )
            )
    return samples


@dataclass
class ObjClsSample:
    image_path: Path
    label: str  # "player" | "referee" | "basketball" | "hoop"
    match_id: str


def load_ebard_obj_cls_split(
    obj_cls_root: str | Path,
    split: str = "test",
) -> list[ObjClsSample]:
    """Load E-BARD-ObjectClassification split ('train' | 'valid' | 'test')."""
    root = Path(obj_cls_root)
    split_map = {"val": "valid", "valid": "valid", "train": "train", "test": "test"}
    json_path = root / f"{split_map.get(split, split)}_classification_dataset.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"ObjectClassification JSON not found: {json_path}")

    raw_list = json.loads(json_path.read_text(encoding="utf-8"))
    samples: list[ObjClsSample] = []
    for item in raw_list:
        raw_img = item["image"]
        # Strip "../obj_classification/data/" prefix used in original cluster paths
        marker = "obj_classification/data/"
        rel = raw_img.split(marker, 1)[-1] if marker in raw_img else raw_img.lstrip("./")
        img_path = root / rel
        ans = [c["value"] for c in item["conversations"] if c["from"] == "gpt"][0].strip().lower()
        match_id = img_path.stem.split("_")[0]
        samples.append(ObjClsSample(image_path=img_path, label=ans, match_id=match_id))
    return samples


def load_jnr_splits_manifest(manifest_path: str | Path | None = None) -> dict[str, Any]:
    if manifest_path is None:
        manifest_path = Path(__file__).resolve().parents[2] / "configs" / "ebard_jnr_splits.json"
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def load_ebard_jnr_tracklets(
    jnr_root: str | Path,
    *,
    subset: str = "cropped",  # "cropped" (983 torso sequences) or "full" (3,633 player sequences)
    split: str = "test",  # "train" | "val" | "test"
    manifest_path: str | Path | None = None,
) -> list[tuple[Tracklet, str]]:
    """Load 16-frame E-BARD JNR tracklets and their ground-truth label ('00'..'99' or 'nan')."""
    root = Path(jnr_root)
    subdir = root / ("annotated_crop" if subset == "cropped" else "annotated")
    if not subdir.is_dir():
        raise FileNotFoundError(f"JNR directory not found: {subdir}")

    manifest = load_jnr_splits_manifest(manifest_path)
    split_key = "val" if split == "valid" else split
    split_dict: dict[str, str] = manifest["splits"][subset][split_key]

    items: list[tuple[Tracklet, str]] = []
    for track_name, gt_raw in split_dict.items():
        tdir = subdir / track_name
        if not tdir.is_dir():
            continue
        frame_files = sorted(tdir.glob("*.png"))
        if not frame_files:
            continue

        # Parse "<match_id>_<clip_idx>-track_<tid>"
        # e.g. "hou-vs-okc-0022400879_1-track_33925"
        left_part, _, tid_part = track_name.partition("-track_")
        match_id = left_part.rsplit("_", 1)[0] if "_" in left_part else left_part
        clip_id = left_part
        raw_tid = int(tid_part) if tid_part.isdigit() else 0

        obs_list: list[FrameObservation] = []
        for idx, fp in enumerate(frame_files[:16]):
            stem_digits = "".join(ch for ch in fp.stem if ch.isdigit())
            fidx = int(stem_digits) if stem_digits else idx
            obs_list.append(
                FrameObservation(
                    frame_idx=fidx,
                    timestamp_s=fidx / 30.0,
                    bbox_xyxy=(0.0, 0.0, 64.0, 128.0),
                    image_path=str(fp),
                )
            )

        norm_gt = normalize_jersey_label(gt_raw)
        gt_str = norm_gt if norm_gt is not None else "nan"
        tracklet = Tracklet(
            track_uid=track_name,
            match_id=match_id,
            clip_id=clip_id,
            raw_track_id=raw_tid,
            observations=obs_list,
            metadata={"gt_jersey": gt_str, "subset": subset},
        )
        items.append((tracklet, gt_str))
    if not items:
        raise ValueError(f"No PNG tracklets found for {subset}/{split_key} in {subdir}")
    return items


@dataclass
class BARDScoringClip:
    match_id: str
    clip_id: str
    video_path: Path
    scorer_number: str
    scorer_color: str
    action_type: str
    all_actions: list[dict[str, Any]]


def load_bard_scoring_clips(
    bard_root: str | Path,
    *,
    match_id: str | None = None,
    require_video_exists: bool = True,
) -> list[BARDScoringClip]:
    """Parse ``BARD/dataset_paths.csv`` and extract clips containing a made basket (result=True)."""
    root = Path(bard_root)
    csv_path = root / "dataset_paths.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"BARD dataset_paths.csv not found: {csv_path}")

    clips: list[BARDScoringClip] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            rel_video = row["urls"].strip()
            vid_match = rel_video.split("/")[0]
            if match_id is not None and vid_match != match_id:
                continue
            vpath = root / rel_video
            if require_video_exists and not vpath.is_file():
                continue

            try:
                actions = ast.literal_eval(row["actions"])
            except Exception:
                continue

            made_shots = [
                a for a in actions
                if isinstance(a, dict)
                and a.get("result") is True
                and "shot" in str(a.get("action", "")).lower()
            ]
            if not made_shots:
                continue
            shot = made_shots[-1]
            norm_num = normalize_jersey_label(shot.get("player"))
            if norm_num is None:
                continue
            clips.append(
                BARDScoringClip(
                    match_id=vid_match,
                    clip_id=f"{vid_match}_{vpath.stem}",
                    video_path=vpath,
                    scorer_number=norm_num,
                    scorer_color=str(shot.get("color", "unknown")).strip().lower(),
                    action_type=str(shot.get("action", "Shot")),
                    all_actions=actions,
                )
            )
    return clips
