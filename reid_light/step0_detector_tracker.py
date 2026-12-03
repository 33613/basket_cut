"""Step 0: Lightweight basketball entity detection, short-window tracking, and scorer selection.

Uses E-BARD's fine-tuned YOLOv8n (3.2M params, 4 classes: basketball, hoop, player, referee)
with built-in ByteTrack/BoT-SORT for raw videos (e.g. BARD clips), and also supports importing
existing MOTIP ``tracks.jsonl`` files from the main ``basket_cut`` repository.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from reid_light.config import Step0DetectionConfig, WindowConfig
from reid_light.schemas import FrameObservation, Tracklet
from reid_light.role_context import annotate_role_context
from reid_light.scoreboard import ScoreboardReader


def _normalize_class_name(raw_name: str) -> str:
    name = raw_name.strip().lower()
    if "ref" in name:
        return "referee"
    if "hoop" in name or "rim" in name or "basket" == name:
        return "hoop"
    if "ball" in name:
        return "basketball"
    if "player" in name or "person" in name:
        return "player"
    return "other"


class EBARDDetectorTracker:
    """Lightweight 4-class detector + tracker for [t - pre_s, t + post_s] scoring windows."""

    def __init__(self, cfg: Step0DetectionConfig | None = None, device: str | None = None) -> None:
        self.cfg = cfg or Step0DetectionConfig()
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
        import torch

        ckpt_path = hf_hub_download(
            repo_id=self.cfg.hf_repo_id,
            filename=self.cfg.hf_filename,
        )
        self._model = YOLO(ckpt_path)
        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        return self._model

    def track_video_window(
        self,
        video_path: str | Path,
        *,
        match_id: str,
        clip_id: str,
        event_time_s: float | None = None,
        window_cfg: WindowConfig | None = None,
        frame_stride: int = 1,
        keep_rgb_crops: bool = True,
    ) -> tuple[list[Tracklet], dict]:
        """Run 4-class detection + tracking on a video clip or [t-pre, t+post] window.

        Returns ``(tracklets, scene_info)`` where ``scene_info`` records detected ball/hoop
        trajectories and marks ``is_target_scorer=True`` on the most likely scorer tracklet.
        """
        model = self._ensure_model()
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        image_size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        scoreboard = ScoreboardReader(self.cfg.scoreboard_regions_by_match.get(match_id), fps)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = total_frames / max(fps, 1e-6)

        win = window_cfg or WindowConfig()
        has_event_time = event_time_s is not None
        has_explicit_window = has_event_time or window_cfg is not None
        if event_time_s is None:
            # BARD clips only contain actions in sequence, without a shot timestamp.
            event_time_s = duration_s * 0.65
        start_s = max(0.0, event_time_s - win.pre_event_s) if has_explicit_window else 0.0
        end_s = event_time_s + win.post_event_s if has_explicit_window else None

        start_frame = max(0, int(math.floor(start_s * fps)))
        end_frame = int(math.ceil(end_s * fps)) if end_s is not None else None
        if total_frames > 0:
            end_frame = total_frames - 1 if end_frame is None else min(total_frames - 1, end_frame)
        event_frame = int(round(event_time_s * fps))

        # Keep the detector loaded, but never carry player identities across clips.
        for tracker in getattr(getattr(model, "predictor", None), "trackers", ()):
            tracker.reset()

        raw_obs: dict[int, list[FrameObservation]] = defaultdict(list)
        raw_roles: dict[int, list[str]] = defaultdict(list)
        ball_boxes: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
        hoop_boxes: dict[int, list[tuple[float, float, float, float, float]]] = defaultdict(list)
        shot_cut_frames: list[int] = []
        previous_preview = None

        # Capture raw small-object detections before ByteTrack discards unconfirmed tracks.
        # The model is owned by this detector and processes one video at a time.
        def capture_ball_and_hoop(predictor):
            result = predictor.results[0]
            if result.boxes is None:
                return
            for x1, y1, x2, y2, conf, cls_id in result.boxes.data.cpu().tolist():
                role = _normalize_class_name(result.names[int(cls_id)])
                if role in {"basketball", "hoop"}:
                    boxes_by_frame = ball_boxes if role == "basketball" else hoop_boxes
                    boxes_by_frame[frame_idx].append((x1, y1, x2, y2, conf))

        callbacks = model.callbacks["on_predict_postprocess_end"]
        callbacks.insert(0, capture_ball_and_hoop)
        try:
            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame
            while end_frame is None or frame_idx <= end_frame:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                scoreboard.observe(frame_idx, frame_bgr)
                # Check adjacent decoded frames, including frames skipped by the detector.
                preview = cv2.cvtColor(
                    cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                if previous_preview is not None:
                    difference = cv2.absdiff(preview, previous_preview)
                    if difference.mean() >= 38 and np.mean(difference >= 30) >= 0.55:
                        shot_cut_frames.append(frame_idx)
                previous_preview = preview
                if (frame_idx - start_frame) % max(1, frame_stride) != 0:
                    frame_idx += 1
                    continue

                results = model.track(
                    frame_bgr,
                    imgsz=self.cfg.imgsz,
                    conf=self.cfg.conf_threshold,
                    iou=self.cfg.iou_threshold,
                    tracker=self.cfg.tracker_type,
                    persist=True,
                    verbose=False,
                    device=self.device,
                )
                res = results[0]
                names = res.names
                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    conf_arr = boxes.conf.cpu().numpy()
                    id_arr = (
                        boxes.id.cpu().numpy().astype(int)
                        if boxes.id is not None
                        else np.arange(len(xyxy_arr)) * -1 - 1
                    )
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if keep_rgb_crops else None
                    h, w = frame_bgr.shape[:2]

                    for box, cls_id, conf, tid in zip(xyxy_arr, cls_arr, conf_arr, id_arr):
                        role = _normalize_class_name(names.get(int(cls_id), str(cls_id)))
                        x1, y1, x2, y2 = map(float, box)
                        if tid < 0 or role not in {"player", "referee"}:
                            continue

                        crop_rgb = None
                        if frame_rgb is not None:
                            ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
                            ix2, iy2 = min(w, int(math.ceil(x2))), min(h, int(math.ceil(y2)))
                            if ix2 > ix1 + 4 and iy2 > iy1 + 8:
                                crop_rgb = frame_rgb[iy1:iy2, ix1:ix2].copy()

                        obs = FrameObservation(
                            frame_idx=frame_idx,
                            timestamp_s=frame_idx / max(fps, 1e-6),
                            bbox_xyxy=(x1, y1, x2, y2),
                            det_score=float(conf),
                            role=role,
                            crop_rgb=crop_rgb,
                        )
                        raw_obs[int(tid)].append(obs)
                        raw_roles[int(tid)].append(role)
                frame_idx += 1
        finally:
            callbacks.remove(capture_ball_and_hoop)
            cap.release()

        tracklets: list[Tracklet] = []
        shot_cuts = tuple(shot_cut_frames)
        for tid, obs_list in sorted(raw_obs.items()):
            if len(obs_list) < 3:
                continue
            majority_role = Counter(raw_roles[tid]).most_common(1)[0][0]
            for obs in obs_list:
                obs.role = majority_role
            t = Tracklet(
                track_uid=f"{clip_id}:T{tid:04d}",
                match_id=match_id,
                clip_id=clip_id,
                raw_track_id=tid,
                observations=sorted(obs_list, key=lambda o: o.frame_idx),
                event_frame_idx=event_frame,
                source_start_s=obs_list[0].timestamp_s,
                source_end_s=obs_list[-1].timestamp_s,
                metadata={
                    "majority_role": majority_role, "fps": fps, "frame_height": int(image_size[1]),
                    "shot_cut_frames": shot_cuts,
                },
            )
            tracklets.append(t)

        role_weights = Path(__file__).resolve().parents[1] / "configs" / "role_context.npz"
        if tracklets and role_weights.is_file():
            with np.load(role_weights, allow_pickle=False) as weights:
                annotate_role_context(tracklets, image_size, dict(weights))

        score_change = scoreboard.last_change()
        evidence = _scorer_evidence(
            tracklets,
            ball_boxes=ball_boxes,
            hoop_boxes=hoop_boxes,
            default_event_frame=event_frame if has_event_time else None,
            overlay_band=scoreboard.overlay_band(image_size[1]),
            score_change_frame=score_change["frame"] if score_change and not has_event_time else None,
            fps=fps,
        )
        scorer_uid = evidence["scorer_track_uid"]
        for t in tracklets:
            if score_change and not has_event_time:
                t.metadata["score_change_frame"] = score_change["frame"]
            t.is_target_scorer = t.track_uid == scorer_uid
            if t.is_target_scorer:
                t.event_frame_idx = evidence["release_frame"]
                t.metadata["release_frame"] = evidence["release_frame"]

        return tracklets, {
            "fps": fps,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "event_frame": event_frame,
            **evidence,
            "scoreboard_change": score_change,
            "shot_cut_frames": shot_cuts,
            "role_review_track_uids": [t.track_uid for t in tracklets if t.metadata.get("review_referee")],
            "ball_frames": len(ball_boxes),
            "hoop_frames": len(hoop_boxes),
        }


def _box_center(box: tuple[float, ...]) -> tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def identify_scorer_tracklet(
    tracklets: Iterable[Tracklet],
    *,
    ball_boxes: dict[int, list[tuple[float, float, float, float, float]]] | None = None,
    hoop_boxes: dict[int, list[tuple[float, float, float, float, float]]] | None = None,
    default_event_frame: int | None = None,
    fps: float = 30.0,
) -> str | None:
    """Return the release candidate, or None when the video provides insufficient evidence."""
    return _scorer_evidence(tracklets, ball_boxes=ball_boxes, hoop_boxes=hoop_boxes,
                            default_event_frame=default_event_frame, fps=fps)["scorer_track_uid"]


def _scorer_evidence(tracklets, *, ball_boxes, hoop_boxes, default_event_frame, fps, score_change_frame=None, overlay_band=None):
    result = {"scorer_track_uid": None, "release_frame": None, "arrival_frame": None,
              "scorer_reason": "no_ball_near_rim"}
    arrivals = []
    balls = ball_boxes or {}
    hoops = hoop_boxes or {}
    if overlay_band is not None:
        low, high = overlay_band
        balls = {f: [b for b in boxes if not low <= _box_center(b)[1] <= high] for f, boxes in balls.items()}
        hoops = {f: [b for b in boxes if not low <= _box_center(b)[1] <= high] for f, boxes in hoops.items()}
    # Require a contemporaneous hoop; a camera pan invalidates older screen coordinates.
    centers = {frame: _box_center(max(detections, key=lambda box: box[4]))
               for frame, detections in balls.items() if detections}
    for frame, (bx, by) in centers.items():
        for hf in range(frame - round(0.1 * fps), frame + round(0.1 * fps) + 1):
            for hoop in hoops.get(hf, ()):
                hx, hy = _box_center(hoop)
                width = max(1.0, hoop[2] - hoop[0])
                distance = math.hypot(bx - hx, by - hy) / width
                if distance <= 0.85:
                    arrivals.append((frame, distance, hx, hy, width))
    if not arrivals:
        return result
    if score_change_frame is not None:
        # A broadcast score changes after the basket. An earlier miss in the same clip
        # must not supply the winner when the final basket has no usable ball detection.
        arrivals = [a for a in arrivals if score_change_frame - round(3 * fps) <= a[0]
                    <= score_change_frame + round(.25 * fps)]
        if not arrivals:
            result["scorer_reason"] = "rim_evidence_outside_score_change_window"
            return result
    # BARD assigns the last made shot. Group adjacent near-rim observations into episodes.
    episodes = []
    for item in sorted(arrivals):
        if not episodes or item[0] - episodes[-1][-1][0] > max(1, round(0.4 * fps)):
            episodes.append([])
        episodes[-1].append(item)
    if default_event_frame is None:
        episode = episodes[-1]
    else:
        episode = min(episodes, key=lambda group: min(abs(a[0]-default_event_frame) for a in group))
    arrival, _, hx, hy, rim_width = min(episode, key=lambda item: item[1])
    result["arrival_frame"] = arrival
    # Require contact before the ball approaches the rim and subsequent travel towards it.
    first = arrival - round(2.2 * fps)
    last = arrival - max(1, round(0.12 * fps))
    flight = {f: center for f, center in centers.items() if first <= f <= arrival}
    scores = []
    for t in tracklets:
        contacts = []
        for obs in t.observations:
            f = obs.frame_idx
            if obs.role != "player" or not first <= f <= last or f not in flight:
                continue
            bx, by = flight[f]
            x1, y1, x2, y2 = obs.bbox_xyxy
            h = max(1.0, y2 - y1)
            hand_dist = math.hypot(bx - (x1 + x2) / 2, by - (y1 + 0.24 * h)) / h
            if hand_dist > 0.58:
                continue
            rim_dist = math.hypot(bx - hx, by - hy)
            future = [math.hypot(x - hx, y - hy) for ff, (x, y) in flight.items()
                      if f < ff <= min(arrival, f + round(0.55 * fps))]
            if not future or rim_dist - min(future) < max(0.12 * h, 0.35 * rim_width):
                continue
            contacts.append((f, 1.0 - hand_dist / 0.58))
        if contacts:
            # Require repeat contact in a short stretch; do not reward long spectator tracks.
            for f, strength in contacts:
                nearby = [v for ff, v in contacts if 0 < f - ff <= max(2, round(0.3 * fps))]
                if nearby:
                    score = 0.5 * (strength + max(nearby)) + 0.20 * (f - first) / max(1, arrival - first)
                    scores.append((score, f, t.track_uid))
    best_by_player = {}
    for score, f, uid in scores:
        best_by_player[uid] = max(best_by_player.get(uid, (-1, -1)), (score, f))
    ranked = sorted(best_by_player, key=best_by_player.get, reverse=True)
    if not ranked:
        result["scorer_reason"] = "no_release_contact"
        return result
    score, f = best_by_player[ranked[0]]
    if len(ranked) > 1 and score - best_by_player[ranked[1]][0] < 0.08:
        result["scorer_reason"] = "ambiguous_release"
        return result
    result.update(scorer_track_uid=ranked[0], release_frame=f, scorer_reason="ball_contact_before_arrival")
    return result


def load_motip_tracks_jsonl(
    tracks_jsonl: str | Path,
    *,
    match_id: str,
    clip_id: str,
    video_path: str | Path | None = None,
    event_frame_idx: int | None = None,
    video_meta_path: str | Path | None = None,
    scorer_track_id: int | None = None,
    crop_track_ids: frozenset[int] | None = None,
) -> list[Tracklet]:
    """Import ``tracks.jsonl`` produced by the main ``basket_cut`` MOTIP pipeline."""
    tracks_path = Path(tracks_jsonl)
    meta_path = Path(video_meta_path) if video_meta_path is not None else tracks_path.with_name("video_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if video_meta_path is not None or meta_path.is_file() else {}
    by_tid: dict[int, list[FrameObservation]] = defaultdict(list)
    by_frame: dict[int, list[FrameObservation]] = defaultdict(list)
    seen = set()
    video_ids = set()

    with tracks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = int(row["track_id"])
            fidx = int(row["frame_idx"])
            box = tuple(map(float, row["bbox_xyxy"]))
            if len(box) != 4 or not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"{tracks_path}: invalid bounding box at track {tid}, frame {fidx}")
            if tid < 0 or fidx < 0 or (tid, fidx) in seen:
                raise ValueError(f"{tracks_path}: invalid or duplicate track {tid}, frame {fidx}")
            seen.add((tid, fidx))
            if "video_id" in row:
                video_ids.add(row["video_id"])
            if "processed_frames" in meta and fidx >= int(meta["processed_frames"]):
                raise ValueError(f"{tracks_path}: frame {fidx} outside the MOTIP processed range")
            timestamp = float(row["timestamp_s"]) if "timestamp_s" in row else None
            confidence = float(row.get("det_score", 1.0))
            if (timestamp is not None and (not math.isfinite(timestamp) or timestamp < 0)
                    or not 0.0 <= confidence <= 1.0):
                raise ValueError(f"{tracks_path}: invalid timestamp or confidence at track {tid}, frame {fidx}")
            obs = FrameObservation(
                frame_idx=fidx,
                timestamp_s=timestamp if timestamp is not None else float("nan"),
                bbox_xyxy=(box[0], box[1], box[2], box[3]),
                det_score=confidence,
                role=str(row.get("role", "player")),
            )
            by_tid[tid].append(obs)
            if crop_track_ids is None or tid in crop_track_ids:
                by_frame[fidx].append(obs)

    if len(video_ids) > 1 or (meta.get("video_id") and video_ids and video_ids != {meta["video_id"]}):
        raise ValueError(f"{tracks_path}: track video IDs do not match the video metadata")
    if scorer_track_id is not None and scorer_track_id not in by_tid:
        raise ValueError(f"{tracks_path}: shooter track {scorer_track_id} is missing")
    fps = float(meta["fps"]) if "fps" in meta else None
    width = int(meta["width"]) if "width" in meta else None
    height = int(meta["height"]) if "height" in meta else None
    cut_frames = []
    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video for MOTIP crops: {video_path}")
            decoded_fps = cap.get(cv2.CAP_PROP_FPS)
            width = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if ((fps is not None and abs(fps - decoded_fps) > max(.05, .001 * fps))
                    or width != int(meta.get("width", width)) or height != int(meta.get("height", height))):
                raise ValueError(f"{video_path}: video dimensions or frame rate differ from MOTIP metadata")
            fps = decoded_fps
            previous_preview = None
            max_f = max(by_frame, default=-1)
            for fidx in range(max_f + 1):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"{video_path}: ends before MOTIP frame {max_f}")
                preview = cv2.cvtColor(
                    cv2.resize(bgr, (96, 54), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2GRAY,
                )
                if previous_preview is not None:
                    diff = cv2.absdiff(preview, previous_preview)
                    if diff.mean() >= 38 and np.mean(diff >= 30) >= .55:
                        cut_frames.append(fidx)
                previous_preview = preview
                if fidx not in by_frame:
                    continue
                for obs in by_frame[fidx]:
                    x1, y1, x2, y2 = obs.bbox_xyxy
                    ix1, iy1 = max(0, math.floor(x1)), max(0, math.floor(y1))
                    ix2, iy2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
                    if ix2 > ix1 and iy2 > iy1:
                        obs.crop_rgb = cv2.cvtColor(bgr[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"{tracks_path}: invalid FPS")
    for observations in by_tid.values():
        for obs in observations:
            if math.isnan(obs.timestamp_s):
                obs.timestamp_s = obs.frame_idx / fps if fps else 0.0
            elif (not math.isfinite(obs.timestamp_s) or obs.timestamp_s < 0
                  or (fps is not None and abs(obs.timestamp_s - obs.frame_idx / fps) > 1 / fps)):
                raise ValueError(f"{tracks_path}: timestamp does not match frame {obs.frame_idx}")
    track_metadata = {
        key: value for key, value in (("fps", fps), ("frame_width", width), ("frame_height", height))
        if value is not None
    }
    if video_path is not None:
        track_metadata["shot_cut_frames"] = tuple(cut_frames)

    return [
        Tracklet(
            track_uid=f"{clip_id}:T{tid:04d}",
            match_id=match_id,
            clip_id=clip_id,
            raw_track_id=tid,
            observations=sorted(obs_list, key=lambda o: o.frame_idx),
            event_frame_idx=event_frame_idx,
            is_target_scorer=tid == scorer_track_id,
            metadata=dict(track_metadata),
        )
        for tid, obs_list in sorted(by_tid.items())
    ]


def load_motip_match_exports(
    root: str | Path,
    video_by_clip: dict[str, str | Path],
    *,
    match_id: str,
    scorer_track_ids: dict[str, int] | None = None,
) -> dict[str, list[Tracklet]]:
    """Read existing clip exports from a basket_cut results folder."""
    root = Path(root)
    track_files = {}
    for clip_id in video_by_clip:
        candidates = (
            root / clip_id / "tracking" / "tracks.jsonl",
            root / clip_id / "tracks.jsonl",
        )
        present = [path for path in candidates if path.is_file()]
        if len(present) > 1:
            raise ValueError(f"Multiple MOTIP exports for {clip_id}: {present}")
        if present:
            track_files[clip_id] = present[0]
    missing = sorted(video_by_clip.keys() - track_files.keys())
    if missing:
        raise FileNotFoundError(f"No MOTIP tracks under {root} for: {', '.join(missing)}")
    return {
        clip_id: load_motip_tracks_jsonl(
            track_files[clip_id], match_id=match_id, clip_id=clip_id, video_path=video,
            scorer_track_id=(scorer_track_ids or {}).get(clip_id),
        )
        for clip_id, video in video_by_clip.items()
    }
