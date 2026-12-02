"""Step 1: Occlusion filtering, keypoint-guided torso cropping, and ID-switch splitting.

Enforces the foundational tracklet axioms safely:
1. Co-occurring boxes in the same frame are distinct people (cannot-link) AND heavily
   overlapping boxes corrupt appearance/OCR -> mark and filter occluded frames.
2. A single tracker ID can still suffer an ID switch across an occlusion/missing gap ->
   compare pre-gap vs post-gap torso color & optional embeddings, split inconsistent
   tracklets, and retain the sub-tracklet covering the target event frame.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from reid_light.config import Step1CleanConfig
from reid_light.schemas import FrameObservation, Tracklet


# COCO keypoint indices used by YOLOv8n-pose: 5=L_shoulder, 6=R_shoulder, 11=L_hip, 12=R_hip
SHOULDER_IDXS = (5, 6)
HIP_IDXS = (11, 12)


def box_overlap_fraction(
    target_box: tuple[float, float, float, float],
    other_box: tuple[float, float, float, float],
) -> float:
    """Fraction of ``target_box`` area covered by ``other_box``."""
    tx1, ty1, tx2, ty2 = target_box
    ox1, oy1, ox2, oy2 = other_box
    area = max(1e-6, (tx2 - tx1) * (ty2 - ty1))
    ix1, iy1 = max(tx1, ox1), max(ty1, oy1)
    ix2, iy2 = min(tx2, ox2), min(ty2, oy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float(((ix2 - ix1) * (iy2 - iy1)) / area)


def compute_sharpness_laplacian(rgb: np.ndarray) -> float:
    """Scale-normalized Laplacian variance sharpness metric."""
    if rgb is None or rgb.size == 0:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return 0.0
    scale = min(1.0, 128.0 / max(w, 1), 192.0 / max(h, 1))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (max(4, round(w * scale)), max(4, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def geometric_torso_crop(
    crop_rgb: np.ndarray,
    *,
    shrink_x: float = 0.16,
    top_y: float = 0.14,
    bottom_y: float = 0.54,
) -> np.ndarray:
    """Fallback torso crop when pose keypoints are unavailable or occluded."""
    h, w = crop_rgb.shape[:2]
    x1 = min(w - 2, max(0, int(round(w * shrink_x))))
    x2 = max(x1 + 2, min(w, int(round(w * (1.0 - shrink_x)))))
    y1 = min(h - 2, max(0, int(round(h * top_y))))
    y2 = max(y1 + 2, min(h, int(round(h * bottom_y))))
    return crop_rgb[y1:y2, x1:x2].copy()


def keypoint_torso_crop(
    crop_rgb: np.ndarray,
    keypoints_local_xyc: np.ndarray | None,
    *,
    conf_threshold: float = 0.35,
    fallback_shrink_x: float = 0.16,
    fallback_top_y: float = 0.14,
    fallback_bottom_y: float = 0.54,
) -> np.ndarray:
    """Crop the jersey torso region defined by shoulders (5,6) and hips (11,12)."""
    if crop_rgb is None or crop_rgb.size == 0:
        return crop_rgb
    h, w = crop_rgb.shape[:2]
    if keypoints_local_xyc is None or keypoints_local_xyc.shape[0] < 13:
        return geometric_torso_crop(
            crop_rgb,
            shrink_x=fallback_shrink_x,
            top_y=fallback_top_y,
            bottom_y=fallback_bottom_y,
        )

    shoulders = [keypoints_local_xyc[i] for i in SHOULDER_IDXS if keypoints_local_xyc[i, 2] >= conf_threshold]
    hips = [keypoints_local_xyc[i] for i in HIP_IDXS if keypoints_local_xyc[i, 2] >= conf_threshold]
    if not shoulders or not hips:
        return geometric_torso_crop(
            crop_rgb,
            shrink_x=fallback_shrink_x,
            top_y=fallback_top_y,
            bottom_y=fallback_bottom_y,
        )

    xs = [pt[0] for pt in shoulders + hips]
    sh_y = min(pt[1] for pt in shoulders)
    hip_y = max(pt[1] for pt in hips)
    pad_x = max(4.0, 0.08 * w)
    pad_y = max(4.0, 0.04 * h)

    x1 = max(0, int(math.floor(min(xs) - pad_x)))
    x2 = min(w, int(math.ceil(max(xs) + pad_x)))
    y1 = max(0, int(math.floor(sh_y - pad_y * 0.5)))
    y2 = min(h, int(math.ceil(hip_y + pad_y * 0.5)))

    if (x2 - x1) < max(12, int(0.22 * w)) or (y2 - y1) < max(14, int(0.18 * h)):
        return geometric_torso_crop(
            crop_rgb,
            shrink_x=fallback_shrink_x,
            top_y=fallback_top_y,
            bottom_y=fallback_bottom_y,
        )
    return crop_rgb[y1:y2, x1:x2].copy()


def _quick_torso_lab_signature(torso_rgb: np.ndarray) -> np.ndarray | None:
    """Compact L1-normalized CIELAB histogram for fast within-track jump detection."""
    if torso_rgb is None or torso_rgb.size == 0 or min(torso_rgb.shape[:2]) < 6:
        return None
    lab = cv2.cvtColor(torso_rgb, cv2.COLOR_RGB2LAB)
    # Use central 70% of torso to reduce background bleed
    h, w = lab.shape[:2]
    core = lab[int(h * 0.15) : max(int(h * 0.85), 2), int(w * 0.15) : max(int(w * 0.85), 2)]
    if core.size == 0:
        core = lab
    hist_l = cv2.calcHist([core], [0], None, [8], [0, 256]).flatten()
    hist_a = cv2.calcHist([core], [1], None, [12], [0, 256]).flatten()
    hist_b = cv2.calcHist([core], [2], None, [12], [0, 256]).flatten()
    vec = np.concatenate([hist_l * 0.5, hist_a, hist_b]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None


class TrackletCleaner:
    """Step 1 processor: computes overlaps, extracts torso crops, filters occlusions, and splits ID switches."""

    def __init__(self, cfg: Step1CleanConfig | None = None, device: str | None = None) -> None:
        self.cfg = cfg or Step1CleanConfig()
        self.device = device
        self._pose_model = None

    def _ensure_pose_model(self):
        if not self.cfg.use_pose_keypoints:
            return None
        if self._pose_model is None:
            from ultralytics import YOLO
            import torch

            self._pose_model = YOLO(self.cfg.pose_model)
            if self.device is None:
                self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        return self._pose_model

    def annotate_clip_overlaps(self, tracklets: Iterable[Tracklet]) -> set[tuple[str, str]]:
        """Compute per-frame box overlap fractions and return clip-level cannot-link pairs."""
        by_frame: dict[int, list[tuple[str, FrameObservation]]] = defaultdict(list)
        t_list = list(tracklets)
        for t in t_list:
            for obs in t.observations:
                by_frame[obs.frame_idx].append((t.track_uid, obs))

        cannot_link: set[tuple[str, str]] = set()
        for _, items in by_frame.items():
            n = len(items)
            for i in range(n):
                uid_i, obs_i = items[i]
                max_ov = obs_i.overlap_fraction
                for j in range(n):
                    if i == j:
                        continue
                    uid_j, obs_j = items[j]
                    if uid_i != uid_j:
                        pair = (uid_i, uid_j) if uid_i < uid_j else (uid_j, uid_i)
                        cannot_link.add(pair)
                    ov = box_overlap_fraction(obs_i.bbox_xyxy, obs_j.bbox_xyxy)
                    if ov > max_ov:
                        max_ov = ov
                obs_i.overlap_fraction = max_ov
                if max_ov > self.cfg.max_overlap_fraction:
                    obs_i.is_occluded = True
        return cannot_link

    def populate_quality_and_torso(
        self,
        tracklets: Iterable[Tracklet],
        *,
        already_cropped_torso: bool = False,
        run_pose: bool | None = None,
    ) -> None:
        """Compute sharpness/quality scores and extract torso crops on clean frames."""
        use_pose = self.cfg.use_pose_keypoints if run_pose is None else run_pose
        pose_model = self._ensure_pose_model() if (use_pose and not already_cropped_torso) else None

        pose_queue: list[FrameObservation] = []
        for t in tracklets:
            for obs in t.observations:
                if obs.crop_rgb is None and obs.image_path:
                    bgr = cv2.imread(obs.image_path)
                    if bgr is not None:
                        obs.crop_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if obs.crop_rgb is None:
                    obs.is_occluded = True
                    obs.quality_score = 0.0
                    continue

                h, w = obs.crop_rgb.shape[:2]
                if not already_cropped_torso and (w < self.cfg.min_width or h < self.cfg.min_height):
                    obs.is_occluded = True

                obs.sharpness = compute_sharpness_laplacian(obs.crop_rgb)
                if obs.sharpness < self.cfg.min_sharpness_laplacian:
                    obs.is_occluded = True

                sharp_norm = min(1.0, math.log1p(obs.sharpness) / math.log1p(800.0))
                size_norm = min(1.0, math.sqrt((h * w) / float(128 * 192)))
                obs.quality_score = (
                    (0.45 * sharp_norm + 0.35 * size_norm + 0.20 * obs.det_score)
                    * max(0.0, 1.0 - 0.7 * obs.overlap_fraction)
                )

                if already_cropped_torso:
                    obs.torso_rgb = obs.crop_rgb
                elif not obs.is_occluded and pose_model is not None and obs.keypoints_xyc is None:
                    pose_queue.append(obs)
                elif obs.torso_rgb is None:
                    obs.torso_rgb = keypoint_torso_crop(
                        obs.crop_rgb,
                        obs.keypoints_xyc,
                        conf_threshold=self.cfg.keypoint_conf_threshold,
                        fallback_shrink_x=self.cfg.torso_shrink_x,
                        fallback_top_y=self.cfg.torso_top_y,
                        fallback_bottom_y=self.cfg.torso_bottom_y,
                    )

        # Batched YOLOv8n-pose inference on clean candidate crops
        batch_size = 32
        for start in range(0, len(pose_queue), batch_size):
            batch_obs = pose_queue[start : start + batch_size]
            bgr_list = [cv2.cvtColor(o.crop_rgb, cv2.COLOR_RGB2BGR) for o in batch_obs]
            preds = pose_model.predict(bgr_list, imgsz=256, verbose=False, device=self.device)
            for obs, pred in zip(batch_obs, preds):
                kps_local = None
                if pred.keypoints is not None and len(pred.keypoints) > 0:
                    xy = pred.keypoints.xy.cpu().numpy()
                    conf = (
                        pred.keypoints.conf.cpu().numpy()
                        if pred.keypoints.conf is not None
                        else np.ones(xy.shape[:2], dtype=np.float32)
                    )
                    # Pick the pose closest to crop center when multiple detections appear
                    ch, cw = obs.crop_rgb.shape[:2]
                    best_idx = 0
                    if len(xy) > 1:
                        centers = np.mean(xy[:, [5, 6, 11, 12], :], axis=1)
                        dists = np.hypot(centers[:, 0] - cw * 0.5, centers[:, 1] - ch * 0.4)
                        best_idx = int(np.argmin(dists))
                    kps_local = np.concatenate([xy[best_idx], conf[best_idx][..., None]], axis=-1)
                    obs.keypoints_xyc = kps_local

                obs.torso_rgb = keypoint_torso_crop(
                    obs.crop_rgb,
                    kps_local,
                    conf_threshold=self.cfg.keypoint_conf_threshold,
                    fallback_shrink_x=self.cfg.torso_shrink_x,
                    fallback_top_y=self.cfg.torso_top_y,
                    fallback_bottom_y=self.cfg.torso_bottom_y,
                )

    def split_on_id_switch(
        self,
        tracklet: Tracklet,
        *,
        frame_embeddings: dict[int, np.ndarray] | None = None,
    ) -> list[Tracklet]:
        """Split a tracklet at occlusion/missing boundaries if appearance jumps sharply."""
        obs_list = sorted(tracklet.observations, key=lambda o: o.frame_idx)
        if len(obs_list) < 4:
            return [tracklet]

        # Identify candidate split indices (where a frame gap or heavy overlap occurred)
        candidate_boundaries: list[int] = []
        for idx in range(1, len(obs_list)):
            prev_o, curr_o = obs_list[idx - 1], obs_list[idx]
            frame_gap = curr_o.frame_idx - prev_o.frame_idx
            prev_occ = prev_o.overlap_fraction >= self.cfg.split_overlap_trigger
            curr_occ = curr_o.overlap_fraction >= self.cfg.split_overlap_trigger
            if frame_gap >= self.cfg.split_gap_frames or (prev_occ and not curr_occ):
                candidate_boundaries.append(idx)

        if not candidate_boundaries:
            return [tracklet]

        confirmed_cuts = [0]
        for cut in candidate_boundaries:
            left_segment = [
                o for o in obs_list[confirmed_cuts[-1] : cut]
                if not o.is_occluded and o.torso_rgb is not None
            ][-5:]
            right_segment = [
                o for o in obs_list[cut:]
                if not o.is_occluded and o.torso_rgb is not None
            ][:5]
            if not left_segment or not right_segment:
                continue

            # Compare median LAB torso signatures before vs after occlusion
            left_sigs = [s for o in left_segment if (s := _quick_torso_lab_signature(o.torso_rgb)) is not None]
            right_sigs = [s for o in right_segment if (s := _quick_torso_lab_signature(o.torso_rgb)) is not None]
            jumped = False
            if left_sigs and right_sigs:
                l_mean = np.mean(left_sigs, axis=0)
                r_mean = np.mean(right_sigs, axis=0)
                l_mean /= max(1e-6, float(np.linalg.norm(l_mean)))
                r_mean /= max(1e-6, float(np.linalg.norm(r_mean)))
                color_cos_dist = 1.0 - float(np.dot(l_mean, r_mean))
                if color_cos_dist > self.cfg.split_color_jump_threshold:
                    jumped = True

            if not jumped and frame_embeddings:
                l_emb = [frame_embeddings[o.frame_idx] for o in left_segment if o.frame_idx in frame_embeddings]
                r_emb = [frame_embeddings[o.frame_idx] for o in right_segment if o.frame_idx in frame_embeddings]
                if l_emb and r_emb:
                    lm = np.mean(l_emb, axis=0)
                    rm = np.mean(r_emb, axis=0)
                    lm /= max(1e-6, float(np.linalg.norm(lm)))
                    rm /= max(1e-6, float(np.linalg.norm(rm)))
                    if (1.0 - float(np.dot(lm, rm))) > self.cfg.split_embed_cosine_jump:
                        jumped = True

            if jumped:
                confirmed_cuts.append(cut)

        if len(confirmed_cuts) == 1:
            return [tracklet]

        confirmed_cuts.append(len(obs_list))
        sub_tracklets: list[Tracklet] = []
        for part_i in range(len(confirmed_cuts) - 1):
            chunk = obs_list[confirmed_cuts[part_i] : confirmed_cuts[part_i + 1]]
            if not chunk:
                continue
            covers_event = (
                tracklet.event_frame_idx is not None
                and chunk[0].frame_idx <= tracklet.event_frame_idx <= chunk[-1].frame_idx
            )
            sub_uid = f"{tracklet.track_uid}_p{part_i}"
            sub_tracklets.append(
                Tracklet(
                    track_uid=sub_uid,
                    match_id=tracklet.match_id,
                    clip_id=tracklet.clip_id,
                    raw_track_id=tracklet.raw_track_id,
                    observations=chunk,
                    event_frame_idx=tracklet.event_frame_idx,
                    is_target_scorer=bool(tracklet.is_target_scorer and covers_event),
                    source_start_s=chunk[0].timestamp_s,
                    source_end_s=chunk[-1].timestamp_s,
                    split_from_uid=tracklet.track_uid,
                    metadata=dict(tracklet.metadata),
                )
            )

        # Ensure if parent was target scorer, exactly one sub-tracklet closest to event_frame keeps it
        if tracklet.is_target_scorer and sub_tracklets and not any(s.is_target_scorer for s in sub_tracklets):
            ef = tracklet.event_frame_idx or obs_list[-1].frame_idx
            nearest = min(
                sub_tracklets,
                key=lambda s: min(abs(o.frame_idx - ef) for o in s.observations),
            )
            nearest.is_target_scorer = True
        return sub_tracklets

    def select_top_clean_frames(
        self,
        tracklet: Tracklet,
        *,
        max_samples: int | None = None,
        min_frame_gap: int = 2,
    ) -> list[FrameObservation]:
        """Select non-occluded, temporally diverse high-quality frames from a tracklet."""
        limit = max_samples or self.cfg.max_samples_per_track
        candidates = [
            o for o in tracklet.observations
            if not o.is_occluded and o.crop_rgb is not None
        ]
        if not candidates:
            candidates = [o for o in tracklet.observations if o.crop_rgb is not None]
        candidates.sort(key=lambda o: o.quality_score, reverse=True)

        chosen: list[FrameObservation] = []
        for obs in candidates:
            if len(chosen) >= limit:
                break
            if all(abs(obs.frame_idx - prev.frame_idx) >= min_frame_gap for prev in chosen):
                chosen.append(obs)

        if len(chosen) < min(limit, len(candidates)):
            for obs in candidates:
                if len(chosen) >= limit:
                    break
                if obs not in chosen:
                    chosen.append(obs)
        return sorted(chosen, key=lambda o: o.frame_idx)
