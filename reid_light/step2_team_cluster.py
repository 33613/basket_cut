"""Step 2: Match-level team clustering by jersey color (with referee filtering).

Provides two lightweight, interchangeable backends:
- ``lab`` (Backend 2A, default, 0 VRAM): inner-torso skin/court masking + CIELAB/HSV
  color descriptor + coordinate-wise median per tracklet + match-level K=2 KMeans.
- ``siglip`` (Backend 2B, ~86M params): SigLIP-Base torso embeddings + PCA + K=2 KMeans.

Crucial design: clustering is fit once at the **match level** across all clean player
tracklets so ``team_id=0`` and ``team_id=1`` never flip between clips!
"""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from reid_light.config import Step2TeamConfig
from reid_light.schemas import TeamPrediction, Tracklet
from reid_light.siglip import encode_siglip_crops
from reid_light.step1_track_clean import geometric_torso_crop


# Approximate RGB prototypes for human-readable cluster naming (aligned with E-BARD's 8 colors)
COLOR_PROTOTYPES_RGB: dict[str, tuple[int, int, int]] = {
    "white": (232, 232, 232),
    "black": (32, 32, 36),
    "grey": (135, 138, 142),
    "red": (195, 38, 42),
    "blue": (35, 82, 185),
    "yellow": (230, 195, 40),
    "green": (35, 135, 68),
    "purple": (98, 48, 150),
}


def _rgb_to_lab_pixel(rgb: tuple[int, int, int]) -> np.ndarray:
    patch = np.uint8([[list(rgb)]])
    return cv2.cvtColor(patch, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


COLOR_PROTOTYPES_LAB: dict[str, np.ndarray] = {
    name: _rgb_to_lab_pixel(rgb) for name, rgb in COLOR_PROTOTYPES_RGB.items()
}


def extract_jersey_lab_feature(torso_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract a lighting-resilient jersey color descriptor and mean LAB value from a torso crop.

    Masks out likely skin pixels and extreme specular glare, weighting the chest center.
    Returns ``(feature_vec, median_lab_3d)``.
    """
    if torso_rgb is None or torso_rgb.size == 0:
        return np.zeros(45, dtype=np.float32), np.array([128.0, 128.0, 128.0], dtype=np.float32)

    h, w = torso_rgb.shape[:2]
    # Focus on central 72% width and 10%..88% height of the torso crop
    y1, y2 = int(h * 0.08), max(int(h * 0.88), 2)
    x1, x2 = int(w * 0.14), max(int(w * 0.86), 2)
    core = torso_rgb[y1:y2, x1:x2]
    if core.size == 0:
        core = torso_rgb

    core_small = cv2.resize(core, (32, 32), interpolation=cv2.INTER_AREA)
    ycrcb = cv2.cvtColor(core_small, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(core_small, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(core_small, cv2.COLOR_RGB2LAB)

    # Approximate skin mask in YCrCb (works across light & dark skin tones better than RGB)
    # Only exclude medium-saturation warm skin pixels so red/yellow/orange jerseys survive!
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    skin_mask = (
        (cr >= 135) & (cr <= 173)
        & (cb >= 85) & (cb <= 126)
        & (sat >= 35) & (sat <= 165)
        & (val >= 45)
    )
    valid_mask = (~skin_mask) & (val > 12)
    if int(np.count_nonzero(valid_mask)) < 48:
        valid_mask = np.ones(core_small.shape[:2], dtype=bool)

    mask_u8 = (valid_mask.astype(np.uint8)) * 255
    hist_l = cv2.calcHist([lab], [0], mask_u8, [10], [0, 256]).flatten()
    hist_a = cv2.calcHist([lab], [1], mask_u8, [12], [0, 256]).flatten()
    hist_b = cv2.calcHist([lab], [2], mask_u8, [12], [0, 256]).flatten()
    hist_s = cv2.calcHist([hsv], [1], mask_u8, [8], [0, 256]).flatten()

    for arr in (hist_l, hist_a, hist_b, hist_s):
        s = float(arr.sum())
        if s > 0:
            arr /= s

    med_lab = np.median(lab[valid_mask], axis=0).astype(np.float32)
    scaled_med = np.array(
        [(med_lab[0] - 128.0) / 128.0, (med_lab[1] - 128.0) / 64.0, (med_lab[2] - 128.0) / 64.0],
        dtype=np.float32,
    )
    feat = np.concatenate([hist_l * 0.9, hist_a * 1.2, hist_b * 1.2, hist_s * 0.7, scaled_med * 0.6])
    # Extend with scaled_med into a single normalized vector
    norm = float(np.linalg.norm(feat))
    if norm > 1e-6:
        feat = feat / norm
    return feat.astype(np.float32), med_lab


def nearest_color_name(lab_3d: np.ndarray, allowed_colors: Iterable[str] | None = None) -> str:
    """Map a 3D OpenCV LAB vector to the closest human-readable jersey color name."""
    candidates = (
        {c: COLOR_PROTOTYPES_LAB[c] for c in allowed_colors if c in COLOR_PROTOTYPES_LAB}
        if allowed_colors
        else COLOR_PROTOTYPES_LAB
    )
    if not candidates:
        candidates = COLOR_PROTOTYPES_LAB
    # Weight chroma (a, b) slightly higher than lightness L except for white/black/grey
    weights = np.array([0.85, 1.35, 1.35], dtype=np.float32)
    return min(
        candidates.items(),
        key=lambda kv: float(np.linalg.norm((lab_3d - kv[1]) * weights)),
    )[0]


class MatchTeamClusterer:
    """Match-scoped 2-team classifier supporting 'lab' (0 VRAM) and 'siglip' backends."""

    def __init__(self, cfg: Step2TeamConfig | None = None, device: str | None = None) -> None:
        self.cfg = cfg or Step2TeamConfig()
        self.device = device
        self._siglip_model = None
        self._siglip_processor = None
        self._kmeans: KMeans | None = None
        self._pca: PCA | None = None
        self._cluster_colors: dict[int, str] = {0: "team_0", 1: "team_1"}

    def _ensure_siglip(self):
        if self._siglip_model is not None:
            return self._siglip_model, self._siglip_processor
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._siglip_processor = AutoImageProcessor.from_pretrained(self.cfg.siglip_model)
        self._siglip_model = AutoModel.from_pretrained(self.cfg.siglip_model).to(self.device).eval()
        return self._siglip_model, self._siglip_processor

    def _extract_siglip_batch(self, rgb_crops: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
        if not rgb_crops:
            return np.empty((0, 0), dtype=np.float32)
        model, processor = self._ensure_siglip()
        return encode_siglip_crops(rgb_crops, model, processor, self.device, batch_size)

    def compute_tracklet_features(
        self,
        tracklets: list[Tracklet],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return ``(track_features, track_median_lab)`` for all non-referee player tracklets."""
        track_feats: dict[str, np.ndarray] = {}
        track_labs: dict[str, np.ndarray] = {}

        # Always compute fast LAB stats (used both by 'lab' backend and for human-readable color naming)
        siglip_crops: list[np.ndarray] = []
        siglip_owners: list[str] = []

        for t in tracklets:
            if any(o.role == "referee" for o in t.observations):
                continue
            clean = t.clean_observations(fallback_to_all=False)
            torsos: list[np.ndarray] = []
            for o in clean[:12]:
                if o.torso_rgb is not None and o.torso_rgb.size > 0:
                    torsos.append(o.torso_rgb)
                elif o.crop_rgb is not None and o.crop_rgb.size > 0:
                    torsos.append(geometric_torso_crop(o.crop_rgb))
            if not torsos:
                continue

            frame_vecs, frame_labs = [], []
            for tr in torsos:
                vec, med_lab = extract_jersey_lab_feature(tr)
                frame_vecs.append(vec)
                frame_labs.append(med_lab)
                if self.cfg.backend == "siglip":
                    siglip_crops.append(tr)
                    siglip_owners.append(t.track_uid)

            med_vec = np.median(np.stack(frame_vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(med_vec))
            track_feats[t.track_uid] = (med_vec / max(norm, 1e-6)).astype(np.float32)
            track_labs[t.track_uid] = np.median(np.stack(frame_labs, axis=0), axis=0)

        if self.cfg.backend == "siglip" and siglip_crops:
            all_embs = self._extract_siglip_batch(siglip_crops)
            grouped: dict[str, list[np.ndarray]] = {}
            for uid, emb in zip(siglip_owners, all_embs):
                grouped.setdefault(uid, []).append(emb)
            for uid, embs in grouped.items():
                m = np.median(np.stack(embs, axis=0), axis=0)
                track_feats[uid] = (m / max(float(np.linalg.norm(m)), 1e-6)).astype(np.float32)

        return track_feats, track_labs

    def fit_predict_match(
        self,
        tracklets: list[Tracklet],
        *,
        allowed_match_colors: Iterable[str] | None = None,
    ) -> dict[str, TeamPrediction]:
        """Cluster all player tracklets of a single match into two teams (0 and 1)."""
        results: dict[str, TeamPrediction] = {}
        for t in tracklets:
            if any(o.role == "referee" for o in t.observations):
                results[t.track_uid] = TeamPrediction(
                    team_id=None, color_name="referee", confidence=1.0, is_referee=True
                )

        self._kmeans = self._pca = None
        self._cluster_colors = {0: "team_0", 1: "team_1"}
        allowed_list = list(dict.fromkeys(allowed_match_colors or ()))
        track_feats, track_labs = self.compute_tracklet_features(tracklets)
        uids = sorted(track_feats)
        if not uids:
            return results

        X = np.stack([track_feats[u] for u in uids], axis=0)
        if np.unique(X, axis=0).shape[0] == 1:
            color = nearest_color_name(np.median(list(track_labs.values()), axis=0), allowed_list)
            self._cluster_colors[0] = color
            for uid in uids:
                results[uid] = TeamPrediction(0, color, 0.5, feature=track_feats[uid])
            return results
        if self.cfg.backend == "siglip" and X.shape[0] >= 8 and X.shape[1] > 16:
            n_comp = min(16, X.shape[0] - 1, X.shape[1])
            self._pca = PCA(n_components=n_comp, random_state=42)
            X_fit = self._pca.fit_transform(X)
        else:
            self._pca = None
            X_fit = X

        self._kmeans = KMeans(n_clusters=2, n_init=20, random_state=42)
        labels = self._kmeans.fit_predict(X_fit)
        dists = self._kmeans.transform(X_fit)  # shape (N, 2)

        # Deterministic ordering: cluster 0 = lighter jersey (higher L in LAB)
        l_means = [
            float(np.mean([track_labs[uids[i]][0] for i in range(len(uids)) if labels[i] == c]))
            if any(labels == c) else 0.0
            for c in (0, 1)
        ]
        flip = l_means[1] > l_means[0]
        if flip:
            labels = 1 - labels
            dists = dists[:, ::-1]

        # Name the two team clusters cleanly (ensuring distinct names if allowed_match_colors has 2)
        c0_lab = np.median([track_labs[uids[i]] for i in range(len(uids)) if labels[i] == 0], axis=0)
        c1_lab = np.median([track_labs[uids[i]] for i in range(len(uids)) if labels[i] == 1], axis=0)
        if len(allowed_list) == 2 and all(c in COLOR_PROTOTYPES_LAB for c in allowed_list):
            c_a, c_b = sorted(allowed_list)
            cost_ab = float(np.linalg.norm(c0_lab - COLOR_PROTOTYPES_LAB.get(c_a, c0_lab))) + float(
                np.linalg.norm(c1_lab - COLOR_PROTOTYPES_LAB.get(c_b, c1_lab))
            )
            cost_ba = float(np.linalg.norm(c0_lab - COLOR_PROTOTYPES_LAB.get(c_b, c0_lab))) + float(
                np.linalg.norm(c1_lab - COLOR_PROTOTYPES_LAB.get(c_a, c1_lab))
            )
            self._cluster_colors = {0: c_a, 1: c_b} if cost_ab <= cost_ba else {0: c_b, 1: c_a}
        else:
            name0 = nearest_color_name(c0_lab, allowed_list)
            rem = [k for k in allowed_list if k != name0 and k in COLOR_PROTOTYPES_LAB]
            if not rem:
                rem = [k for k in COLOR_PROTOTYPES_LAB if k != name0]
            name1 = nearest_color_name(c1_lab, rem)
            self._cluster_colors = {0: name0, 1: name1}

        min_dists = np.min(dists, axis=1)
        outlier_thresh = (
            float(np.quantile(min_dists, self.cfg.referee_outlier_quantile))
            if self.cfg.filter_referee_outlier and len(min_dists) >= 25
            else float("inf")
        )

        for idx, uid in enumerate(uids):
            d_own = float(dists[idx, labels[idx]])
            d_other = float(dists[idx, 1 - labels[idx]])
            conf = max(0.0, min(1.0, (d_other - d_own) / max(d_other + d_own, 1e-6) + 0.5))
            # Only flag extreme equidistant grey/black outliers if role wasn't already checked
            is_outlier_ref = bool(
                self.cfg.filter_referee_outlier
                and d_own > outlier_thresh
                and abs(d_other - d_own) < 0.06
            )
            if is_outlier_ref:
                results[uid] = TeamPrediction(
                    team_id=None,
                    color_name="referee_outlier",
                    confidence=1.0 - conf,
                    is_referee=True,
                    feature=track_feats[uid],
                )
            else:
                tid = int(labels[idx])
                results[uid] = TeamPrediction(
                    team_id=tid,
                    color_name=self._cluster_colors[tid],
                    confidence=conf,
                    is_referee=False,
                    feature=track_feats[uid],
                )
        return results
