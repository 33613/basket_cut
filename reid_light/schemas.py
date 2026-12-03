"""Core data contracts for the lightweight basketball player ReID pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np


# All 101 valid basketball jersey numbers ("00" and "0".."99" are distinct!)
VALID_JERSEY_NUMBERS: tuple[str, ...] = ("00",) + tuple(str(i) for i in range(100))
VALID_JERSEY_SET: frozenset[str] = frozenset(VALID_JERSEY_NUMBERS)


def normalize_jersey_label(raw: Any) -> str | None:
    """Normalize a jersey string while strictly preserving '00' vs '0'.

    Returns None when unreadable / 'nan' / invalid.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "null", "unknown", "-1", ""}:
        return None
    if text == "00":
        return "00"
    if text.isascii() and text.isdigit() and 1 <= len(text) <= 2:
        # Preserve "00" above; strip accidental leading zero like "08" -> "8"
        # unless the caller explicitly meant "00".
        if len(text) == 2 and text[0] == "0":
            return text[1]
        return text
    return None


@dataclass
class FrameObservation:
    """Single-frame bounding box and quality/crop evidence inside a tracklet."""

    frame_idx: int
    timestamp_s: float
    bbox_xyxy: tuple[float, float, float, float]
    det_score: float = 1.0
    role: str = "player"  # "player" | "referee" | "other"
    keypoints_xyc: np.ndarray | None = None  # shape (17, 3) in image coords if available
    overlap_fraction: float = 0.0
    sharpness: float = 0.0
    quality_score: float = 1.0
    is_occluded: bool = False
    image_path: str | None = None
    crop_rgb: np.ndarray | None = field(default=None, repr=False)
    torso_rgb: np.ndarray | None = field(default=None, repr=False)


@dataclass
class Tracklet:
    """Continuous single-person trajectory within a clip or possession window."""

    track_uid: str
    match_id: str
    clip_id: str
    raw_track_id: int
    observations: list[FrameObservation] = field(default_factory=list)
    event_frame_idx: int | None = None
    is_target_scorer: bool = False
    source_start_s: float | None = None
    source_end_s: float | None = None
    split_from_uid: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def start_frame(self) -> int:
        return min(obs.frame_idx for obs in self.observations) if self.observations else 0

    @property
    def end_frame(self) -> int:
        return max(obs.frame_idx for obs in self.observations) if self.observations else 0

    @property
    def frame_set(self) -> set[int]:
        return {obs.frame_idx for obs in self.observations}

    def clean_observations(
        self,
        max_overlap: float = 0.35,
        min_sharpness: float = 0.0,
        *,
        fallback_to_all: bool = True,
    ) -> list[FrameObservation]:
        """Return observations that pass occlusion and sharpness filters."""
        valid = [
            obs
            for obs in self.observations
            if not obs.is_occluded
            and obs.overlap_fraction <= max_overlap
            and obs.sharpness >= min_sharpness
        ]
        return list(self.observations) if not valid and fallback_to_all else valid


@dataclass
class TeamPrediction:
    """Tracklet-level team assignment result."""

    team_id: int | None  # 0 or 1 for the two teams; None if referee/unknown
    color_name: str = "unknown"
    confidence: float = 0.0
    is_referee: bool = False
    feature: np.ndarray | None = field(default=None, repr=False)


@dataclass
class FrameNumberReading:
    """Per-frame legibility + 101-class jersey probability reading."""

    frame_idx: int
    legibility_prob: float
    top_number: str | None
    top_prob: float
    weight: float
    probs: dict[str, float] = field(default_factory=dict, repr=False)


@dataclass
class NumberPrediction:
    """Tracklet-level consolidated jersey number prediction."""

    number: str | None  # One of VALID_JERSEY_NUMBERS or None (abstain)
    confidence: float = 0.0
    runner_up: str | None = None
    runner_up_confidence: float = 0.0
    margin: float = 0.0
    legible_frame_count: int = 0
    total_frame_count: int = 0
    abstain_reason: str | None = None
    posterior: dict[str, float] = field(default_factory=dict, repr=False)
    frame_readings: list[FrameNumberReading] = field(default_factory=list, repr=False)


@dataclass
class AppearanceRepresentation:
    """Tracklet-level pooled appearance feature and top-K frame bank."""

    embedding: np.ndarray  # L2-normalized 1D vector (D,) or part matrix (P, D)
    frame_embeddings: np.ndarray  # shape (K, D) or (K, P, D), L2-normalized
    frame_weights: np.ndarray  # shape (K,)
    frame_indices: list[int] = field(default_factory=list)
    backend_name: str = "osnet_ain"
    part_visibility: np.ndarray | None = field(default=None, repr=False)
    frame_part_visibility: np.ndarray | None = field(default=None, repr=False)


@dataclass
class PlayerProfile:
    """Match-scoped player archive entry keyed by (match_id, team_id, jersey_number)."""

    player_id: str
    match_id: str
    team_id: int
    jersey_number: str
    color_name: str = "unknown"
    anchor_track_uids: list[str] = field(default_factory=list)
    assigned_track_uids: list[str] = field(default_factory=list)
    prototype_embeddings: np.ndarray | None = field(default=None, repr=False)  # shape (M, D) or (M, P, D)
    centroid_embedding: np.ndarray | None = field(default=None, repr=False)  # shape (D,) or (P, D)
    prototype_visibility: np.ndarray | None = field(default=None, repr=False)  # shape (M, P)
    centroid_visibility: np.ndarray | None = field(default=None, repr=False)  # shape (P,)
    best_thumbnail_rgb: np.ndarray | None = field(default=None, repr=False)

    @property
    def all_track_uids(self) -> list[str]:
        seen: list[str] = []
        for uid in self.anchor_track_uids + self.assigned_track_uids:
            if uid not in seen:
                seen.append(uid)
        return seen


@dataclass
class AssignmentDecision:
    """Final identity resolution decision for a single tracklet."""

    track_uid: str
    status: str  # "anchor" | "auto_reid" | "pending_review" | "manual" | "referee_filtered"
    player_id: str | None = None
    team_id: int | None = None
    jersey_number: str | None = None
    best_distance: float | None = None
    second_distance: float | None = None
    margin: float | None = None
    pending_cluster_id: str | None = None
    reason: str = ""
    candidate_rankings: list[tuple[str, float]] = field(default_factory=list)
