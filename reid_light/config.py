"""Typed configuration loader for reid_light."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
import yaml


@dataclass
class PathsConfig:
    drive_basketball_root: str = "runtime"
    datasets_root: str = "runtime/data"
    project_root: str = "."
    local_cache_root: str = "runtime/cache/reid"
    checkpoints_dir: str = "runtime/models/reid"
    outputs_dir: str = "runtime/outputs/reid"


@dataclass
class WindowConfig:
    pre_event_s: float = 5.0
    post_event_s: float = 3.0


@dataclass
class Step0DetectionConfig:
    hf_repo_id: str = "GabrieleGiudici/E-BARD-detection-models"
    hf_filename: str = "BODD_yolov8n_0001.pt"
    imgsz: int = 704
    conf_threshold: float = 0.25
    iou_threshold: float = 0.50
    tracker_type: str = "bytetrack.yaml"
    scoreboard_regions_by_match: dict[str, list[list[float]]] = field(default_factory=dict)


@dataclass
class Step1CleanConfig:
    pose_model: str = "yolov8n-pose.pt"
    use_pose_keypoints: bool = True
    keypoint_conf_threshold: float = 0.35
    max_overlap_fraction: float = 0.35
    min_sharpness_laplacian: float = 8.0
    min_width: int = 20
    min_height: int = 48
    torso_shrink_x: float = 0.16
    torso_top_y: float = 0.14
    torso_bottom_y: float = 0.54
    split_gap_frames: int = 6
    split_overlap_trigger: float = 0.40
    split_color_jump_threshold: float = 0.38
    split_embed_cosine_jump: float = 0.42
    max_samples_per_track: int = 16


@dataclass
class Step2TeamConfig:
    backend: str = "lab"
    siglip_model: str = "google/siglip-base-patch16-224"
    filter_referee_outlier: bool = True
    referee_outlier_quantile: float = 0.96


@dataclass
class Step3JNRConfig:
    legibility_backbone: str = "mobilenetv3_small_100"
    legibility_threshold: float = 0.45
    parseq_arch: str = "parseq"
    parseq_repo: str | None = None
    min_track_prob: float = 0.52
    min_top1_top2_margin: float = 0.18
    min_legible_frames: int = 1
    min_winner_frame_span: int = 2


@dataclass
class Step4ReIDConfig:
    backend: str = "siglip"
    osnet_weights: str = "osnet_ain_x1_0_msmt17.pt"
    siglip_model: str = "google/siglip-base-patch16-224"
    body_weight: float = 0.65
    torso_weight: float = 0.35
    top_k_frames: int = 8


@dataclass
class Step5GalleryConfig:
    abs_cosine_dist_threshold: float = 0.24
    single_candidate_scale: float = 0.80
    min_rival_margin: float = 0.04
    max_prototypes_per_player: int = 8
    pending_cluster_dist: float = 0.18
    use_ocr_assisted_reid: bool = False
    assisted_max_distance: float = 0.12
    assisted_min_appearance_margin: float = 0.008
    assisted_min_ocr_score: float = 0.30
    assisted_min_ocr_margin: float = 0.12
    use_verified_multiclip_reid: bool = False
    verified_second_distance_limit: float = 0.14
    verified_single_player_limit: float = 0.08
    verified_min_margin: float = 0.012
    use_same_shot_continuity: bool = False
    continuity_max_gap_s: float = 0.50
    continuity_max_appearance_distance: float = 0.18


@dataclass
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    window: WindowConfig = field(default_factory=WindowConfig)
    step0_detection: Step0DetectionConfig = field(default_factory=Step0DetectionConfig)
    step1_clean: Step1CleanConfig = field(default_factory=Step1CleanConfig)
    step2_team: Step2TeamConfig = field(default_factory=Step2TeamConfig)
    step3_jnr: Step3JNRConfig = field(default_factory=Step3JNRConfig)
    step4_reid: Step4ReIDConfig = field(default_factory=Step4ReIDConfig)
    step5_gallery: Step5GalleryConfig = field(default_factory=Step5GalleryConfig)


def _merge_dataclass(cls: type, raw: dict[str, Any] | None):
    if not raw:
        return cls()
    valid = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in raw.items() if k in valid}
    return cls(**filtered)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load PipelineConfig from YAML file or return defaults."""
    if path is None:
        default_candidate = Path(__file__).resolve().parent.parent / "configs" / "shot_reid.yaml"
        if default_candidate.is_file():
            path = default_candidate
        else:
            return PipelineConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PipelineConfig(
        paths=_merge_dataclass(PathsConfig, data.get("paths")),
        window=_merge_dataclass(WindowConfig, data.get("window")),
        step0_detection=_merge_dataclass(Step0DetectionConfig, data.get("step0_detection")),
        step1_clean=_merge_dataclass(Step1CleanConfig, data.get("step1_clean")),
        step2_team=_merge_dataclass(Step2TeamConfig, data.get("step2_team")),
        step3_jnr=_merge_dataclass(Step3JNRConfig, data.get("step3_jnr")),
        step4_reid=_merge_dataclass(Step4ReIDConfig, data.get("step4_reid")),
        step5_gallery=_merge_dataclass(Step5GalleryConfig, data.get("step5_gallery")),
    )
