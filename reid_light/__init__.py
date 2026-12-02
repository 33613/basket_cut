"""reid_light: Modular lightweight player identification & gallery archive for basketball highlights."""

from reid_light.config import PipelineConfig, load_config
from reid_light.pipeline import LightHighlightIdentityPipeline
from reid_light.schemas import (
     VALID_JERSEY_NUMBERS,
    AppearanceRepresentation,
    AssignmentDecision,
    FrameObservation,
    NumberPrediction,
    PlayerProfile,
    TeamPrediction,
    Tracklet,
    normalize_jersey_label,
)
from reid_light.step5_matcher_gallery import MatchIdentityGallery

__all__ = [
    "VALID_JERSEY_NUMBERS",
    "AppearanceRepresentation",
    "AssignmentDecision",
    "FrameObservation",
    "LightHighlightIdentityPipeline",
    "MatchIdentityGallery",
    "NumberPrediction",
    "PipelineConfig",
    "PlayerProfile",
    "TeamPrediction",
    "Tracklet",
    "load_config",
    "normalize_jersey_label",
]
