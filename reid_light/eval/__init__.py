"""Evaluation utilities and E-BARD / BARD dataset loaders."""

from reid_light.eval.benchmarks import (
    evaluate_jnr_predictions,
    evaluate_team_clustering_on_ebard,
    run_masked_number_reid_simulation,
)
from reid_light.eval.data_staging import stage_ebard_zip_to_local
from reid_light.eval.ebard_datasets import (
    BARDScoringClip,
    ObjClsSample,
    TeamSample,
    load_bard_scoring_clips,
    load_ebard_jnr_tracklets,
    load_ebard_obj_cls_split,
    load_ebard_team_split,
    load_jnr_splits_manifest,
)

__all__ = [
    "BARDScoringClip",
    "ObjClsSample",
    "TeamSample",
    "evaluate_jnr_predictions",
    "evaluate_team_clustering_on_ebard",
    "load_bard_scoring_clips",
    "load_ebard_jnr_tracklets",
    "load_ebard_obj_cls_split",
    "load_ebard_team_split",
    "load_jnr_splits_manifest",
    "run_masked_number_reid_simulation",
    "stage_ebard_zip_to_local",
]
