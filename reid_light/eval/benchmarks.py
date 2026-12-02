"""Quantitative benchmark evaluators for Team Clustering, JNR, and Masked-Number ReID Simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
import time
from typing import Any, Sequence

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, precision_score, recall_score

from reid_light.config import Step2TeamConfig, Step5GalleryConfig
from reid_light.eval.ebard_datasets import TeamSample
from reid_light.schemas import (
    AppearanceRepresentation,
    FrameObservation,
    NumberPrediction,
    TeamPrediction,
    Tracklet,
    normalize_jersey_label,
)
from reid_light.step2_team_cluster import MatchTeamClusterer
from reid_light.step5_matcher_gallery import MatchIdentityGallery


def evaluate_team_clustering_on_ebard(
    samples: Sequence[TeamSample],
    *,
    backend: str = "lab",
    siglip_model: str = "google/siglip-base-patch16-224",
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate match-level 2-team clustering on E-BARD TeamAttribution samples.

    Metrics:
    - ``binary_hungarian_acc``: 2-cluster permutation-invariant accuracy per match (weighted by match size)
    - ``named_color_acc``: exact color name match when mapped to match's 2 team colors
    - ``mean_match_ari``: mean Adjusted Rand Index across matches
    """
    by_match: dict[str, list[TeamSample]] = defaultdict(list)
    for s in samples:
        by_match[s.match_id].append(s)

    cfg = Step2TeamConfig(backend=backend, siglip_model=siglip_model, filter_referee_outlier=False)
    clusterer = MatchTeamClusterer(cfg=cfg, device=device)

    total_samples = 0
    total_hungarian_correct = 0
    total_color_correct = 0
    match_aris: list[float] = []
    t0 = time.perf_counter()

    for match_id, m_samples in sorted(by_match.items()):
        # Keep only the 2 dominant ground-truth team colors in case of rare annotation noise
        top2_colors = [c for c, _ in Counter(s.color_label for s in m_samples).most_common(2)]
        filtered = [s for s in m_samples if s.color_label in top2_colors]
        if len(filtered) < 4 or len(top2_colors) < 2:
            continue

        tracklets: list[Tracklet] = []
        gt_colors: list[str] = []
        for idx, s in enumerate(filtered):
            bgr = cv2.imread(str(s.image_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            obs = FrameObservation(
                frame_idx=s.frame_idx,
                timestamp_s=0.0,
                bbox_xyxy=(0.0, 0.0, float(rgb.shape[1]), float(rgb.shape[0])),
                crop_rgb=rgb,
            )
            tracklets.append(
                Tracklet(
                    track_uid=f"{match_id}:S{idx}",
                    match_id=match_id,
                    clip_id=match_id,
                    raw_track_id=idx,
                    observations=[obs],
                )
            )
            gt_colors.append(s.color_label)

        if len(tracklets) < 4:
            continue

        allowed = filtered[0].match_colors if len(filtered[0].match_colors) == 2 else top2_colors
        preds = clusterer.fit_predict_match(tracklets, allowed_match_colors=allowed)

        pred_ids = np.array([preds[t.track_uid].team_id or 0 for t in tracklets], dtype=int)
        pred_names = [preds[t.track_uid].color_name for t in tracklets]
        gt_bin = np.array([0 if c == top2_colors[0] else 1 for c in gt_colors], dtype=int)

        acc_direct = int(np.sum(pred_ids == gt_bin))
        acc_flipped = int(np.sum((1 - pred_ids) == gt_bin))
        total_hungarian_correct += max(acc_direct, acc_flipped)
        total_color_correct += sum(1 for p, g in zip(pred_names, gt_colors) if p == g)
        total_samples += len(tracklets)
        match_aris.append(float(adjusted_rand_score(gt_bin, pred_ids)))

    elapsed = time.perf_counter() - t0
    return {
        "backend": backend,
        "evaluated_matches": len(match_aris),
        "evaluated_crops": total_samples,
        "binary_team_accuracy": total_hungarian_correct / max(1, total_samples),
        "named_color_accuracy": total_color_correct / max(1, total_samples),
        "mean_match_ari": float(np.mean(match_aris)) if match_aris else 0.0,
        "elapsed_seconds": round(elapsed, 2),
        "crops_per_second": round(total_samples / max(elapsed, 1e-6), 1),
    }


def evaluate_jnr_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str | None],
) -> dict[str, float]:
    """Compute official E-BARD JNR metrics + unreadable ('nan') abstention precision/recall."""
    gt = [normalize_jersey_label(y) or "nan" for y in y_true]
    pr = [normalize_jersey_label(y) or "nan" for y in y_pred]

    overall_acc = float(accuracy_score(gt, pr))
    overall_f1 = float(f1_score(gt, pr, average="weighted", zero_division=0))

    legible_idx = [i for i, g in enumerate(gt) if g != "nan"]
    gt_no_nan = [gt[i] for i in legible_idx]
    pr_no_nan = [pr[i] for i in legible_idx]
    no_nan_acc = float(accuracy_score(gt_no_nan, pr_no_nan)) if gt_no_nan else 0.0
    no_nan_f1 = float(f1_score(gt_no_nan, pr_no_nan, average="weighted", zero_division=0)) if gt_no_nan else 0.0

    # Precision ONLY when the model actually claims a jersey number (critical for anchor purity!)
    claimed_idx = [i for i, p in enumerate(pr) if p != "nan"]
    anchor_precision = (
        sum(1 for i in claimed_idx if pr[i] == gt[i]) / float(len(claimed_idx))
        if claimed_idx
        else 1.0
    )
    anchor_coverage = (
        sum(1 for i in legible_idx if pr[i] != "nan") / float(max(1, len(legible_idx)))
    )

    gt_is_nan = [1 if g == "nan" else 0 for g in gt]
    pr_is_nan = [1 if p == "nan" else 0 for p in pr]
    nan_recall = float(recall_score(gt_is_nan, pr_is_nan, zero_division=0))
    nan_precision = float(precision_score(gt_is_nan, pr_is_nan, zero_division=0))

    return {
        "overall_acc": overall_acc,
        "overall_weighted_f1": overall_f1,
        "no_nan_acc": no_nan_acc,
        "no_nan_weighted_f1": no_nan_f1,
        "claimed_anchor_precision": anchor_precision,
        "legible_coverage": anchor_coverage,
        "nan_abstention_recall": nan_recall,
        "nan_abstention_precision": nan_precision,
        "support_total": float(len(gt)),
        "support_nan": float(sum(gt_is_nan)),
    }


def run_masked_number_reid_simulation(
    tracklets: Sequence[Tracklet],
    teams: dict[str, TeamPrediction],
    appearances: dict[str, AppearanceRepresentation],
    true_numbers: dict[str, str],
    *,
    anchor_fraction: float = 0.5,
    abs_thresholds: Sequence[float] = (0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.38, 0.45, 0.60),
    min_rival_margin: float = 0.04,
    seed: int = 42,
    split_by_clip: bool = False,
) -> list[dict[str, Any]]:
    """Simulate Step 4 & Step 5 on real multi-clip game tracklets by masking 50% of numbers.

    For the legacy split, group by predicted team and annotated number. The whole-clip
    split instead puts every observation from a clip on one side, and measures false
    archives for people with no reference among the selected anchor clips.
    Both protocols measure matching conditional on team predictions and known jersey labels.
    """
    if not 0.0 < anchor_fraction < 1.0:
        raise ValueError("anchor_fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    by_match: dict[str, list[Tracklet]] = defaultdict(list)
    for t in tracklets:
        num = normalize_jersey_label(true_numbers.get(t.track_uid))
        tp = teams.get(t.track_uid)
        if num is None or tp is None or tp.team_id is None or tp.is_referee or t.track_uid not in appearances:
            continue
        by_match[t.match_id].append(t)

    # Pre-split anchor vs masked-query per (match_id, team_id, number)
    match_splits: dict[str, tuple[list[Tracklet], set[str], set[str], dict[str, str]]] = {}
    for match_id, m_tracks in sorted(by_match.items()):
        by_identity: dict[tuple[int, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        gt_pid_by_uid: dict[str, str] = {}
        for t in m_tracks:
            tid = int(teams[t.track_uid].team_id)  # type: ignore[arg-type]
            num = normalize_jersey_label(true_numbers[t.track_uid])
            assert num is not None
            by_identity[(tid, num)][t.clip_id].append(t.track_uid)
            gt_pid_by_uid[t.track_uid] = MatchIdentityGallery.make_player_id(match_id, tid, num)

        anchor_uids: set[str] = set()
        query_uids: set[str] = set()
        if split_by_clip:
            all_clips: dict[str, list[str]] = defaultdict(list)
            for t in m_tracks:
                all_clips[t.clip_id].append(t.track_uid)
            clip_groups = [all_clips]
        else:
            clip_groups = [by_clip for _, by_clip in sorted(by_identity.items())]
        for by_clip in clip_groups:
            shuffled_clips = sorted(by_clip)
            rng.shuffle(shuffled_clips)
            anchor_count = 1
            if len(shuffled_clips) > 1:
                anchor_count = max(1, min(len(shuffled_clips) - 1, round(len(shuffled_clips) * anchor_fraction)))
            for clip_id in shuffled_clips[:anchor_count]:
                anchor_uids.update(by_clip[clip_id])
            for clip_id in shuffled_clips[anchor_count:]:
                query_uids.update(by_clip[clip_id])
        if query_uids:
            match_splits[match_id] = (m_tracks, anchor_uids, query_uids, gt_pid_by_uid)

    curve: list[dict[str, float]] = []
    for t_abs in abs_thresholds:
        cfg = Step5GalleryConfig(
            abs_cosine_dist_threshold=float(t_abs),
            min_rival_margin=float(min_rival_margin),
        )
        total_queries = 0
        auto_assigned = 0
        auto_correct = 0
        known_queries = 0
        unknown_queries = 0
        unknown_assigned = 0
        pending_clusters_total = 0
        pending_tracks_total = 0

        for match_id, (m_tracks, anchor_uids, query_uids, gt_pid_by_uid) in match_splits.items():
            sim_numbers: dict[str, NumberPrediction] = {}
            for t in m_tracks:
                if t.track_uid in anchor_uids:
                    sim_numbers[t.track_uid] = NumberPrediction(
                        number=normalize_jersey_label(true_numbers[t.track_uid]),
                        confidence=0.95,
                    )
                else:
                    sim_numbers[t.track_uid] = NumberPrediction(
                        number=None, abstain_reason="masked_for_eval"
                    )

            gallery = MatchIdentityGallery(match_id=match_id, cfg=cfg)
            decisions = gallery.resolve_all(
                m_tracks,
                teams=teams,
                numbers=sim_numbers,
                appearances=appearances,
            )
            for q_uid in query_uids:
                total_queries += 1
                dec = decisions[q_uid]
                has_reference = gt_pid_by_uid[q_uid] in gallery.profiles
                known_queries += has_reference
                unknown_queries += not has_reference
                if dec.status == "auto_reid":
                    auto_assigned += 1
                    unknown_assigned += not has_reference
                    if dec.player_id == gt_pid_by_uid[q_uid]:
                        auto_correct += 1
                else:
                    pending_tracks_total += 1
            pending_clusters_total += sum(
                not query_uids.isdisjoint(members) for members in gallery.pending_clusters.values()
            )

        precision = auto_correct / float(auto_assigned) if auto_assigned > 0 else float("nan")
        coverage = auto_assigned / float(max(1, total_queries))
        clicks_needed = pending_clusters_total
        click_reduction = 1.0 - (clicks_needed / float(max(1, total_queries)))
        curve.append(
            {
                "abs_threshold": float(t_abs),
                "min_margin": float(min_rival_margin),
                "total_masked_queries": float(total_queries),
                "auto_assigned": float(auto_assigned),
                "auto_correct": float(auto_correct),
                "auto_precision": precision,
                "auto_coverage": coverage,
                "pending_tracks": float(pending_tracks_total),
                "human_clicks_needed": float(clicks_needed),
                "human_click_reduction": click_reduction,
                "protocol": "whole_clip_open_set" if split_by_clip else "per_identity",
                "known_queries": known_queries,
                "unseen_identity_queries": unknown_queries,
                "unseen_identity_assigned": unknown_assigned,
                "unseen_identity_false_archive_rate": unknown_assigned / unknown_queries if unknown_queries else None,
                "correct_per_query": auto_correct / total_queries if total_queries else None,
            }
        )
    return curve
