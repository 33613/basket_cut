"""End-to-end facade connecting Steps 0–5 for match-scoped basketball highlight identity resolution."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from reid_light.config import PipelineConfig, load_config
from reid_light.role_context import annotate_role_context
from reid_light.schemas import AssignmentDecision, NumberPrediction, TeamPrediction, Tracklet, normalize_jersey_label
from reid_light.step0_detector_tracker import EBARDDetectorTracker
from reid_light.step1_track_clean import TrackletCleaner
from reid_light.step2_team_cluster import MatchTeamClusterer
from reid_light.step3_jersey_ocr import TrackletJerseyRecognizer
from reid_light.step4_appearance_reid import TrackletAppearanceExtractor
from reid_light.step5_matcher_gallery import MatchIdentityGallery


def assess_release_pose(track: Tracklet, threshold: float) -> str:
    """Check the already-computed wrist poses in the half-second around a putative release."""
    release = track.metadata.get("release_frame")
    if release is None:
        return "insufficient"
    fps = track.metadata.get("fps", 30)
    fully_observed = []
    for obs in track.observations:
        joints = obs.keypoints_xyc
        if obs.is_occluded or joints is None or len(joints) < 13 or abs(obs.frame_idx-release) > .5*fps:
            continue
        # Close-ups cut off the hips. Full-body pose estimates on these can put both
        # hands near the waist even when the player is holding the ball overhead.
        x1, y1, x2, y2 = obs.bbox_xyxy
        frame_height = track.metadata.get("frame_height")
        if frame_height and y2-y1 > .58*frame_height and x2-x1 > .8*(y2-y1):
            continue
        heights = []
        for shoulder, wrist, hip in ((5, 9, 11), (6, 10, 12)):
            if min(joints[j, 2] for j in (shoulder, wrist, hip)) < threshold:
                continue
            torso = joints[hip, 1] - joints[shoulder, 1]
            if torso > 8:
                heights.append((joints[shoulder, 1] - joints[wrist, 1]) / torso)
        if heights and max(heights) >= 0:
            return "raised_wrist"
        if len(heights) == 2:
            fully_observed.append((obs.frame_idx, max(heights)))
    if len(fully_observed) >= 3:
        frames = [f for f, _ in fully_observed]
        if (max(frames)-min(frames) >= .15*fps and min(abs(f-release) for f in frames) <= .15*fps
                and max(h for _, h in fully_observed) < -.25):
            return "both_wrists_low"
    return "insufficient"


class LightHighlightIdentityPipeline:
    """Orchestrates track cleaning, team clustering, jersey OCR, OSNet ReID, and gallery matching."""

    def __init__(
        self,
        cfg: PipelineConfig | None = None,
        *,
        legibility_ckpt: str | Path | None = None,
        parseq_ckpt: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.device = device
        ckpt_dir = Path(self.cfg.paths.checkpoints_dir)
        leg_path = legibility_ckpt or (ckpt_dir / "legibility_mbv3.pt")
        ocr_path = parseq_ckpt or (ckpt_dir / "parseq_ebard_jnr.pt")

        self.detector = EBARDDetectorTracker(self.cfg.step0_detection, device=device)
        self.cleaner = TrackletCleaner(self.cfg.step1_clean, device=device)
        self.team_clusterer = MatchTeamClusterer(self.cfg.step2_team, device=device)
        self.jersey_recognizer = TrackletJerseyRecognizer(
            self.cfg.step3_jnr,
            legibility_ckpt=leg_path,
            parseq_ckpt=ocr_path,
            device=device,
        )
        self.reid_extractor = TrackletAppearanceExtractor(
            self.cfg.step4_reid,
            weights_dir=ckpt_dir,
            device=device,
        )

    def process_match_tracklets(
        self,
        match_id: str,
        raw_tracklets_by_clip: dict[str, Sequence[Tracklet]],
        *,
        already_cropped_torso: bool = False,
        allowed_match_colors: Iterable[str] | None = None,
        roster_by_team: dict[int, Iterable[str]] | None = None,
        verified_identities: dict[str, tuple[str, str]] | None = None,
        scorers_only: bool = False,
    ) -> MatchIdentityGallery:
        """Run Steps 1–5, optionally with manually verified (team color, jersey) tracks."""
        verified = verified_identities or {}
        if verified and not set(verified).issubset(
            {track.track_uid for clips in raw_tracklets_by_clip.values() for track in clips
             if not scorers_only or track.is_target_scorer}
        ):
            raise ValueError("A verified identity refers to a missing tracklet")
        all_clean_tracklets: list[Tracklet] = []
        global_cannot_link: set[tuple[str, str]] = set()
        role_model = Path(__file__).resolve().parents[1] / "configs" / "role_context.npz"
        role_weights = None
        if role_model.is_file():
            with np.load(role_model, allow_pickle=False) as weights:
                role_weights = dict(weights)

        # Step 1: Per-clip overlap calculation, quality/pose torso extraction, and ID-switch splitting
        for _, clip_tracks in sorted(raw_tracklets_by_clip.items()):
            clip_list = list(clip_tracks)
            if scorers_only and not any(t.is_target_scorer for t in clip_list):
                continue
            self.cleaner.annotate_clip_overlaps(clip_list)
            context = []
            if scorers_only:
                context = [t for t in clip_list if not t.is_target_scorer]
                clip_list = [t for t in clip_list if t.is_target_scorer]
            self.cleaner.populate_quality_and_torso(
                clip_list, already_cropped_torso=already_cropped_torso
            )
            split_tracks: list[Tracklet] = []
            for t in clip_list:
                if t.is_target_scorer and "release_frame" in t.metadata:
                    pose = assess_release_pose(t, self.cfg.step1_clean.keypoint_conf_threshold)
                    t.metadata["release_pose"] = pose
                    if pose == "both_wrists_low":
                        t.is_target_scorer = False
                if t.track_uid in verified:
                    split_tracks.append(t)
                else:
                    split_tracks.extend(self.cleaner.split_on_id_switch(t))
            if scorers_only:
                split_tracks = [t for t in split_tracks if t.is_target_scorer]

            # Recompute cannot-link pairs on split sub-tracklets
            clip_cl = self.cleaner.annotate_clip_overlaps(split_tracks)
            global_cannot_link.update(clip_cl)
            role_tracks = split_tracks + context
            dimensions = {(t.metadata.get("frame_width"), t.metadata.get("frame_height")) for t in role_tracks}
            if role_weights is not None and len(dimensions) == 1:
                width, height = next(iter(dimensions))
                if width and height:
                    annotate_role_context(role_tracks, (width, height), role_weights)
            all_clean_tracklets.extend(split_tracks)

        # Step 2: Match-level team clustering
        team_preds = self.team_clusterer.fit_predict_match(
            all_clean_tracklets,
            allowed_match_colors=allowed_match_colors,
        )
        team_by_color = {tp.color_name: tp.team_id for tp in team_preds.values() if tp.team_id is not None}
        for uid, (color, number) in verified.items():
            if color not in team_by_color or normalize_jersey_label(number) is None:
                raise ValueError(f"Cannot resolve verified identity {uid}: {color} #{number}")
            team_preds[uid] = TeamPrediction(team_by_color[color], color, 1.0)
        team_id_map = {uid: tp.team_id for uid, tp in team_preds.items()}

        # Step 3: Tracklet-level legibility gate + PARSeq jersey number consolidation
        player_tracks = [
            t for t in all_clean_tracklets
            if team_preds.get(t.track_uid) is not None and not team_preds[t.track_uid].is_referee
        ]
        number_preds = self.jersey_recognizer.predict_tracklets(
            [t for t in player_tracks if t.track_uid not in verified],
            team_ids=team_id_map,
            cannot_link=global_cannot_link,
            roster_by_team=roster_by_team,
        )

        for uid, (_, number) in verified.items():
            number_preds[uid] = NumberPrediction(normalize_jersey_label(number), confidence=1.0)

        # Step 4: Dual-region appearance features (computed for all player tracks so anchors have prototypes)
        appearances = self.reid_extractor.extract_tracklets(player_tracks)

        # Step 5: Two-Pass global anchor gallery + constrained dual-threshold matching + review clusters
        gallery = MatchIdentityGallery(match_id=match_id, cfg=self.cfg.step5_gallery)
        gallery.resolve_all(
            all_clean_tracklets,
            teams=team_preds,
            numbers=number_preds,
            appearances=appearances,
            cannot_link=global_cannot_link,
            verified_track_uids=frozenset(verified),
        )
        return gallery

    @staticmethod
    def export_gallery_report(
        gallery: MatchIdentityGallery,
        output_json: str | Path,
        *,
        scorer_clip_ids: Iterable[str] = (),
    ) -> dict:
        """Export resolved player archive, scorer events, and pending review queue to JSON."""
        players_out = []
        for pid, prof in sorted(gallery.profiles.items()):
            players_out.append(
                {
                    "player_id": pid,
                    "team_id": prof.team_id,
                    "color_name": prof.color_name,
                    "jersey_number": prof.jersey_number,
                    "anchor_tracks": prof.anchor_track_uids,
                    "assigned_tracks": prof.assigned_track_uids,
                }
            )

        scorers_out = []
        for uid, t in sorted(gallery.tracklets.items()):
            if not t.is_target_scorer:
                continue
            dec: AssignmentDecision | None = gallery.decisions.get(uid)
            scorers_out.append(
                {
                    "clip_id": t.clip_id,
                    "track_uid": uid,
                    "status": dec.status if dec else "unknown",
                    "player_id": dec.player_id if dec else None,
                    "team_id": dec.team_id if dec else None,
                    "jersey_number": dec.jersey_number if dec else None,
                    "pending_cluster_id": dec.pending_cluster_id if dec else None,
                    "best_distance": dec.best_distance if dec else None,
                    "margin": dec.margin if dec else None,
                    "reason": dec.reason if dec else "",
                }
            )

        rejected_by_pose = {t.clip_id for t in gallery.tracklets.values()
                            if t.metadata.get("release_pose") == "both_wrists_low"}
        missing_clips = set(scorer_clip_ids) - {item["clip_id"] for item in scorers_out}
        for clip_id in sorted(missing_clips):
            scorers_out.append(
                {
                    "clip_id": clip_id,
                    "track_uid": None,
                    "status": "scorer_not_found",
                    "player_id": None,
                    "team_id": None,
                    "jersey_number": None,
                    "pending_cluster_id": None,
                    "best_distance": None,
                    "margin": None,
                    "reason": "release_pose_needs_review" if clip_id in rejected_by_pose else "no_scorer_tracklet",
                }
            )
        scorers_out.sort(key=lambda item: item["clip_id"])

        report = {
            "match_id": gallery.match_id,
            "stats": gallery.summary_stats(),
            "players": players_out,
            "scorer_assignments": scorers_out,
            "pending_clusters": gallery.pending_clusters,
            "decisions": {u: asdict(d) for u, d in sorted(gallery.decisions.items())},
            "track_sources": {
                uid: {
                    "clip_id": track.clip_id,
                    "raw_track_id": track.raw_track_id,
                    "split_from_uid": track.split_from_uid,
                    "start_frame": track.start_frame,
                    "end_frame": track.end_frame,
                    "review_referee": track.metadata.get("review_referee", False),
                    "referee_context_median": track.metadata.get("referee_context_median"),
                }
                for uid, track in sorted(gallery.tracklets.items())
            },
        }
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
