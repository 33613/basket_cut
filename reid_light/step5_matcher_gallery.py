"""Step 5: Two-Pass Global Anchor Gallery, Dual-Threshold ReID Assignment, and Human Review Queue.

Implements "better left unassigned than misassigned" (混人不如不分配):
- Pass 1 (Global Anchor Building): scans ALL clips of the match first and builds ``PlayerProfile``
  anchors keyed by ``(match_id, team_id, jersey_number)`` from confident number predictions,
  respecting ``cannot_link`` constraints.
- Pass 2 (Constrained Appearance Matching): for every unnumbered tracklet, restricts candidates
  to **same team** AND **no cannot-link overlap** with any tracklet already in that profile.
  Accepts ONLY when ``best_dist <= T_abs`` AND ``second_dist - best_dist >= T_margin``.
- Pass 3 (Pending Review Mini-Clustering + Cascading Manual Confirmation): groups remaining
  unassigned tracklets into conservative same-team mini-clusters so the user confirms whole
  clusters in a few clicks, automatically re-running Pass 2 after each manual confirmation!
"""

from __future__ import annotations

from collections import defaultdict
from heapq import heappop, heappush
from typing import Sequence

import numpy as np

from reid_light.config import Step5GalleryConfig
from reid_light.kpr import kpr_pair_distances, pool_kpr_parts
from reid_light.schemas import (
    AppearanceRepresentation,
    AssignmentDecision,
    NumberPrediction,
    PlayerProfile,
    TeamPrediction,
    Tracklet,
    normalize_jersey_label,
)
from reid_light.step4_appearance_reid import l2_normalize


def track_to_profile_distance(
    rep: AppearanceRepresentation,
    profile: PlayerProfile,
) -> float:
    """Set-to-set distance combining centroid stability and best-view alignment."""
    if profile.centroid_embedding is None or profile.prototype_embeddings is None:
        return 1.0
    if rep.part_visibility is not None and profile.centroid_visibility is not None:
        if rep.frame_part_visibility is None or profile.prototype_visibility is None:
            return 1.0
        d_centroid = float(
            kpr_pair_distances(
                rep.embedding[None],
                rep.part_visibility[None],
                profile.centroid_embedding[None],
                profile.centroid_visibility[None],
            )[0, 0]
        )
        dist_mat = kpr_pair_distances(
            rep.frame_embeddings,
            rep.frame_part_visibility,
            profile.prototype_embeddings,
            profile.prototype_visibility,
        )
        best_per_query = np.min(dist_mat, axis=1)
        k = min(2, len(best_per_query))
        d_pair = float(np.mean(np.sort(best_per_query)[:k]))
        return float(0.50 * d_centroid + 0.50 * d_pair)
    d_centroid = 1.0 - float(np.dot(rep.embedding, profile.centroid_embedding))
    # Pairwise cosine similarity between query top frames and gallery prototypes
    sim_mat = rep.frame_embeddings @ profile.prototype_embeddings.T  # (Kq, Mp)
    best_per_query = np.max(sim_mat, axis=1)
    k = min(2, len(best_per_query))
    top_sim = float(np.mean(np.sort(best_per_query)[-k:]))
    d_pair = 1.0 - top_sim
    return float(0.50 * d_centroid + 0.50 * d_pair)


def track_to_track_distance(
    rep_a: AppearanceRepresentation,
    rep_b: AppearanceRepresentation,
) -> float:
    if rep_a.part_visibility is not None and rep_b.part_visibility is not None:
        if rep_a.frame_part_visibility is None or rep_b.frame_part_visibility is None:
            return 1.0
        d_cent = float(
            kpr_pair_distances(
                rep_a.embedding[None],
                rep_a.part_visibility[None],
                rep_b.embedding[None],
                rep_b.part_visibility[None],
            )[0, 0]
        )
        dist_mat = kpr_pair_distances(
            rep_a.frame_embeddings,
            rep_a.frame_part_visibility,
            rep_b.frame_embeddings,
            rep_b.frame_part_visibility,
        )
        return float(0.55 * d_cent + 0.45 * float(np.min(dist_mat)))
    d_cent = 1.0 - float(np.dot(rep_a.embedding, rep_b.embedding))
    sim_mat = rep_a.frame_embeddings @ rep_b.frame_embeddings.T
    top_sim = float(np.max(sim_mat))
    return float(0.55 * d_cent + 0.45 * (1.0 - top_sim))


def _motion_endpoint(observations, *, at_end):
    """Estimate image-plane velocity from observations near one track endpoint."""
    edge, neighbor = observations[-2:][::-1] if at_end else observations[:2]
    delta = edge.timestamp_s - neighbor.timestamp_s
    if not 0.0 < abs(delta) <= 0.25:
        return None
    a = np.asarray(edge.bbox_xyxy)
    b = np.asarray(neighbor.bbox_xyxy)
    size = a[2:] - a[:2]
    if not np.all(np.isfinite([a, b])) or min(size) <= 0 or min(b[2:] - b[:2]) <= 0:
        return None
    center = (a[:2] + a[2:]) * 0.5
    velocity = (center - (b[:2] + b[2:]) * 0.5) / delta
    return edge, neighbor.frame_idx, center, size, velocity


def same_shot_continuations(tracklets: Sequence[Tracklet], max_gap_s: float) -> list[tuple[str, str]]:
    """Find unambiguous, bidirectional motion matches without using player identities."""
    per_clip = defaultdict(list)
    for track in tracklets:
        if len(track.observations) >= 2 and "shot_cut_frames" in track.metadata:
            per_clip[track.match_id, track.clip_id].append(track)
    pairs = []
    for tracks in per_clip.values():
        cuts = set().union(*(t.metadata["shot_cut_frames"] for t in tracks))
        starts, ends = [], []
        for track in tracks:
            obs = sorted(track.observations, key=lambda o: o.frame_idx)
            if any(obs[0].frame_idx < cut <= obs[-1].frame_idx for cut in cuts):
                continue
            start = _motion_endpoint(obs, at_end=False)
            end = _motion_endpoint(obs, at_end=True)
            if start is not None:
                starts.append((track.track_uid, start))
            if end is not None:
                ends.append((track.track_uid, end))
        starts.sort(key=lambda item: item[1][0].frame_idx)
        successors, predecessors = defaultdict(list), defaultdict(list)
        for left, (tail, tail_sample, p, size_p, velocity_p) in ends:
            for right, (head, head_sample, q, size_q, velocity_q) in starts:
                if head.frame_idx <= tail.frame_idx or left == right:
                    continue
                gap = head.timestamp_s - tail.timestamp_s
                if gap > max_gap_s:
                    break
                if gap <= 0 or any(tail_sample < cut <= head_sample for cut in cuts):
                    continue
                height = min(size_p[1], size_q[1])
                if (max(size_p[1], size_q[1]) > 1.35 * height
                        or max(size_p[0], size_q[0]) > 1.8 * min(size_p[0], size_q[0])):
                    continue
                displacement = q - p
                if np.linalg.norm(displacement) > 0.85 * height:
                    continue
                if max(np.linalg.norm(displacement - velocity_p * gap),
                       np.linalg.norm(displacement - velocity_q * gap)) > 0.30 * height:
                    continue
                successors[left].append(right)
                predecessors[right].append(left)
        for left, candidates in sorted(successors.items()):
            if len(candidates) == 1 and len(predecessors[candidates[0]]) == 1:
                pairs.append((left, candidates[0]))
    return pairs


class MatchIdentityGallery:
    """Stateful match-scoped player identity archive and constrained resolver."""

    def __init__(self, match_id: str, cfg: Step5GalleryConfig | None = None) -> None:
        self.match_id = match_id
        self.cfg = cfg or Step5GalleryConfig()
        self.tracklets: dict[str, Tracklet] = {}
        self.teams: dict[str, TeamPrediction] = {}
        self.numbers: dict[str, NumberPrediction] = {}
        self.appearances: dict[str, AppearanceRepresentation] = {}
        self.cannot_link: set[tuple[str, str]] = set()
        self.profiles: dict[str, PlayerProfile] = {}
        self.decisions: dict[str, AssignmentDecision] = {}
        self.pending_clusters: dict[str, list[str]] = {}
        self._review_reasons: dict[str, str] = {}
        self._confirmation_appearances: dict[str, AppearanceRepresentation] | None = None

    @staticmethod
    def make_player_id(match_id: str, team_id: int, jersey_number: str) -> str:
        return f"{match_id}:T{team_id}:#{jersey_number}"

    def _has_conflict(self, uid: str, existing_uids: Sequence[str]) -> bool:
        t_cand = self.tracklets.get(uid)
        for other in existing_uids:
            pair = (uid, other) if uid < other else (other, uid)
            if pair in self.cannot_link:
                return True
            # Also check same-clip overlapping frame intervals
            t_other = self.tracklets.get(other)
            if (
                t_cand is not None
                and t_other is not None
                and t_cand.clip_id == t_other.clip_id
                and bool(t_cand.frame_set & t_other.frame_set)
            ):
                return True
        return False

    def _refresh_profile_prototypes(
        self, profile: PlayerProfile, *, appearances: dict[str, AppearanceRepresentation] | None = None,
    ) -> None:
        source = self.appearances if appearances is None else appearances
        all_vecs: list[np.ndarray] = []
        all_vis: list[np.ndarray] = []
        best_thumb = profile.best_thumbnail_rgb
        best_qual = -1.0

        for uid in profile.anchor_track_uids:
            rep = source.get(uid)
            if rep is not None:
                for vec in rep.frame_embeddings:
                    all_vecs.append(vec)
                if rep.frame_part_visibility is not None:
                    for vis in rep.frame_part_visibility:
                        all_vis.append(vis)
            t = self.tracklets.get(uid)
            if appearances is None and t is not None:
                for obs in t.clean_observations():
                    if obs.crop_rgb is not None and obs.quality_score > best_qual:
                        best_qual = obs.quality_score
                        best_thumb = obs.crop_rgb

        profile.best_thumbnail_rgb = best_thumb
        if not all_vecs:
            return

        stacked = np.stack(all_vecs, axis=0)
        limit = self.cfg.max_prototypes_per_player
        if all_vis and len(all_vis) == len(all_vecs):
            stacked_vis = np.stack(all_vis, axis=0).astype(np.float32)
            centroid, centroid_vis = pool_kpr_parts(stacked, stacked_vis)
            if len(stacked) <= limit:
                protos = stacked
                proto_vis = stacked_vis
            else:
                chosen = [0]
                while len(chosen) < limit:
                    dists = kpr_pair_distances(
                        stacked, stacked_vis, stacked[chosen], stacked_vis[chosen],
                    )
                    min_dist_to_chosen = np.min(dists, axis=1)
                    min_dist_to_chosen[chosen] = -1.0
                    chosen.append(int(np.argmax(min_dist_to_chosen)))
                protos = stacked[chosen]
                proto_vis = stacked_vis[chosen]
            profile.prototype_embeddings = protos.astype(np.float32)
            profile.centroid_embedding = centroid
            profile.prototype_visibility = proto_vis.astype(np.float32)
            profile.centroid_visibility = centroid_vis
            return

        centroid = l2_normalize(np.mean(stacked, axis=0)).astype(np.float32)

        # Farthest-point / diverse high-quality prototype selection up to max_prototypes_per_player
        if len(stacked) <= limit:
            protos = stacked
        else:
            chosen = [0]
            while len(chosen) < limit:
                sims = stacked @ stacked[chosen].T  # (N, len(chosen))
                max_sim_to_chosen = np.max(sims, axis=1)
                max_sim_to_chosen[chosen] = np.inf
                chosen.append(int(np.argmin(max_sim_to_chosen)))
            protos = stacked[chosen]

        profile.prototype_embeddings = protos.astype(np.float32)
        profile.centroid_embedding = centroid
        profile.prototype_visibility = None
        profile.centroid_visibility = None

    def resolve_all(
        self,
        tracklets: Sequence[Tracklet],
        teams: dict[str, TeamPrediction],
        numbers: dict[str, NumberPrediction],
        appearances: dict[str, AppearanceRepresentation],
        *,
        cannot_link: set[tuple[str, str]] | None = None,
        verified_track_uids: frozenset[str] = frozenset(),
        review_reasons: dict[str, str] | None = None,
        confirmation_appearances: dict[str, AppearanceRepresentation] | None = None,
    ) -> dict[str, AssignmentDecision]:
        """Run full Two-Pass resolution + Pending Review clustering across the match."""
        self.tracklets = {t.track_uid: t for t in tracklets}
        self.teams = dict(teams)
        self.numbers = dict(numbers)
        self.appearances = dict(appearances)
        self._review_reasons = dict(review_reasons or {})
        self._confirmation_appearances = (
            dict(confirmation_appearances) if confirmation_appearances is not None else None
        )
        self.cannot_link = {
            (a, b) if a < b else (b, a) for a, b in (cannot_link or set()) if a != b
        }
        self.profiles.clear()
        self.decisions.clear()
        self.pending_clusters.clear()

        # --- PASS 1: Register confident (team_id, jersey_number) anchors ---
        # Sort by number confidence descending so conflicts favor strongest evidence
        anchor_candidates = [
            t.track_uid
            for t in tracklets
            if t.track_uid not in self._review_reasons
            and teams.get(t.track_uid) is not None
            and not teams[t.track_uid].is_referee
            and teams[t.track_uid].team_id is not None
            and numbers.get(t.track_uid) is not None
            and numbers[t.track_uid].number is not None
        ]
        anchor_candidates.sort(key=lambda u: (u in verified_track_uids, numbers[u].confidence), reverse=True)

        for uid in anchor_candidates:
            team_pred = teams[uid]
            num_pred = numbers[uid]
            assert team_pred.team_id is not None and num_pred.number is not None
            pid = self.make_player_id(self.match_id, team_pred.team_id, num_pred.number)

            profile = self.profiles.get(pid)
            if profile is None:
                profile = PlayerProfile(
                    player_id=pid,
                    match_id=self.match_id,
                    team_id=team_pred.team_id,
                    jersey_number=num_pred.number,
                    color_name=team_pred.color_name,
                    anchor_track_uids=[uid],
                )
                self.profiles[pid] = profile
            else:
                if self._has_conflict(uid, profile.anchor_track_uids):
                    # Simultaneous conflicting track claiming same number -> demote to Pass 2
                    continue
                profile.anchor_track_uids.append(uid)

            self.decisions[uid] = AssignmentDecision(
                track_uid=uid,
                status="manual" if uid in verified_track_uids else "anchor",
                player_id=pid,
                team_id=team_pred.team_id,
                jersey_number=num_pred.number,
                best_distance=0.0,
                reason=("verified_reference" if uid in verified_track_uids
                        else f"confident_jersey_number (p={num_pred.confidence:.2f})"),
            )

        for prof in self.profiles.values():
            self._refresh_profile_prototypes(prof)

        # Mark referees explicitly
        for t in tracklets:
            tp = teams.get(t.track_uid)
            if tp is not None and tp.is_referee:
                self.decisions[t.track_uid] = AssignmentDecision(
                    track_uid=t.track_uid,
                    status="referee_filtered",
                    reason="non_player_or_referee",
                )

        # --- PASS 2 & PASS 3: Constrained ReID matching + Pending Review clustering ---
        self._run_pass2_and_pass3()
        return dict(self.decisions)

    def _run_pass2_and_pass3(self) -> None:
        """Match unresolved player tracklets against same-team profiles and cluster leftovers."""
        if self.cfg.use_same_shot_continuity and self._confirmation_appearances is None:
            self._assign_same_shot_continuations()
        unresolved = [
            uid
            for uid in self.tracklets
            if self.decisions.get(uid) is None
            or self.decisions[uid].status == "pending_review"
        ]

        # Clear previous pending clusters before recomputing
        self.pending_clusters.clear()
        still_pending_by_team: dict[int, list[str]] = defaultdict(list)
        proposed_assignments: list[AssignmentDecision] = []
        confirmation_profiles = {}
        if self._confirmation_appearances is not None:
            for pid, profile in self.profiles.items():
                reference = PlayerProfile(
                    pid, profile.match_id, profile.team_id, profile.jersey_number,
                    anchor_track_uids=profile.anchor_track_uids,
                )
                self._refresh_profile_prototypes(reference, appearances=self._confirmation_appearances)
                confirmation_profiles[pid] = reference

        for uid in sorted(unresolved):
            team_pred = self.teams.get(uid)
            if uid in self._review_reasons:
                cid = f"PENDING-GATE-{uid}"
                self.pending_clusters[cid] = [uid]
                self.decisions[uid] = AssignmentDecision(
                    uid, "pending_review", team_id=team_pred.team_id if team_pred else None,
                    pending_cluster_id=cid, reason=self._review_reasons[uid],
                )
                continue
            if team_pred is None or team_pred.team_id is None:
                cid = f"PENDING-UNKNOWN-{uid}"
                self.pending_clusters[cid] = [uid]
                self.decisions[uid] = AssignmentDecision(
                    track_uid=uid,
                    status="pending_review",
                    pending_cluster_id=cid,
                    reason="unknown_team",
                )
                continue
            team_id = team_pred.team_id
            rep = self.appearances.get(uid)
            if rep is None:
                self.decisions[uid] = AssignmentDecision(
                    track_uid=uid,
                    status="pending_review",
                    team_id=team_id,
                    reason="no_clean_appearance_frames",
                )
                still_pending_by_team[team_id].append(uid)
                continue

            # Filter profiles to SAME TEAM and NO CANNOT-LINK CONFLICT
            compatible_profiles = [
                prof
                for prof in self.profiles.values()
                if prof.team_id == team_id
                and prof.prototype_embeddings is not None
                and not self._has_conflict(uid, prof.all_track_uids)
            ]

            if not compatible_profiles:
                self.decisions[uid] = AssignmentDecision(
                    track_uid=uid,
                    status="pending_review",
                    team_id=team_id,
                    reason="no_compatible_same_team_anchors",
                )
                still_pending_by_team[team_id].append(uid)
                continue

            ranked = sorted(
                ((prof.player_id, track_to_profile_distance(rep, prof)) for prof in compatible_profiles),
                key=lambda kv: kv[1],
            )
            best_pid, best_d = ranked[0]
            second_d = ranked[1][1] if len(ranked) > 1 else None
            margin = (second_d - best_d) if second_d is not None else None

            if len(ranked) == 1:
                strict_thresh = self.cfg.abs_cosine_dist_threshold * self.cfg.single_candidate_scale
                accepted = best_d <= strict_thresh
                reject_reason = f"single_candidate_dist_above_{strict_thresh:.3f}"
            else:
                assert margin is not None
                if best_d > self.cfg.abs_cosine_dist_threshold:
                    accepted = False
                    reject_reason = f"distance_{best_d:.3f}_above_threshold_{self.cfg.abs_cosine_dist_threshold:.3f}"
                elif margin < self.cfg.min_rival_margin:
                    accepted = False
                    reject_reason = f"ambiguous_margin_{margin:.3f}_below_{self.cfg.min_rival_margin:.3f}"
                else:
                    accepted = True
                    reject_reason = ""

            reason = "passed_same_team_dual_threshold"
            if self.cfg.use_ocr_assisted_reid:
                hint = self._corroborating_number(uid)
                target_number = self.profiles[best_pid].jersey_number
                if hint is not None and hint != target_number and accepted:
                    accepted = False
                    reject_reason = "conflicting_ocr_and_appearance"
                elif accepted and margin is None and hint is None:
                    accepted = False
                    reject_reason = "single_candidate_needs_ocr_confirmation"
                elif (not accepted and hint == target_number and margin is not None
                      and margin >= self.cfg.assisted_min_appearance_margin
                      and best_d <= self.cfg.assisted_max_distance):
                    accepted = True
                    reason = "agreeing_ocr_and_appearance"

            if self.cfg.use_verified_multiclip_reid and not accepted:
                reference_match = self._match_verified_clips(uid, rep, compatible_profiles)
                if reference_match is not None:
                    best_pid, best_d, second_d = reference_match
                    margin = second_d - best_d if second_d is not None else None
                    accepted = True
                    reason = "two_verified_reference_clips"

            if accepted and self._confirmation_appearances is not None:
                reject_reason = self._appearance_confirmation_rejection(
                    uid, best_pid, compatible_profiles, confirmation_profiles,
                )
                accepted = reject_reason is None
                reason = "independent_appearance_agreement"

            if accepted:
                target_prof = self.profiles[best_pid]
                proposed_assignments.append(AssignmentDecision(
                    track_uid=uid,
                    status="auto_reid",
                    player_id=best_pid,
                    team_id=team_id,
                    jersey_number=target_prof.jersey_number,
                    best_distance=best_d,
                    second_distance=second_d,
                    margin=margin,
                    reason=reason,
                    candidate_rankings=ranked[:5],
                ))
            else:
                self.decisions[uid] = AssignmentDecision(
                    track_uid=uid,
                    status="pending_review",
                    team_id=team_id,
                    best_distance=best_d,
                    second_distance=second_d,
                    margin=margin,
                    reason=reject_reason or "",
                    candidate_rankings=ranked[:5],
                )
                still_pending_by_team[team_id].append(uid)

        # Resolve simultaneous claims only after all candidates have seen the same gallery.
        # A weak claim cannot remove a candidate from another track's appearance ranking.
        source_priority = {"agreeing_ocr_and_appearance": 0, "two_verified_reference_clips": 1}
        proposed_assignments.sort(key=lambda d: (
            source_priority.get(d.reason, 2),
            -(d.margin if d.margin is not None else -1.0),
            d.best_distance,
            d.track_uid,
        ))
        for decision in proposed_assignments:
            uid = decision.track_uid
            profile = self.profiles[decision.player_id]
            if self._has_conflict(uid, profile.all_track_uids):
                decision.status = "pending_review"
                decision.player_id = None
                decision.jersey_number = None
                decision.reason = "same_time_stronger_appearance_claim"
                still_pending_by_team[profile.team_id].append(uid)
            else:
                profile.assigned_track_uids.append(uid)
            self.decisions[uid] = decision

        # --- PASS 3: Pre-cluster pending tracklets per team (complete-link, respecting cannot-link) ---
        for team_id, p_uids in sorted(still_pending_by_team.items()):
            clusters = self._cluster_pending_tracks(p_uids)
            for c_idx, members in enumerate(clusters):
                cid = f"PENDING-T{team_id}-C{c_idx:03d}"
                self.pending_clusters[cid] = members
                for u in members:
                    self.decisions[u].pending_cluster_id = cid

    def _appearance_confirmation_rejection(self, uid, best_pid, profiles, reference_profiles):
        """The second encoder must rank the same winner against the same rival set."""
        query = self._confirmation_appearances.get(uid)
        references = [reference_profiles[p.player_id] for p in profiles]
        if (query is None or len(references) < 2
                or any(p.prototype_embeddings is None for p in references)):
            return "appearance_confirmation_missing_rival_or_features"
        ranked = sorted((track_to_profile_distance(query, p), p.player_id) for p in references)
        distance, winner = ranked[0]
        margin = ranked[1][0] - distance
        if (winner != best_pid or not np.isfinite(distance) or not np.isfinite(margin)
                or distance > self.cfg.abs_cosine_dist_threshold or margin < 0.005):
            return "independent_appearance_disagreement"
        return None

    def _assign_same_shot_continuations(self) -> None:
        sources = {uid: d.player_id for uid, d in self.decisions.items()
                   if d.player_id is not None and d.status in {"anchor", "manual"}}
        if not sources:
            return
        proposals = defaultdict(dict)
        for pair in same_shot_continuations(list(self.tracklets.values()), self.cfg.continuity_max_gap_s):
            for source, target in (pair, pair[::-1]):
                if source in sources:
                    proposals[target][sources[source]] = source
        for uid, candidates in sorted(proposals.items()):
            if uid in self._review_reasons:
                continue
            current = self.decisions.get(uid)
            if len(candidates) != 1 or (current is not None and current.status != "pending_review"):
                continue
            pid, source = next(iter(candidates.items()))
            profile = self.profiles[pid]
            team = self.teams.get(uid)
            if team is None or team.is_referee or team.team_id != profile.team_id:
                continue
            number = self.numbers.get(uid)
            if number is not None:
                hint = number.number or self._corroborating_number(uid)
                if hint is not None and hint != profile.jersey_number:
                    continue
            left, right = self.appearances.get(source), self.appearances.get(uid)
            if left is None or right is None:
                continue
            distance = track_to_track_distance(left, right)
            if (not np.isfinite(distance) or distance > self.cfg.continuity_max_appearance_distance
                    or self._has_conflict(uid, profile.all_track_uids)):
                continue
            profile.assigned_track_uids.append(uid)
            self.decisions[uid] = AssignmentDecision(
                track_uid=uid, status="auto_reid", player_id=pid,
                team_id=profile.team_id, jersey_number=profile.jersey_number, best_distance=distance,
                reason=f"same_shot_continuation_from:{source}",
            )

    def _match_verified_clips(self, uid, query, profiles):
        """Accept when two distinct verified clips support a match and nearest evidence has a clear lead."""
        nearest = []
        for profile in profiles:
            clip_scores = {}
            for anchor in profile.anchor_track_uids:
                track, reference = self.tracklets.get(anchor), self.appearances.get(anchor)
                if (track is None or reference is None or self.decisions[anchor].status != "manual"
                        or track.clip_id == self.tracklets[uid].clip_id):
                    continue
                distance = track_to_track_distance(query, reference)
                clip_scores[track.clip_id] = min(clip_scores.get(track.clip_id, float("inf")), distance)
            distances = sorted(clip_scores.values())
            if distances:
                nearest.append((distances[0], profile.player_id, distances[1:2]))
        if not nearest:
            return None
        nearest.sort()
        best, player, second_reference = nearest[0]
        rival = nearest[1][0] if len(nearest) > 1 else None
        limit = self.cfg.verified_second_distance_limit if rival is not None else self.cfg.verified_single_player_limit
        hint = self._corroborating_number(uid)
        if hint is not None and hint != self.profiles[player].jersey_number:
            return None
        if not second_reference or second_reference[0] > limit:
            return None
        if rival is not None and rival - best < self.cfg.verified_min_margin:
            return None
        return player, best, rival

    def _corroborating_number(self, uid: str) -> str | None:
        prediction = self.numbers.get(uid)
        if (not prediction or not prediction.posterior
                or prediction.abstain_reason == "same_frame_same_team_duplicate_number"):
            return None
        number = max(prediction.posterior, key=prediction.posterior.get)
        score = prediction.posterior[number]
        rival = max((p for n, p in prediction.posterior.items() if n != number), default=0.0)
        if score < self.cfg.assisted_min_ocr_score or score - rival < self.cfg.assisted_min_ocr_margin:
            return None
        frames = [r.frame_idx for r in prediction.frame_readings if r.weight > 0 and r.top_number == number]
        return number if frames and max(frames) - min(frames) >= 2 else None

    def _cluster_pending_tracks(self, uids: list[str]) -> list[list[str]]:
        """Complete linkage with forbidden pairs. Score each track pair only once."""
        groups = {i: [uid] for i, uid in enumerate(uids)}
        neighbors = {i: {} for i in groups}
        heap = []

        def add_edge(i, j, distance):
            neighbors[i][j] = neighbors[j][i] = distance
            # Match historical tie ordering: later index pair wins equal distances.
            heappush(heap, (distance, -min(i, j), -max(i, j)))

        for i, uid in enumerate(uids):
            left = self.appearances.get(uid)
            if left is None:
                continue
            for j in range(i + 1, len(uids)):
                other = uids[j]
                right = self.appearances.get(other)
                if right is None or self._has_conflict(uid, [other]):
                    continue
                distance = track_to_track_distance(left, right)
                if distance <= self.cfg.pending_cluster_dist:
                    add_edge(i, j, distance)
        while heap:
            distance, neg_i, neg_j = heappop(heap)
            i, j = -neg_i, -neg_j
            if i not in neighbors or neighbors[i].get(j) != distance:
                continue
            groups[i].extend(groups.pop(j))
            # A merged cluster may join k only if both children were compatible with k.
            common = {k: max(neighbors[i][k], neighbors[j][k])
                      for k in neighbors[i].keys() & neighbors[j].keys()}
            for k in list(neighbors[j]):
                del neighbors[k][j]
            del neighbors[j]
            for k in list(neighbors[i]):
                del neighbors[k][i]
            neighbors[i].clear()
            for k, d in common.items():
                add_edge(i, k, d)
        return list(groups.values())

    def _remove_pending_member(self, uid: str) -> None:
        cid = self.decisions[uid].pending_cluster_id
        if cid is not None:
            members = self.pending_clusters[cid]
            members.remove(uid)
            if not members:
                del self.pending_clusters[cid]

    def mark_pending_non_player(self, uid: str) -> None:
        """Record a human-confirmed non-player without adding to any identity profile."""
        if self.decisions[uid].status != "pending_review":
            raise ValueError(f"轨迹 {uid} 已处理")
        self._remove_pending_member(uid)
        self.teams[uid] = TeamPrediction(None, is_referee=True)
        self.tracklets[uid].is_target_scorer = False
        self.decisions[uid] = AssignmentDecision(
            uid, "referee_filtered", reason="confirmed_non_player",
        )

    def assign_manual(
        self,
        target_uid_or_cluster_id: str,
        *,
        team_id: int,
        jersey_number: str,
        cascade_rematch: bool = True,
    ) -> dict[str, AssignmentDecision]:
        """Assign a pending tracklet OR an entire pending mini-cluster to (team_id, jersey_number).

        Immediately adds the confirmed tracklet's appearance templates into that player's
        gallery and optionally triggers cascading Pass 2 re-matching on remaining pending tracks!
        """
        norm_num = normalize_jersey_label(jersey_number)
        if norm_num is None:
            raise ValueError(f"无效球衣号码：{jersey_number!r}")
        if team_id not in (0, 1):
            raise ValueError(f"无效队伍编号：{team_id!r}")

        if target_uid_or_cluster_id in self.pending_clusters:
            target_uids = list(self.pending_clusters[target_uid_or_cluster_id])
        elif target_uid_or_cluster_id in self.tracklets:
            target_uids = [target_uid_or_cluster_id]
        else:
            raise KeyError(f"Unknown track_uid or pending_cluster_id: {target_uid_or_cluster_id}")

        pid = self.make_player_id(self.match_id, team_id, norm_num)
        prof = self.profiles.get(pid)
        existing_uids = prof.all_track_uids if prof else []
        for i, uid in enumerate(target_uids):
            if self.decisions[uid].status != "pending_review":
                raise ValueError(f"轨迹 {uid} 已处理")
            if self._has_conflict(uid, existing_uids + target_uids[:i]):
                raise ValueError(f"轨迹 {uid} 与同一球员档案中的轨迹同帧共现")

        if prof is None:
            color_name = next(
                (t.color_name for t in self.teams.values() if t.team_id == team_id and not t.is_referee),
                "unknown",
            )
            prof = PlayerProfile(
                player_id=pid,
                match_id=self.match_id,
                team_id=team_id,
                jersey_number=norm_num,
                color_name=color_name,
            )
            self.profiles[pid] = prof

        for uid in target_uids:
            prof.anchor_track_uids.append(uid)
            self._remove_pending_member(uid)
            self.decisions[uid] = AssignmentDecision(
                track_uid=uid,
                status="manual",
                player_id=pid,
                team_id=team_id,
                jersey_number=norm_num,
                best_distance=0.0,
                reason="confirmed_by_user",
            )

        self._refresh_profile_prototypes(prof)
        if cascade_rematch:
            self._run_pass2_and_pass3()
        return dict(self.decisions)

    def summary_stats(self) -> dict[str, int]:
        counts = defaultdict(int)
        for d in self.decisions.values():
            counts[d.status] += 1
        return {
            "total_tracklets": len(self.decisions),
            "registered_players": len(self.profiles),
            "anchor": counts["anchor"],
            "auto_reid": counts["auto_reid"],
            "same_shot_continuation": sum(
                d.reason.startswith("same_shot_continuation_from:") for d in self.decisions.values()
            ),
            "manual": counts["manual"],
            "pending_review_tracks": counts["pending_review"],
            "pending_review_clusters": len(self.pending_clusters),
            "referee_filtered": counts["referee_filtered"],
        }
