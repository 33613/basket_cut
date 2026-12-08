"""Pure-CPU unit tests verifying every core algorithmic contract of reid_light."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from reid_light.config import Step1CleanConfig, Step3JNRConfig, Step5GalleryConfig
from reid_light.schemas import (
    AppearanceRepresentation,
    FrameObservation,
    NumberPrediction,
    TeamPrediction,
    Tracklet,
    normalize_jersey_label,
)
from reid_light.step1_track_clean import TrackletCleaner
from reid_light.step2_team_cluster import MatchTeamClusterer
from reid_light.step3_jersey_ocr import aggregate_tracklet_number_probabilities
from reid_light.step4_appearance_reid import l2_normalize
from reid_light.step5_matcher_gallery import MatchIdentityGallery, same_shot_continuations


def _solid_crop(rgb: tuple[int, int, int], h: int = 96, w: int = 48) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = rgb
    # Add a crisp white/gray stripe so Laplacian sharpness > min_sharpness_laplacian
    img[h // 3 : h // 3 + 6, w // 4 : 3 * w // 4] = (255 - rgb[0], 255 - rgb[1], 255 - rgb[2])
    return img


def test_normalize_jersey_preserves_double_zero_vs_zero():
    assert normalize_jersey_label("00") == "00"
    assert normalize_jersey_label("0") == "0"
    assert normalize_jersey_label(0) == "0"
    assert normalize_jersey_label("08") == "8"
    assert normalize_jersey_label("23") == "23"
    assert normalize_jersey_label("nan") is None
    assert normalize_jersey_label("NaN") is None
    assert normalize_jersey_label("105") is None


def test_m01_cached_ebqwen_keeps_anchors_in_appearance_comparison():
    from unittest.mock import Mock
    import pytest

    from cli.shot_m01 import gallery_with_cached_ebqwen, gallery_with_osnet

    track = Tracklet("shooter", "M01", "M01_001", 1, [
        FrameObservation(f, f / 50, (10, 10, 30, 70)) for f in (5, 8)
    ])
    team = TeamPrediction(0, "yellow")
    siglip = AppearanceRepresentation(np.array([1., 0.]), np.array([[1., 0.]]), np.ones(1))
    osnet = AppearanceRepresentation(np.array([0., 1.]), np.array([[0., 1.]]), np.ones(1))
    baseline = MatchIdentityGallery("M01")
    baseline.resolve_all([track], {"shooter": team}, {}, {"shooter": siglip})
    trace = {"shooter": dict(number="00", answers=["00", "00"], frame_groups=[[5], [8]], abstain_reason=None)}
    saved = dict(
        track_sources={"shooter": dict(clip_id="M01_001", raw_track_id=1, start_frame=5,
                                      end_frame=8, split_from_uid=None)},
        decisions={"shooter": dict(status="anchor", player_id="M01:T0:#00", team_id=0)},
    )
    frozen = gallery_with_cached_ebqwen(baseline, trace, saved)
    extractor = Mock()
    extractor.extract_tracklets.return_value = {"shooter": osnet}
    alternative = gallery_with_osnet(frozen, extractor)
    extractor.extract_tracklets.assert_called_once_with([track])
    assert alternative.appearances["shooter"] is osnet
    assert frozen.appearances["shooter"] is siglip
    assert alternative.teams["shooter"] is team
    assert alternative.profiles["M01:T0:#00"].anchor_track_uids == ["shooter"]

    trace["shooter"]["frame_groups"] = [[5], [5]]
    with pytest.raises(ValueError, match="consensus"):
        gallery_with_cached_ebqwen(baseline, trace, saved)


def test_rim_reanchor_requires_a_unique_observed_downward_crossing():
    from reid_light.shot_selection import infer_rim_crossing

    def rows(start=5., tid=1, ys=(95., 102., 108.), observed=True):
        return [
            dict(source_timestamp_s=start + i * .04,
                 ball_track=dict(ball_track_id=tid, center_xy=[150., y], observed=observed, confirmed=True),
                 rims=[dict(bbox_xyxy=[130., 95., 170., 105.])])
            for i, y in enumerate(ys)
        ]

    assert 5.02 < infer_rim_crossing(rows()) < 5.04
    assert infer_rim_crossing(rows(ys=(108., 102., 95.))) is None
    assert infer_rim_crossing(rows(observed=False)) is None
    assert infer_rim_crossing(rows() + rows(start=6., tid=2)) is None


def test_free_throw_action_filter_preserves_cached_rows_and_excludes_weak_or_invalid_samples():
    from types import SimpleNamespace

    from reid_light.shot_selection import FIELD_SHOT_LABELS, FREE_THROW_LABEL, free_throw_action_rows

    def sample(frame, free_throw, field_shot, **extra):
        return dict(track_id=3, frame_idx=frame, action_candidates=[
            dict(label=FREE_THROW_LABEL, score=free_throw), dict(label=FIELD_SHOT_LABELS[0], score=field_shot),
        ], **extra)

    actions = [sample(73, .7, .3), sample(77, .65, .20), sample(80, .36, .70),
               sample(84, .99, 0., temporal_padding=True), sample(86, .98, 0., proposal_frame_offset=1),
               sample(99, .97, 0.), sample(85, .96, 0.)]
    tracks = [SimpleNamespace(track_id=3, frame_idx=f) for f in (73, 77, 80, 84, 86, 99)]
    options = SimpleNamespace(max_lookback_s=4., min_flight_s=.1, score_threshold=.35)
    filtered, peaks = free_throw_action_rows(tracks, actions, 4., 100, 50., options)
    assert [row["frame_idx"] for row in filtered] == [73, 77]
    assert all(row["action_candidates"][0]["label"] == FREE_THROW_LABEL for row in filtered)
    assert len(actions[0]["action_candidates"]) == 2
    assert peaks[FREE_THROW_LABEL] == [dict(track_id=3, score=.7, source_frame=173)]
    assert peaks[FIELD_SHOT_LABELS[0]][0]["source_frame"] == 180


def test_weighted_free_throw_actions_can_override_ball_only_candidate_without_combining_separate_episodes():
    from reid_light.shot_selection import rank_free_throw_candidates

    link = dict(candidates=[dict(track_id=9, peak_source_time_s=5., ball_evidence=dict(ball_score=.85))])
    ft = dict(track_id=4, peak_source_time_s=4.2, score=.85, peak_score=.88, support_count=2)
    assert rank_free_throw_candidates(link, [], action_weight=.6, min_margin=.1)[1] == "no_supported_free_throw_action"
    assert rank_free_throw_candidates(link, [ft], action_weight=.2, min_margin=.1)[1] == "ball_evidence_retained"
    ranked, reason = rank_free_throw_candidates(link, [ft], action_weight=.6, min_margin=.1)
    assert reason == "supported_free_throw_action" and ranked[0]["track_id"] == 4
    assert ranked[0]["free_throw_ball_score"] == 0.
    assert ranked[0]["peak_score"] == .88
    assert link["candidates"][0]["track_id"] == 9

    same_track_later = dict(link["candidates"][0], track_id=4)
    ranked, _ = rank_free_throw_candidates(dict(candidates=[same_track_later]), [ft], action_weight=.6, min_margin=.1)
    assert ranked[0]["free_throw_ball_score"] == 0.
    same_track_aligned = dict(same_track_later, peak_source_time_s=4.3)
    ranked, _ = rank_free_throw_candidates(dict(candidates=[same_track_aligned]), [ft], action_weight=.6, min_margin=.1)
    assert ranked[0]["free_throw_ball_score"] == .85
    assert rank_free_throw_candidates(link, [dict(ft, score=.65)], action_weight=.6, min_margin=.1)[1] == (
        "ambiguous_free_throw_scores"
    )


def test_free_throw_local_ball_requires_distinct_observations_and_protects_strong_selection():
    from types import SimpleNamespace

    from reid_light.shot_selection import local_free_throw_ball_support, rank_locally_confirmed_free_throws

    fps, window_start = 50, 100
    actor = dict(track_id=4, score=.70, peak_score=.75, peak_source_time_s=4.78,
                 support_count=2, action_interval_source_s=[4.70, 4.84])
    distractor = dict(actor, track_id=9, score=.98)
    frames = (235, 237, 239)
    tracks = [SimpleNamespace(track_id=tid, frame_idx=f-window_start, det_score=.9, bbox_xyxy=box)
              for f in frames for tid, box in ((4, (80, 200, 120, 300)), (9, (180, 200, 220, 300)))]
    ball = dict(label="ball", score=.8, bbox_xyxy=[97, 202, 103, 208])
    rows = [dict(source_frame_idx=f, source_timestamp_s=f/fps, detections=[ball, ball]) for f in frames]
    actions = [distractor, actor]
    support = local_free_throw_ball_support(tracks, actions, rows, 5.8, window_start, ball_threshold=.15)
    assert support[0]["support_frames"] == []
    assert support[1]["support_frames"] == list(frames)
    weak_link = dict(shooter_track_id=9, selection_basis="action_reference", candidates=[])
    ranked, reason = rank_locally_confirmed_free_throws(weak_link, actions, support, action_weight=.6, min_margin=.1)
    assert reason == "supported_free_throw_action" and ranked[0]["track_id"] == 4

    strong_link = dict(weak_link, selection_basis="selected_target",
                       candidates=[dict(track_id=9, ball_evidence=dict(ball_score=.9))])
    assert rank_locally_confirmed_free_throws(strong_link, actions, support, action_weight=.6, min_margin=.1) == (
        [], "protected_ball_selection",
    )
    ambiguous_tracks = tracks + [SimpleNamespace(track_id=2, frame_idx=f-window_start, det_score=.9,
                                                 bbox_xyxy=(81, 200, 121, 300)) for f in frames]
    ambiguous = local_free_throw_ball_support(ambiguous_tracks, actions, rows, 5.8, window_start, ball_threshold=.15)
    assert all(not item["support_frames"] for item in ambiguous)
    isolated = local_free_throw_ball_support(tracks, actions, rows[:1], 5.8, window_start, ball_threshold=.15)
    assert isolated[1]["local_ball_frames"] == [235] and isolated[1]["support_frames"] == []


def test_free_throw_score_floor_preserves_baseline_on_low_score_and_reports_all_changes():
    from cli.replay_m01_selection import gate_free_throw_action, summarize_free_throw_thresholds

    ranked = [dict(track_id=4, free_throw_action_score=.55)]
    supported = "supported_free_throw_action"
    assert gate_free_throw_action(ranked, supported, .55) == supported
    assert gate_free_throw_action(ranked, supported, .60) == "below_free_throw_action_threshold"
    assert gate_free_throw_action([], "protected_ball_selection", .60) == "protected_ball_selection"

    predictions = {
        "wrong_to_correct": dict(reanchored=1, free_throw_action_threshold_nominations={"0.55": 4, "0.6": 1}),
        "wrong_to_wrong": dict(reanchored=2, free_throw_action_threshold_nominations={"0.55": 3, "0.6": 2}),
        "unscorable": dict(reanchored=2, free_throw_action_threshold_nominations={"0.55": 3, "0.6": 2}),
    }
    report = summarize_free_throw_thresholds(predictions, list(predictions), {"wrong_to_correct": {4}, "wrong_to_wrong": {5}})
    assert report["0.55"] == dict(correct=1, gained=["wrong_to_correct"], lost=[],
                                  changed_clips=["unscorable", "wrong_to_correct", "wrong_to_wrong"])
    assert report["0.6"] == dict(correct=0, gained=[], lost=[], changed_clips=[])


def test_shot_mechanism_recovers_airborne_launch_and_preserves_supported_close_contact():
    from types import SimpleNamespace

    from reid_light.shot_mechanism import choose_shot_by_mechanism, projected_free_flight

    fps, offset = 50, 200
    points = []
    rows = []
    for frame in range(254, 303, 2):
        t = frame / fps
        elapsed = t - 5.08
        x, y = 100 + 60 * elapsed, 205 - 450 * elapsed + 330 * elapsed ** 2
        points.append((t, x, y))
        rows.append(dict(source_timestamp_s=t, ball_track=dict(
            ball_track_id=8, center_xy=(x, y), observed=True, confirmed=True,
        )))

    launcher = dict(track_id=4, peak_frame=254-offset, peak_source_time_s=5.08, score=.7,
                    ball_evidence=dict(mode="separation_then_rim", ball_track_id=8,
                                       contact_interval_source_s=[4.96, 5.08]))
    close = dict(track_id=9, peak_frame=299-offset, peak_source_time_s=5.98, score=.8,
                 ball_evidence=dict(mode="hand_to_rim_candidate", ball_track_id=8,
                                    contact_interval_source_s=[5.56, 5.98]))
    tracks = [SimpleNamespace(track_id=4, frame_idx=254-offset, bbox_xyxy=(80, 200, 120, 300))]
    link = dict(shooter_track_id=9, candidates=[close], earlier_ball_controls=[launcher])
    candidate, diagnostics = choose_shot_by_mechanism(link, tracks, rows, (6., 8))
    assert candidate["track_id"] == 4
    assert diagnostics["mechanism"] == "airborne"
    assert diagnostics["reason"] == "airborne_launcher_overrides_flight_overlap"
    assert link["shooter_track_id"] == 9

    held_close = dict(close, role_evidence=dict(holder=dict(supported=True)))
    candidate, diagnostics = choose_shot_by_mechanism(dict(link, candidates=[held_close]), tracks, rows, (6., 8))
    assert candidate is None and diagnostics["mechanism"] == "uncertain"
    candidate, diagnostics = choose_shot_by_mechanism(dict(link, earlier_ball_controls=[]), tracks, rows, (6., 8))
    assert candidate is None and diagnostics["mechanism"] == "near_rim"

    t, x, y = points[10]
    points[10] = (t, x, y + 40)
    assert projected_free_flight(points, 5.08, 6., 100.) is None
    candidate, diagnostics = choose_shot_by_mechanism(dict(link, candidates=[]), tracks, [], None)
    assert candidate is None and diagnostics["mechanism"] == "uncertain"


def test_raw_shot_contacts_cover_earlier_and_near_rim_actions_before_ranking():
    from types import SimpleNamespace

    from reid_light.shot_contact import (
        choose_contact_backed_shooter, collect_raw_shot_contacts, contact_backed_action_rows,
    )

    fps, offset = 50, 200
    tracks, balls = [], {}
    for tid, x, frames in ((4, 100, (230, 232, 234)), (9, 240, (283, 285, 287)), (12, 300, (283, 285, 287))):
        for frame in frames:
            tracks.append(SimpleNamespace(track_id=tid, frame_idx=frame-offset, det_score=.9,
                                          bbox_xyxy=(x-20, 200, x+20, 300)))
            row = balls.setdefault(frame, dict(source_frame_idx=frame, source_timestamp_s=frame/fps,
                                               detections=[], rims=[dict(bbox_xyxy=(230, 197, 250, 210))]))
            row["detections"].append(dict(label="ball", score=.9, bbox_xyxy=(x-2, 203, x+2, 207)))
    contacts = collect_raw_shot_contacts(tracks, balls.values(), 6., offset, ball_threshold=.15)
    assert [(c["track_id"], c["route"]) for c in contacts] == [(4, "earlier_contact"), (9, "near_rim")]
    actions = [dict(track_id=4, frame_idx=32), dict(track_id=9, frame_idx=83), dict(track_id=12, frame_idx=87),
               dict(track_id=4, frame_idx=51, temporal_padding=True)]
    assert contact_backed_action_rows(actions, contacts, offset, fps) == actions[:2]

    early = dict(track_id=4, peak_source_time_s=4.64, score=.80)
    close = dict(track_id=9, peak_source_time_s=5.66, score=.60)
    weak = dict(shooter_track_id=12, selection_basis="action_reference", candidates=[])
    chosen, reason = choose_contact_backed_shooter(weak, contacts, [early, close], offset, min_margin=.10)
    assert reason == "contact_backed_action" and chosen["peak_frame"] == 34
    assert chosen["local_contact"]["source_frames"] == [230, 232, 234]
    assert weak["shooter_track_id"] == 12

    strong = dict(weak, selection_basis="selected_target", candidates=[dict(track_id=12, ball_evidence={"mode": "x"})])
    assert choose_contact_backed_shooter(strong, contacts, [early], offset, min_margin=.10) == (
        None, "protected_ball_selection",
    )


def test_stationary_release_flight_uses_ascending_ball_and_preserves_review_on_a_tie():
    from types import SimpleNamespace

    from cli.replay_m01_selection import apply_release_flight
    from reid_light.shot_selection import rim_crossing_path, stationary_release_flight

    fps, window = 50, 200
    rim_y = 205 - 450 * .92 + 330 * .92 ** 2
    balls = []
    for frame in range(240, 307, 2):
        t = frame / fps
        flight = max(0., t - 5.08)
        balls.append(dict(
            source_frame_idx=frame, source_timestamp_s=t,
            ball_track=dict(ball_track_id=8, center_xy=(100 + 60 * flight, 205 - 450 * flight + 330 * flight ** 2),
                            observed=True, confirmed=True),
            rims=[dict(bbox_xyxy=(135, rim_y - 5, 175, rim_y + 5))],
        ))
    crossing = rim_crossing_path(balls)
    assert 5.98 <= crossing[0] <= 6.02 and crossing[1] == 8

    def track(tid, box, frames):
        return [SimpleNamespace(frame_idx=f - window, track_id=tid, bbox_xyxy=box, det_score=.9) for f in frames]

    shooter = track(4, (80, 200, 120, 300), range(230, 308))
    under_rim = track(9, (140, 72, 180, 172), range(230, 308))
    candidates, reason = stationary_release_flight(shooter + under_rim, balls, crossing, window, fps)
    assert reason == "unique_stationary_launch"
    assert [c["track_id"] for c in candidates] == [4]
    link = dict(event_id="M01_010", shooter_track_id=9, review_candidates=[dict(track_id=9)])
    span = dict(source_start_frame=250, source_end_frame_inclusive=280)
    revised = apply_release_flight(link, candidates[0], span, window)
    assert revised["shooter_track_id"] == 4 and revised["trajectory"] == span
    assert [c["track_id"] for c in revised["review_candidates"]] == [4, 9]
    assert link["shooter_track_id"] == 9

    duplicate = track(7, (80, 200, 120, 300), range(230, 308))
    assert stationary_release_flight(shooter + duplicate, balls, crossing, window, fps)[1] == "ambiguous_launch_evidence"
    fragmented = [obj for obj in balls if not 267 <= obj["source_frame_idx"] <= 287]
    assert stationary_release_flight(shooter, fragmented, crossing, window, fps)[1] == "rim_path_does_not_reach_release_window"


def test_backward_ball_replay_recovers_a_launch_only_from_observed_boxes():
    from types import SimpleNamespace

    from cli.replay_m01_selection import replay_backward_ball
    from reid_light.shot_selection import rim_crossing_path, stationary_release_flight

    source = dict(width=640, height=480, fps=50)
    window = 200
    rim_y = 205 - 450 * .92 + 330 * .92 ** 2
    balls = []
    for frame in range(240, 307, 2):
        t = frame / source["fps"]
        flight = max(0., t - 5.08)
        x, y = 100 + 60 * flight, 205 - 450 * flight + 330 * flight ** 2
        box = (x - 4, y - 4, x + 4, y + 4)
        balls.append(dict(
            source_frame_idx=frame, source_timestamp_s=t,
            ball_track=dict(ball_track_id=8 if frame >= 274 else 6, center_xy=(x, y), bbox_xyxy=box,
                            observed=True, confirmed=True),
            detections=[dict(label="ball", bbox_xyxy=box, score=.85),
                        dict(label="ball", bbox_xyxy=(400, 300, 408, 308), score=.98)],
            rims=[dict(bbox_xyxy=(135, rim_y - 5, 175, rim_y + 5))],
        ))
    shooter = [SimpleNamespace(frame_idx=f - window, track_id=4, bbox_xyxy=(80, 200, 120, 300), det_score=.9)
               for f in range(230, 308)]
    crossing = rim_crossing_path(balls)
    candidates, reason = stationary_release_flight(shooter, balls, crossing, window, source["fps"])
    assert not candidates
    recovered, new_reason, frames = replay_backward_ball(
        shooter, balls, crossing, window, source, reason, ball_threshold=.15,
    )
    assert new_reason == "unique_stationary_launch" and recovered[0]["track_id"] == 4
    assert all(frame < 274 for frame in frames)
    assert {row["ball_track"]["ball_track_id"] for row in balls} == {6, 8}

    ambiguous = [dict(row, detections=[row["detections"][0]] * 2) if row["source_frame_idx"] < 274 else row
                 for row in balls]
    assert replay_backward_ball(
        shooter, ambiguous, crossing, window, source, reason, ball_threshold=.15,
    )[1] == "no_recoverable_prefix"
    assert replay_backward_ball(
        shooter, balls, crossing, window, source, new_reason, ball_threshold=.15,
    )[1] == "existing_path_unchanged"


def test_jersey_comparison_uses_disjoint_views_and_abstains_on_disagreement():
    from unittest.mock import Mock

    from reid_light.jersey_comparison import compare_jersey_readers
    from reid_light.schemas import FrameNumberReading

    cfg = Step3JNRConfig()
    crop = _solid_crop((230, 210, 15))
    frames = [0, 3, 6, 9, 12]
    track = Tracklet("scorer", "M01", "M01_001", 1, [
        FrameObservation(f, f / 50, (10, 10, 40, 80), torso_rgb=crop)
        for f in frames
    ])
    baseline = {"scorer": NumberPrediction("00", frame_readings=[
        FrameNumberReading(f, .9 if f else .1, "00", .95, .9, {"00": .95}) for f in frames
    ])}
    model = Mock()
    model.predict_images.side_effect = ["00", "00"]
    parseq, ebqwen, trace = compare_jersey_readers([track], baseline, cfg, model)
    assert parseq["scorer"].number == ebqwen["scorer"].number == "00"
    assert trace["scorer"]["frame_groups"] == [[3, 9], [6, 12]]
    assert model.predict_images.call_count == 2
    assert ebqwen["scorer"].posterior == {}
    model.predict_images.side_effect = ["00", "0"]
    _, ebqwen, trace = compare_jersey_readers([track], baseline, cfg, model)
    assert ebqwen["scorer"].number is None
    assert trace["scorer"]["abstain_reason"] == "ebqwen_disagreement"


def test_m01_audit_separates_unscorable_tracks_and_wrong_selection():
    from cli.audit_shot_m01 import audit_selection
    from cli.shot_m01 import score_clip, summarize

    bbox = (10, 10, 30, 70)
    event = dict(event_id="clip", action_label="2PT Shot", goal_frame=100, fps=50,
                 visible_boxes={100: bbox}, nominal_goal_time_s=2.0,
                 team_color="black", jersey_number="7", player_id="player")
    track = Tracklet("clip:T0007", "M01", "clip", 7, [
        FrameObservation(f, f / 50, bbox) for f in (99, 100, 101)
    ])
    link = dict(shooter_track_id=3, status="forced_top1_target",
                candidates=[dict(track_id=3), dict(track_id=7)])
    gallery = MatchIdentityGallery("M01", Step5GalleryConfig())
    score = score_clip(event, link, [track], gallery)
    assert score["motip_found"] is None
    assert summarize([score])["gt_insufficient"] == 1

    event["visible_boxes"] = {f: bbox for f in (99, 100, 101)}
    result = audit_selection(event, link, [track])
    assert result["strict_matching_raw_track_ids"] == [7]
    assert result["gt_rank_in_exported_candidates"] == 2
    assert result["selection_reason"] == "gt_track_exported_in_candidates_but_not_selected"


def test_m01_sweep_only_relaxes_median_and_reports_added_eligible_ids():
    from cli.audit_shot_m01 import audit_selection
    from cli.replay_m01_selection import median_iou_sweep

    bbox = (0, 0, 100, 100)
    event = dict(goal_frame=100, fps=50, visible_boxes={f: bbox for f in range(95, 104)})
    qualified_at_40 = Tracklet("clip:T0002", "M01", "clip", 2, [
        FrameObservation(f, f / 50, bbox if f < 98 else (0, 0, 42, 100)) for f in range(95, 104)
    ])
    too_few = Tracklet("clip:T0003", "M01", "clip", 3, [
        FrameObservation(f, f / 50, bbox) for f in (99, 100)
    ])
    truth = dict(clip=audit_selection(event, dict(shooter_track_id=2), [qualified_at_40, too_few]))
    assert not truth["clip"]["strict_matching_raw_track_ids"]
    report = median_iou_sweep(["clip"], truth, {"clip": set()}, {"clip": {"reanchored": 2}}, ["reanchored"])
    assert report["0.50"]["motip_found"] == report["0.45"]["motip_found"] == 0
    assert report["0.40"]["newly_matched"] == ["clip"]
    assert report["0.35"]["additional_matching_ids"] == {"clip": [2]}
    assert report["0.40"]["top1_correct"] == {"reanchored": 1}


def test_m01_shadow_replay_uses_recovered_track_own_span(tmp_path):
    import json

    from cli.shot_m01 import load_link_event

    def candidate(tid, score, start, end, ball=9):
        return dict(track_id=tid, score=score, peak_source_time_s=end,
                    action_interval_source_s=[start, end],
                    ball_evidence=dict(ball_track_id=ball, rim_anchor_source_s=6.0,
                                       control_interval_source_s=[start, end]))

    link = dict(shooter_track_id=1, status="candidate", selection_basis="selected_target",
                trajectory=dict(source_start_frame=275, source_end_frame_inclusive=325),
                candidates=[candidate(1, .6, 5.5, 6.0)],
                earlier_ball_controls=[candidate(2, .8, 4.5, 5.0),
                                       candidate(3, .99, 4.5, 5.0, ball=8)])
    folder = tmp_path / "events" / "M01_001"
    folder.mkdir(parents=True)
    (folder / "link.json").write_text(json.dumps(link))
    rows = [dict(track_id=tid, frame_idx=f - 100, bbox_xyxy=[10, 10, 30, 70])
            for tid in (1, 2, 3) for f in (200, 225, 250, 275, 300, 325)]
    (folder / "tracks.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    timeline = dict(window_start_frame=100, window_end_frame_exclusive=350)
    source = dict(fps=50., frame_count=450)
    event = dict(event_id="M01_001")

    variant, raw, scoped = load_link_event(
        tmp_path, timeline, source, event, tmp_path / "source.jsonl", decode_crops=False,
        selection_policy="stronger-earlier-control",
    )
    assert variant["shooter_track_id"] == 2
    assert variant["upstream_shooter_track_id"] == 1
    picked = next(t for t in scoped if t.is_target_scorer)
    assert [o.frame_idx for o in picked.observations] == [225, 250, 275]
    assert picked.event_frame_idx == 250
    assert any(t.raw_track_id == 2 and len(t.observations) == 6 for t in raw)
    assert json.loads((folder / "link.json").read_text()) == link


def test_m01_reanchored_handoff_preserves_frozen_cache_and_uses_replay_span(tmp_path):
    import json
    import pytest

    from cli.shot_m01 import load_link_event
    from pipeline.media import sha256_file

    clip = "M01_001"
    folder = tmp_path / "events" / clip
    folder.mkdir(parents=True)
    link_path = folder / "link.json"
    link_path.write_text(json.dumps(dict(shooter_track_id=7)))
    tracks = folder / "tracks.jsonl"
    tracks.write_text("".join(json.dumps(dict(track_id=0, frame_idx=f, bbox_xyxy=[5, 5, 30, 50])) + "\n"
                              for f in range(80)))
    timeline = dict(window_start_frame=100, window_end_frame_exclusive=180)
    source = dict(fps=50., frame_count=200, sha256="video-fingerprint")
    manifest = dict(
        source_video_sha256=source["sha256"], window_start_frame=100, window_end_frame_exclusive=180,
        original_link_sha256=sha256_file(link_path), tracks_sha256=sha256_file(tracks),
        inferred_rim_time_s=3.08,
        link=dict(event_id=clip, shooter_track_id=0,
                  trajectory=dict(source_start_frame=140, source_end_frame_inclusive=160),
                  review_candidates=[dict(track_id=0, peak_source_frame=143)]),
    )

    result, _, scoped = load_link_event(tmp_path, timeline, source, dict(event_id=clip),
                                        tmp_path / "source.jsonl", decode_crops=False, replay=manifest)
    assert result["shooter_track_id"] == 0
    assert result["upstream_shooter_track_id"] == 7
    assert scoped[0].start_frame == 140 and scoped[0].end_frame == 160
    assert scoped[0].event_frame_idx == 143
    assert json.loads(link_path.read_text())["shooter_track_id"] == 7
    with pytest.raises(ValueError, match="does not match"):
        load_link_event(tmp_path, timeline, dict(source, sha256="other-video"), dict(event_id=clip),
                        tmp_path / "other.jsonl", decode_crops=False, replay=manifest)


def test_m01_through_rim_keeps_same_continuous_track():
    from cli.shot_m01 import shooter_observations

    frames = (246, 250, 253, 256, 260, 270)
    track = Tracklet("clip:T0001", "M01", "clip", 1, [
        FrameObservation(f, f / 50, (10, 10, 30, 70)) for f in frames
    ])
    assert [o.frame_idx for o in shooter_observations(track, 245, 250)] == [246, 250]
    extended = shooter_observations(track, 245, 250, extension_end=264)
    assert [o.frame_idx for o in extended] == [246, 250, 253, 256, 260]
    track.metadata["shot_cut_frames"] = (255,)
    extended = shooter_observations(track, 245, 250, extension_end=264)
    assert [o.frame_idx for o in extended] == [246, 250, 253]
    track.metadata.clear()
    extended = shooter_observations(track, 245, 250, extension_end=270, max_tracking_gap_s=.1)
    assert [o.frame_idx for o in extended] == [246, 250, 253, 256, 260]
    track.observations[3].bbox_xyxy = (410, 10, 430, 70)
    extended = shooter_observations(track, 245, 250, extension_end=270)
    assert [o.frame_idx for o in extended] == [246, 250, 253]
    track.metadata["shot_cut_frames"] = (248,)
    earlier = shooter_observations(track, 250, 253, extension_start=240)
    assert [o.frame_idx for o in earlier] == [250, 253]
    track.metadata.clear()
    earlier = shooter_observations(track, 250, 253, extension_start=240, max_tracking_gap_s=.05)
    assert [o.frame_idx for o in earlier] == [250, 253]


def test_contact_through_rim_uses_frozen_observed_rim_and_stops_at_track_gap(tmp_path):
    import json

    from cli.shot_m01 import load_link_event
    from pipeline.media import sha256_file

    clip = "M01_001"
    folder = tmp_path / "events" / clip
    folder.mkdir(parents=True)
    link_path = folder / "link.json"
    link_path.write_text(json.dumps(dict(shooter_track_id=7)))
    tracks = folder / "tracks.jsonl"
    tracks.write_text("".join(json.dumps(dict(track_id=4, frame_idx=f, bbox_xyxy=[5, 5, 30, 50])) + "\n"
                              for f in (5, 10, 14, 19, 24, 29, 50, 56, 60)))
    timeline = dict(window_start_frame=100, window_end_frame_exclusive=180)
    source = dict(fps=50., frame_count=200, sha256="video-fingerprint")
    manifest = dict(
        source_video_sha256=source["sha256"], **timeline,
        original_link_sha256=sha256_file(link_path), tracks_sha256=sha256_file(tracks), inferred_rim_time_s=2.8,
        link=dict(event_id=clip, shooter_track_id=4, selection_basis="local_ball_contact_action",
                  trajectory=dict(source_start_frame=105, source_end_frame_inclusive=119),
                  candidates=[dict(track_id=4, peak_source_time_s=2.28, local_contact=dict(track_id=4))]),
    )

    def load(policy, replay=manifest):
        link, _, scoped = load_link_event(tmp_path, timeline, source, dict(event_id=clip),
                                         tmp_path / "source.jsonl", decode_crops=False,
                                         replay=replay, segment_policy=policy)
        return link, scoped[0]

    old, old_track = load("through-rim")
    assert old_track.end_frame == 119 and not old["reid_input_extended"]
    new, new_track = load("through-rim-contact")
    assert new_track.start_frame == old_track.start_frame and new_track.event_frame_idx == old_track.event_frame_idx
    assert new_track.raw_track_id == 4 and new_track.end_frame == 129
    assert new["reid_input_extension_source"] == "inferred_rim_after_local_contact"
    assert load("through-rim-contact", dict(manifest, inferred_rim_time_s=None))[1].end_frame == 119
    assert load("through-rim-contact", dict(manifest, link=dict(manifest["link"], selection_basis="action_reference")))[1].end_frame == 119

    selected = dict(
        manifest["link"], selection_basis="selected_target", status="candidate",
        trajectory=dict(source_start_frame=114, source_end_frame_inclusive=119),
        candidates=[dict(track_id=4, peak_source_time_s=2.38,
                         ball_evidence=dict(contact_interval_source_s=[2.28, 2.38], rim_anchor_source_s=2.8))],
    )
    original, original_track = load("through-rim", dict(manifest, link=selected))
    padded, padded_track = load("through-rim-precontact", dict(manifest, link=selected))
    assert original_track.start_frame == 114 and padded_track.start_frame == 105
    assert padded["reid_input_precontact_extended"]
    assert original_track.end_frame == padded_track.end_frame == 129
    assert original_track.event_frame_idx == padded_track.event_frame_idx
    assert load("through-rim-precontact", manifest)[1].end_frame == 119
    assert load("through-rim-precontact", dict(manifest, link=dict(selected, status="forced_top1_target")))[1].start_frame == 114


def test_step1_overlap_and_id_switch_split():
    cleaner = TrackletCleaner(
        Step1CleanConfig(use_pose_keypoints=False, split_gap_frames=4, split_color_jump_threshold=0.20)
    )
    # Track 1 starts as bright white jersey (frames 0..4), disappears across occlusion gap,
    # then switches to pure red jersey (frames 12..16); event occurs at frame 2!
    obs_t1 = [
        FrameObservation(frame_idx=f, timestamp_s=f / 30.0, bbox_xyxy=(10, 10, 58, 106), crop_rgb=_solid_crop((235, 235, 235)))
        for f in range(5)
    ] + [
        FrameObservation(frame_idx=f, timestamp_s=f / 30.0, bbox_xyxy=(12, 10, 60, 106), crop_rgb=_solid_crop((210, 25, 25)))
        for f in range(12, 17)
    ]
    t1 = Tracklet(
        track_uid="clip1:T0001",
        match_id="m1",
        clip_id="clip1",
        raw_track_id=1,
        observations=obs_t1,
        event_frame_idx=2,
        is_target_scorer=True,
    )
    # Co-occurring Track 2 heavily overlaps Track 1 at frame 4
    t2 = Tracklet(
        track_uid="clip1:T0002",
        match_id="m1",
        clip_id="clip1",
        raw_track_id=2,
        observations=[
            FrameObservation(frame_idx=4, timestamp_s=4 / 30.0, bbox_xyxy=(12, 12, 56, 104), crop_rgb=_solid_crop((25, 60, 210)))
        ],
    )

    cannot_link = cleaner.annotate_clip_overlaps([t1, t2])
    assert ("clip1:T0001", "clip1:T0002") in cannot_link
    assert t1.observations[4].is_occluded is True

    cleaner.populate_quality_and_torso([t1, t2], run_pose=False)
    parts = cleaner.split_on_id_switch(t1)
    assert len(parts) == 2
    assert parts[0].is_target_scorer is True
    assert parts[1].is_target_scorer is False


def test_step2_lab_team_clustering_separates_two_jerseys():
    clusterer = MatchTeamClusterer()
    tracks = []
    for i in range(6):
        rgb = (235, 235, 235) if i < 3 else (30, 75, 200)
        obs = FrameObservation(
            frame_idx=i,
            timestamp_s=0.0,
            bbox_xyxy=(0, 0, 48, 96),
            crop_rgb=_solid_crop(rgb),
        )
        tracks.append(Tracklet(track_uid=f"T{i}", match_id="m1", clip_id="c1", raw_track_id=i, observations=[obs]))

    preds = clusterer.fit_predict_match(tracks, allowed_match_colors=["white", "blue"])
    team_white = {preds[f"T{i}"].team_id for i in range(3)}
    team_blue = {preds[f"T{i}"].team_id for i in range(3, 6)}
    assert len(team_white) == 1 and len(team_blue) == 1
    assert team_white != team_blue
    assert preds["T0"].color_name == "white"
    assert preds["T3"].color_name == "blue"


def test_step3_number_probability_consolidation_and_abstention():
    cfg = Step3JNRConfig(legibility_threshold=0.45, min_track_prob=0.50, min_top1_top2_margin=0.18)
    # 2 blurry frames (low legibility) hallucinate "11", 3 sharp frames read "23" clearly
    f_idxs = [0, 1, 2, 3, 4]
    leg = [0.15, 0.20, 0.85, 0.90, 0.80]
    qual = [0.3, 0.3, 0.9, 0.95, 0.85]
    dists = [
        {"11": 0.80, "23": 0.05},
        {"11": 0.75, "23": 0.05},
        {"23": 0.82, "11": 0.05},
        {"23": 0.88, "28": 0.06},
        {"23": 0.79, "28": 0.08},
    ]
    res = aggregate_tracklet_number_probabilities(f_idxs, leg, qual, dists, cfg=cfg)
    assert res.number == "23"
    assert res.legible_frame_count == 3

    # Ambiguous tie between "8" and "0" -> must abstain (None)!
    amb_dists = [{"8": 0.46, "0": 0.42}, {"8": 0.44, "0": 0.45}]
    amb_res = aggregate_tracklet_number_probabilities([0, 1], [0.9, 0.9], [0.9, 0.9], amb_dists, cfg=cfg)
    assert amb_res.number is None
    assert amb_res.abstain_reason in {"low_track_confidence", "ambiguous_top2_margin"}


def test_step5_two_pass_gallery_cannot_link_and_manual_cascade():
    def _make_rep(vec: list[float]) -> AppearanceRepresentation:
        v = l2_normalize(np.array(vec, dtype=np.float32))
        return AppearanceRepresentation(
            embedding=v,
            frame_embeddings=v[None, :],
            frame_weights=np.array([1.0], dtype=np.float32),
            frame_indices=[0],
        )

    # Clip 1 & Clip 2 tracklets
    t_anchor_8 = Tracklet("c2:T1", "m1", "c2", 1, [FrameObservation(10, 0.3, (0, 0, 10, 20))])
    t_anchor_23 = Tracklet("c2:T2", "m1", "c2", 2, [FrameObservation(10, 0.3, (50, 0, 60, 20))])
    # Query in Clip 1: unnumbered, looks very close to #8
    t_query_ok = Tracklet("c1:T1", "m1", "c1", 1, [FrameObservation(5, 0.1, (0, 0, 10, 20))])
    # Simultaneous track in Clip 2 at frame 10: ALSO looks close to #8, but co-occurs with t_anchor_8!
    t_cooccur_conflict = Tracklet("c2:T3", "m1", "c2", 3, [FrameObservation(10, 0.3, (80, 0, 90, 20))])
    # Ambiguous unknown player (two tracks from clips 3 & 4 that look identical to each other, far from #8 and #23)
    t_unk_a = Tracklet("c3:T1", "m1", "c3", 1, [FrameObservation(1, 0.0, (0, 0, 10, 20))])
    t_unk_b = Tracklet("c4:T1", "m1", "c4", 1, [FrameObservation(1, 0.0, (0, 0, 10, 20))])

    tracks = [t_query_ok, t_anchor_8, t_anchor_23, t_cooccur_conflict, t_unk_a, t_unk_b]
    teams = {t.track_uid: TeamPrediction(team_id=0, color_name="white", confidence=0.95) for t in tracks}
    numbers = {
        "c2:T1": NumberPrediction(number="8", confidence=0.92),
        "c2:T2": NumberPrediction(number="23", confidence=0.90),
        "c1:T1": NumberPrediction(number=None, abstain_reason="no_legible_frames"),
        "c2:T3": NumberPrediction(number=None, abstain_reason="no_legible_frames"),
        "c3:T1": NumberPrediction(number=None, abstain_reason="no_legible_frames"),
        "c4:T1": NumberPrediction(number=None, abstain_reason="no_legible_frames"),
    }
    apps = {
        "c2:T1": _make_rep([1.0, 0.0, 0.0, 0.0]),
        "c2:T2": _make_rep([0.0, 1.0, 0.0, 0.0]),
        "c1:T1": _make_rep([0.98, 0.10, 0.0, 0.0]),
        "c2:T3": _make_rep([0.99, 0.05, 0.0, 0.0]),
        "c3:T1": _make_rep([0.0, 0.0, 1.0, 0.0]),
        "c4:T1": _make_rep([0.0, 0.02, 0.99, 0.0]),
    }

    gallery = MatchIdentityGallery(
        match_id="m1",
        cfg=Step5GalleryConfig(abs_cosine_dist_threshold=0.20, min_rival_margin=0.05, pending_cluster_dist=0.15),
    )
    decisions = gallery.resolve_all(
        tracks,
        teams=teams,
        numbers=numbers,
        appearances=apps,
        cannot_link={("c2:T1", "c2:T3")},
    )

    # Even though c1:T1 came from an earlier clip than c2:T1, global two-pass matched it to #8!
    assert decisions["c1:T1"].status == "auto_reid"
    assert decisions["c1:T1"].jersey_number == "8"

    # c2:T3 co-occurred at frame 10 with #8 -> cannot-link blocked it from merging into #8!
    assert decisions["c2:T3"].status == "pending_review"
    assert decisions["c2:T3"].jersey_number is None

    # c3:T1 and c4:T1 were grouped into a single pending mini-cluster so 1 click assigns both!
    assert decisions["c3:T1"].pending_cluster_id == decisions["c4:T1"].pending_cluster_id
    cid = decisions["c3:T1"].pending_cluster_id
    assert cid is not None

    updated = gallery.assign_manual(cid, team_id=0, jersey_number="00")
    assert updated["c3:T1"].jersey_number == "00"
    assert updated["c4:T1"].jersey_number == "00"


def test_siglip_tensor_and_pooled_output():
    import torch
    from types import SimpleNamespace
    from transformers.feature_extraction_utils import BatchFeature

    from reid_light.config import Step2TeamConfig, Step4ReIDConfig
    from reid_light.step4_appearance_reid import TrackletAppearanceExtractor

    class Processor:
        def __call__(self, images, return_tensors):
            return BatchFeature({"pixel_values": torch.zeros(len(images), 3, 4, 4)})

    crops = [_solid_crop((30, 50, 170)) for _ in range(3)]
    for wrapped_output in (True, False):
        class Model:
            def get_image_features(self, pixel_values):
                vector = torch.tensor([3.0, 4.0]).expand(len(pixel_values), -1)
                return SimpleNamespace(pooler_output=vector) if wrapped_output else vector

        model, processor = Model(), Processor()
        clusterer = MatchTeamClusterer(Step2TeamConfig(backend="siglip"), device="cpu")
        clusterer._siglip_model, clusterer._siglip_processor = model, processor
        extractor = TrackletAppearanceExtractor(Step4ReIDConfig(backend="siglip"), device="cpu")
        extractor._encoder = ("siglip", model, processor)
        expected = np.tile([0.6, 0.8], (3, 1))
        np.testing.assert_allclose(clusterer._extract_siglip_batch(crops, batch_size=2), expected)
        np.testing.assert_allclose(extractor.encode_crops(crops, batch_size=2), expected)


def test_step2_single_distinct_feature_uses_one_team():
    crop = _solid_crop((232, 232, 232))
    tracks = [
        Tracklet(str(i), "m", "c", i, [FrameObservation(0, 0, (0, 0, 48, 96), crop_rgb=crop)])
        for i in range(2)
    ]
    predictions = MatchTeamClusterer().fit_predict_match(tracks, allowed_match_colors=iter(["white", "black"]))
    assert {(p.team_id, p.color_name) for p in predictions.values()} == {(0, "white")}


def test_manual_conflict_keeps_gallery_intact_and_unknown_can_be_reviewed():
    import pytest

    shared_frame = [FrameObservation(0, 0, (0, 0, 10, 20))]
    anchor = Tracklet("anchor", "m", "c", 1, shared_frame)
    unknown = Tracklet("query", "m", "c", 2, shared_frame)
    gallery = MatchIdentityGallery("m")
    decisions = gallery.resolve_all(
        [anchor, unknown],
        {"anchor": TeamPrediction(0, "white")},
        {"anchor": NumberPrediction("8", 0.95)},
        {},
    )
    pending_id = decisions["query"].pending_cluster_id
    assert decisions["query"].reason == "unknown_team"
    with pytest.raises(ValueError):
        gallery.assign_manual(pending_id, team_id=0, jersey_number="8")
    assert gallery.pending_clusters == {pending_id: ["query"]}
    assert gallery.profiles["m:T0:#8"].all_track_uids == ["anchor"]

    gallery.assign_manual("query", team_id=0, jersey_number="00", cascade_rematch=False)
    assert gallery.decisions["query"].status == "manual"
    assert gallery.profiles["m:T0:#00"].all_track_uids == ["query"]
    assert not gallery.pending_clusters


def test_occluded_track_provides_no_automatic_evidence():
    from reid_light.step3_jersey_ocr import TrackletJerseyRecognizer
    from reid_light.step4_appearance_reid import TrackletAppearanceExtractor

    obs = FrameObservation(
        0, 0, (0, 0, 48, 96),
        crop_rgb=_solid_crop((232, 232, 232)), torso_rgb=_solid_crop((232, 232, 232)),
        is_occluded=True,
    )
    track = Tracklet("track", "m", "c", 1, [obs])
    assert MatchTeamClusterer().fit_predict_match([track]) == {}
    assert TrackletJerseyRecognizer().predict_tracklets([track])["track"].number is None
    assert TrackletAppearanceExtractor().extract_tracklets([track]) == {}


def test_shooter_requires_repeat_contact_and_clear_rim_evidence():
    from reid_light.step0_detector_tracker import _scorer_evidence

    shooter = Tracklet("shooter", "m", "c", 1, [
        FrameObservation(f, f / 10, (0, 0, 20, 80)) for f in (1, 2, 3)
    ])
    ball = {f: [(x-1, 18, x+1, 22, .9)] for f, x in [(1, 10), (2, 12), (3, 26), (5, 55), (7, 90)]}
    kwargs = dict(ball_boxes=ball, hoop_boxes={7:[(82, 16, 98, 24, .9)]}, fps=10, default_event_frame=7)
    result = _scorer_evidence([shooter], **kwargs)
    assert result["scorer_track_uid"] == "shooter" and result["release_frame"] in (2, 3)
    rival = Tracklet("rival", "m", "c", 2, shooter.observations)
    assert _scorer_evidence([shooter, rival], **kwargs)["scorer_reason"] == "ambiguous_release"
    kwargs["hoop_boxes"] = {7:[(320, 16, 335, 24, .9)]}
    assert _scorer_evidence([shooter], **kwargs)["scorer_track_uid"] is None


def test_ocr_requires_winner_on_distinct_separated_frames():
    def recognize(indices, readings):
        return aggregate_tracklet_number_probabilities(
            indices, [1.]*len(indices), [1.]*len(indices), readings)
    assert recognize([2, 2], [{"00":.95}]*2).number is None
    assert recognize([2, 3], [{"00":.95}]*2).number is None
    assert recognize([2, 5], [{"00":.99},{"0":.21}]).number is None
    assert recognize([2, 5], [{"00":.95}]*2).number == "00"


def test_pending_clusters_complete_link_and_conflict():
    import reid_light.step5_matcher_gallery as impl
    from unittest.mock import patch
    gallery = MatchIdentityGallery("m", Step5GalleryConfig(pending_cluster_dist=.2))
    gallery.appearances = {key:key for key in "ABCD"}
    gallery.cannot_link = {("B","D")}
    distances = {"AB":.05, "AC":.19, "AD":.07, "BC":.25, "CD":.06}
    def distance(x,y):
        return distances["".join(sorted((x,y)))]
    with patch.object(impl, "track_to_track_distance", side_effect=distance) as metric:
        clusters = gallery._cluster_pending_tracks(list("ABCD"))
    assert clusters == [["A","B"],["C","D"]]
    assert metric.call_count == 5


def test_scoreboard_masks_and_last_basket_timing():
    import cv2
    from reid_light.scoreboard import ScoreboardReader
    from reid_light.step0_detector_tracker import _scorer_evidence

    reader = ScoreboardReader([[.25, .5, .45, .9], [.7, .5, .9, .9]], 12)
    for f in range(24):
        frame = np.zeros((100, 320, 3), np.uint8)
        cv2.putText(frame, "4", (85, 83), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "0" if f < 12 else "2", (231, 83),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        reader.observe(f, frame)
    assert reader.last_change()["frame"] == 12
    evidence = _scorer_evidence([], ball_boxes={4:[(1, 1, 3, 3, .95)]},
                                hoop_boxes={4:[(0, 0, 4, 4, .95)]},
                                default_event_frame=None, fps=12, score_change_frame=100)
    assert evidence["scorer_reason"] == "rim_evidence_outside_score_change_window"
    overlay = _scorer_evidence([], ball_boxes={4:[(1, 1, 3, 3, .95)]},
                               hoop_boxes={4:[(0, 0, 4, 4, .95)]},
                               default_event_frame=None, fps=12, overlay_band=(1,3))
    assert overlay["arrival_frame"] is None


def test_release_pose_only_vetoes_repeated_visible_low_wrists():
    from reid_light.pipeline import assess_release_pose
    track = Tracklet("u", "m", "c", 1, [], metadata={"release_frame": 12, "fps": 30})
    for f in (6, 9, 12, 15):
        observation = FrameObservation(f, f/30, (0,0,50,100))
        joints = np.zeros((17,3), dtype=float)
        joints[[5,6,9,10,11,12],2] = .9
        joints[[5,6],1] = 20
        joints[[9,10],1] = 40
        joints[[11,12],1] = 55
        observation.keypoints_xyc = joints
        track.observations.append(observation)
    assert assess_release_pose(track, .35) == "both_wrists_low"
    track.observations[-1].keypoints_xyc[9,1] = 15
    assert assess_release_pose(track, .35) == "raised_wrist"
    for obs in track.observations:
        obs.keypoints_xyc[9,2] = .2
    assert assess_release_pose(track, .35) == "insufficient"


def test_verified_reference_and_weak_ocr_open_an_additional_assignment_path():
    from cli.shot_m01 import build_ocr_assisted_gallery
    from reid_light.schemas import FrameNumberReading
    from unittest.mock import patch

    observations = [FrameObservation(1, 0, (0, 0, 10, 20))]
    tracks = [Tracklet(uid, "m", uid, 1, observations) for uid in ("ref8", "ref9", "query")]
    team = {t.track_uid: TeamPrediction(0, "yellow") for t in tracks}
    vec = np.array([1., 0.], dtype=np.float32)
    rep = AppearanceRepresentation(vec, vec[None], np.ones(1))
    embeddings = {t.track_uid:rep for t in tracks}
    numbers = {"ref8": NumberPrediction("8", 1), "ref9": NumberPrediction("9", 1)}
    ground = frozenset({"ref8", "ref9"})
    def hint(label):
        return NumberPrediction(None, posterior={label: .4},
                                frame_readings=[FrameNumberReading(f, .8, label, .5, .9) for f in (1, 6)])
    def distance(_, profile):
        return .05 if profile.jersey_number == "8" else .075
    with patch("reid_light.step5_matcher_gallery.track_to_profile_distance", side_effect=distance):
        g = MatchIdentityGallery("m", Step5GalleryConfig(use_ocr_assisted_reid=True))
        numbers["query"] = hint("8")
        result = g.resolve_all(tracks, team, numbers, embeddings, verified_track_uids=ground)
        assert result["ref8"].reason == "verified_reference"
        assert result["query"].reason == "agreeing_ocr_and_appearance"
        assert g.profiles["m:T0:#8"].anchor_track_uids == ["ref8"]
        numbers["query"] = hint("9")
        assert g.resolve_all(tracks, team, numbers, embeddings, verified_track_uids=ground)["query"].status == "pending_review"
        single = [tracks[0], tracks[-1]]
        numbers["query"] = NumberPrediction(None)
        result = g.resolve_all(single, team, numbers, embeddings, verified_track_uids=ground)
        assert result["query"].reason == "single_candidate_needs_ocr_confirmation"
        g.cfg.use_ocr_assisted_reid = False
        numbers["query"] = hint("8")
        assert g.resolve_all(tracks, team, numbers, embeddings, verified_track_uids=ground)["query"].status == "pending_review"
        g.resolve_all(tracks, team, numbers, embeddings)
        assisted = build_ocr_assisted_gallery(g)
        assert assisted.decisions["query"].reason == "agreeing_ocr_and_appearance"
        assert assisted.decisions["query"].jersey_number == "8"
        assert g.decisions["query"].status == "pending_review"
        assert not g.cfg.use_ocr_assisted_reid


def test_multiclip_reid_needs_two_distinct_verified_reference_clips():
    from unittest.mock import patch

    tracks = [
        Tracklet(uid, "m", clip, i, [FrameObservation(i, 0, (0, 0, 20, 40))])
        for i, (uid, clip) in enumerate((("a", "c1"), ("b", "c2"), ("q", "c3")))
    ]
    teams = {t.track_uid: TeamPrediction(0, "yellow") for t in tracks}
    vec = np.array([1., 0.], dtype=np.float32)
    app = {t.track_uid: AppearanceRepresentation(vec, vec[None], np.ones(1)) for t in tracks}
    numbers = {"a": NumberPrediction("8", 1), "b": NumberPrediction("8", 1)}
    bank = frozenset({"a", "b"})
    gallery = MatchIdentityGallery("m", Step5GalleryConfig(
        use_ocr_assisted_reid=True, use_verified_multiclip_reid=True
    ))
    with patch("reid_light.step5_matcher_gallery.track_to_track_distance", return_value=.05):
        result = gallery.resolve_all(tracks, teams, numbers, app, verified_track_uids=bank)
        assert result["q"].reason == "two_verified_reference_clips"
        tracks[1].clip_id = "c1"
        result = gallery.resolve_all(tracks, teams, numbers, app, verified_track_uids=bank)
        assert result["q"].reason == "single_candidate_needs_ocr_confirmation"
        tracks[1].clip_id = "c2"
        result = gallery.resolve_all(tracks, teams, numbers, app, verified_track_uids=frozenset({"a"}))
        assert result["q"].status == "pending_review"


def test_same_shot_continuity_requires_unique_motion_and_confirmed_identity():
    def moving_track(uid, first_frame, x=10, cuts=()):
        obs = [FrameObservation(f, f / 25, (x + f, 0, x + f + 40, 100))
               for f in (first_frame, first_frame + 2, first_frame + 4)]
        return Tracklet(uid, "match", "clip", first_frame, obs, metadata={"shot_cut_frames": cuts})

    source = moving_track("source", 0)
    target = moving_track("target", 8)
    next_fragment = moving_track("next", 19)
    assert same_shot_continuations([source, target], .5) == [("source", "target")]
    assert same_shot_continuations([source, target, moving_track("ambiguous", 10, x=12)], .5) == []
    assert same_shot_continuations([source, moving_track("across_cut", 8, cuts=(6,))], .5) == []
    assert same_shot_continuations([source, moving_track("far", 8, x=130)], .5) == []

    tracks = [source, target, next_fragment, moving_track("rival", 0, x=180)]
    team = TeamPrediction(0, "yellow", 1.0)
    teams = {t.track_uid: team for t in tracks}
    numbers = {"source": NumberPrediction("8", 1.0), "rival": NumberPrediction("15", 1.0)}
    vec = np.array([1., 0.], dtype=np.float32)
    representation = AppearanceRepresentation(vec, vec[None, :], np.ones(1))
    apps = {t.track_uid: representation for t in tracks}
    gallery = MatchIdentityGallery("match", Step5GalleryConfig(use_same_shot_continuity=True))
    decisions = gallery.resolve_all(tracks, teams, numbers, apps, verified_track_uids=frozenset({"source"}))
    assert decisions["target"].jersey_number == "8"
    assert decisions["target"].reason == "same_shot_continuation_from:source"
    assert decisions["next"].status == "pending_review"
    assert gallery.summary_stats()["same_shot_continuation"] == 1

    decisions = gallery.resolve_all(tracks, teams, numbers, apps, cannot_link={("source", "target")})
    assert decisions["target"].reason != "same_shot_continuation_from:source"


def test_simultaneous_reid_claims_give_identity_to_stronger_evidence():
    observations = [FrameObservation(10, .4, (0., 0., 40., 100.))]
    tracks = [
        Tracklet(uid, "match", clip, i, observations)
        for i, (uid, clip) in enumerate([("a-weak", "query"), ("z-strong", "query"), ("seed8", "ref"), ("seed23", "ref")])
    ]

    def appearance(vector):
        v = l2_normalize(np.array(vector, dtype=np.float32))
        return AppearanceRepresentation(v, v[None, :], np.ones(1))

    teams = {t.track_uid: TeamPrediction(0, "yellow", .99) for t in tracks}
    numbers = {"seed8": NumberPrediction("8", .98), "seed23": NumberPrediction("23", .98)}
    appearances = {
        "seed8": appearance([1., 0.]),
        "seed23": appearance([.55, .84]),
        "z-strong": appearance([1., 0.]),
        "a-weak": appearance([.96, .28]),
    }
    gallery = MatchIdentityGallery("match")
    decisions = gallery.resolve_all(tracks, teams, numbers, appearances)
    assert decisions["z-strong"].jersey_number == "8"
    assert decisions["a-weak"].status == "pending_review"
    assert decisions["a-weak"].reason == "same_time_stronger_appearance_claim"
    assert decisions["a-weak"].candidate_rankings[0][0] == decisions["z-strong"].player_id


def test_motip_match_import_reads_native_clips_and_rejects_mixed_inputs(tmp_path):
    import json
    import cv2
    import pytest

    from reid_light.step0_detector_tracker import load_motip_match_exports

    metadata_dir = tmp_path / "clip" / "tracking"
    metadata_dir.mkdir(parents=True)
    rows = [
        {"video_id": "clip", "frame_idx": f, "timestamp_s": f / 25, "track_id": 42,
         "bbox_xyxy": [4., 6., 26., 42.], "det_score": .8, "category_id": 0,
         "source": "motip_sportsmot"}
        for f in (0, 2, 4)
    ]
    jsonl = metadata_dir / "tracks.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"video_id": "clip", "fps": 25, "width": 64, "height": 64, "processed_frames": 5}
    (metadata_dir / "video_meta.json").write_text(json.dumps(meta))
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 64))
    assert writer.isOpened()
    for f in range(5):
        writer.write(np.full((64, 64, 3), 20 if f < 3 else 220, dtype=np.uint8))
    writer.release()

    args = (tmp_path, {"clip": video})
    [track] = load_motip_match_exports(*args, match_id="match", scorer_track_ids={"clip": 42})["clip"]
    assert track.is_target_scorer
    assert track.track_uid == "clip:T0042"
    assert track.metadata["shot_cut_frames"] == (3,)
    assert track.observations[-1].crop_rgb.shape == (36, 22, 3)
    with pytest.raises(ValueError, match="video IDs"):
        rows[-1]["video_id"] = "other"
        jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
        load_motip_match_exports(*args, match_id="match")


def test_whole_clip_reid_evaluation_counts_false_archives_for_unseen_players():
    from reid_light.eval.benchmarks import run_masked_number_reid_simulation

    tracks = [Tracklet(uid, "m", clip, i, [FrameObservation(5, .2, (1, 1, 10, 30))])
              for i, (uid, clip) in enumerate((("a", "clip1"), ("b", "clip2")))]
    teams = {t.track_uid: TeamPrediction(0, "black") for t in tracks}
    vec = np.array([1., 0.], dtype=np.float32)
    reps = {t.track_uid: AppearanceRepresentation(vec, vec[None, :], np.ones(1)) for t in tracks}
    curves = run_masked_number_reid_simulation(
        tracks, teams, reps, {"a": "8", "b": "12"}, abs_thresholds=(.24,), split_by_clip=True,
    )
    [row] = curves
    assert row["total_masked_queries"] == 1
    assert row["known_queries"] == 0
    assert row["unseen_identity_queries"] == 1
    assert row["unseen_identity_assigned"] == 1
    assert row["auto_correct"] == 0


def test_role_review_supports_legacy_and_updated_features():
    from reid_light.role_context import annotate_role_context, role_features

    boxes = [(0.25, 0.3, .1, .2), (0.55, 0.65, .09, .2)]
    tracks = []
    for uid, (x, y, w, h) in zip(("a", "b"), boxes):
        box = ((x-w/2)*100, (y-h/2)*100, (x+w/2)*100, (y+h/2)*100)
        tracks.append(Tracklet(uid, "m", "clip", 0, [FrameObservation(f, f/25, box) for f in range(4)]))
    for version in (1, 2):
        columns = role_features(boxes, version=version).shape[1]
        w = {"mean": np.zeros(columns), "scale": np.ones(columns), "W0": np.zeros((columns, 1)),
             "b0": np.zeros(1), "W1": np.zeros((1, 1)), "b1": np.zeros(1),
             "W2": np.zeros((1, 1)), "b2": np.array([5.0]), "threshold": .95}
        if version == 2:
            w["feature_version"] = version
        annotate_role_context(tracks, (100, 100), w)
        assert all(t.metadata["review_referee"] for t in tracks)
        assert all(o.role == "player" for t in tracks for o in t.observations)


def test_manually_excluding_pending_non_player_keeps_other_cluster_members():
    tracks = [Tracklet(uid, "m", uid, i, [FrameObservation(0, 0., (0, 0, 40, 100))],
                       is_target_scorer=True) for i, uid in enumerate(("a", "b"))]
    teams = {t.track_uid: TeamPrediction(0, "white") for t in tracks}
    vec = np.array([1., 0.], dtype=np.float32)
    reps = {t.track_uid: AppearanceRepresentation(vec, vec[None, :], np.ones(1)) for t in tracks}
    gallery = MatchIdentityGallery("m")
    gallery.resolve_all(tracks, teams, {}, reps)
    cid = gallery.decisions["a"].pending_cluster_id
    assert set(gallery.pending_clusters[cid]) == {"a", "b"}
    gallery.mark_pending_non_player("a")
    assert gallery.decisions["a"].reason == "confirmed_non_player"
    assert gallery.teams["a"].is_referee
    assert not gallery.tracklets["a"].is_target_scorer
    assert gallery.pending_clusters[cid] == ["b"]
    assert gallery.summary_stats()["referee_filtered"] == 1


def test_kpr_pair_distances_match_cross_clip_contract_and_ignore_occluded_parts():
    from pipeline.identity.cross_clip import part_distances
    from reid_light.kpr import kpr_pair_distances

    rng = np.random.default_rng(7)
    raw = rng.normal(size=(4, 5, 8)).astype(np.float32)
    emb = raw / np.linalg.norm(raw, axis=-1, keepdims=True)
    vis = np.array([
        [1.0, 0.8, 0.6, 0.0, 0.4],
        [0.9, 0.7, 0.0, 0.5, 0.3],
        [0.0, 1.0, 0.0, 0.0, 0.0],  # Only 1 visible part -> < min_common_parts=2
        [1.0, 0.9, 0.8, 0.7, 0.6],
    ], dtype=np.float32)

    ref = part_distances(emb, vis, min_common_parts=2)
    got = kpr_pair_distances(emb, vis, emb, vis, min_common_parts=2)
    finite = np.isfinite(ref)
    assert np.allclose(got[finite], ref[finite], atol=1e-5)
    assert np.all(got[~finite] == 1.0)


def test_gallery_resolves_kpr_part_representations_and_preserves_frozen_anchors():
    from unittest.mock import Mock
    from cli.shot_m01 import compare_appearance_ranks, gallery_with_kpr
    from reid_light.kpr import build_kpr_representation

    tracks = [
        Tracklet(uid, "M01", f"M01_00{i+1}", 1, [FrameObservation(5, 0.1, (0, 0, 40, 90))],
                 is_target_scorer=True)
        for i, uid in enumerate(("anc_9", "anc_3", "qry_9"))
    ]
    teams = {t.track_uid: TeamPrediction(0, "yellow") for t in tracks}
    numbers = {
        "anc_9": NumberPrediction("9", confidence=1.0),
        "anc_3": NumberPrediction("3", confidence=1.0),
        "qry_9": NumberPrediction(None, abstain_reason="ebqwen_unreadable_or_invalid"),
    }
    # SigLIP collapses teammates together; KPR separates non-jersey parts (head/legs/shoes)
    collapsed = AppearanceRepresentation(
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.ones(1, dtype=np.float32),
    )
    baseline = MatchIdentityGallery("M01")
    baseline.resolve_all(tracks, teams, numbers, {t.track_uid: collapsed for t in tracks})
    assert baseline.decisions["qry_9"].status == "pending_review"

    p9 = np.array([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    p3 = np.array([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]], dtype=np.float32)
    # Query has part 0 occluded (vis=0), parts 1 & 2 visible and matching #9!
    q9 = np.array([[[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    v_full = np.ones((1, 3), dtype=np.float32)
    v_occ = np.array([[0.0, 1.0, 1.0]], dtype=np.float32)
    kpr_reps = {
        "anc_9": build_kpr_representation(p9, v_full, np.ones(1), [5], backend_name="kpr_sports_none"),
        "anc_3": build_kpr_representation(p3, v_full, np.ones(1), [5], backend_name="kpr_sports_none"),
        "qry_9": build_kpr_representation(q9, v_occ, np.ones(1), [5], backend_name="kpr_sports_none"),
    }
    extractor = Mock()
    extractor.extract_both_modes.return_value = (kpr_reps, kpr_reps)
    g_none, g_kp = gallery_with_kpr(baseline, extractor)
    assert g_none.decisions["qry_9"].status == "auto_reid"
    assert g_none.decisions["qry_9"].player_id == "M01:T0:#9"
    assert g_kp.profiles["M01:T0:#9"].anchor_track_uids == ["anc_9"]
    extractor.extract_both_modes.return_value = (kpr_reps, None)
    g_none, g_kp = gallery_with_kpr(baseline, extractor)
    assert g_kp is None and g_none.decisions["qry_9"].status == "auto_reid"

    base_rows = [dict(reid_segment_correct=True, identity_assigned=False,
                      correct_identity_in_gallery=True, correct_identity_rank_in_exported_top5=2)]
    kpr_rows = [dict(reid_segment_correct=True, identity_assigned=True,
                     correct_identity_in_gallery=True, correct_identity_rank_in_exported_top5=1)]
    ranks = compare_appearance_ranks(base_rows, kpr=kpr_rows, kpr_kp=kpr_rows)
    assert ranks == {
        "baseline_unassigned_on_correct_segment": 1,
        "with_correct_identity_in_gallery": 1,
        "siglip_rank1": 0,
        "siglip_top5": 1,
        "kpr_rank1": 1,
        "kpr_top5": 1,
        "kpr_kp_rank1": 1,
        "kpr_kp_top5": 1,
    }


def test_kpr_subprocess_extractor_verifies_sha256_and_routes_prompts(tmp_path):
    import hashlib
    from subprocess import CalledProcessError
    import pytest
    import torch
    from reid_light.kpr import KPRSubprocessExtractor

    ckpt = tmp_path / "kpr.pth.tar"
    ckpt.write_bytes(b"trusted-kpr-weights")
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    fake_repo = tmp_path / "repo"
    pkg = fake_repo / "pipeline" / "identity"
    tools_pkg = fake_repo / "tools" / "models"
    pkg.mkdir(parents=True)
    tools_pkg.mkdir(parents=True)
    for init_dir in (fake_repo / "pipeline", pkg, fake_repo / "tools", tools_pkg):
        (init_dir / "__init__.py").write_text("", encoding="utf-8")
    (tools_pkg / "kpr_checkpoint.py").write_text(
        "import hashlib\n"
        "def sha256_file(p): return hashlib.sha256(p.read_bytes()).hexdigest()\n",
        encoding="utf-8",
    )
    (pkg / "kpr_backend.py").write_text(
        "import torch\n"
        "class KPRPromptChannelMismatch(RuntimeError):\n"
        "    def __init__(self, actual, expected):\n"
        "        self.actual_channels, self.expected_channels = actual, expected\n"
        "class KPRBackend:\n"
        "    def __init__(self, *, prompt_mode, config_path, **kw):\n"
        "        self.mode, self.config_path = prompt_mode, config_path\n"
        "    def extract(self, samples, *, batch_size):\n"
        "        n = len(samples)\n"
        "        val = [0.0, 1.0] if self.mode == 'keypoints' else [1.0, 0.0]\n"
        "        if self.mode == 'keypoints':\n"
        "            assert all('keypoints_xyc' in s for s in samples)\n"
        "            if self.config_path.name == 'mismatch.yaml':\n"
        "                raise KPRPromptChannelMismatch(8, 3)\n"
        "        emb = torch.tensor(val, dtype=torch.float32).view(1, 1, 2).repeat(n, 3, 1)\n"
        "        vis = torch.ones((n, 3), dtype=torch.float32)\n"
        "        return emb, vis\n",
        encoding="utf-8",
    )

    crop = _solid_crop((200, 180, 20), h=64, w=32)
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[5] = [10.0, 15.0, 0.9]
    obs_kp = FrameObservation(1, 0.02, (0, 0, 32, 64), crop_rgb=crop, keypoints_xyc=kp, quality_score=0.9)
    obs_no_kp = FrameObservation(2, 0.04, (0, 0, 32, 64), crop_rgb=crop, keypoints_xyc=None, quality_score=0.8)
    track = Tracklet("t1", "M01", "M01_001", 1, [obs_kp, obs_no_kp], is_target_scorer=True)

    ext = KPRSubprocessExtractor(
        kpr_python=Path(sys.executable),
        kpr_root=tmp_path,
        checkpoint_path=ckpt,
        config_path=ckpt,
        device="cpu",
        expected_sha256=sha,
    )
    ext.repo_root = fake_repo
    rep_none, rep_kp = ext.extract_both_modes([track])
    assert np.allclose(rep_none["t1"].frame_embeddings[:, 0, :], [1.0, 0.0])
    # First frame had valid keypoints -> [0, 1]; second had None -> reused none [1, 0]
    assert np.allclose(rep_kp["t1"].frame_embeddings[0, 0, :], [0.0, 1.0])
    assert np.allclose(rep_kp["t1"].frame_embeddings[1, 0, :], [1.0, 0.0])
    assert ext.prompt_diagnostics["status"] == "completed"
    assert ext.prompt_diagnostics["prompted_frames"] == 1

    ext.config_path = tmp_path / "mismatch.yaml"
    fallback, unavailable = ext.extract_both_modes([track])
    assert unavailable is None
    assert np.array_equal(fallback["t1"].frame_embeddings, rep_none["t1"].frame_embeddings)
    assert ext.prompt_diagnostics == dict(status="incompatible_channels", unprompted_frames=2,
                                          keypoint_frames=1, prompted_frames=0,
                                          generated_channels=8, expected_channels=3)

    no_keypoints = Tracklet("t2", "M01", "M01_002", 1, [obs_no_kp], is_target_scorer=True)
    assert ext.extract_both_modes([no_keypoints])[1] is None
    assert ext.prompt_diagnostics["status"] == "no_valid_keypoints"

    ext_bad = KPRSubprocessExtractor(
        kpr_python=Path(sys.executable),
        kpr_root=tmp_path,
        checkpoint_path=ckpt,
        config_path=ckpt,
        device="cpu",
        expected_sha256="0" * 64,
    )
    ext_bad.repo_root = fake_repo
    with pytest.raises(CalledProcessError):
        ext_bad.extract_both_modes([track])


def test_precision_shooter_gate_requires_clean_segment_to_keep_ball_evidence():
    from dataclasses import replace

    from reid_light.shot_precision import shooter_review_reason

    track = Tracklet("scorer", "M01", "M01_001", 0, [
        FrameObservation(f, f / 25, (0, 0, 30, 60)) for f in range(20, 30)
    ])
    link = dict(status="candidate", shooter_track_id=0, selection_basis="selected_target",
                candidates=[dict(track_id=0, ball_evidence=dict(rim_anchor_source_s=1.04, action_score=.5),
                                 evidence=[dict(source_frame_idx=f) for f in (20, 21, 22)])])
    assert shooter_review_reason(link, track) is None
    assert shooter_review_reason(dict(link, status="forced_top1_target"), track) == "shooter_unverified_nomination"
    trimmed = replace(track, observations=track.observations[2:])
    assert shooter_review_reason(link, trimmed) == "shooter_contact_lost_after_cleanup"
    local = dict(link, selection_basis="local_ball_contact_action", inferred_rim_time_s=1.04,
                 candidates=[dict(track_id=0, local_contact=dict(track_id=0, source_frames=[20, 21, 22]))])
    assert shooter_review_reason(local, track) is None
    track.metadata["shot_cut_frames"] = [26]
    assert shooter_review_reason(link, track) == "shooter_segment_crosses_camera_cut"


def test_padded_jersey_views_use_unshared_times_and_keep_double_zero():
    from unittest.mock import Mock

    from reid_light.jersey_comparison import read_padded_jerseys

    track = Tracklet("a", "M01", "M01_001", 0, [
        FrameObservation(f, f / 25, (0, 0, 48, 96), quality_score=1.0,
                         is_occluded=f == 0, crop_rgb=_solid_crop((200, 0, 0)))
        for f in (0, 1, 2, 5, 7, 8)
    ])
    model = Mock()
    model.predict_images.side_effect = ["00", "00"]
    results, trace = read_padded_jerseys([track], model, keypoint_conf_threshold=.35)
    first, second = trace["a"]["frame_groups"]
    assert min(second) - max(first) >= 3 and 0 not in first
    assert results["a"].number == "00"
    assert model.predict_images.call_args_list[0].args[0][0].size == (42, 55)
    model.predict_images.side_effect = ["00", "0"]
    results, _ = read_padded_jerseys([track], model, keypoint_conf_threshold=.35)
    assert results["a"].number is None and results["a"].abstain_reason == "ebqwen_disagreement"


def test_precision_gallery_blocks_weak_anchors_conflicts_and_encoder_disagreement():
    from cli.shot_m01 import precision_gallery_variants

    uids = ["anchor_a", "anchor_b", "weak", "query", "uncertain", "conflict", "same_winner"]
    tracks = [Tracklet(uid, "M01", f"M01_{i:03d}", i) for i, uid in enumerate(uids)]
    teams = {uid: TeamPrediction(0, "yellow", .8) for uid in uids}
    teams["uncertain"] = TeamPrediction(1, "black", .59)
    teams["conflict"] = TeamPrediction(1, "black", .8)
    numbers = {uid: NumberPrediction(number, confidence=1.0)
               for uid, number in zip(uids[:3], ("00", "0", "12"), strict=True)}
    numbers["uncertain"] = NumberPrediction("2", confidence=1.0)
    numbers["conflict"] = NumberPrediction("11", confidence=1.0)
    padded = dict(numbers, conflict=NumberPrediction("1", confidence=1.0))
    trace = {"conflict": {"answers": ["1", "1"]}}

    def rep(x, y):
        vec = np.array([x, y], dtype=np.float32)
        return AppearanceRepresentation(vec, vec[None], np.ones(1))

    a, b = rep(1, 0), rep(0, 1)
    kpr_features = {uid: a for uid in uids}
    kpr_features["anchor_b"] = b
    siglip_features = dict(kpr_features, query=b)

    primary, secondary = MatchIdentityGallery("M01"), MatchIdentityGallery("M01")
    primary.resolve_all(tracks, teams, numbers, kpr_features)
    secondary.resolve_all(tracks, teams, numbers, siglip_features)
    variants = precision_gallery_variants(secondary, primary, padded, trace, {"weak": "weak_shooter"})
    assert variants["precision-shooter"].decisions["query"].status == "auto_reid"
    final = variants["precision-first"]
    assert "M01:T0:#12" not in final.profiles
    assert final.decisions["weak"].reason == "weak_shooter"
    assert final.decisions["uncertain"].reason == "team_color_uncertain"
    assert final.decisions["conflict"].reason == "conflicting_jersey_evidence"
    assert final.decisions["query"].reason == "independent_appearance_disagreement"
    assert final.decisions["same_winner"].reason == "independent_appearance_agreement"
    assert final.decisions["same_winner"].jersey_number == "00"
    final.assign_manual("query", team_id=0, jersey_number="0")
    assert final.decisions["weak"].status == "pending_review"

    result = primary.resolve_all(
        tracks[:1] + tracks[-1:], teams, numbers, kpr_features, confirmation_appearances=siglip_features,
    )
    assert result["same_winner"].reason == "appearance_confirmation_missing_rival_or_features"



def test_small_jersey_crop_is_enlarged_without_cropping():
    from PIL import Image

    from reid_light.review_model import fit_jersey_crop

    small = Image.new("RGB", (14, 35))
    normal = Image.new("RGB", (28, 35))
    assert fit_jersey_crop(small, 28).size == (28, 70)
    assert fit_jersey_crop(normal, 28) is normal
