"""Paired jersey reader evaluation on model-selected torso views."""


import numpy as np
from PIL import Image

from reid_light.schemas import NumberPrediction, VALID_JERSEY_SET
from reid_light.step1_track_clean import geometric_torso_crop
from reid_light.step3_jersey_ocr import aggregate_tracklet_number_probabilities

NUMBER_PROMPT = (
    "What is the player jersey number that you see in the images? "
    "Answer only 00 or a number from 0 to 99. If you cannot identify it, answer nan."
)


def select_jersey_views(track, baseline_readings, config):
    """Take up to 16 time-spread torso views admitted by the existing OCR prefilter."""
    readings = {r.frame_idx: r for r in baseline_readings
                if r.legibility_prob >= config.legibility_threshold * .5}
    candidates = []
    for obs in sorted(track.clean_observations(fallback_to_all=False), key=lambda o: o.frame_idx):
        if obs.frame_idx not in readings:
            continue
        crop = obs.torso_rgb
        if crop is None and obs.crop_rgb is not None:
            crop = geometric_torso_crop(obs.crop_rgb)
        if crop is not None and crop.size:
            candidates.append((obs, crop, readings[obs.frame_idx]))
    if len(candidates) <= 16:
        return candidates
    return [max((candidates[i] for i in group), key=lambda view: view[0].quality_score)
            for group in np.array_split(np.arange(len(candidates)), 16)]


def compare_jersey_readers(tracklets, baseline_numbers, config, model):
    """Compare cached PARSeq reads and EBQwen on exactly the same selected images."""
    parseq_numbers, ebqwen_numbers, trace = {}, {}, {}
    for track in tracklets:
        uid = track.track_uid
        old = baseline_numbers.get(uid)
        views = select_jersey_views(track, old.frame_readings if old else (), config)
        parseq_numbers[uid] = aggregate_tracklet_number_probabilities(
            [o.frame_idx for o, _, _ in views],
            [r.legibility_prob for _, _, r in views],
            [o.quality_score for o, _, _ in views],
            [r.probs for _, _, r in views],
            cfg=config,
        )
        groups = (views[::2], views[1::2])
        frame_groups = [[o.frame_idx for o, _, _ in group] for group in groups]
        answers = []
        number = None
        reason = "ebqwen_insufficient_distinct_frames"
        if len(views) >= 2 and views[-1][0].frame_idx - views[0][0].frame_idx >= config.min_winner_frame_span:
            answers = [model.predict_images([Image.fromarray(crop) for _, crop, _ in group], NUMBER_PROMPT)
                       for group in groups]
            if answers[0] == answers[1] and answers[0] in VALID_JERSEY_SET:
                number, reason = answers[0], None
            elif any(answer not in VALID_JERSEY_SET for answer in answers):
                reason = "ebqwen_unreadable_or_invalid"
            else:
                reason = "ebqwen_disagreement"
        # This is the vote agreement used for ordering anchors, not a probability.
        ebqwen_numbers[uid] = NumberPrediction(
            number=number, confidence=float(number is not None), total_frame_count=len(views),
            abstain_reason=reason,
        )
        trace[uid] = dict(frame_groups=frame_groups, answers=answers, number=number, abstain_reason=reason)
    return parseq_numbers, ebqwen_numbers, trace


def read_padded_jerseys(tracklets, model, *, keypoint_conf_threshold):
    """Read two temporally separate groups of clean, wider upper-body crops."""
    numbers, trace = {}, {}
    for track in tracklets:
        views = sorted(
            (o for o in track.clean_observations(fallback_to_all=False)
             if o.crop_rgb is not None and o.crop_rgb.size),
            key=lambda o: o.frame_idx,
        )
        groups = ([], [])
        if views:
            middle = (views[0].timestamp_s + views[-1].timestamp_s) / 2
            early = [o for o in views if o.timestamp_s <= middle - .06 + 1e-9]
            late = [o for o in views if o.timestamp_s >= middle + .06 - 1e-9]
            groups = tuple(
                [max(bucket, key=lambda o: _padded_view_quality(o, keypoint_conf_threshold))
                 for bucket in np.array_split(np.asarray(group, dtype=object), min(len(group), 4))]
                if group else []
                for group in (early, late)
            )
        answers = []
        number, reason = None, "ebqwen_insufficient_distinct_frames"
        if all(groups):
            answers = [
                model.predict_images([
                    Image.fromarray(geometric_torso_crop(o.crop_rgb, shrink_x=.06, top_y=.08, bottom_y=.66))
                    for o in group
                ], NUMBER_PROMPT)
                for group in groups
            ]
            if answers[0] == answers[1] and answers[0] in VALID_JERSEY_SET:
                number, reason = answers[0], None
            elif all(answer in VALID_JERSEY_SET for answer in answers):
                reason = "ebqwen_disagreement"
            else:
                reason = "ebqwen_unreadable_or_invalid"
        uid = track.track_uid
        numbers[uid] = NumberPrediction(
            number=number,
            confidence=float(number is not None),
            total_frame_count=sum(map(len, groups)),
            abstain_reason=reason,
        )
        trace[uid] = dict(number=number, answers=answers, abstain_reason=reason,
                          frame_groups=[[o.frame_idx for o in group] for group in groups])
    return numbers, trace


def _padded_view_quality(obs, keypoint_conf_threshold):
    """Prefer a wide visible shoulder span without guessing front versus back."""
    pose = obs.keypoints_xyc
    if pose is None or len(pose) < 7 or min(pose[5, 2], pose[6, 2]) < keypoint_conf_threshold:
        return obs.quality_score
    span = abs(pose[5, 0] - pose[6, 0]) / obs.crop_rgb.shape[1]
    return obs.quality_score * (1.0 + .25 * min(1.0, span))
