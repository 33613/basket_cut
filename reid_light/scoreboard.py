"""Locate changes in the two score fields of a configured broadcast graphic."""

import cv2
import numpy as np


def _digit_mask(crop):
    if crop.size == 0:
        return None
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 32))
    mask = (gray > 155).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # The configured rectangles contain only the score digits. Ignore edge noise.
    glyphs = [i for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
              if 12 <= h and w >= 3 and area >= 26 and w < 60]
    if not 1 <= len(glyphs) <= 3:
        return None
    cleaned = np.isin(labels, glyphs)
    if not .03 <= cleaned.mean() <= .62:
        return None
    return cleaned


def _similarity(left, right):
    return np.count_nonzero(left & right) / max(1, np.count_nonzero(left | right))


class ScoreboardReader:
    """A time cue only. The graphic supplies no team, jersey or player label."""

    def __init__(self, regions, fps):
        self.regions = regions
        self.interval = max(1, round(fps / 4))
        self.next_frame = 0
        self.samples = []
        self.panel_reference = None

    def observe(self, frame_idx, frame):
        if not self.regions or frame_idx < self.next_frame:
            return
        self.next_frame = frame_idx + self.interval
        height, width = frame.shape[:2]
        masks = []
        logos = []
        for left, top, right, bottom in self.regions:
            crop = frame[round(top*height):round(bottom*height), round(left*width):round(right*width)]
            masks.append(_digit_mask(crop))
            edge = round(left*width)
            logo = frame[round(top*height):round(bottom*height), max(0, edge - crop.shape[1]):edge]
            if logo.size == 0:
                return
            logos.append(cv2.resize(logo, (24, 12)).astype(np.float32))
        if self.panel_reference is None and all(mask is not None for mask in masks):
            self.panel_reference = logos
        if self.panel_reference is not None and any(
            np.abs(current-ref).mean() > 18 for current,ref in zip(logos,self.panel_reference)
        ):
            masks = [None, None]
        self.samples.append((frame_idx, masks))

    def last_change(self):
        stable = []
        pending = []
        for idx, (frame, masks) in enumerate(self.samples):
            if any(m is None for m in masks):
                pending.clear()
                continue
            if pending and min(_similarity(a,b) for a,b in zip(masks, pending[0][1])) < .84:
                pending.clear()
            pending.append((frame, masks))
            if len(pending) != 3 and not (idx == len(self.samples)-1 and len(pending) == 2):
                continue
            start, pair = pending[0]
            if not stable or min(_similarity(a,b) for a,b in zip(stable[-1][1], pair)) < .80:
                stable.append((start, pair))
        if len(stable) < 2:
            return None
        (previous_start, previous), (start, current) = stable[-2:]
        scores = sorted(_similarity(a,b) for a,b in zip(previous, current))
        if scores[0] > .76 or scores[1] < .90:
            return None
        # Do not infer a time across a missing/animated graphic lasting over 1 second.
        recent = [(f, m) for f, m in self.samples if previous_start <= f < start
                  and all(x is not None for x in m)
                  and min(_similarity(a,b) for a,b in zip(m,previous)) >= .84]
        if not recent or start - recent[-1][0] > 4*self.interval:
            return None
        return {"frame":start, "source":"stable_score_graphic_change"}

    def overlay_band(self, frame_height):
        """Vertical extent of the opaque score strip, for a calibrated full-width overlay."""
        if not self.regions:
            return None
        return (min(r[1] for r in self.regions)*frame_height,
                max(r[3] for r in self.regions)*frame_height)
