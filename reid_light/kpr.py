"""Isolated KPR multi-part appearance adapter for frozen shooter ReID comparisons."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Sequence

import cv2
import numpy as np

from reid_light.schemas import AppearanceRepresentation, Tracklet
from reid_light.step4_appearance_reid import l2_normalize


_KPR_WORKER = """
import json
import sys
from pathlib import Path
import numpy as np

repo_root, kpr_root, config_path, ckpt_path, expected_sha, in_npz, out_npz, batch_s, use_gpu_s = sys.argv[1:10]
sys.path.insert(0, repo_root)

from pipeline.identity.kpr_backend import KPRBackend, KPRPromptChannelMismatch
from tools.models.kpr_checkpoint import sha256_file

actual_sha = sha256_file(Path(ckpt_path))
if expected_sha and actual_sha != expected_sha.lower().strip():
    raise RuntimeError(f"KPR checkpoint SHA-256 mismatch: expected={expected_sha}, actual={actual_sha}")

with np.load(in_npz, allow_pickle=False) as data:
    flat_bgr = data["flat_bgr"]
    shapes = data["shapes"]
    kps = data["keypoints_xyc"]
    has_kp = data["has_keypoints"]

crops = []
offset = 0
for h, w, c in shapes:
    size = int(h * w * c)
    crops.append(flat_bgr[offset : offset + size].reshape((int(h), int(w), int(c))))
    offset += size

batch_size = int(batch_s)
use_gpu = use_gpu_s == "1"

backend_none = KPRBackend(
    kpr_root=Path(kpr_root),
    config_path=Path(config_path),
    checkpoint_path=Path(ckpt_path),
    prompt_mode="none",
    use_gpu=use_gpu,
)
emb_none_t, vis_none_t = backend_none.extract([{"image": img} for img in crops], batch_size=batch_size)
emb_none = emb_none_t.numpy().astype(np.float32)
vis_none = vis_none_t.numpy().astype(np.float32)
del backend_none

outputs = dict(emb_none=emb_none, vis_none=vis_none)
kp_indices = [i for i, flag in enumerate(has_kp) if bool(flag)]
prompt_diagnostics = dict(status="no_valid_keypoints", unprompted_frames=len(crops),
                          keypoint_frames=len(kp_indices), prompted_frames=0)
if kp_indices:
    backend_kp = KPRBackend(
        kpr_root=Path(kpr_root),
        config_path=Path(config_path),
        checkpoint_path=Path(ckpt_path),
        prompt_mode="keypoints",
        use_gpu=use_gpu,
    )
    empty_neg = np.empty((0, 17, 3), dtype=np.float32)
    prompted_samples = [
        {"image": crops[i], "keypoints_xyc": kps[i], "negative_kps": empty_neg}
        for i in kp_indices
    ]
    try:
        emb_p_t, vis_p_t = backend_kp.extract(prompted_samples, batch_size=batch_size)
    except KPRPromptChannelMismatch as exc:
        prompt_diagnostics.update(status="incompatible_channels", generated_channels=exc.actual_channels,
                                  expected_channels=exc.expected_channels)
        print(f"KPR keypoint comparison skipped. {exc}", file=sys.stderr, flush=True)
    else:
        emb_kp = emb_none.copy()
        vis_kp = vis_none.copy()
        emb_kp[kp_indices] = emb_p_t.numpy().astype(np.float32)
        vis_kp[kp_indices] = vis_p_t.numpy().astype(np.float32)
        outputs.update(emb_kp=emb_kp, vis_kp=vis_kp)
        prompt_diagnostics.update(status="completed", prompted_frames=len(kp_indices))

np.savez_compressed(out_npz, **outputs, prompt_diagnostics=json.dumps(prompt_diagnostics))
"""


def sanitize_kpr_parts(
    embeddings: np.ndarray,
    visibility: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure part vectors are finite unit-norm where visible and visibility lies in [0, 1]."""
    emb = np.asarray(embeddings, dtype=np.float32)
    vis = np.clip(np.asarray(visibility, dtype=np.float32), 0.0, 1.0)
    norms = np.linalg.norm(emb, axis=-1)
    active = norms > 1e-5
    vis = np.where(active, vis, 0.0).astype(np.float32)
    already_unit = np.abs(norms - 1.0) <= 1e-6
    normalized = emb / np.maximum(norms[..., None], 1e-12)
    unit_emb = np.where(
        active[..., None],
        np.where(already_unit[..., None], emb, normalized),
        0.0,
    ).astype(np.float32)
    return unit_emb, vis


def pool_kpr_parts(
    frame_embeddings: np.ndarray,
    frame_visibility: np.ndarray,
    frame_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool frame-level KPR part features weighted by part visibility and frame quality."""
    fe, fv = sanitize_kpr_parts(frame_embeddings, frame_visibility)
    if frame_weights is not None:
        fw = np.asarray(frame_weights, dtype=np.float32)
        fw = fw / max(float(fw.sum()), 1e-6)
        weights = fv * fw[:, None]
    else:
        weights = fv
    denom = weights.sum(axis=0)
    pooled = (fe * weights[..., None]).sum(axis=0) / np.maximum(denom[:, None], 1e-12)
    pooled_vis = fv.mean(axis=0).astype(np.float32)
    pooled_vis[denom <= 1e-12] = 0.0
    return sanitize_kpr_parts(pooled, pooled_vis)


def kpr_pair_distances(
    left_embeddings: np.ndarray,
    left_visibility: np.ndarray,
    right_embeddings: np.ndarray,
    right_visibility: np.ndarray,
    *,
    min_common_parts: int = 2,
) -> np.ndarray:
    """Visibility-weighted KPR body-part distance in [0, 1] for M x N pairs."""
    le, lv = sanitize_kpr_parts(left_embeddings, left_visibility)
    re, rv = sanitize_kpr_parts(right_embeddings, right_visibility)
    if le.ndim != 3 or re.ndim != 3 or le.shape[1:] != re.shape[1:]:
        raise ValueError(f"Incompatible KPR part shapes: {le.shape} vs {re.shape}")
    m, parts, _ = le.shape
    n = re.shape[0]
    le_sq = np.square(le).sum(axis=-1)
    re_sq = np.square(re).sum(axis=-1)
    numerator = np.zeros((m, n), dtype=np.float32)
    denominator = np.zeros((m, n), dtype=np.float32)
    common = np.zeros((m, n), dtype=np.int16)
    for part in range(parts):
        squared = le_sq[:, part, None] + re_sq[None, :, part] - 2.0 * (le[:, part] @ re[:, part].T)
        weights = np.sqrt(lv[:, part, None] * rv[None, :, part])
        numerator += np.sqrt(np.maximum(squared, 0.0)) * weights
        denominator += weights
        common += weights > 0
    valid = (denominator > 1e-12) & (common >= min_common_parts)
    out = np.ones((m, n), dtype=np.float32)
    out[valid] = np.clip((numerator[valid] / denominator[valid]) * 0.5, 0.0, 1.0)
    return out


def build_kpr_representation(
    frame_embeddings: np.ndarray,
    frame_visibility: np.ndarray,
    frame_weights: np.ndarray,
    frame_indices: list[int],
    *,
    backend_name: str,
) -> AppearanceRepresentation:
    fe, fv = sanitize_kpr_parts(frame_embeddings, frame_visibility)
    fw = np.asarray(frame_weights, dtype=np.float32)
    fw = fw / max(float(fw.sum()), 1e-6)
    pooled_emb, pooled_vis = pool_kpr_parts(fe, fv, fw)
    return AppearanceRepresentation(
        embedding=pooled_emb,
        frame_embeddings=fe,
        frame_weights=fw,
        frame_indices=list(frame_indices),
        backend_name=backend_name,
        part_visibility=pooled_vis,
        frame_part_visibility=fv,
    )


class KPRSubprocessExtractor:
    """Extract unprompted and, when supported, keypoint-prompted representations."""

    def __init__(
        self,
        *,
        kpr_python: Path,
        kpr_root: Path,
        checkpoint_path: Path,
        config_path: Path | None = None,
        top_k_frames: int = 8,
        keypoint_conf_threshold: float = 0.35,
        device: str = "cuda:0",
        batch_size: int = 64,
        expected_sha256: str | None = None,
    ) -> None:
        from tools.models.kpr_checkpoint import PUBLISHED_SHA256

        self.repo_root = Path(__file__).resolve().parents[1]
        self.kpr_python = kpr_python.expanduser().absolute()
        self.kpr_root = kpr_root.expanduser().resolve()
        self.checkpoint_path = checkpoint_path.expanduser().resolve()
        self.config_path = (
            config_path.expanduser().resolve()
            if config_path is not None
            else (self.repo_root / "configs/kpr/multidataset_sports_test.yaml")
        )
        self.top_k_frames = top_k_frames
        self.keypoint_conf_threshold = keypoint_conf_threshold
        self.device = device
        self.batch_size = batch_size
        self.expected_sha256 = PUBLISHED_SHA256 if expected_sha256 is None else expected_sha256
        self.prompt_diagnostics: dict[str, int | str] = {}

    def extract_both_modes(
        self,
        tracklets: Sequence[Tracklet],
    ) -> tuple[dict[str, AppearanceRepresentation], dict[str, AppearanceRepresentation] | None]:
        from pipeline.identity.archive import keypoints_for_crop

        bgr_crops: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []
        has_kp_list: list[bool] = []
        owners: list[tuple[str, int, float]] = []

        for t in tracklets:
            clean = [
                o for o in t.clean_observations(fallback_to_all=False)
                if o.crop_rgb is not None and o.crop_rgb.size > 0
            ]
            if not clean:
                continue
            clean.sort(key=lambda o: o.quality_score, reverse=True)
            for o in clean[: self.top_k_frames]:
                bgr = cv2.cvtColor(o.crop_rgb, cv2.COLOR_RGB2BGR)
                h, w = bgr.shape[:2]
                if o.keypoints_xyc is not None and np.asarray(o.keypoints_xyc).shape == (17, 3):
                    kp = keypoints_for_crop(
                        o.keypoints_xyc,
                        crop_xyxy=(0, 0, w, h),
                        coordinate_space="crop",
                        allow_many=False,
                    )
                    valid_kp = bool(np.any(kp[:, 2] >= self.keypoint_conf_threshold))
                else:
                    kp = np.zeros((17, 3), dtype=np.float32)
                    valid_kp = False
                bgr_crops.append(bgr)
                kps_list.append(kp)
                has_kp_list.append(valid_kp)
                owners.append((t.track_uid, o.frame_idx, max(0.05, float(o.quality_score))))

        if not bgr_crops:
            self.prompt_diagnostics = dict(status="no_usable_crops", unprompted_frames=0,
                                           keypoint_frames=0, prompted_frames=0)
            return {}, None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        env = dict(os.environ, PYTHONPATH=str(self.repo_root))
        use_gpu = "0" if str(self.device) == "cpu" else "1"
        if str(self.device).startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = str(self.device).split(":", 1)[1]

        with TemporaryDirectory(prefix="kpr-shot-") as tmp:
            in_npz = Path(tmp) / "inputs.npz"
            out_npz = Path(tmp) / "outputs.npz"
            np.savez(
                in_npz,
                flat_bgr=np.concatenate([c.reshape(-1) for c in bgr_crops]),
                shapes=np.asarray([c.shape for c in bgr_crops], dtype=np.int32),
                keypoints_xyc=np.stack(kps_list, axis=0).astype(np.float32),
                has_keypoints=np.asarray(has_kp_list, dtype=bool),
            )
            subprocess.run(
                [
                    str(self.kpr_python), "-u", "-c", _KPR_WORKER,
                    str(self.repo_root), str(self.kpr_root), str(self.config_path),
                    str(self.checkpoint_path), self.expected_sha256,
                    str(in_npz), str(out_npz), str(self.batch_size), use_gpu,
                ],
                cwd=str(self.repo_root),
                env=env,
                check=True,
            )
            with np.load(out_npz, allow_pickle=False) as res:
                self.prompt_diagnostics = json.loads(res["prompt_diagnostics"].item())
                unprompted = self._group_by_track(owners, res["emb_none"], res["vis_none"], "kpr_sports_none")
                prompted = None
                if self.prompt_diagnostics["status"] == "completed":
                    prompted = self._group_by_track(owners, res["emb_kp"], res["vis_kp"], "kpr_sports_keypoints")

        return unprompted, prompted

    @staticmethod
    def _group_by_track(
        owners: Sequence[tuple[str, int, float]],
        embeddings: np.ndarray,
        visibility: np.ndarray,
        backend_name: str,
    ) -> dict[str, AppearanceRepresentation]:
        by_uid: dict[str, list[tuple[int, float, np.ndarray, np.ndarray]]] = {}
        for (uid, fidx, w), emb, vis in zip(owners, embeddings, visibility):
            by_uid.setdefault(uid, []).append((fidx, w, emb, vis))

        out: dict[str, AppearanceRepresentation] = {}
        for uid, items in by_uid.items():
            items.sort(key=lambda x: x[1], reverse=True)
            out[uid] = build_kpr_representation(
                frame_embeddings=np.stack([x[2] for x in items], axis=0),
                frame_visibility=np.stack([x[3] for x in items], axis=0),
                frame_weights=np.asarray([x[1] for x in items], dtype=np.float32),
                frame_indices=[x[0] for x in items],
                backend_name=backend_name,
            )
        return out
