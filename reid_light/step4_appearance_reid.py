"""Step 4: Lightweight tracklet-level appearance feature extraction for unnumbered players.

Supports pluggable backends natively compatible with Colab Python 3.12 + PyTorch 2.x:
- ``osnet_ain`` (Default, 2.2M params): cross-domain OSNet-AIN-x1.0 (loaded via BoxMOT
  with local Drive caching + automatic pure-timm instance-normalized fallback if Google Drive
  public gdown links are rate-limited).
- ``siglip`` (Comparison switch, ~86M params): SigLIP-Base visual encoder.

Each clean frame is encoded using a dual-region representation (full body + torso crop)
and pooled across top-K clean frames of the tracklet via quality-weighted L2 normalization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from reid_light.config import Step4ReIDConfig
from reid_light.schemas import AppearanceRepresentation, Tracklet
from reid_light.siglip import encode_siglip_crops
from reid_light.step1_track_clean import geometric_torso_crop


def l2_normalize(vec: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    return vec / np.maximum(norm, 1e-6)


class TrackletAppearanceExtractor:
    """Extracts quality-weighted tracklet embeddings and top-K frame banks."""

    def __init__(
        self,
        cfg: Step4ReIDConfig | None = None,
        *,
        weights_dir: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.cfg = cfg or Step4ReIDConfig()
        self.weights_dir = Path(weights_dir) if weights_dir else Path("./checkpoints")
        self.device = device
        self._encoder = None
        self._active_backend_name = self.cfg.backend

    def _ensure_encoder(self):
        if self._encoder is not None:
            return self._encoder
        import torch

        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        if self.cfg.backend == "osnet_ain":
            self._encoder = self._load_osnet_or_fallback()
        elif self.cfg.backend == "siglip":
            from transformers import AutoImageProcessor, AutoModel

            proc = AutoImageProcessor.from_pretrained(self.cfg.siglip_model)
            mod = AutoModel.from_pretrained(self.cfg.siglip_model).to(self.device).eval()
            self._encoder = ("siglip", mod, proc)
            self._active_backend_name = "siglip"
        else:
            raise ValueError(f"Unknown Step 4 ReID backend: {self.cfg.backend!r}")
        return self._encoder

    def _load_osnet_or_fallback(self):
        """Load standalone OSNet-AIN-x1.0 (2.2M) with multi-source ReID weights from HuggingFace."""
        from reid_light.osnet_ain import load_osnet_ain_x1_0_reid

        self.weights_dir.mkdir(parents=True, exist_ok=True)
        local_ckpt = self.weights_dir / self.cfg.osnet_weights
        model = load_osnet_ain_x1_0_reid(
            checkpoint_path=local_ckpt if local_ckpt.is_file() else None,
            device=self.device,
        )
        self._active_backend_name = "osnet_ain_x1_0"
        return ("osnet", model)

    def encode_crops(self, rgb_crops: Sequence[np.ndarray], batch_size: int = 64) -> np.ndarray:
        """Encode a batch of RGB crops into L2-normalized vectors of shape (N, D)."""
        if not rgb_crops:
            return np.zeros((0, 512), dtype=np.float32)
        import torch

        enc = self._ensure_encoder()
        kind = enc[0]
        outputs: list[np.ndarray] = []

        if kind in {"osnet", "timm"}:
            model = enc[1]
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, len(rgb_crops), batch_size):
                    batch = []
                    for img in rgb_crops[start : start + batch_size]:
                        r = cv2.resize(img, (128, 256), interpolation=cv2.INTER_LINEAR)
                        arr = (r.astype(np.float32) / 255.0 - mean) / std
                        batch.append(np.transpose(arr, (2, 0, 1)))
                    x = torch.from_numpy(np.stack(batch, axis=0)).to(self.device)
                    feat = model(x)
                    if isinstance(feat, (tuple, list)):
                        feat = feat[0]
                    outputs.append(l2_normalize(feat.cpu().numpy().astype(np.float32), axis=-1))

        elif kind == "siglip":
            _, model, processor = enc
            return encode_siglip_crops(rgb_crops, model, processor, self.device, batch_size)

        return np.concatenate(outputs, axis=0)

    def extract_tracklets(
        self,
        tracklets: Sequence[Tracklet],
    ) -> dict[str, AppearanceRepresentation]:
        """Compute dual-region (body + torso) quality-weighted representations for tracklets."""
        body_crops: list[np.ndarray] = []
        torso_crops: list[np.ndarray] = []
        owners: list[tuple[str, int, float]] = []

        for t in tracklets:
            clean = [
                o for o in t.clean_observations(fallback_to_all=False)
                if o.crop_rgb is not None and o.crop_rgb.size > 0
            ]
            if not clean:
                continue
            clean.sort(key=lambda o: o.quality_score, reverse=True)
            chosen = clean[: self.cfg.top_k_frames]
            for o in chosen:
                body_crops.append(o.crop_rgb)
                torso = o.torso_rgb if o.torso_rgb is not None else geometric_torso_crop(o.crop_rgb)
                torso_crops.append(torso)
                owners.append((t.track_uid, o.frame_idx, max(0.05, float(o.quality_score))))

        if not body_crops:
            return {}

        body_embs = self.encode_crops(body_crops)
        torso_embs = self.encode_crops(torso_crops)
        fused = l2_normalize(
            self.cfg.body_weight * body_embs + self.cfg.torso_weight * torso_embs,
            axis=-1,
        )

        by_uid: dict[str, list[tuple[int, float, np.ndarray]]] = {}
        for (uid, fidx, w), vec in zip(owners, fused):
            by_uid.setdefault(uid, []).append((fidx, w, vec))

        results: dict[str, AppearanceRepresentation] = {}
        for uid, items in by_uid.items():
            items.sort(key=lambda x: x[1], reverse=True)
            f_idxs = [x[0] for x in items]
            weights = np.array([x[1] for x in items], dtype=np.float32)
            weights /= max(float(weights.sum()), 1e-6)
            f_embs = np.stack([x[2] for x in items], axis=0)
            pooled = l2_normalize(np.sum(f_embs * weights[:, None], axis=0))
            results[uid] = AppearanceRepresentation(
                embedding=pooled.astype(np.float32),
                frame_embeddings=f_embs.astype(np.float32),
                frame_weights=weights,
                frame_indices=f_idxs,
                backend_name=self._active_backend_name,
            )
        return results
