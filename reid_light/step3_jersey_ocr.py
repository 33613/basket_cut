"""Step 3: Lightweight Jersey Number Recognition (Legibility Gate + PARSeq + Tracklet Voting).

Replaces heavy VLM (Qwen-VL) number reading with a ~26.5M total parameter pipeline inspired by
Koshkina & Elder (CVPRW 2024):
1. ``LegibilityClassifier`` (MobileNetV3-Small, 2.5M): filters out blurred/side/occluded crops.
2. ``PARSeqDigitRecognizer`` (PARSeq, ~24M via torch.hub): computes exact sequence probabilities
   over all 101 valid basketball numbers ("00" and "0".."99") while penalizing chest wordmarks
   (e.g. "BULLS", "NIKE") via non-digit probability mass!
3. ``TrackletNumberAggregator``: quality & legibility weighted probability consolidation across
   the tracklet with strict top-1 confidence, top1-top2 margin, optional team roster masking,
   and same-frame same-team duplicate number conflict resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from reid_light.config import Step3JNRConfig
from reid_light.schemas import (
    VALID_JERSEY_NUMBERS,
    FrameNumberReading,
    NumberPrediction,
    Tracklet,
    normalize_jersey_label,
)
from reid_light.step1_track_clean import geometric_torso_crop


class LegibilityClassifier:
    """Binary CNN gate predicting P(number is visible & legible | torso crop)."""

    def __init__(
        self,
        backbone_name: str = "mobilenetv3_small_100",
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.backbone_name = backbone_name
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        import timm
        import torch

        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        has_ckpt = self.checkpoint_path is not None and self.checkpoint_path.is_file()
        model = timm.create_model(
            self.backbone_name,
            pretrained=not has_ckpt,
            num_classes=1,
        )
        if has_ckpt:
            state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"] if "model" in state else state)
            self.is_trained = True
        else:
            # Untrained classification head has random weights; fall back to heuristic quality
            # until fine-tuned on E-BARD JNR or loaded from checkpoint.
            self.is_trained = False
        self._model = model.to(self.device).eval()
        return self._model

    @staticmethod
    def _preprocess_batch(rgb_crops: Sequence[np.ndarray]):
        import torch

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensors = []
        for img in rgb_crops:
            resized = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
            arr = (resized.astype(np.float32) / 255.0 - mean) / std
            tensors.append(np.transpose(arr, (2, 0, 1)))
        return torch.from_numpy(np.stack(tensors, axis=0))

    def predict_proba(self, rgb_crops: Sequence[np.ndarray], batch_size: int = 64) -> np.ndarray:
        """Return legibility probability in [0, 1] for each crop."""
        if not rgb_crops:
            return np.zeros(0, dtype=np.float32)
        has_checkpoint = self.checkpoint_path is not None and self.checkpoint_path.is_file()
        if not has_checkpoint and not getattr(self, "is_trained", False):
            # Clean contrast + edge density heuristic before checkpoint is trained
            scores = []
            for crop in rgb_crops:
                gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                lap = float(cv2.Laplacian(cv2.resize(gray, (64, 64)), cv2.CV_64F).var())
                contrast = float(np.std(gray))
                s = min(0.95, (min(1.0, lap / 350.0) * 0.6 + min(1.0, contrast / 55.0) * 0.4))
                scores.append(max(0.1, s))
            return np.array(scores, dtype=np.float32)

        model = self._ensure_model()
        import torch

        probs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(rgb_crops), batch_size):
                x = self._preprocess_batch(rgb_crops[start : start + batch_size]).to(self.device)
                logits = model(x).squeeze(-1)
                p = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
                probs.append(np.atleast_1d(p))
        return np.concatenate(probs, axis=0)

    def fit(
        self,
        train_items: Sequence[tuple[str | Path, int]],
        val_items: Sequence[tuple[str | Path, int]] | None = None,
        *,
        epochs: int = 6,
        batch_size: int = 64,
        lr: float = 1e-3,
        save_path: str | Path | None = None,
    ) -> dict[str, list[float]]:
        """Fine-tune the binary legibility gate on (image_path, is_legible_0_or_1) pairs."""
        import timm
        import torch
        from torch.utils.data import DataLoader, Dataset

        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        class _CropDS(Dataset):
            def __init__(self, pairs, augment: bool = False):
                self.pairs = list(pairs)
                self.augment = augment

            def __len__(self):
                return len(self.pairs)

            def __getitem__(self, idx):
                path, label = self.pairs[idx]
                bgr = cv2.imread(str(path))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((64, 64, 3), dtype=np.uint8)
                if self.augment:
                    if np.random.rand() < 0.3:
                        # Random slight brightness/contrast jitter
                        alpha = np.random.uniform(0.8, 1.2)
                        beta = np.random.uniform(-15, 15)
                        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                x = LegibilityClassifier._preprocess_batch([rgb])[0]
                return x, torch.tensor(float(label), dtype=torch.float32)

        model = timm.create_model(self.backbone_name, pretrained=True, num_classes=1).to(self.device)
        pos_count = max(1, sum(lbl for _, lbl in train_items))
        neg_count = max(1, len(train_items) - pos_count)
        pos_weight = torch.tensor([neg_count / float(pos_count)], device=self.device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        train_loader = DataLoader(_CropDS(train_items, augment=True), batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(_CropDS(val_items, augment=False), batch_size=batch_size, shuffle=False, num_workers=2) if val_items else None

        history: dict[str, list[float]] = {"train_loss": [], "val_acc": []}
        best_val = -1.0
        for _ in range(epochs):
            model.train()
            running_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                logits = model(x).squeeze(-1)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(y)
            history["train_loss"].append(running_loss / max(1, len(train_items)))

            if val_loader is not None:
                model.eval()
                correct, total = 0, 0
                with torch.inference_mode():
                    for x, y in val_loader:
                        x, y = x.to(self.device), y.to(self.device)
                        preds = (torch.sigmoid(model(x).squeeze(-1)) >= 0.5).float()
                        correct += int((preds == y).sum().item())
                        total += len(y)
                val_acc = correct / max(1, total)
                history["val_acc"].append(val_acc)
                if save_path and val_acc >= best_val:
                    best_val = val_acc
                    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": model.state_dict(), "backbone": self.backbone_name}, save_path)

        if save_path and val_loader is None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "backbone": self.backbone_name}, save_path)

        if save_path and val_loader is not None and best_val >= 0:
            state = torch.load(save_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
        model.eval()
        self._model = model
        self.is_trained = True
        if save_path:
            self.checkpoint_path = Path(save_path)
        return history


class PARSeqDigitRecognizer:
    """Scene Text Recognition wrapper around PARSeq computing exact 101-number distributions."""

    def __init__(
        self,
        arch: str = "parseq",
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
        local_repo: str | Path | None = None,
    ) -> None:
        self.arch = arch
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.local_repo = Path(local_repo).expanduser().resolve() if local_repo else None
        self.device = device
        self._model = None
        self._digit_ids: dict[str, int] = {}
        self._eos_id: int = 0
        self._img_size: tuple[int, int] = (32, 128)  # (H, W) expected by PARSeq

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        import torch

        if self.device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        has_checkpoint = self.checkpoint_path is not None and self.checkpoint_path.is_file()
        if self.local_repo is not None:
            model = torch.hub.load(str(self.local_repo), self.arch, source="local", pretrained=not has_checkpoint)
        else:
            model = torch.hub.load("baudm/parseq", self.arch, pretrained=not has_checkpoint, trust_repo=True)
        if has_checkpoint:
            state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            state_dict = state.get("model", state)
            # Official PARSeq weights contain the inner network. Fine-tuned
            # checkpoints saved here contain the Lightning wrapper.
            if state_dict.keys() == model.model.state_dict().keys():
                model.model.load_state_dict(state_dict)
            else:
                model.load_state_dict(state_dict)

        model = model.to(self.device).eval()
        self._model = model

        # Extract exact token indices for '0'..'9' and EOS from PARSeq's tokenizer
        tok = model.tokenizer
        self._eos_id = int(getattr(tok, "eos_id", 0))
        self._digit_ids = {}
        for d in "0123456789":
            encoded = tok.encode([d])  # shape (1, 3): [BOS, digit_id, EOS]
            self._digit_ids[d] = int(encoded[0, 1].item())

        if hasattr(model, "hparams") and hasattr(model.hparams, "img_size"):
            sz = tuple(model.hparams.img_size)
            if len(sz) == 2:
                self._img_size = (int(sz[0]), int(sz[1]))
        return self._model

    def _preprocess_batch(self, rgb_crops: Sequence[np.ndarray]):
        import torch

        target_h, target_w = self._img_size
        tensors = []
        for img in rgb_crops:
            # Pad aspect-preservingly slightly so narrow single digits aren't stretched 4x wide
            resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            # PARSeq normalizes RGB in [-1, 1] (mean=0.5, std=0.5)
            arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
            tensors.append(np.transpose(arr, (2, 0, 1)))
        return torch.from_numpy(np.stack(tensors, axis=0))

    def predict_distributions(
        self,
        rgb_crops: Sequence[np.ndarray],
        *,
        batch_size: int = 64,
    ) -> list[dict[str, float]]:
        """Return per-crop probability dictionary over VALID_JERSEY_NUMBERS.

        Note: probabilities intentionally sum to ``<= 1.0`` (the remaining mass corresponds
        to non-digit letters like team wordmarks "LAKERS" or 3+ character strings), so
        chest wordmark crops naturally receive low jersey-number probability!
        """
        if not rgb_crops:
            return []
        import torch

        model = self._ensure_model()
        decoder = getattr(model, "model", model)
        digits = tuple(self._digit_ids)
        doubles = tuple(number for number in VALID_JERSEY_NUMBERS if len(number) == 2)
        bos_id = model.tokenizer.bos_id
        eos_id = self._eos_id

        def next_token_probs(memory, prefixes):
            tokens = torch.tensor(
                [[bos_id, *(self._digit_ids[c] for c in prefix)] for prefix in prefixes],
                device=memory.device,
            )
            # Limit decoder memory independently of the number of candidate prefixes.
            mask = torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool, device=memory.device).triu(1)
            parts = []
            for start in range(0, len(memory) * len(tokens), batch_size):
                idx = torch.arange(start, min(start + batch_size, len(memory) * len(tokens)), device=memory.device)
                contexts = tokens[idx % len(tokens)]
                encoded = memory[idx // len(tokens)]
                hidden = decoder.decode(contexts, encoded, tgt_mask=mask, tgt_query_mask=mask)
                parts.append(decoder.head(hidden[:, -1]).float().softmax(dim=-1))
            return torch.cat(parts).reshape(len(memory), len(tokens), -1).cpu().numpy()

        all_dists: list[dict[str, float]] = []
        with torch.inference_mode():
            for start in range(0, len(rgb_crops), batch_size):
                x = self._preprocess_batch(rgb_crops[start : start + batch_size]).to(self.device)
                memory = decoder.encode(x)
                first = next_token_probs(memory, ("",))[:, 0]
                second = next_token_probs(memory, digits)
                end = next_token_probs(memory, doubles)[..., eos_id]
                for i in range(len(x)):
                    dist = {
                        digit: float(first[i, self._digit_ids[digit]] * second[i, j, eos_id])
                        for j, digit in enumerate(digits)
                    }
                    for j, number in enumerate(doubles):
                        d1, d2 = number
                        dist[number] = float(
                            first[i, self._digit_ids[d1]]
                            * second[i, int(d1), self._digit_ids[d2]]
                            * end[i, j]
                        )
                    all_dists.append(dist)
        return all_dists

    def finetune(
        self,
        train_items: Sequence[tuple[str | Path, str]],
        val_items: Sequence[tuple[str | Path, str]] | None = None,
        *,
        epochs: int = 8,
        batch_size: int = 64,
        lr: float = 5e-5,
        save_path: str | Path | None = None,
    ) -> dict[str, list[float]]:
        """Fine-tune PARSeq on legible basketball torso crops (image_path, number_str)."""
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset

        model = self._ensure_model()
        img_size = self._img_size

        class _DigitDS(Dataset):
            def __init__(self, items, augment: bool = False):
                self.items = [(p, lbl) for p, lbl in items if normalize_jersey_label(lbl) is not None]
                self.augment = augment

            def __len__(self):
                return len(self.items)

            def __getitem__(self, idx):
                path, lbl = self.items[idx]
                norm_lbl = normalize_jersey_label(lbl)
                bgr = cv2.imread(str(path))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((64, 64, 3), dtype=np.uint8)
                if self.augment and np.random.rand() < 0.4:
                    alpha = np.random.uniform(0.8, 1.2)
                    beta = np.random.uniform(-18, 18)
                    rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                resized = cv2.resize(rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_CUBIC)
                arr = np.transpose((resized.astype(np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))
                return torch.from_numpy(arr), norm_lbl

        train_ds = _DigitDS(train_items, augment=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        history: dict[str, list[float]] = {"train_loss": [], "val_acc": []}
        best_val = -1.0
        for _ in range(epochs):
            model.train()
            total_loss, count = 0.0, 0
            for x, labels in train_loader:
                x = x.to(self.device)
                optimizer.zero_grad()
                tgt = model.tokenizer.encode(list(labels), device=self.device)
                decoder = getattr(model, "model", model)
                tgt_in = tgt[:, :-1]
                mask = torch.ones(tgt_in.shape[1], tgt_in.shape[1], dtype=torch.bool, device=x.device).triu(1)
                pad = (tgt_in == model.tokenizer.pad_id) | (tgt_in == model.tokenizer.eos_id)
                encoded = decoder.encode(x)
                hidden = decoder.decode(tgt_in, encoded, tgt_mask=mask, tgt_padding_mask=pad, tgt_query_mask=mask)
                logits = decoder.head(hidden)
                loss = F.cross_entropy(
                    logits.flatten(0, 1), tgt[:, 1:].reshape(-1), ignore_index=model.tokenizer.pad_id,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(labels)
                count += len(labels)
            history["train_loss"].append(total_loss / max(1, count))

            model.eval()
            if val_items:
                val_crops, val_gt = [], []
                for p, lbl in val_items[:512]:
                    nl = normalize_jersey_label(lbl)
                    if nl is None:
                        continue
                    bgr = cv2.imread(str(p))
                    if bgr is not None:
                        val_crops.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                        val_gt.append(nl)
                dists = self.predict_distributions(val_crops, batch_size=batch_size)
                correct = sum(
                    1 for d, g in zip(dists, val_gt) if max(d.items(), key=lambda kv: kv[1])[0] == g
                )
                val_acc = correct / max(1, len(val_gt))
                history["val_acc"].append(val_acc)
                if save_path and val_acc >= best_val:
                    best_val = val_acc
                    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": model.state_dict(), "arch": self.arch}, save_path)

        if save_path and not val_items:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "arch": self.arch}, save_path)
        if save_path and val_items and best_val >= 0:
            state = torch.load(save_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
        model.eval()
        if save_path:
            self.checkpoint_path = Path(save_path)
        return history


def aggregate_tracklet_number_probabilities(
    frame_indices: Sequence[int],
    legibility_probs: Sequence[float],
    quality_scores: Sequence[float],
    frame_distributions: Sequence[dict[str, float]],
    *,
    cfg: Step3JNRConfig | None = None,
    allowed_roster_numbers: Iterable[str] | None = None,
) -> NumberPrediction:
    """Pure probability consolidation function (unit-testable without GPU models)."""
    cfg = cfg or Step3JNRConfig()
    total_frames = len(frame_distributions)
    if total_frames == 0:
        return NumberPrediction(number=None, total_frame_count=0, abstain_reason="empty_tracklet")

    roster_set = (
        {n for raw in allowed_roster_numbers if (n := normalize_jersey_label(raw)) is not None}
        if allowed_roster_numbers is not None
        else None
    )

    readings: list[FrameNumberReading] = []
    pooled_scores: dict[str, float] = {num: 0.0 for num in VALID_JERSEY_NUMBERS}
    total_evidence_weight = 0.0
    legible_count = 0

    for fidx, leg_p, qual, dist in zip(frame_indices, legibility_probs, quality_scores, frame_distributions):
        filtered_dist = (
            {k: v for k, v in dist.items() if k in roster_set}
            if roster_set
            else dict(dist)
        )
        digit_mass = sum(filtered_dist.values())
        top_num, top_p = max(filtered_dist.items(), key=lambda kv: kv[1]) if filtered_dist else (None, 0.0)

        # Effective frame weight combines legibility gate, image quality, and digit mass
        effective_leg = float(leg_p) * min(1.0, digit_mass / 0.35)
        is_legible = effective_leg >= cfg.legibility_threshold and top_p >= 0.20
        weight = effective_leg * max(0.15, float(qual)) if is_legible else 0.0
        if is_legible:
            legible_count += 1
            total_evidence_weight += weight
            for num, p in filtered_dist.items():
                pooled_scores[num] += weight * p

        readings.append(
            FrameNumberReading(
                frame_idx=int(fidx),
                legibility_prob=float(leg_p),
                top_number=top_num,
                top_prob=float(top_p),
                weight=weight,
                probs=filtered_dist,
            )
        )

    if legible_count < cfg.min_legible_frames or total_evidence_weight <= 1e-6:
        return NumberPrediction(
            number=None,
            legible_frame_count=legible_count,
            total_frame_count=total_frames,
            abstain_reason="no_legible_frames",
            frame_readings=readings,
        )

    # Normalize consolidated distribution over valid numbers (preserving non-digit abstention mass)
    norm_denom = max(total_evidence_weight, sum(pooled_scores.values()), 1e-6)
    posterior = {k: v / norm_denom for k, v in pooled_scores.items() if v > 0}
    ranked = sorted(posterior.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked:
        return NumberPrediction(
            number=None,
            legible_frame_count=legible_count,
            total_frame_count=total_frames,
            abstain_reason="zero_digit_mass",
            frame_readings=readings,
        )

    best_num, best_conf = ranked[0]
    second_num, second_conf = ranked[1] if len(ranked) > 1 else (None, 0.0)
    margin = best_conf - second_conf

    if best_conf < cfg.min_track_prob:
        return NumberPrediction(
            number=None,
            confidence=best_conf,
            runner_up=second_num,
            runner_up_confidence=second_conf,
            margin=margin,
            legible_frame_count=legible_count,
            total_frame_count=total_frames,
            abstain_reason="low_track_confidence",
            posterior=posterior,
            frame_readings=readings,
        )

    if margin < cfg.min_top1_top2_margin:
        return NumberPrediction(
            number=None,
            confidence=best_conf,
            runner_up=second_num,
            runner_up_confidence=second_conf,
            margin=margin,
            legible_frame_count=legible_count,
            total_frame_count=total_frames,
            abstain_reason="ambiguous_top2_margin",
            posterior=posterior,
            frame_readings=readings,
        )

    winner_frames = [r.frame_idx for r in readings if r.weight > 0 and r.top_number == best_num]
    confirmed = bool(winner_frames) and max(winner_frames) - min(winner_frames) >= cfg.min_winner_frame_span
    return NumberPrediction(
        number=best_num if confirmed else None,
        confidence=best_conf,
        runner_up=second_num,
        runner_up_confidence=second_conf,
        margin=margin,
        legible_frame_count=legible_count,
        total_frame_count=total_frames,
        abstain_reason=None if confirmed else "unconfirmed_winner_across_frames",
        posterior=posterior,
        frame_readings=readings,
    )


class TrackletJerseyRecognizer:
    """End-to-end Step 3 module: Legibility gate -> PARSeq -> Tracklet consolidation + conflict check."""

    def __init__(
        self,
        cfg: Step3JNRConfig | None = None,
        *,
        legibility_ckpt: str | Path | None = None,
        parseq_ckpt: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.cfg = cfg or Step3JNRConfig()
        self.legibility = LegibilityClassifier(
            backbone_name=self.cfg.legibility_backbone,
            checkpoint_path=legibility_ckpt,
            device=device,
        )
        self.ocr = PARSeqDigitRecognizer(
            arch=self.cfg.parseq_arch,
            checkpoint_path=parseq_ckpt,
            device=device,
            local_repo=self.cfg.parseq_repo,
        )

    def predict_tracklets(
        self,
        tracklets: Sequence[Tracklet],
        *,
        team_ids: dict[str, int | None] | None = None,
        cannot_link: set[tuple[str, str]] | None = None,
        roster_by_team: dict[int, Iterable[str]] | None = None,
    ) -> dict[str, NumberPrediction]:
        """Predict consolidated jersey numbers for a list of tracklets."""
        # 1. Gather candidate torso crops across all non-referee tracklets for fast batched legibility
        flat_crops: list[np.ndarray] = []
        flat_meta: list[tuple[str, int, float]] = []  # (track_uid, frame_idx, quality)

        for t in tracklets:
            if team_ids and team_ids.get(t.track_uid) is None:
                continue
            for obs in t.clean_observations(fallback_to_all=False):
                torso = obs.torso_rgb
                if torso is None and obs.crop_rgb is not None:
                    torso = geometric_torso_crop(obs.crop_rgb)
                if torso is None or torso.size == 0:
                    continue
                flat_crops.append(torso)
                flat_meta.append((t.track_uid, obs.frame_idx, obs.quality_score))

        leg_probs = self.legibility.predict_proba(flat_crops) if flat_crops else np.zeros(0, dtype=np.float32)

        # 2. Only run PARSeq on frames passing a loose legibility pre-filter (>= 0.5 * threshold)
        ocr_indices = [
            i for i, lp in enumerate(leg_probs) if lp >= self.cfg.legibility_threshold * 0.5
        ]
        ocr_crops = [flat_crops[i] for i in ocr_indices]
        ocr_dists = self.ocr.predict_distributions(ocr_crops) if ocr_crops else []
        dist_by_flat_idx: dict[int, dict[str, float]] = dict(zip(ocr_indices, ocr_dists))

        grouped: dict[str, list[tuple[int, float, float, dict[str, float]]]] = {
            t.track_uid: [] for t in tracklets
        }
        for i, (uid, fidx, qual) in enumerate(flat_meta):
            grouped[uid].append((fidx, float(leg_probs[i]), qual, dist_by_flat_idx.get(i, {})))

        predictions: dict[str, NumberPrediction] = {}
        for t in tracklets:
            rows = grouped.get(t.track_uid, [])
            tid = team_ids.get(t.track_uid) if team_ids else None
            roster = roster_by_team.get(tid) if (roster_by_team and tid is not None) else None
            predictions[t.track_uid] = aggregate_tracklet_number_probabilities(
                [r[0] for r in rows],
                [r[1] for r in rows],
                [r[2] for r in rows],
                [r[3] for r in rows],
                cfg=self.cfg,
                allowed_roster_numbers=roster,
            )

        # 3. Enforce same-frame same-team uniqueness: if two cannot-link same-team tracks claim
        # the exact same number, keep the higher-confidence track and abstain on the weaker one.
        if cannot_link and team_ids:
            for uid_a, uid_b in sorted(cannot_link):
                pa, pb = predictions.get(uid_a), predictions.get(uid_b)
                if not pa or not pb or pa.number is None or pa.number != pb.number:
                    continue
                if team_ids.get(uid_a) is not None and team_ids.get(uid_a) == team_ids.get(uid_b):
                    loser = uid_b if pa.confidence >= pb.confidence else uid_a
                    old = predictions[loser]
                    predictions[loser] = NumberPrediction(
                        number=None,
                        confidence=old.confidence,
                        runner_up=old.runner_up,
                        runner_up_confidence=old.runner_up_confidence,
                        margin=old.margin,
                        legible_frame_count=old.legible_frame_count,
                        total_frame_count=old.total_frame_count,
                        abstain_reason="same_frame_same_team_duplicate_number",
                        posterior=old.posterior,
                        frame_readings=old.frame_readings,
                    )
        return predictions
