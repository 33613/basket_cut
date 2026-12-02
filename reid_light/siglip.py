"""Shared SigLIP image encoding for team attribution and appearance matching."""

from collections.abc import Sequence

import numpy as np


def encode_siglip_crops(rgb_crops: Sequence[np.ndarray], model, processor, device, batch_size: int) -> np.ndarray:
    """Encode crops across Transformers versions returning tensors or model outputs."""
    from PIL import Image
    import torch
    import torch.nn.functional as F

    batches = []
    with torch.inference_mode():
        for start in range(0, len(rgb_crops), batch_size):
            images = [Image.fromarray(crop) for crop in rgb_crops[start : start + batch_size]]
            inputs = processor(images=images, return_tensors="pt").to(device)
            features = model.get_image_features(**inputs)
            if not torch.is_tensor(features):
                features = features.pooler_output
            batches.append(F.normalize(features.float(), dim=-1, eps=1e-6).cpu().numpy())
    return np.concatenate(batches)
