"""On-demand second opinion on the selected basketball track, using public E-BARD weights."""

from math import ceil

from PIL import Image
import numpy as np

from reid_light.schemas import normalize_jersey_label


def fit_jersey_crop(image, minimum_side):
    """Preserve the crop and its aspect ratio when a side is smaller than a vision patch."""
    width, height = image.size
    scale = minimum_side / min(width, height)
    if scale <= 1:
        return image
    return image.resize((ceil(width * scale), ceil(height * scale)), Image.Resampling.BICUBIC)


class EBARDReviewModel:
    def __init__(self, *, model_path=None, processor_path=None, device="cuda"):
        self.model = None
        self.processor = None
        self.model_path = model_path
        self.processor_path = processor_path
        self.device = device

    def predict(self, track, task):
        observations = sorted(
            (o for o in track.clean_observations(fallback_to_all=False)
             if o.crop_rgb is not None and o.crop_rgb.size), key=lambda o: o.frame_idx)
        if not observations:
            return None
        if task == "role":
            selected = [max(observations, key=lambda o: o.quality_score)]
            prompt = "Classify the central subject. Answer only player or referee."
        elif task == "number":
            buckets = np.array_split(np.arange(len(observations)), min(16, len(observations)))
            selected = [max((observations[i] for i in bucket), key=lambda o: o.quality_score) for bucket in buckets]
            prompt = "What jersey number is visible on this player? Answer only 00 or a number from 0 to 99. If unreadable, answer nan."
        else:
            raise ValueError(f"Unknown review task: {task}")

        images = [Image.fromarray(o.crop_rgb) for o in selected]
        raw = self.predict_images(images, prompt)
        if task == "number":
            return normalize_jersey_label(raw)
        return {"player":"球员", "referee":"裁判"}.get(raw.lower().rstrip("."))

    def predict_images(self, images, prompt):
        import torch

        if self.model is None:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            if str(self.device).startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("EBQwen 多帧复核需要 GPU；原视频与参考图仍可使用。")
            self.processor = AutoProcessor.from_pretrained(
                self.processor_path or "Qwen/Qwen2.5-VL-3B-Instruct",
                max_pixels=256 * 28 * 28, local_files_only=self.processor_path is not None,
            )
            dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
            if self.model_path is not None and str(self.device).startswith("cuda") and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path or "GabrieleGiudici/EBQwen2.5-VL-3B",
                torch_dtype=dtype, local_files_only=self.model_path is not None,
            ).to(self.device).eval()
        vision = self.processor.image_processor
        minimum_side = vision.patch_size * vision.merge_size
        images = [fit_jersey_crop(image, minimum_side) for image in images]
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=10, do_sample=False)
        return self.processor.batch_decode(
            generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
        )[0].strip()
