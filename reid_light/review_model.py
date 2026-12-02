"""On-demand second opinion on the selected basketball track, using public E-BARD weights."""

from PIL import Image
import numpy as np

from reid_light.schemas import normalize_jersey_label


class EBARDReviewModel:
    def __init__(self):
        self.model = None
        self.processor = None

    def predict(self, track, task):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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

        if self.model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("EBQwen 多帧复核需要 GPU；原视频与参考图仍可使用。")
            self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct",
                                                           max_pixels=256 * 28 * 28)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                "GabrieleGiudici/EBQwen2.5-VL-3B", torch_dtype=torch.float16
            ).to("cuda").eval()
        images = [Image.fromarray(o.crop_rgb) for o in selected]
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=10, do_sample=False)
        raw = self.processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        if task == "number":
            return normalize_jersey_label(raw)
        return {"player":"球员", "referee":"裁判"}.get(raw.lower().rstrip("."))
