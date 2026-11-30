"""Qwen3.5 contextual image inference, NF4 by default (PhotoNamer contract)."""

from __future__ import annotations

import json

from PIL import Image

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-4B"


def resolve_model_path(model_id=DEFAULT_MODEL_ID):
    """Resolve the provisioned default snapshot; leave explicit overrides intact."""
    if model_id != DEFAULT_MODEL_ID:
        return model_id
    from src.models import get_model_paths

    return get_model_paths().weights("qwen3.5-4b")


class PhotoNamer:
    def __init__(self, model_id=DEFAULT_MODEL_ID, four_bit=True, device="cuda:0", long_side=1024):
        import torch
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        self.torch, self.long_side = torch, long_side
        model_path = str(resolve_model_path(model_id))
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.template_args = (
            {"enable_thinking": False}
            if AutoConfig.from_pretrained(model_path, local_files_only=True).model_type.startswith(
                "qwen3"
            )
            else {}
        )
        kwargs = {"device_map": device}
        if four_bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["dtype"] = torch.bfloat16
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, local_files_only=True, **kwargs
        ).eval()

    def ask(self, paths, text, max_new_tokens=1536):
        content = []
        for path in paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((self.long_side, self.long_side))
                content.append({"type": "image", "image": image.copy()})
        content.append({"type": "text", "text": text})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **self.template_args,
        ).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1
            )
        raw = self.processor.batch_decode(
            output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0].strip()
        text = raw.split("</think>")[-1].strip()
        try:
            result = json.loads(text[text.index("{") : text.rindex("}") + 1])
        except (ValueError, TypeError) as error:
            raise ValueError(f"Label model did not return valid JSON: {raw}") from error
        if not isinstance(result, dict):
            raise ValueError("Label model result must be an object")
        result["raw"] = raw
        return result

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()
