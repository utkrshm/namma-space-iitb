"""Modern diffusers port of SILICA's single-step joint glass/disparity predictor.

Adapted from rtarun1/Silica, src/silica_core/model.py (SILICA.__call__),
commit 17746ab546a4b195909b8ea1e0d45c6964928782. Authors: the SILICA authors.
Changes: use current StableDiffusionPipeline loading/prompt APIs instead of the
copied historical pipeline, validate inputs, and pass the random generator to VAE.
This adaptation is CC BY-NC-SA 4.0, WITHOUT WARRANTIES; license and attribution:
https://github.com/rtarun1/Silica/blob/17746ab546a4b195909b8ea1e0d45c6964928782/LICENSE
https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode

Outputs are relative disparity (not metric depth) and glass segmentation RGB.
Modern diffusers UNet/VAE use PyTorch scaled-dot-product attention by default;
no xformers/flash-attn build or legacy dependency environment is required.
"""

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion.pipeline_output import StableDiffusionPipelineOutput
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize


class SILICA(StableDiffusionPipeline):
    """Load the official checkpoint with ``SILICA.from_pretrained(path)``."""

    default_processing_resolution = 768

    @torch.no_grad()
    def __call__(
        self,
        x0=None,
        task_emb=None,
        prompt=None,
        timesteps=None,
        generator=None,
        prompt_embeds=None,
        output_type="pil",
        return_dict=True,
        cross_attention_kwargs=None,
        processing_res=None,
        match_input_res=True,
        resample_method="bilinear",
    ):
        if x0 is None or x0.ndim != 4 or x0.shape[1] != 3:
            raise ValueError("x0 must be normalized RGB [batch, 3, height, width] in [-1, 1]")
        if not timesteps or len(timesteps) != 1:
            raise ValueError("SILICA is a single-step predictor; provide timesteps=[999]")
        if task_emb is None or task_emb.shape != (x0.shape[0], 4):
            raise ValueError("task_emb must have shape [batch, 4]")
        processing_res = (
            self.default_processing_resolution if processing_res is None else processing_res
        )
        if processing_res < 0:
            raise ValueError("processing_res must be nonnegative")
        original_size = x0.shape[-2:]
        if processing_res:
            scale = processing_res / max(original_size)
            size = [max(1, int(edge * scale)) for edge in original_size]
            mode = InterpolationMode(resample_method)
            x0 = resize(x0, size, mode, antialias=True)

        device = self._execution_device
        self._cross_attention_kwargs = cross_attention_kwargs
        prompt_embeds, _ = self.encode_prompt(
            prompt,
            device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
            prompt_embeds=prompt_embeds,
        )
        rgb_latents = self.vae.encode(x0.to(device=device, dtype=self.vae.dtype))
        rgb_latents = rgb_latents.latent_dist.sample(generator=generator)
        rgb_latents *= self.vae.config.scaling_factor
        prediction = self.unet(
            rgb_latents,
            torch.tensor(timesteps[0], device=device).long(),
            encoder_hidden_states=prompt_embeds,
            cross_attention_kwargs=cross_attention_kwargs,
            class_labels=task_emb.to(device=device, dtype=self.unet.dtype),
            return_dict=False,
        )[0]
        if output_type == "latent":
            image = prediction
        else:
            image = self.vae.decode(
                prediction / self.vae.config.scaling_factor,
                return_dict=False,
                generator=generator,
            )[0]
            image = self.image_processor.postprocess(
                image,
                output_type=output_type,
                do_denormalize=[True] * image.shape[0],
            )
        if match_input_res:
            if isinstance(image, torch.Tensor):
                image = resize(image, original_size, InterpolationMode.NEAREST)
            elif isinstance(image, np.ndarray):
                tensor = torch.from_numpy(image).permute(0, 3, 1, 2)
                image = resize(tensor, original_size, InterpolationMode.NEAREST)
                image = image.permute(0, 2, 3, 1).numpy()
            else:
                image = [
                    item.resize(original_size[::-1], Image.Resampling.NEAREST) for item in image
                ]
        self.maybe_free_model_hooks()
        if not return_dict:
            return image
        return StableDiffusionPipelineOutput(images=image, nsfw_content_detected=None)
