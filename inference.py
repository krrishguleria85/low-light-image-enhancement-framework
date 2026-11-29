import os
import time
from dataclasses import dataclass

from PIL import Image

from utils.enhancement import classical_enhance

OUTPUT_DIR = "outputs"

PROMPT = (
  "a well-lit photograph, natural colors, realistic lighting, "
  "sharp details, high quality, photorealistic"
)
NEGATIVE_PROMPT = "dark, underexposed, noisy, blurry, distorted, oversaturated"


@dataclass
class EnhancementResult:
  original: Image.Image       # input at its original size
  brightened: Image.Image     # after classical stage
  enhanced: Image.Image       # final output, same size as the input
  output_path: str
  runtime: float


def sd_size(size, max_side=512):
  """Scale so the longest side is max_side and both sides are multiples of 8
  (required by the Stable Diffusion VAE), keeping the aspect ratio."""
  w, h = size
  scale = max_side / max(w, h)
  return (max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8))


class ImageEnhancer():
  """Two-stage enhancer: classical brightening, then optional Stable Diffusion refinement."""

  def __init__(self, use_diffusion=True):
    self.use_diffusion = use_diffusion
    self.pipe = None
    if use_diffusion:
      from models.model_loader import ModelLoader  # heavy import, only when needed
      self.pipe = ModelLoader().load_model()

  def enhance(self, image, strength=0.15, steps=30, guidance_scale=6.5,
              output_path=None, seed=42):
    """image: a PIL image or a file path."""
    if isinstance(image, (str, os.PathLike)):
      image = Image.open(image)
    original = image.convert("RGB")

    start_time = time.time()

    brightened = classical_enhance(original)
    enhanced = brightened

    if self.use_diffusion and strength > 0:
      import torch
      generator = torch.Generator(device="cpu").manual_seed(seed)
      refined = self.pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=brightened.resize(sd_size(original.size), Image.LANCZOS),
        strength=strength,
        guidance_scale=guidance_scale,
        num_inference_steps=steps,
        generator=generator,
      ).images[0]
      enhanced = refined.resize(original.size, Image.LANCZOS)

    runtime = time.time() - start_time

    if output_path is None:
      output_path = os.path.join(OUTPUT_DIR, "enhanced_image.png")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    enhanced.save(output_path)

    return EnhancementResult(original, brightened, enhanced, output_path, runtime)
