import torch
from diffusers import StableDiffusionImg2ImgPipeline


def gpu_supports_fp16():
  """GTX 16xx cards (e.g. GTX 1650) produce black/NaN images in float16 with
  Stable Diffusion, so they must run in float32."""
  name = torch.cuda.get_device_name(0)
  return "GTX 16" not in name


class ModelLoader():
  def __init__(self, model_name="CompVis/stable-diffusion-v1-4"):
    self.model_name = model_name

    self.device = (
      "cuda"
      if torch.cuda.is_available()
      else "cpu"
    )

    self.pipe = None

  def load_model(self):
    dtype = torch.float32
    if self.device == "cuda" and gpu_supports_fp16():
      dtype = torch.float16

    gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
    print(f"Loading Stable Diffusion model ({self.model_name}) on {gpu_name} [{dtype}]...")

    self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
      self.model_name,
      torch_dtype=dtype,
      safety_checker=None,          # false positives return black images on dark photos
      requires_safety_checker=False,
    )

    if self.device == "cuda":
      vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
      if vram_gb < 6:
        # Small GPUs (e.g. 4 GB GTX 1650): keep only the active sub-model on the GPU.
        self.pipe.enable_model_cpu_offload()
      else:
        self.pipe = self.pipe.to("cuda")
    else:
      self.pipe = self.pipe.to("cpu")

    self.pipe.enable_attention_slicing()
    self.pipe.vae.enable_slicing()
    self.pipe.set_progress_bar_config(disable=True)

    print("Model Loaded Successfully!")

    return self.pipe
