import os

import numpy as np
import pytest
from PIL import Image

from conftest import HIGH_IMAGE, LOW_IMAGE
from inference import ImageEnhancer, sd_size
from utils.enhancement import classical_enhance, mean_brightness
from utils.metrics import ImageMetrics


def test_sd_size_keeps_aspect_ratio_and_multiple_of_8():
  w, h = sd_size((600, 400))
  assert w == 512 and h % 8 == 0 and abs(w / h - 1.5) < 0.05


def test_classical_enhance_brightens_and_improves_metrics():
  low = Image.open(LOW_IMAGE).convert("RGB")
  high = np.array(Image.open(HIGH_IMAGE).convert("RGB"))
  out = classical_enhance(low)

  assert out.size == low.size
  assert mean_brightness(out) > 2 * mean_brightness(low)

  metrics = ImageMetrics()
  assert metrics.cal_psnr(high, np.array(out)) > metrics.cal_psnr(high, np.array(low))
  assert metrics.cal_ssim(high, np.array(out)) > metrics.cal_ssim(high, np.array(low))


def test_dark_green_cast_is_removed():
  """A dark photo with a green tint (typical of phone cameras) must not come out green."""
  import cv2
  rng = np.random.default_rng(0)
  dark = rng.normal([10, 16, 10], 3, size=(120, 160, 3)).clip(0, 255).astype(np.uint8)
  out = np.array(classical_enhance(Image.fromarray(dark)))
  lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
  # a* < 128 means green; output should be close to neutral
  assert abs(lab[..., 1].mean() - 128) < 3


def test_enhancer_without_diffusion(tmp_path):
  enhancer = ImageEnhancer(use_diffusion=False)
  out_path = tmp_path / "nested" / "out.png"
  result = enhancer.enhance(LOW_IMAGE, output_path=str(out_path))

  assert os.path.exists(out_path)
  assert result.enhanced.size == result.original.size
  assert mean_brightness(result.enhanced) > mean_brightness(result.original)


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"),
                    reason="loads Stable Diffusion; set RUN_SLOW=1 to run")
def test_enhancer_with_diffusion(tmp_path):
  enhancer = ImageEnhancer(use_diffusion=True)
  result = enhancer.enhance(LOW_IMAGE, steps=10, output_path=str(tmp_path / "out.png"))
  assert result.enhanced.size == result.original.size
  assert mean_brightness(result.enhanced) > 2 * mean_brightness(result.original)
