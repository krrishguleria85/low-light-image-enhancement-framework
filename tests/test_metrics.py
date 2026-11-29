import math

import numpy as np
from PIL import Image

from conftest import HIGH_IMAGE, LOW_IMAGE
from utils.metrics import ImageMetrics


def load(path):
  return np.array(Image.open(path).convert("RGB"))


def test_identical_images():
  metrics = ImageMetrics()
  img = load(HIGH_IMAGE)
  assert math.isinf(metrics.cal_psnr(img, img))
  assert metrics.cal_ssim(img, img) == 1.0


def test_dark_image_scores_low_against_ground_truth():
  metrics = ImageMetrics()
  assert metrics.cal_psnr(load(HIGH_IMAGE), load(LOW_IMAGE)) < 15
  assert metrics.cal_ssim(load(HIGH_IMAGE), load(LOW_IMAGE)) < 0.5


def test_no_reference_metrics_rank_dark_below_bright():
  metrics = ImageMetrics()
  dark, bright = load(LOW_IMAGE), load(HIGH_IMAGE)
  assert metrics.cal_contrast(dark) < metrics.cal_contrast(bright)
  assert 0 <= metrics.cal_entropy(dark) < metrics.cal_entropy(bright) <= 8
  assert metrics.cal_colourfulness(dark) < metrics.cal_colourfulness(bright)


def test_grey_image_has_zero_colourfulness():
  grey = np.full((32, 32, 3), 128, dtype=np.uint8)
  assert ImageMetrics().cal_colourfulness(grey) == 0


def test_timer():
  metrics = ImageMetrics()
  assert metrics.process_time() == 0
  metrics.start_timer()
  metrics.stop_timer()
  assert metrics.process_time() >= 0
