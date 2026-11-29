import time
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

class ImageMetrics:
  def __init__(self):
    self.start_time = None
    self.end_time = None
  
  def start_timer(self):
    self.start_time = time.time()
    
  def stop_timer (self):
    self.end_time = time.time()
    
  def process_time(self):
    if self.start_time is None or self.end_time is None:
      return 0
    return self.end_time - self.start_time
  
  def cal_psnr(self, original, enhanced):
    return peak_signal_noise_ratio(original, enhanced, data_range=255)
  
  def cal_ssim(self, original, enhanced):
    return structural_similarity(
      original,
      enhanced,
      channel_axis=2,
      data_range=255
    )

  # ---- No-reference metrics: need only one image (work on any photo) ----

  def cal_contrast(self, image):
    """RMS contrast: standard deviation of the grey image (0-255). Higher = more contrast."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(gray.std())

  def cal_entropy(self, image):
    """Shannon entropy of the grey histogram in bits (0-8). Higher = more visible detail.
    Dark images use only a few grey levels, so their entropy is low."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())

  def cal_colourfulness(self, image):
    """Hasler & Suesstrunk (2003) colourfulness. ~0 = grey, 15-35 = moderate, >45 = very colourful."""
    r, g, b = [image[..., i].astype(np.float64) for i in range(3)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
  
  