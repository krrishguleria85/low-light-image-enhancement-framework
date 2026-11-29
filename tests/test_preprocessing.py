import numpy as np

from conftest import LOW_IMAGE
from utils.preprocessing import ImagePreprocessor


def test_load_and_resize():
  processor = ImagePreprocessor()
  image = processor.load_image(LOW_IMAGE)
  assert image.mode == "RGB"
  assert processor.resize_image(image).size == (512, 512)


def test_normalize_roundtrip():
  processor = ImagePreprocessor()
  image = processor.load_image(LOW_IMAGE)
  arr = processor.normalize_image(image)
  assert arr.dtype == np.float32 and 0.0 <= arr.min() and arr.max() <= 1.0
  restored = processor.denormalize_image(arr)
  assert np.array_equal(restored, processor.pil_to_numpy(image))
