"""Classical (non-AI) low-light enhancement used as the first stage of the pipeline.

Stable Diffusion img2img cannot brighten a very dark image on its own: at low
strength it barely changes the input, and at high strength it invents content.
So we first fix exposure with fast, well-understood image processing and then
(optionally) let Stable Diffusion refine texture and noise.
"""

import cv2
import numpy as np
from PIL import Image


def gray_world_balance(image_rgb, min_gain=0.8, max_gain=1.25):
    """Mild automatic white balance: scale R, G, B so their averages are equal.
    Removes overall colour casts (e.g. the green tint of dark phone photos).
    Gains are limited so scenes that really are one colour are not ruined."""
    img = image_rgb.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0) + 1e-6
    gains = np.clip(means.mean() / means, min_gain, max_gain)
    return np.clip(img * gains, 0, 255).astype(np.uint8)


def auto_gamma(image_rgb, target_mean=0.45):
    """Brighten with a gamma curve chosen so the mean luminance reaches target_mean."""
    img = image_rgb.astype(np.float32) / 255.0
    luminance = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mean = float(np.clip(luminance.mean(), 1e-4, 0.999))
    gamma = np.log(target_mean) / np.log(mean)
    gamma = float(np.clip(gamma, 0.15, 1.0))  # only ever brighten
    return (np.power(img, gamma) * 255.0).clip(0, 255).astype(np.uint8)


def denoise(image_rgb, strength=5, colour_strength=10):
    """Brightening amplifies sensor noise; remove most of it.
    colour_strength is higher so colour blotches / JPEG colour blocks are smoothed."""
    return cv2.fastNlMeansDenoisingColored(image_rgb, None, strength, colour_strength, 7, 21)


def suppress_dark_chroma(enhanced_rgb, original_rgb, threshold=0.08):
    """In the darkest parts of the original photo the colour information is mostly
    noise, and brightening turns it into false colour (usually green). Fade those
    pixels towards neutral grey; pixels that were reasonably lit are untouched."""
    luminance = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    weight = np.clip(luminance / threshold, 0, 1)
    weight = cv2.GaussianBlur(weight, (0, 0), 3)[..., None]  # smooth transitions
    lab = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * weight
    return cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def clahe_lab(image_rgb, clip_limit=1.5, tile_grid=8):
    """Local contrast enhancement on the L channel only, so colours are preserved."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def classical_enhance(image, target_mean=0.45, denoise_strength=5):
    """White balance -> gamma -> denoise -> dark-colour suppression -> CLAHE.
    Accepts and returns a PIL RGB image."""
    original = np.array(image.convert("RGB"))
    arr = gray_world_balance(original)
    arr = auto_gamma(arr, target_mean)
    if denoise_strength > 0:
        arr = denoise(arr, denoise_strength)
    arr = suppress_dark_chroma(arr, original)
    arr = clahe_lab(arr)
    return Image.fromarray(arr)


def mean_brightness(image):
    """Mean pixel value (0-255) – a simple no-reference brightness indicator."""
    return float(np.array(image.convert("L")).mean())
