# Changes made after the July 2026 version

This file lists every change made to the original internship code (written in June–July 2026).

## Summary

| File | Status | What changed |
|---|---|---|
| `utils/enhancement.py` | **New** | Classical enhancement stage: gamma correction, denoising, CLAHE |
| `inference.py` | Rewritten | Two-stage pipeline, keeps aspect ratio, returns a result object |
| `models/model_loader.py` | Changed | GPU-aware loading (GTX 1650 safe), safety checker off, duplicate line removed |
| `app.py` | Changed | Correct PSNR/SSIM, settings sidebar, reference image, result kept after download |
| `evaluate.py` | **New** | Benchmark of 4 methods on LOL eval15 |
| `tests/` | **New** | pytest test suite (replaces the 3 old test scripts) |
| `test_inference.py`, `test_metrics.py`, `test_preprocessing.py` | **Deleted** | Moved into `tests/` as real pytest tests |
| `requirements.txt` | Changed | Exact versions, CUDA PyTorch, unused packages removed |
| `readme.md` | Changed | New pipeline, results table, findings, how to run tests and evaluation |
| `.gitignore` | Filled in | Was empty |
| `results/` | **New** | Evaluation results and sample images (created by `evaluate.py`) |
| `demo_photos/` | **New** | Copies of 3 LOL eval15 images (111, 669, 146) for the live demo |
| `.claude/launch.json` | **New** | Only used by Claude Code to start the app; can be deleted |

| `utils/metrics.py` | Extended | Your PSNR/SSIM/timer code unchanged; added contrast, entropy and colourfulness |

Unchanged: `utils/preprocessing.py`, `dataset/`.

---

## Details

### 1. `utils/enhancement.py` (new)
- `auto_gamma()` brightens the image with a gamma curve chosen automatically so the mean brightness reaches 0.45. It never darkens an image.
- `denoise()` removes the noise that brightening amplifies (OpenCV non-local means).
- `clahe_lab()` improves local contrast on the L channel only, so colours are preserved.
- `classical_enhance()` runs all three. `mean_brightness()` is used in the app.

**Why:** the original Stable Diffusion-only method did not brighten images (output brightness 25.0 vs input 24.9).

### 2. `inference.py` (rewritten)
| Before (July) | Now |
|---|---|
| Stable Diffusion directly on the dark image | Classical stage first, Stable Diffusion optional |
| Resized every image to 512×512 (distorted) | Keeps the aspect ratio; output has the original size |
| Strength 0.22, prompt only | Strength 0.15 by default, plus a negative prompt and a fixed seed (repeatable results) |
| Saved to `outputs/` and crashed if the folder was missing | Creates the folder automatically |
| Returned a tuple of 4 values | Returns an `EnhancementResult` object (original, brightened, enhanced, path, runtime) |
| Input had to be a file path | Accepts a file path or a PIL image (no temporary file needed) |

### 3. `models/model_loader.py`
- On GTX 16-series GPUs, uses `float32`, because `float16` gives black images on these cards.
- On GPUs with less than 6 GB of memory, uses `enable_model_cpu_offload()` to fit in memory.
- Turned off the safety checker, which wrongly flags dark photos and returns black images.
- Removed the duplicate `enable_attention_slicing()` call and hid the progress bar.

### 4. `app.py`
| Before (July) | Now |
|---|---|
| PSNR/SSIM compared output with the **dark input** (wrong) | Compared with the **well-lit reference** image |
| No reference image | Optional reference upload, plus automatic detection of LOL dataset images |
| No settings | Sidebar: Stable Diffusion on/off (off by default), strength (default 0.15), steps |
| Shows original and enhanced | Also shows the reference, brightness before/after, and improvement vs input |
| Results disappeared after clicking Download | Results are kept (`st.session_state`) |
| Saved a temporary file to disk | Passes the image directly |
| `use_container_width` (deprecated) | `width="stretch"` |

Metrics display (latest): for each of PSNR and SSIM the app shows three values: input vs reference, enhanced vs reference, and the improvement (enhanced − input).

### 5. `evaluate.py` (new)
Scores 4 methods on the 15 LOL eval15 images against the ground truth:

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Input (no enhancement) | 7.77 | 0.1914 |
| Classical | **16.59** | **0.6720** |
| Stable Diffusion only (July method) | 7.76 | 0.1682 |
| Classical + Stable Diffusion (strength 0.3) | 15.24 | 0.4730 |

### 6. `tests/` (new)
9 pytest tests: preprocessing, metrics, classical enhancement, enhancer without diffusion, and enhancer with Stable Diffusion (slow; runs only when `RUN_SLOW=1`). The old `test_inference.py` crashed because it expected 2 return values instead of 4.

### 7. `requirements.txt`
- Pinned exact versions, so the project installs the same way on another machine.
- Added the CUDA 12.6 PyTorch index, so the GPU version is installed.
- Removed unused packages: torchvision, torchaudio, pandas, matplotlib, scipy, tqdm, einops, pyyaml, requests.
- Added pytest.

### 8. Colour correction and metrics for any photo (latest)
Testing on a real dark phone photo showed two problems: Stable Diffusion distorted the person's face, and the classical stage gave a green tint and colour blotches in dark areas.
- `utils/enhancement.py`: added `gray_world_balance()` (automatic white balance) and `suppress_dark_chroma()` (removes false colour in the darkest areas), and colour-noise removal is now stronger. On LOL eval15: PSNR 16.59 → 16.25, SSIM 0.6720 → 0.6751.
- `utils/metrics.py`: added `cal_contrast()`, `cal_entropy()` and `cal_colourfulness()`. These need no reference image.
- `app.py`: shows a quality table (brightness, contrast, entropy, colourfulness) for input vs enhanced on **every** photo, plus PSNR/SSIM when a reference exists.
- `tests/`: 3 new tests (no-reference metrics, green-cast removal). Total: 12.

### 9. Default settings change
The evaluation showed that Stable Diffusion invents details (grey patches, washed-out colours), so:
- The app now starts with **classical-only** enhancement (best accuracy, under 1 second).
- Stable Diffusion is optional, with a lower default strength of **0.15** (was 0.3).
