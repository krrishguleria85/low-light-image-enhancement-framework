# Low-Light Image Enhancement Framework Using Stable Diffusion
<p align="center">
  <img src="assets/comparison.png" width="100%" alt="Comparison of enhancement methods">
</p>
<p align="center"><i>Low-light input → Stable Diffusion only → Classical (final) → Classical + SD → Ground truth</i></p>

### Highlights
- 📈 **PSNR 7.77 → 16.25 dB** and **SSIM 0.19 → 0.68** on the LOL benchmark (15 test images)
- ⚡ Under **1 second** per image (classical stage)
- 🔬 Showed that pretrained Stable Diffusion **hallucinates details** and lowers accuracy
- 🖥️ Streamlit web app · runs on a 4 GB GTX 1650 · 12 automated tests

## Pipeline
<p align="center"><img src="assets/pipeline.png" width="90%" alt="Two-stage pipeline"></p>

## Web App
<p align="center"><img src="assets/app_screenshot.png" width="90%" alt="Streamlit app"></p>
### Demo: classical enhancement (under 1 s)

https://github.com/user-attachments/assets/2b3fcaa5-d869-4d51-b2b3-012b06f6d5f7

### Demo: with Stable Diffusion refinement (~40 s, lower accuracy)

https://github.com/user-attachments/assets/311df470-c5b2-420b-9836-1c32ac8915cd


## Project Overview

This project enhances low-light images with a **two-stage pipeline**:

1. **Classical exposure correction:** automatic gamma correction (brightens the image to a target mean luminance), non-local-means denoising, and CLAHE local contrast on the L channel of LAB colour space.
2. **Stable Diffusion refinement (optional):** a pretrained Stable Diffusion Image-to-Image model (`CompVis/stable-diffusion-v1-4`) adds texture and sharpness at low strength. It can also invent details (see Results).

Why two stages? Stable Diffusion img2img on its own cannot brighten a very dark photo. At low strength it hardly changes the input (in our first version the output brightness was 25.0 for an input of 24.9). At high strength it invents new content. Fixing the exposure first and then refining gives a much better result.

The application is built using Python, PyTorch, Hugging Face Diffusers, OpenCV and Streamlit.

---
## Features

- Two-stage low-light enhancement (classical + Stable Diffusion)
- Aspect ratio preserved (no squashing to 512×512)
- Streamlit web interface with adjustable diffusion strength and steps
- PSNR and SSIM computed **against a well-lit reference image** (uploaded, or detected automatically when the input is a LOL dataset image)
- Quantitative evaluation script on the LOL eval15 split
- Image upload and download support
- Automated tests with pytest

---
## Results (LOL eval15, 15 images)
<p align="center"><img src="assets/results_chart.png" width="85%" alt="Results chart"></p>
PSNR and SSIM are measured against the ground-truth `high/` images (higher is better).

| Method | PSNR (dB) | SSIM | Time / image (s)* |
|---|---|---|---|
| Input (no enhancement) | 7.77 | 0.1914 | 0.00 |
| Classical v1 (gamma + denoise + CLAHE) | **16.59** | 0.6720 | 0.41 |
| **Classical v2: v1 + colour correction (current default)** | 16.25 | **0.6751** | ~0.5 |
| Stable Diffusion only (first version, strength 0.22) | 7.76 | 0.1682 | 61.65 |
| Classical v1 + Stable Diffusion (strength 0.3) | 15.24 | 0.4730 | 88.82 |

\* Measured on an NVIDIA GTX 1650 (4 GB, float32).

Classical v2 adds gray-world white balance, stronger colour-noise removal and suppression of false colour in the darkest areas. It costs 0.34 dB of PSNR on LOL, but removes the strong green cast that v1 produced on real dark phone photos (which the LOL images do not show).

**Findings**

- Stable Diffusion alone (the first version of this project) does **not** enhance low-light images: PSNR is unchanged and SSIM drops slightly.
- Classical exposure correction gives the largest gain: PSNR more than doubles and SSIM rises from 0.19 to 0.67, in under half a second per image.
- On real photos of people, Stable Diffusion **distorts faces** and invents objects (for example, grass in dark areas), so it should not be used for faithful restoration.
- Adding Stable Diffusion after the classical stage produces a visually sharper result, but it **hallucinates detail** (for example, objects on a bookshelf are replaced by invented ones). This lowers fidelity to the ground truth (PSNR 15.24, SSIM 0.47). Stable Diffusion is therefore an optional refinement step in the app.
- Future work: fine-tune the model on `our485`, add the LPIPS perceptual metric, and compare with learned methods such as Zero-DCE or RetinexNet.

Sample outputs for the first image are in `results/samples/`.

Reproduce with `python evaluate.py` (results are written to `results/`).

> Note: the parameters of the classical stage were chosen with a quick check on eval15. A stricter set-up would tune them on `our485` only.

---
## Technologies Used

- Python 3.10
- PyTorch
- Hugging Face Diffusers
- OpenCV
- Streamlit
- Pillow
- NumPy
- scikit-image
- pytest

---
## Dataset

LOL (Low-Light) Dataset: 500 pairs of low-light and normal-light images.

```
dataset/
└── lol_dataset/
    ├── our485/      # 485 training pairs
    │   ├── low/
    │   └── high/
    └── eval15/      # 15 evaluation pairs
        ├── low/
        └── high/
```
The dataset is **not included** in this repository. Download it from Kaggle:
https://www.kaggle.com/datasets/soumikrakshit/lol-dataset
and extract it so the folders are `dataset/lol_dataset/eval15/` and `dataset/lol_dataset/our485/`.

---
## Project Structure

```
cdac__project_2026/
├── dataset/
├── models/
│   └── model_loader.py      # loads the Stable Diffusion img2img pipeline
├── utils/
│   ├── enhancement.py       # classical stage: gamma, denoise, CLAHE
│   ├── preprocessing.py     # image loading / conversion helpers
│   └── metrics.py           # PSNR, SSIM, timer
├── tests/                   # pytest test suite
├── results/                 # evaluation results (created by evaluate.py)
├── outputs/                 # last enhanced image (created at runtime)
├── app.py                   # Streamlit web app
├── inference.py             # two-stage ImageEnhancer
├── evaluate.py              # benchmark on LOL eval15
├── requirements.txt
└── readme.md
```

---
## Installation

Create a virtual environment

```bash
python -m venv venv
```

Activate the environment (Windows)

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---
## Run Application

```bash
streamlit run app.py
```

The application will open in your browser. By default it uses fast, classical-only enhancement. Tick **Refine with Stable Diffusion** in the sidebar to add the Stable Diffusion stage (default strength 0.15).

## Run Evaluation

```bash
python evaluate.py
```

Use `python evaluate.py --no-diffusion` for a fast run without Stable Diffusion.

## Run Tests

```bash
python -m pytest tests
```

The Stable Diffusion test is skipped by default because it is slow. Set the environment variable `RUN_SLOW=1` to include it.

---
## Output

The application provides:

- Original, enhanced and (if available) reference images side by side
- No-reference quality table for any photo: brightness, contrast, entropy (detail) and colourfulness, for input and output
- PSNR and SSIM against the reference (when available): input score, enhanced score and improvement
- Processing time
- Download of the enhanced image

---

## Notes
- The first run downloads the Stable Diffusion model from Hugging Face (about 5–6 GB). Later runs use the local cache.
- On a CPU, the Stable Diffusion stage takes about 60–90 seconds per image. A CUDA GPU is used automatically when available; `requirements.txt` installs the CUDA 12.6 build of PyTorch (which also runs on CPU-only machines).
- GTX 16-series GPUs (e.g. GTX 1650) run in float32 because float16 gives black images on them. GPUs with less than 6 GB of memory use model CPU offload to fit.
- The Stable Diffusion safety checker is turned off because it often flags dark photos by mistake and replaces them with a black image.
