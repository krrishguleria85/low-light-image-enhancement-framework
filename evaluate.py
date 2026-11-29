"""Evaluate enhancement methods on the LOL eval15 split against the ground-truth 'high' images.

Usage:
  python evaluate.py                 # all methods (Stable Diffusion is slow on CPU)
  python evaluate.py --no-diffusion  # only the fast methods
"""

import argparse
import csv
import os
import time

import numpy as np
from PIL import Image

from inference import NEGATIVE_PROMPT, PROMPT, sd_size
from utils.enhancement import classical_enhance
from utils.metrics import ImageMetrics

LOW_DIR = os.path.join("dataset", "lol_dataset", "eval15", "low")
HIGH_DIR = os.path.join("dataset", "lol_dataset", "eval15", "high")
RESULTS_DIR = "results"


def run_sd(pipe, image, strength, steps, seed=42):
  import torch
  out = pipe(
    prompt=PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    image=image.resize(sd_size(image.size), Image.LANCZOS),
    strength=strength,
    guidance_scale=6.5,
    num_inference_steps=steps,
    generator=torch.Generator(device="cpu").manual_seed(seed),
  ).images[0]
  return out.resize(image.size, Image.LANCZOS)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--no-diffusion", action="store_true")
  parser.add_argument("--strength", type=float, default=0.3)
  parser.add_argument("--steps", type=int, default=30)
  parser.add_argument("--limit", type=int, default=None, help="only the first N images")
  args = parser.parse_args()

  methods = {
    "Input (no enhancement)": lambda img: img,
    "Classical (gamma + denoise + CLAHE)": classical_enhance,
  }

  if not args.no_diffusion:
    from models.model_loader import ModelLoader
    pipe = ModelLoader().load_model()
    # The original approach: Stable Diffusion directly on the dark image.
    methods["Stable Diffusion only (old, strength 0.22)"] = (
      lambda img: run_sd(pipe, img, 0.22, args.steps))
    methods[f"Classical + Stable Diffusion (strength {args.strength})"] = (
      lambda img: run_sd(pipe, classical_enhance(img), args.strength, args.steps))

  files = sorted(os.listdir(LOW_DIR), key=lambda f: int(os.path.splitext(f)[0]))
  if args.limit:
    files = files[:args.limit]

  metrics = ImageMetrics()
  sample_dir = os.path.join(RESULTS_DIR, "samples")
  os.makedirs(sample_dir, exist_ok=True)

  rows = []
  for name, fn in methods.items():
    psnrs, ssims, times = [], [], []
    for f in files:
      low = Image.open(os.path.join(LOW_DIR, f)).convert("RGB")
      high = np.array(Image.open(os.path.join(HIGH_DIR, f)).convert("RGB"))

      start = time.time()
      out = fn(low)
      times.append(time.time() - start)

      out_np = np.array(out)
      psnrs.append(metrics.cal_psnr(high, out_np))
      ssims.append(metrics.cal_ssim(high, out_np))

      if f == files[0]:
        slug = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
        out.save(os.path.join(sample_dir, f"{os.path.splitext(f)[0]}_{slug}.png"))

    row = {
      "method": name,
      "psnr": float(np.mean(psnrs)),
      "ssim": float(np.mean(ssims)),
      "seconds_per_image": float(np.mean(times)),
    }
    rows.append(row)
    print(f"{name:55s} PSNR {row['psnr']:6.2f}  SSIM {row['ssim']:.4f}  "
          f"{row['seconds_per_image']:.2f} s/img")

  with open(os.path.join(RESULTS_DIR, "eval_results.csv"), "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

  with open(os.path.join(RESULTS_DIR, "eval_results.md"), "w", encoding="utf-8") as fh:
    fh.write(f"Evaluation on LOL eval15 ({len(files)} images), higher is better.\n\n")
    fh.write("| Method | PSNR (dB) | SSIM | Time / image (s) |\n|---|---|---|---|\n")
    for r in rows:
      fh.write(f"| {r['method']} | {r['psnr']:.2f} | {r['ssim']:.4f} | "
               f"{r['seconds_per_image']:.2f} |\n")

  print(f"\nSaved results to {RESULTS_DIR}/")


if __name__ == "__main__":
  main()
