Evaluation on LOL eval15 (15 images), higher is better.

| Method | PSNR (dB) | SSIM | Time / image (s) |
|---|---|---|---|
| Input (no enhancement) | 7.77 | 0.1914 | 0.00 |
| Classical (gamma + denoise + CLAHE) | 16.59 | 0.6720 | 0.41 |
| Stable Diffusion only (old, strength 0.22) | 7.76 | 0.1682 | 61.65 |
| Classical + Stable Diffusion (strength 0.3) | 15.24 | 0.4730 | 88.82 |
