import io
import os

import numpy as np
import streamlit as st
from PIL import Image

from inference import ImageEnhancer
from utils.enhancement import mean_brightness
from utils.metrics import ImageMetrics

DATASET_DIR = os.path.join("dataset", "lol_dataset")

st.set_page_config(
  page_title="Low-Light Image Enhancement",
  page_icon="🔦",
  layout="wide"
)

with st.sidebar:
  st.header("Project Information")
  st.write("**Project:** Low-Light Image Enhancement")
  st.write("**Framework:** Stable Diffusion")
  st.write("**Library:** Diffusers")
  st.write("**Backend:** PyTorch")
  st.write("**Dataset:** LOL Dataset")

  st.markdown("---")
  st.header("Settings")
  use_diffusion = st.checkbox(
    "Refine with Stable Diffusion",
    value=False,
    help="Stage 1 (gamma + denoise + CLAHE) always runs. "
         "Stage 2 refines the result with Stable Diffusion img2img.",
  )
  strength = st.slider("Diffusion strength", 0.05, 0.6, 0.15, 0.05,
                       disabled=not use_diffusion)
  steps = st.slider("Inference steps", 10, 50, 30, 5, disabled=not use_diffusion)


st.title("🔦 Low-Light Image Enhancement Framework")
st.write("Two-stage enhancement: classical exposure correction, "
         "then AI refinement using Stable Diffusion, Diffusers and PyTorch.")

st.markdown("---")


@st.cache_resource
def load_enhancer(with_diffusion):
  return ImageEnhancer(use_diffusion=with_diffusion)


def find_lol_ground_truth(uploaded_name, image):
  """If the upload is an image from the LOL 'low' folders, return its 'high' pair."""
  for split in ("eval15", "our485"):
    low_path = os.path.join(DATASET_DIR, split, "low", uploaded_name)
    high_path = os.path.join(DATASET_DIR, split, "high", uploaded_name)
    if os.path.exists(low_path) and os.path.exists(high_path):
      low = Image.open(low_path).convert("RGB")
      if low.size == image.size and np.array_equal(np.array(low), np.array(image)):
        return Image.open(high_path).convert("RGB")
  return None


upload_file = st.file_uploader(
  "📤 Upload a Low-Light Image",
  type=["png", "jpg", "jpeg"]
)

reference_file = st.file_uploader(
  "🎯 (Optional) Upload the well-lit reference image to compute PSNR / SSIM",
  type=["png", "jpg", "jpeg"]
)

if upload_file is not None:
  image = Image.open(upload_file).convert("RGB")

  reference = None
  reference_source = None
  if reference_file is not None:
    reference = Image.open(reference_file).convert("RGB")
    reference_source = "uploaded reference"
  else:
    reference = find_lol_ground_truth(upload_file.name, image)
    if reference is not None:
      reference_source = "LOL dataset ground truth"

  st.write(f"**Uploaded file:** {upload_file.name} — {image.size[0]} x {image.size[1]}")
  if reference_source:
    st.info(f"Metrics will be computed against the {reference_source}.")

  if st.button("✨ Enhance Image"):
    with st.spinner("Enhancing image... Please wait..."):
      try:
        enhancer = load_enhancer(use_diffusion)
        result = enhancer.enhance(image, strength=strength, steps=steps)
      except Exception as e:
        st.error(f"Error: {e}")
        st.stop()
    st.session_state["result"] = result
    st.session_state["result_for"] = upload_file.name

  result = st.session_state.get("result")
  if result is not None and st.session_state.get("result_for") == upload_file.name:

    # compare images
    cols = st.columns(3 if reference is not None else 2)
    with cols[0]:
      st.subheader("Original")
      st.image(result.original, width="stretch")
    with cols[1]:
      st.subheader("Enhanced")
      st.image(result.enhanced, width="stretch")
    if reference is not None:
      with cols[2]:
        st.subheader("Reference")
        st.image(reference, width="stretch")

    st.success("✅ Enhancement Completed")

    metrics = ImageMetrics()
    st.metric("Processing time", f"{result.runtime:.2f} s")

    # No-reference quality: works for any photo, no ground truth needed
    in_img, out_img = np.array(result.original), np.array(result.enhanced)
    quality = [
      ("Brightness (0–255, ~100–130 is well lit)",
       mean_brightness(result.original), mean_brightness(result.enhanced), "{:.1f}"),
      ("Contrast (higher = more contrast)",
       metrics.cal_contrast(in_img), metrics.cal_contrast(out_img), "{:.1f}"),
      ("Entropy / detail (0–8 bits, higher = more visible detail)",
       metrics.cal_entropy(in_img), metrics.cal_entropy(out_img), "{:.2f}"),
      ("Colourfulness (higher = more colourful)",
       metrics.cal_colourfulness(in_img), metrics.cal_colourfulness(out_img), "{:.1f}"),
    ]
    st.markdown("**Image quality (no reference needed – works for any photo)**")
    st.table([
      {"Measure": name, "Input": fmt.format(a), "Enhanced": fmt.format(b),
       "Change": ("+" if b >= a else "") + fmt.format(b - a)}
      for name, a, b, fmt in quality
    ])

    # PSNR / SSIM only make sense against a well-lit reference image
    if reference is not None:
      ref_np = np.array(reference.resize(result.enhanced.size, Image.LANCZOS))
      out_np = np.array(result.enhanced)
      in_np = np.array(result.original.resize(result.enhanced.size))

      psnr_in, psnr_out = metrics.cal_psnr(ref_np, in_np), metrics.cal_psnr(ref_np, out_np)
      ssim_in, ssim_out = metrics.cal_ssim(ref_np, in_np), metrics.cal_ssim(ref_np, out_np)

      st.markdown("**Similarity to the reference image** (higher is better)")
      p1, p2, p3 = st.columns(3)
      p1.metric("PSNR: input vs reference", f"{psnr_in:.2f} dB")
      p2.metric("PSNR: enhanced vs reference", f"{psnr_out:.2f} dB")
      p3.metric("PSNR improvement", f"{psnr_out - psnr_in:+.2f} dB")

      s1, s2, s3 = st.columns(3)
      s1.metric("SSIM: input vs reference", f"{ssim_in:.4f}")
      s2.metric("SSIM: enhanced vs reference", f"{ssim_out:.4f}")
      s3.metric("SSIM improvement", f"{ssim_out - ssim_in:+.4f}")
    else:
      st.caption("PSNR / SSIM need a well-lit reference photo of the same scene. "
                 "Upload one above (or use a LOL dataset image) to see them.")

    buffer = io.BytesIO()
    result.enhanced.save(buffer, format="PNG")
    st.download_button(
      "⬇ Download Enhanced Image",
      data=buffer.getvalue(),
      file_name="enhanced_image.png",
      mime="image/png"
    )

st.markdown("---")
st.caption(
  "Developed for CDAC Summer Training (AI & ML) Project using Stable Diffusion, Diffusers, and PyTorch."
)
