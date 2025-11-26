# app.py
"""
AI Personal Style Transformer — Stable local demo version
(For Colab / Streamlit Cloud deployment)
"""

import io
import base64
from typing import Tuple

import streamlit as st
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
import numpy as np

st.set_page_config(page_title="AI Personal Style Transformer", layout="centered")

# ---------- Utilities ----------
def img_to_bytes(img: Image.Image, fmt="PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()

def download_link(img: Image.Image, filename="stylized.png"):
    b = img_to_bytes(img, fmt="PNG")
    b64 = base64.b64encode(b).decode()
    href = f'<a href="data:file/png;base64,{b64}" download="{filename}">Download image</a>'
    return href

# ---------- Local stylizer functions ----------
def local_watercolor(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    small = img.resize((max(64, img.width//4), max(64, img.height//4)), resample=Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(radius=2))
    up = small.resize(img.size, resample=Image.NEAREST)
    blended = Image.blend(img, up, alpha=0.6)
    enhanced = ImageEnhance.Color(blended).enhance(1.2)
    return enhanced.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))

def local_cyberpunk(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    arr = np.array(img).astype(np.float32)
    arr[..., 2] = np.clip(arr[..., 2] * 1.6, 0, 255)
    arr[..., 0] = np.clip(arr[..., 0] * 0.9, 0, 255)
    h, w = arr.shape[:2]
    y = np.linspace(-1, 1, h)[:, None]
    x = np.linspace(-1, 1, w)[None, :]
    mask = 1 - (0.6 * (x**2 + y**2))
    mask = np.clip(mask, 0.4, 1.0)
    arr[..., :3] = arr[..., :3] * mask[..., None]
    out = Image.fromarray(arr.astype(np.uint8))
    out = ImageEnhance.Contrast(out).enhance(1.25)
    out = out.filter(ImageFilter.DETAIL)
    return out

def local_pencil_sketch(img: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(img)
    inv = ImageOps.invert(gray)
    blur = inv.filter(ImageFilter.GaussianBlur(radius=15))
    base = np.array(gray).astype(np.float32)
    blend = np.array(blur).astype(np.float32)
    denom = (255.0 - blend) + 1e-6
    sketch = np.clip((base * 255.0) / denom, 0, 255).astype(np.uint8)
    return Image.fromarray(sketch)

def local_oil_paint(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    out = img.filter(ImageFilter.ModeFilter(size=7))
    out = out.filter(ImageFilter.SMOOTH)
    out = ImageEnhance.Sharpness(out).enhance(1.05)
    return out

def local_cartoonify(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    small = img.resize((img.width//2, img.height//2))
    edge = small.filter(ImageFilter.FIND_EDGES).resize(img.size)
    edge = ImageOps.grayscale(edge).point(lambda p: 255 if p > 40 else 0)
    arr = np.array(img).astype(np.uint8)
    levels = 6
    arr = (arr // (256 // levels)) * (256 // levels)
    poster = Image.fromarray(arr)
    poster.paste(Image.new("RGB", img.size, (0,0,0)), mask=edge)
    poster = poster.filter(ImageFilter.SMOOTH_MORE)
    return poster

LOCAL_STYLES = {
    "Watercolor": local_watercolor,
    "Cyberpunk": local_cyberpunk,
    "Pencil Sketch": local_pencil_sketch,
    "Oil Painting": local_oil_paint,
    "Cartoonify (3D-ish)": local_cartoonify,
}

# ---------- UI ----------
st.title("AI Personal Style Transformer — Local Demo")
st.write("This demo uses local image processing (Pillow + numpy).")
st.write("本地 Demo：使用 Pillow + numpy 进行风格处理（无 API）。")

col1, col2 = st.columns([1, 1])
with col1:
    uploaded = st.file_uploader("Upload image — 上传图片", type=["jpg", "jpeg", "png"])
    style = st.selectbox("Choose style — 选择风格", list(LOCAL_STYLES.keys()))
    apply_btn = st.button("Generate / 生成")
with col2:
    preview = st.empty()
    result_ph = st.empty()

if uploaded:
    try:
        img = Image.open(uploaded).convert("RGB")
        preview.image(img, caption="Original / 原图", use_column_width=True)
    except Exception as e:
        st.error(f"Error loading image: {e}")

if apply_btn:
    if not uploaded:
        st.warning("Please upload an image first. 请先上传图片。")
    else:
        with st.spinner("Processing... 处理中..."):
            try:
                img = Image.open(uploaded).convert("RGB")
                func = LOCAL_STYLES.get(style)
                out = func(img)
                result_ph.image(out, caption=f"Result — {style}", use_column_width=True)
                st.markdown(download_link(out, filename=f"stylized_{style}.png"), unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Processing failed: {e}")

