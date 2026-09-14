import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from svd_utils import (
    compress_image,
    compression_ratio_from_k,
    energy_retained,
    k_from_compression_percentage,
    max_rank,
    psnr,
    storage_sizes_bytes,
)

st.set_page_config(
    page_title="Image Compression with SVD",
    page_icon="🖼️",
    layout="wide",
)

st.markdown("""
<style>
.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

div[data-testid="stMetric"]{
    background:#f8f9fa;
    border-radius:12px;
    padding:12px;
    border:1px solid #ddd;
}

[data-testid="stSidebar"]{
    background:#f4f6f8;
}

h1{
    color:#1565C0;
}

h2,h3{
    color:#37474F;
}

.stButton>button{
    border-radius:8px;
}
</style>
""", unsafe_allow_html=True)

st.title("🖼️ Image Compression using SVD")
st.markdown("Upload an image and choose either the number of singular values (**k**) or a target compression ratio.")

uploaded_file = st.file_uploader(
    "Choose an image (jpg, jpeg, png, bmp)",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is None:
    st.info("Please upload an image to start.")
    st.stop()

image = Image.open(uploaded_file).convert("RGB")
image_array = np.array(image)
m, n, channels = image_array.shape
rank_max = max_rank((m, n))

st.success(f"Image uploaded successfully. Dimensions: {m} × {n} pixels | Max possible rank: {rank_max}")

st.sidebar.header("⚙️ Compression Settings")

mode = st.sidebar.radio(
    "Select compression method:",
    options=["Number of components (k)", "Compression percentage"],
)

if mode == "Number of components (k)":
    k = st.sidebar.slider(
        "Number of singular values (k):",
        min_value=1,
        max_value=rank_max,
        value=min(50, rank_max),
        step=1,
        help="Larger k means better quality and larger compressed size.",
    )
    effective_ratio = compression_ratio_from_k(m, n, k) * 100
    st.sidebar.metric("Size ratio (% of original)", f"{effective_ratio:.2f}%")

else:
    percentage = st.sidebar.slider(
        "Compressed size percentage (relative to original):",
        min_value=1.0,
        max_value=100.0,
        value=20.0,
        step=1.0,
        help="e.g., 20% means compressed size is about 20% of original.",
    )
    k = k_from_compression_percentage(m, n, percentage)
    st.sidebar.metric("Corresponding k", k)

st.sidebar.caption(f"Allowed k range: 1 to {rank_max}")

with st.spinner("Computing SVD and reconstructing image..."):
    compressed_array, singular_values_list = compress_image(image_array, k)

compressed_image = Image.fromarray(compressed_array)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original Image")
    st.image(image, use_container_width=True)

with col2:
    st.subheader(f"Compressed Image (k = {k})")
    st.image(compressed_image, use_container_width=True)

st.markdown("---")
st.subheader("📊 Compression Statistics")

sizes = storage_sizes_bytes(m, n, channels, k)
quality = psnr(image_array, compressed_array)
avg_energy = float(np.mean([energy_retained(s, k) for s in singular_values_list]))

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
metric_col1.metric("Est. Original Size", f"{sizes['original_bytes'] / 1024:.1f} KB")
metric_col2.metric("Est. Compressed Size", f"{sizes['compressed_bytes'] / 1024:.1f} KB")
metric_col3.metric("Compression Ratio", f"{sizes['ratio'] * 100:.2f}%")
metric_col4.metric("PSNR (Quality)", f"{quality:.2f} dB" if np.isfinite(quality) else "∞")

st.progress(min(max(avg_energy / 100, 0.0), 1.0), text=f"Energy retained: {avg_energy:.2f}%")

st.markdown("---")
st.subheader("📈 Singular Values Plot")

max_len = max(len(s) for s in singular_values_list)
channel_names = ["Red", "Green", "Blue"][:channels]
chart_data = pd.DataFrame(
    {
        name: np.pad(s, (0, max_len - len(s)), constant_values=np.nan)
        for name, s in zip(channel_names, singular_values_list)
    }
)
st.line_chart(chart_data)

st.markdown("---")
buffer = io.BytesIO()
compressed_image.save(buffer, format="PNG")
st.download_button(
    label="⬇️ Download Compressed Image",
    data=buffer.getvalue(),
    file_name=f"compressed_k{k}.png",
    mime="image/png",
)