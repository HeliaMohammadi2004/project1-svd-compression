"""
app.py
------
پروژه ۱ - جبر خطی
فشرده‌سازی تصویر با استفاده از تجزیه مقادیر تکین (SVD) به کمک Streamlit.

اجرا:
    streamlit run app.py
"""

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

# ----------------------------------------------------------------------------
# تنظیمات کلی صفحه
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="فشرده‌سازی تصویر با SVD",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ فشرده‌سازی تصویر با روش SVD")
st.caption(
    "پروژه ۱ - جبر خطی | تصویر خود را بارگذاری کنید و با انتخاب تعداد "
    "کامپوننت‌ها یا درصد فشرده‌سازی، نتیجه را به‌صورت زنده مشاهده کنید."
)

# ----------------------------------------------------------------------------
# بارگذاری تصویر
# ----------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "یک تصویر انتخاب کنید (jpg, jpeg, png, bmp)",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is None:
    st.info("برای شروع، یک تصویر بارگذاری کنید.")
    st.stop()

# باز کردن تصویر و تبدیل به RGB برای یکسان‌سازی تعداد کانال‌ها
image = Image.open(uploaded_file).convert("RGB")
image_array = np.array(image)
m, n, channels = image_array.shape
rank_max = max_rank((m, n))

st.success(f"تصویر با موفقیت بارگذاری شد. ابعاد: {m} × {n} پیکسل | حداکثر رتبه ممکن: {rank_max}")

# ----------------------------------------------------------------------------
# انتخاب حالت فشرده‌سازی: بر اساس تعداد کامپوننت یا درصد فشرده‌سازی
# ----------------------------------------------------------------------------
st.sidebar.header("⚙️ تنظیمات فشرده‌سازی")

mode = st.sidebar.radio(
    "روش تعیین میزان فشرده‌سازی را انتخاب کنید:",
    options=["تعداد کامپوننت‌ها (k)", "درصد فشرده‌سازی"],
)

if mode == "تعداد کامپوننت‌ها (k)":
    k = st.sidebar.slider(
        "تعداد مقادیر تکین (k):",
        min_value=1,
        max_value=rank_max,
        value=min(50, rank_max),
        step=1,
        help="هرچه k بزرگ‌تر باشد، کیفیت تصویر بهتر و حجم فایل فشرده بزرگ‌تر می‌شود.",
    )
    effective_ratio = compression_ratio_from_k(m, n, k) * 100
    st.sidebar.metric("درصد حجم نسبت به اصل", f"{effective_ratio:.2f}%")

else:
    percentage = st.sidebar.slider(
        "درصد حجم نهایی نسبت به تصویر اصلی (%):",
        min_value=1.0,
        max_value=100.0,
        value=20.0,
        step=1.0,
        help="مثلاً مقدار ۲۰٪ یعنی حجم فایل فشرده حدود ۲۰٪ حجم اصلی خواهد بود.",
    )
    k = k_from_compression_percentage(m, n, percentage)
    st.sidebar.metric("تعداد کامپوننت‌های متناظر (k)", k)

st.sidebar.caption(f"محدوده مجاز k: 1 تا {rank_max}")

# ----------------------------------------------------------------------------
# محاسبه‌ی فشرده‌سازی
# ----------------------------------------------------------------------------
with st.spinner("در حال محاسبه‌ی SVD و بازسازی تصویر..."):
    compressed_array, singular_values_list = compress_image(image_array, k)

compressed_image = Image.fromarray(compressed_array)

# ----------------------------------------------------------------------------
# نمایش تصاویر (اصلی در برابر فشرده‌شده)
# ----------------------------------------------------------------------------
col1, col2 = st.columns(2)
with col1:
    st.subheader("تصویر اصلی")
    st.image(image, use_container_width=True)

with col2:
    st.subheader(f"تصویر فشرده‌شده (k = {k})")
    st.image(compressed_image, use_container_width=True)

# ----------------------------------------------------------------------------
# معیارها و آمار فشرده‌سازی
# ----------------------------------------------------------------------------
st.markdown("---")
st.subheader("📊 آمار و معیارهای فشرده‌سازی")

sizes = storage_sizes_bytes(m, n, channels, k)
quality = psnr(image_array, compressed_array)
avg_energy = float(np.mean([energy_retained(s, k) for s in singular_values_list]))

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
metric_col1.metric("حجم برآوردی اصلی", f"{sizes['original_bytes'] / 1024:.1f} KB")
metric_col2.metric("حجم برآوردی فشرده", f"{sizes['compressed_bytes'] / 1024:.1f} KB")
metric_col3.metric("نسبت فشرده‌سازی", f"{sizes['ratio'] * 100:.2f}%")
metric_col4.metric("PSNR (کیفیت)", f"{quality:.2f} dB" if np.isfinite(quality) else "∞")

st.progress(min(max(avg_energy / 100, 0.0), 1.0), text=f"انرژی حفظ‌شده در تصویر: {avg_energy:.2f}%")

# ----------------------------------------------------------------------------
# نمودار مقادیر تکین
# ----------------------------------------------------------------------------
st.markdown("---")
st.subheader("📈 نمودار مقادیر تکین (Singular Values)")

max_len = max(len(s) for s in singular_values_list)
channel_names = ["Red", "Green", "Blue"][:channels]
chart_data = pd.DataFrame(
    {
        name: np.pad(s, (0, max_len - len(s)), constant_values=np.nan)
        for name, s in zip(channel_names, singular_values_list)
    }
)
st.line_chart(chart_data)
st.caption(
    f"خط عمودی فرضی در k = {k} نشان می‌دهد از چه نقطه‌ای به بعد مقادیر تکین "
    "(و در نتیجه اطلاعات تصویر) نادیده گرفته می‌شوند."
)

# ----------------------------------------------------------------------------
# دانلود تصویر فشرده‌شده
# ----------------------------------------------------------------------------
st.markdown("---")
buffer = io.BytesIO()
compressed_image.save(buffer, format="PNG")
st.download_button(
    label="⬇️ دانلود تصویر فشرده‌شده",
    data=buffer.getvalue(),
    file_name=f"compressed_k{k}.png",
    mime="image/png",
)

with st.expander("ℹ️ توضیح روش کار (SVD)"):
    st.markdown(
        r"""
هر ماتریس $A$ با ابعاد $m \times n$ (مثلاً یک کانال رنگی از تصویر) را می‌توان
به‌صورت زیر تجزیه کرد:

$$A = U \Sigma V^{T}$$

که در آن $U$ و $V$ ماتریس‌های متعامد و $\Sigma$ ماتریسی قطری شامل مقادیر تکین
(به ترتیب نزولی) است. برای فشرده‌سازی، به‌جای تمام مقادیر تکین، فقط $k$ مقدار
اول (بزرگ‌ترین‌ها) نگه داشته می‌شود:

$$A_k = U_k \Sigma_k V_k^{T}$$

این تقریب، بهترین تقریب رتبه-$k$ ممکن برای $A$ از نظر نُرم فروبنیوس است
(قضیه Eckart–Young). هرچه $k$ بزرگ‌تر باشد، تصویر بازسازی‌شده به تصویر اصلی
نزدیک‌تر است، اما حجم ذخیره‌سازی نیز بیشتر می‌شود. حجم لازم برای ذخیره‌ی
$A_k$ برابر است با $k(m+n+1)$ عدد، در مقابل $mn$ عدد برای ذخیره‌ی کامل $A$.
        """
    )
