"""
demo_cli.py
-----------
یک دموی سریع خط‌فرمان (بدون نیاز به Streamlit) برای بررسی عملکرد هسته‌ی
فشرده‌سازی SVD. یک تصویر نمونه به‌صورت مصنوعی می‌سازد، آن را با چند مقدار
k فشرده می‌کند و گزارش عددی چاپ می‌کند.

اجرا:
    python demo_cli.py
"""

import numpy as np

from svd_utils import (
    compress_image,
    compression_ratio_from_k,
    energy_retained,
    k_from_compression_percentage,
    max_rank,
    psnr,
)


def make_sample_image(size=(120, 160)) -> np.ndarray:
    """ساخت یک تصویر مصنوعی گرادیانی + الگوی سینوسی برای تست."""
    m, n = size
    y = np.linspace(0, 4 * np.pi, m).reshape(-1, 1)
    x = np.linspace(0, 4 * np.pi, n).reshape(1, -1)
    r = 127 + 127 * np.sin(x)
    g = 127 + 127 * np.cos(y)
    b = 127 + 127 * np.sin(x + y)
    image = np.stack([r * np.ones((m, n)), g * np.ones((m, n)), b], axis=2)
    return np.clip(image, 0, 255).astype(np.uint8)


def main():
    image = make_sample_image()
    m, n, _ = image.shape
    print(f"تصویر نمونه با ابعاد {m}x{n} ساخته شد. حداکثر رتبه: {max_rank((m, n))}\n")

    print(f"{'k':>5} | {'نسبت فشرده‌سازی':>18} | {'انرژی حفظ‌شده':>15} | {'PSNR (dB)':>10}")
    print("-" * 60)
    for k in [1, 2, 5, 10, 20, 40, 80]:
        compressed, s_list = compress_image(image, k)
        ratio = compression_ratio_from_k(m, n, k) * 100
        energy = np.mean([energy_retained(s, k) for s in s_list])
        quality = psnr(image, compressed)
        print(f"{k:>5} | {ratio:>17.2f}% | {energy:>14.2f}% | {quality:>10.2f}")

    print("\nمثال معکوس: یافتن k متناظر با درصد فشرده‌سازی هدف:")
    for target_pct in [5, 10, 25, 50]:
        k = k_from_compression_percentage(m, n, target_pct)
        achieved = compression_ratio_from_k(m, n, k) * 100
        print(f"  هدف {target_pct:>3}%  ->  k = {k:<4} (نسبت واقعی: {achieved:.2f}%)")


if __name__ == "__main__":
    main()
