"""
تست‌های واحد برای svd_utils.py
اجرا:
    python -m pytest tests/ -v
یا به‌صورت مستقیم:
    python tests/test_svd_utils.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from svd_utils import (  # noqa: E402
    compress_channel,
    compress_image,
    compression_ratio_from_k,
    energy_retained,
    k_from_compression_percentage,
    max_rank,
    psnr,
    storage_sizes_bytes,
)


def test_compress_channel_full_rank_reconstructs_exactly():
    rng = np.random.default_rng(0)
    m, n = 20, 15
    channel = rng.uniform(0, 255, size=(m, n))
    k = min(m, n)
    reconstructed, s = compress_channel(channel, k)
    assert np.allclose(reconstructed, channel, atol=1e-6)
    assert len(s) == k


def test_compress_channel_reduces_error_as_k_increases():
    rng = np.random.default_rng(1)
    channel = rng.uniform(0, 255, size=(30, 30))
    errors = []
    for k in [1, 5, 10, 20, 30]:
        reconstructed, _ = compress_channel(channel, k)
        err = np.linalg.norm(channel - reconstructed)
        errors.append(err)
    # خطا باید به‌صورت غیرصعودی کاهش پیدا کند
    assert all(errors[i] >= errors[i + 1] - 1e-6 for i in range(len(errors) - 1))
    assert errors[-1] < 1e-6  # k = رتبه کامل => خطای صفر


def test_max_rank():
    assert max_rank((10, 20)) == 10
    assert max_rank((20, 10)) == 10
    assert max_rank((5, 5)) == 5


def test_compression_ratio_from_k_monotonic():
    m, n = 100, 80
    r1 = compression_ratio_from_k(m, n, 5)
    r2 = compression_ratio_from_k(m, n, 40)
    assert r1 < r2


def test_k_from_compression_percentage_respects_bound():
    # برای درصدهای خیلی کوچک، k همواره حداقل ۱ است و ممکن است نسبت
    # واقعیِ حاصل کمی بیشتر از درصد درخواستی شود (چون نمی‌توان از رتبه ۱
    # پایین‌تر رفت). این رفتار طبیعی و مورد انتظار است.
    m, n = 200, 150
    for pct in [10, 25, 50, 90, 100]:
        k = k_from_compression_percentage(m, n, pct)
        achieved_ratio = compression_ratio_from_k(m, n, k) * 100
        assert 1 <= k <= min(m, n)
        assert achieved_ratio <= pct + 1e-6

    # حالت مرزی: درصد بسیار کوچک باید حداقل k=1 برگرداند
    k_min = k_from_compression_percentage(m, n, 1)
    assert k_min == 1


def test_energy_retained_increases_with_k_and_reaches_100():
    rng = np.random.default_rng(2)
    channel = rng.uniform(0, 255, size=(25, 25))
    _, s = compress_channel(channel, min(channel.shape))
    e_low = energy_retained(s, 2)
    e_high = energy_retained(s, min(channel.shape))
    assert e_low < e_high
    assert abs(e_high - 100.0) < 1e-6


def test_compress_image_rgb_shapes_and_dtype():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(40, 32, 3), dtype=np.uint8)
    compressed, s_list = compress_image(image, k=10)
    assert compressed.shape == image.shape
    assert compressed.dtype == np.uint8
    assert len(s_list) == 3


def test_compress_image_grayscale():
    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, size=(40, 32), dtype=np.uint8)
    compressed, s_list = compress_image(image, k=10)
    assert compressed.shape == image.shape
    assert len(s_list) == 1


def test_storage_sizes_bytes_ratio_matches_formula():
    m, n, channels, k = 50, 40, 3, 5
    sizes = storage_sizes_bytes(m, n, channels, k)
    expected_ratio = (k * (m + n + 1)) / (m * n)
    assert abs(sizes["ratio"] - expected_ratio) < 1e-9
    assert sizes["saved_bytes"] == sizes["original_bytes"] - sizes["compressed_bytes"]


def test_psnr_identical_images_is_infinite():
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    value = psnr(image, image)
    assert value == float("inf")


def test_psnr_decreases_with_more_noise():
    rng = np.random.default_rng(6)
    image = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8).astype(np.float64)
    noisy_small = image + rng.normal(0, 5, image.shape)
    noisy_large = image + rng.normal(0, 40, image.shape)
    assert psnr(image, noisy_small) > psnr(image, noisy_large)


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    passed, failed = 0, 0
    for test in tests:
        try:
            test()
            print(f"✅ {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"❌ {test.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
