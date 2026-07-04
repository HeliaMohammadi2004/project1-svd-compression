"""
svd_utils.py
------------
پیاده‌سازی هسته‌ی ریاضی پروژه: فشرده‌سازی تصویر با استفاده از تجزیه مقادیر تکین (SVD).

نکات ریاضی:
    هر ماتریس A با ابعاد (m x n) را می‌توان به صورت زیر تجزیه کرد:
        A = U * S * V^T
    که در آن:
        U  : ماتریس متعامد (m x m) شامل بردارهای تکین چپ
        S  : ماتریس قطری (m x n) شامل مقادیر تکین (به ترتیب نزولی)
        V^T: ماتریس متعامد (n x n) شامل بردارهای تکین راست

    برای فشرده‌سازی، به‌جای استفاده از تمام مقادیر تکین، فقط k مقدار تکین بزرگ
    (که بیشترین انرژی/اطلاعات ماتریس را در خود دارند) نگه می‌داریم:
        A_k = U[:, :k] * S[:k, :k] * V^T[:k, :]

    میزان داده‌ی لازم برای ذخیره‌ی A_k به جای A:
        ذخیره‌ی کامل A      -> m * n     عدد
        ذخیره‌ی فشرده A_k   -> k * (m + n + 1)  عدد
    از این رابطه برای محاسبه‌ی نسبت فشرده‌سازی و همچنین برای یافتن k متناظر با
    یک درصد فشرده‌سازی دلخواه استفاده می‌شود.
"""

from __future__ import annotations

import numpy as np


def compress_channel(channel: np.ndarray, k: int) -> np.ndarray:
    """
    فشرده‌سازی یک کانال (ماتریس دو‌بعدی) تصویر با نگه‌داشتن k مقدار تکین اول.

    Parameters
    ----------
    channel : np.ndarray
        ماتریس دو‌بعدی (m x n) مقادیر پیکسل (یک کانال رنگی یا تصویر خاکستری).
    k : int
        تعداد مقادیر تکین که نگه داشته می‌شود (1 <= k <= min(m, n)).

    Returns
    -------
    np.ndarray
        ماتریس بازسازی‌شده با همان ابعاد ورودی (float64، کلیپ‌نشده).
    """
    if channel.ndim != 2:
        raise ValueError("channel باید یک ماتریس دو‌بعدی باشد.")

    m, n = channel.shape
    max_k = min(m, n)
    k = int(np.clip(k, 1, max_k))

    # full_matrices=False برای کارایی بهتر حافظه و سرعت
    U, S, Vt = np.linalg.svd(channel.astype(np.float64), full_matrices=False)

    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k, :]

    reconstructed = (U_k * S_k) @ Vt_k
    return reconstructed, S


def max_rank(image_shape: tuple[int, int]) -> int:
    """بیشترین مقدار ممکن برای k با توجه به ابعاد تصویر (min(m, n))."""
    m, n = image_shape[0], image_shape[1]
    return int(min(m, n))


def compression_ratio_from_k(m: int, n: int, k: int) -> float:
    """
    نسبت فشرده‌سازی (فضای فشرده / فضای اصلی) برای یک کانال با ابعاد (m x n)
    و رتبه‌ی انتخابی k.

    مقدار برگشتی بین 0 و 1 است؛ هرچه کوچک‌تر باشد فشرده‌سازی بیشتر است.
    """
    original = m * n
    compressed = k * (m + n + 1)
    return compressed / original


def k_from_compression_percentage(m: int, n: int, percentage: float) -> int:
    """
    یافتن بزرگ‌ترین k به‌طوری‌که نسبت فشرده‌سازی حاصل، از درصد فشرده‌سازی
    درخواستی کاربر بیشتر نشود.

    Parameters
    ----------
    m, n : int
        ابعاد ماتریس (کانال تصویر).
    percentage : float
        درصد فشرده‌سازی هدف در بازه‌ی (0, 100]. برای مثال percentage=20
        یعنی حجم داده‌ی نهایی حداکثر 20 درصد حجم اصلی باشد (یعنی 80٪
        کاهش حجم).

    Returns
    -------
    int
        مقدار k متناظر (حداقل 1 و حداکثر min(m, n)).
    """
    if not (0 < percentage <= 100):
        raise ValueError("percentage باید در بازه‌ی (0, 100] باشد.")

    target_ratio = percentage / 100.0
    max_k = min(m, n)

    # k * (m + n + 1) <= target_ratio * m * n  =>  k <= target_ratio * m * n / (m+n+1)
    k = int(np.floor((target_ratio * m * n) / (m + n + 1)))
    k = int(np.clip(k, 1, max_k))
    return k


def energy_retained(singular_values: np.ndarray, k: int) -> float:
    """
    درصد انرژی (اطلاعات) حفظ‌شده با نگه‌داشتن k مقدار تکین اول.
    انرژی بر اساس مجموع مربعات مقادیر تکین تعریف می‌شود.
    """
    total_energy = np.sum(singular_values ** 2)
    if total_energy == 0:
        return 100.0
    retained = np.sum(singular_values[:k] ** 2)
    return float(retained / total_energy * 100.0)


def compress_image(image_array: np.ndarray, k: int):
    """
    فشرده‌سازی یک تصویر (خاکستری یا رنگی RGB/RGBA) با رتبه‌ی k.

    برای تصاویر رنگی، SVD به‌صورت مستقل روی هر کانال رنگی (R, G, B[, A])
    اعمال می‌شود.

    Parameters
    ----------
    image_array : np.ndarray
        آرایه‌ی تصویر با شکل (m, n) برای خاکستری یا (m, n, c) برای رنگی.
    k : int
        رتبه‌ی انتخابی (تعداد مقادیر تکین نگه‌داشته‌شده).

    Returns
    -------
    compressed_image : np.ndarray (uint8)
        تصویر بازسازی‌شده و کلیپ‌شده در بازه‌ی [0, 255].
    singular_values : list[np.ndarray]
        لیست مقادیر تکین هر کانال (برای رسم نمودار / محاسبه‌ی انرژی).
    """
    if image_array.ndim == 2:
        # تصویر خاکستری
        reconstructed, s = compress_channel(image_array, k)
        compressed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        return compressed, [s]

    elif image_array.ndim == 3:
        channels = image_array.shape[2]
        reconstructed_channels = []
        singular_values_list = []
        for c in range(channels):
            reconstructed, s = compress_channel(image_array[:, :, c], k)
            reconstructed_channels.append(reconstructed)
            singular_values_list.append(s)

        compressed = np.stack(reconstructed_channels, axis=2)
        compressed = np.clip(compressed, 0, 255).astype(np.uint8)
        return compressed, singular_values_list

    else:
        raise ValueError("image_array باید 2 یا 3 بعدی باشد.")


def storage_sizes_bytes(m: int, n: int, channels: int, k: int) -> dict:
    """
    برآورد حجم ذخیره‌سازی (بر حسب بایت، با فرض ۴ بایت برای هر عدد float32)
    برای تصویر اصلی در مقابل تصویر فشرده‌شده.
    """
    bytes_per_number = 4  # float32
    original_bytes = m * n * channels * bytes_per_number
    compressed_bytes = channels * k * (m + n + 1) * bytes_per_number
    return {
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "saved_bytes": max(original_bytes - compressed_bytes, 0),
        "ratio": compressed_bytes / original_bytes if original_bytes else 0.0,
    }


def psnr(original: np.ndarray, compressed: np.ndarray) -> float:
    """
    محاسبه‌ی PSNR (Peak Signal-to-Noise Ratio) به‌عنوان معیار کیفیت
    بازسازی تصویر. مقدار بالاتر یعنی افت کیفیت کمتر.
    """
    original = original.astype(np.float64)
    compressed = compressed.astype(np.float64)
    mse = np.mean((original - compressed) ** 2)
    if mse == 0:
        return float("inf")
    max_pixel = 255.0
    return float(20 * np.log10(max_pixel) - 10 * np.log10(mse))
