from __future__ import annotations
import numpy as np

def compress_channel(channel, k):
    if channel.ndim != 2:
        raise ValueError("channel must be a 2D array")

    m, n = channel.shape
    max_k = min(m, n)
    k = int(np.clip(k, 1, max_k))

    U, S, Vt = np.linalg.svd(channel.astype(np.float64), full_matrices=False)

    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k, :]

    reconstructed = (U_k * S_k) @ Vt_k
    return reconstructed, S

def max_rank(image_shape):
    m, n = image_shape[0], image_shape[1]
    return min(m, n)

def compression_ratio_from_k(m, n, k):
    original = m * n
    compressed = k * (m + n + 1)
    return compressed / original


def k_from_compression_percentage(m, n, percentage):
    if not (0 < percentage <= 100):
        raise ValueError("percentage must be between 0 and 100")

    target_ratio = percentage / 100.0
    max_k = min(m, n)

    k = int((target_ratio * m * n) / (m + n + 1))
    k = int(np.clip(k, 1, max_k))
    return k

def energy_retained(singular_values, k):
    total_energy = np.sum(singular_values ** 2)
    if total_energy == 0:
        return 100.0

    retained = np.sum(singular_values[:k] ** 2)
    return (retained / total_energy) * 100.0

def compress_image(image_array, k):
    if image_array.ndim == 2:
        reconstructed, s = compress_channel(image_array, k)
        compressed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        return compressed, [s]

    elif image_array.ndim == 3:
        channels = image_array.shape[2]
        rec_channels = []
        s_list = []

        for c in range(channels):
            reconstructed, s = compress_channel(image_array[:, :, c], k)
            rec_channels.append(reconstructed)
            s_list.append(s)

        compressed = np.stack(rec_channels, axis=2)
        compressed = np.clip(compressed, 0, 255).astype(np.uint8)
        return compressed, s_list

    else:
        raise ValueError("image must be 2D or 3D")

def storage_sizes_bytes(m, n, channels, k):
    bytes_per_number = 4

    original_bytes = m * n * channels * bytes_per_number
    compressed_bytes = channels * k * (m + n + 1) * bytes_per_number

    return {
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "saved_bytes": max(original_bytes - compressed_bytes, 0),
        "ratio": compressed_bytes / original_bytes if original_bytes else 0.0,
    }

def psnr(original, compressed):
    original = original.astype(np.float64)
    compressed = compressed.astype(np.float64)

    mse = np.mean((original - compressed) ** 2)

    if mse == 0:
        return float("inf")

    max_pixel = 255.0
    return 20 * np.log10(max_pixel) - 10 * np.log10(mse)