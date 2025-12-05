# Bản sửa size watermark 32x32
import os, math, hashlib
import time

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from scipy.linalg import hessenberg

# ───────── tham số ─────────
BLOCK_SIZE   = 4
T            = 0.042
ARNOLD_ITER  = 10
WM_SIZE      = 32

KEY_ARNOLD   = 12345
KEY_BLOCK    = 54321

INPUT_FOLDER     = "image512"
WATERMARK_PATH   = os.path.join(INPUT_FOLDER, "w_binary.png")
OUT_IMG_FOLDER   = "output_hess_2016"
OUT_WM_FOLDER    = "output_hess_2016_watermark"
Path(OUT_IMG_FOLDER).mkdir(exist_ok=True)
Path(OUT_WM_FOLDER).mkdir(exist_ok=True)


def arnold(img: np.ndarray, iters: int, key: int, inv=False):
    n, out = img.shape[0], img.copy()
    steps = iters + key % 7
    for _ in range(steps):
        tmp = np.zeros_like(out)
        for x in range(n):
            for y in range(n):
                xx, yy = ((2*x - y) % n, (y - x) % n) if inv else ((x + y) % n, (x + 2*y) % n)
                tmp[xx, yy] = out[x, y]
        out = tmp
    return out


def md5_prng(seed: int, total: int, need: int) -> List[int]:
    res, i, s = [], 0, seed.to_bytes(8, "little")
    while len(res) < need:
        dig = hashlib.md5(s + i.to_bytes(4, "little")).digest()
        for j in range(0, 16, 4):
            v = int.from_bytes(dig[j:j+4], "little") % total
            if v not in res:
                res.append(v)
                if len(res) == need:
                    break
        i += 1
    return res


def get_indices(shape: Tuple[int, int], need: int, key: int):
    rows, cols = shape[0] // BLOCK_SIZE, shape[1] // BLOCK_SIZE
    total_blocks = rows * cols
    flat = md5_prng(key, rows * cols, min(need, total_blocks))
    return [(idx // cols, idx % cols) for idx in flat]


def hess_qh(block: np.ndarray):
    h, q = hessenberg(block.astype(np.float64), calc_q=True)
    return q, h


def embed_in_q(q: np.ndarray, bit: int):
    # Công thức nhúng trên Q từ hess_new.py
    q22, q32 = q[1, 1], q[2, 1]
    avgQ = (abs(q22) + abs(q32)) / 2
    sq22, sq32 = np.sign(q22), np.sign(q32)
    if bit == 1:
        q[1, 1] = sq22 * (avgQ + T / 2)
        q[2, 1] = sq32 * (avgQ - T / 2)
    else:
        q[1, 1] = sq22 * (avgQ - T / 2)
        q[2, 1] = sq32 * (avgQ + T / 2)


def extract_from_q(q: np.ndarray) -> int:
    # Công thức trích xuất trên Q từ hess_new.py
    q22a = abs(q[1, 1])
    q32a = abs(q[2, 1])
    return 1 if q22a > q32a else 0


# ======================= EMBED (modified to use 32x32 bits total) =======================
def embed(img: np.ndarray, wm: np.ndarray, fname: str):
    # Resize watermark to 32x32
    wm32 = cv2.resize(wm, (WM_SIZE, WM_SIZE))

    # Convert to grayscale if needed
    if wm32.ndim == 3:
        wm_gray = cv2.cvtColor(wm32, cv2.COLOR_BGR2GRAY)
    else:
        wm_gray = wm32

    # Ensure binary 0/255
    _, wm_bin = cv2.threshold(wm_gray, 127, 255, cv2.THRESH_BINARY)

    # Arnold scrambling once on binary watermark
    perm = arnold(wm_bin, ARNOLD_ITER, KEY_ARNOLD)

    # One bit per pixel => 32 * 32 bits
    bits = (perm.flatten() > 0).astype(np.uint8)   # 0/1 array of length 1024
    n_bits = WM_SIZE * WM_SIZE                     # 32*32

    out = img.astype(np.float64).copy()

    # Embed the same 1024 bits into each of the 3 channels (redundant)
    start = time.time()
    for ch in range(3):
        channel = out[..., ch]
        idxs = get_indices(channel.shape, n_bits, KEY_BLOCK + ch * 77)
        for k, (by, bx) in enumerate(idxs):
            bit = int(bits[k])
            y0, x0 = by * BLOCK_SIZE, bx * BLOCK_SIZE
            block = channel[y0:y0 + BLOCK_SIZE, x0:x0 + BLOCK_SIZE]
            q, h = hess_qh(block)
            embed_in_q(q, bit)
            block_star = np.real_if_close(q @ h @ q.T)
            channel[y0:y0 + BLOCK_SIZE, x0:x0 + BLOCK_SIZE] = np.clip(block_star, 0, 255)
        out[..., ch] = channel

    out_uint8 = out.astype(np.uint8)
    cv2.imwrite(os.path.join(OUT_IMG_FOLDER, f"embed_{fname}"), out_uint8)
    return out_uint8
    end = time.time()
    print(f"Embed time: {(end - start) * 1000:.4f} ms")


# ======================= EXTRACT (modified to recover 32x32 bits) =======================
def extract(wm_img: np.ndarray, fname: str):
    n_bits = WM_SIZE * WM_SIZE      # 32 * 32 bits
    rec_bits_layers = []

    # Extract 1024 bits from each channel
    for ch in range(3):
        channel = wm_img[..., ch].astype(np.float64)
        idxs = get_indices(channel.shape, n_bits, KEY_BLOCK + ch * 77)
        bits = np.zeros(n_bits, dtype=np.uint8)
        for k, (by, bx) in enumerate(idxs):
            y0, x0 = by * BLOCK_SIZE, bx * BLOCK_SIZE
            block = channel[y0:y0 + BLOCK_SIZE, x0:x0 + BLOCK_SIZE]
            q, _ = hess_qh(block)
            bits[k] = extract_from_q(q)
        rec_bits_layers.append(bits)

    # Majority vote across 3 channels -> final 1024 bits
    bits_arr = np.stack(rec_bits_layers, axis=0)   # (3, 1024)
    sum_bits = bits_arr.sum(axis=0)
    final_bits = (sum_bits >= 2).astype(np.uint8)  # 0/1

    # Convert bits to 0/255 image and inverse Arnold once
    perm_rec = (final_bits.reshape(WM_SIZE, WM_SIZE) * 255).astype(np.uint8)
    wm_single = arnold(perm_rec, ARNOLD_ITER, KEY_ARNOLD, inv=True)

    # For saving/metrics, replicate to 3 channels
    wm_rec = np.stack([wm_single, wm_single, wm_single], axis=-1)

    cv2.imwrite(os.path.join(OUT_WM_FOLDER, f"extracted_{fname}"), wm_rec)
    return wm_rec


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100 if mse == 0 else 20 * math.log10(255 / math.sqrt(mse))


def ssim(a, b):
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a, b = a.astype(np.float64), b.astype(np.float64)
    m1, m2, var1, var2 = a.mean(), b.mean(), a.var(), b.var()
    cov = ((a - m1) * (b - m2)).mean()
    return ((2 * m1 * m2 + C1) * (2 * cov + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (var1 + var2 + C2))


def nc(w1, w2, eps=1e-8):
    w1, w2 = w1.astype(np.float64), w2.astype(np.float64)
    d = np.linalg.norm(w1) * np.linalg.norm(w2)
    return 0 if d < eps else float((w1 * w2).sum() / d)


def calculate_metrics(gray_host, gray_wm, gray_wm_orig, gray_extracted):
    psnr_v = psnr(gray_host, gray_wm)
    ssim_v = ssim(gray_host, gray_wm)
    nc_v = nc(gray_wm_orig, gray_extracted)
    return psnr_v, ssim_v, nc_v


def main():
    wm_orig = cv2.imread(WATERMARK_PATH)
    if wm_orig is None:
        raise FileNotFoundError(WATERMARK_PATH)

    for fn in sorted(os.listdir(INPUT_FOLDER)):
        if not fn.lower().endswith('.bmp'):
            continue
        host = cv2.imread(os.path.join(INPUT_FOLDER, fn))
        if host is None:
            print(f"[skip] {fn}")
            continue

        wm_img = embed(host, wm_orig, fn)
        wm_ext = extract(wm_img, fn)

        psnr_v, ssim_v, nc_v = calculate_metrics(
            cv2.cvtColor(host, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_img, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_orig, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_ext, cv2.COLOR_BGR2GRAY)
        )
        print(f"{fn}: PSNR={psnr_v:.4f} dB, SSIM={ssim_v:.4f}, NC={nc_v:.4f}")


if __name__ == "__main__":
    main()
