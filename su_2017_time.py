import os, math, time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from scipy.linalg import schur

BLOCK_SIZE = 4
T    = 0.04
BETA = 0.4
ARNOLD_ITER, WM_SIZE = 10, 32

KEY_ARNOLD      = 12345
KEY_BLOCK_BASE  = 54321  

INPUT_FOLDER     = "Image512"
WATERMARK_PATH   = os.path.join(INPUT_FOLDER, "w_binary.png")
OUTPUT_FOLDER    = "output_schur_2017"
EXTRACTED_FOLDER = "output_schur_2017_watermark"

for p in (OUTPUT_FOLDER, EXTRACTED_FOLDER):
    Path(p).mkdir(exist_ok=True)

def arnold_transform(img: np.ndarray, iters: int, key: int, inverse=False):
    n = img.shape[0]; out = img.copy(); steps = iters + key % 7
    for _ in range(steps):
        tmp = np.zeros_like(out)
        for x in range(n):
            for y in range(n):
                if inverse:
                    xx, yy = (2*x - y) % n, (y - x) % n
                else:
                    xx, yy = (x + y) % n, (x + 2*y) % n
                tmp[xx, yy] = out[x, y]
        out = tmp
    return out


def get_block_indices(shape: Tuple[int, int], block: int, key: int):
    h, w = shape
    rows, cols = h // block, w // block
    total, need = rows * cols, (rows * cols) // 2 
    rng = np.random.default_rng(key)
    flat = rng.choice(total, need, replace=False)
    return [(idx // cols, idx % cols) for idx in flat]

def schur_decomposition(block: np.ndarray):
    d, u = schur(block.astype(np.float64), output="complex")
    return u, d

def normalize_column(u: np.ndarray, col: int):
    n = np.linalg.norm(u[:, col]);  u[:, col] /= n if n > 0 else 1

def embed_bit(u: np.ndarray, d: np.ndarray, bit: int):
    c = int(np.argmax(np.abs(np.diag(d))))
    u2, u3 = u[1, c], u[2, c]
    abs2, abs3 = abs(u2), abs(u3)
    avg = (abs2 + abs3) / 2
    if bit == 1:
        u[1, c] = np.sign(u2) * (avg + BETA*T/2)
        u[2, c] = np.sign(u3) * (avg - (1-BETA/2)*T)
    else:
        u[1, c] = np.sign(u2) * (avg - BETA*T/2)
        u[2, c] = np.sign(u3) * (avg + (1-BETA/2)*T)
    normalize_column(u, c)

def extract_bit(u: np.ndarray, d: np.ndarray) -> int:
    c = int(np.argmax(np.abs(np.diag(d))))
    return 1 if abs(u[1, c]) > abs(u[2, c]) else 0


def embed(host_bgr: np.ndarray, wm_bgr: np.ndarray) -> np.ndarray:
    wm_resized = cv2.resize(wm_bgr, (WM_SIZE, WM_SIZE))
    wm_bits = []
    for ch in range(3):
        perm = arnold_transform(wm_resized[..., ch], ARNOLD_ITER, KEY_ARNOLD)
        wm_bits.append((perm.flatten() > 127).astype(np.uint8))  # 1 024 bit

    out = host_bgr.astype(np.float64).copy()
    for ch in range(3):
        channel = out[..., ch]
        indices = get_block_indices(channel.shape, BLOCK_SIZE,
                                    KEY_BLOCK_BASE + ch*100)
        for idx, (by, bx) in enumerate(indices):
            bit = int(wm_bits[ch][idx % (WM_SIZE*WM_SIZE)])     
            y0, x0 = by*BLOCK_SIZE, bx*BLOCK_SIZE
            block = channel[y0:y0+BLOCK_SIZE, x0:x0+BLOCK_SIZE]
            u, d = schur_decomposition(block)
            embed_bit(u, d, bit)
            block_star = np.real_if_close(u @ d @ np.linalg.inv(u))
            channel[y0:y0+BLOCK_SIZE, x0:x0+BLOCK_SIZE] = np.clip(block_star, 0, 255)
        out[..., ch] = channel
    return out.astype(np.uint8)


def extract(wm_img_bgr: np.ndarray) -> np.ndarray:
    extracted_bits = [[] for _ in range(3)]
    for ch in range(3):
        channel = wm_img_bgr[..., ch].astype(np.float64)
        indices = get_block_indices(channel.shape, BLOCK_SIZE,
                                    KEY_BLOCK_BASE + ch*100)
        bits = np.zeros(WM_SIZE * WM_SIZE, dtype=np.uint8)
        for idx, (by, bx) in enumerate(indices):
            y0, x0 = by * BLOCK_SIZE, bx * BLOCK_SIZE
            block = channel[y0:y0 + BLOCK_SIZE, x0:x0 + BLOCK_SIZE]
            u, d = schur_decomposition(block)
            bit = extract_bit(u, d)
            bits[idx % (WM_SIZE * WM_SIZE)] = bit
        extracted_bits[ch] = bits

    wm_rec = np.zeros((WM_SIZE, WM_SIZE, 3), dtype=np.uint8)
    for ch in range(3):
        arr = extracted_bits[ch].reshape(WM_SIZE, WM_SIZE) * 255
        wm_rec[..., ch] = arnold_transform(arr, ARNOLD_ITER, KEY_ARNOLD, inverse=True)
    return wm_rec


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))

def ssim(img1, img2):
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    m1, m2 = img1.mean(), img2.mean()
    v1, v2 = img1.var(), img2.var()
    cov = ((img1 - m1)*(img2 - m2)).mean()
    return ((2*m1*m2 + C1)*(2*cov + C2)) / ((m1**2 + m2**2 + C1)*(v1 + v2 + C2))

def nc(w1, w2, eps=1e-8):
    w1, w2 = w1.astype(np.float64), w2.astype(np.float64)
    denom = np.linalg.norm(w1)*np.linalg.norm(w2)
    return 0.0 if denom < eps else float((w1*w2).sum()/denom)

def calculate_metrics(gray_host, gray_wm, gray_wm_orig, gray_extracted):
    psnr_v = psnr(gray_host, gray_wm)
    ssim_v = ssim(gray_host, gray_wm)
    nc_v   = nc(gray_wm_orig, gray_extracted)
    return psnr_v, ssim_v, nc_v

# ────────── Main ─────────────────────
def main():
    wm_orig = cv2.imread(WATERMARK_PATH)
    if wm_orig is None:
        raise FileNotFoundError(WATERMARK_PATH)

    for fname in sorted(os.listdir(INPUT_FOLDER)):
        if not fname.lower().endswith(".bmp"):
            continue
        host = cv2.imread(os.path.join(INPUT_FOLDER, fname))
        if host is None:
            print(f"[WARN] Skip {fname}"); continue

        # Đo thời gian embedding
        embed_start = time.time()
        watermarked = embed(host, wm_orig)
        embed_time = time.time() - embed_start
        
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"embed_{fname}"), watermarked)

        # Đo thời gian extraction
        extract_start = time.time()
        extracted = extract(watermarked)
        extract_time = time.time() - extract_start
        
        cv2.imwrite(os.path.join(EXTRACTED_FOLDER, f"extracted_{fname}"), extracted)

        psnr_v, ssim_v, nc_v = calculate_metrics(
            cv2.cvtColor(host, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(watermarked, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_orig, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
        )
        print(f"{fname}: PSNR={psnr_v:.2f} dB, SSIM={ssim_v:.4f}, NC={nc_v:.4f}, EmbedTime={embed_time:.4f}s, ExtractTime={extract_time:.4f}s")

if __name__ == "__main__":
    main()