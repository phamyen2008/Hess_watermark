import os, math, hashlib, json, time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from scipy.linalg import schur

BLOCK_SIZE  = 4       
T           = 0.03   
DELTA       = 25     
ARNOLD_ITER = 10
WM_SIZE     = 32       

KEY_ARNOLD  = 12345
KEY_BLOCK   = 54321 
KEY_F       = b"flagsecret"

INPUT_FOLDER     = "Image512"
WATERMARK_PATH   = os.path.join(INPUT_FOLDER, "w_binary.png")
OUTPUT_FOLDER    = "output_schur_2019"
EXTRACTED_FOLDER = "output_schur_2019_watermark"
FLAG_FOLDER      = "output_schur_2019_flag"

for p in (OUTPUT_FOLDER, EXTRACTED_FOLDER, FLAG_FOLDER):
    Path(p).mkdir(exist_ok=True)


def arnold_transform(img: np.ndarray, iters: int, key: int, inverse=False) -> np.ndarray:
    n = img.shape[0]
    out = img.copy()
    steps = iters + key % 7
    for _ in range(steps):
        tmp = np.zeros_like(out)
        for x in range(n):
            for y in range(n):
                if inverse:
                    xx = (2*x - y) % n
                    yy = (y - x) % n
                else:
                    xx = (x + y) % n
                    yy = (x + 2*y) % n
                tmp[xx, yy] = out[x, y]
        out = tmp
    return out

def md5_prng(seed: int, max_val: int, count: int) -> List[int]:
    out, i = [], 0
    h = seed.to_bytes(8, 'little')
    while len(out) < count:
        digest = hashlib.md5(h + i.to_bytes(4,'little')).digest()
        for j in range(0, 16, 4):
            idx = int.from_bytes(digest[j:j+4], 'little') % max_val
            if idx not in out:
                out.append(idx)
                if len(out) == count:
                    break
        i += 1
    return out

def get_block_indices(shape: Tuple[int,int], key: int) -> List[Tuple[int,int]]:
    rows, cols = shape[0] // BLOCK_SIZE, shape[1] // BLOCK_SIZE
    total = rows * cols         
    need  = total // 2           
    flat  = md5_prng(key, total, need)
    return [(idx // cols, idx % cols) for idx in flat]

def schur_decomp(block: np.ndarray):
    d, u = schur(block.astype(np.float64), output="complex")
    return u, d

def normalize_column(u: np.ndarray, col: int):
    n = np.linalg.norm(u[:, col])
    if n > 0:
        u[:, col] /= n


def embed_U(u: np.ndarray, d: np.ndarray, bit: int):
    c = int(np.argmax(np.abs(np.diag(d))))
    u2, u3 = u[1, c], u[2, c]
    abs2, abs3 = abs(u2), abs(u3)
    avg = (abs2 + abs3) / 2
    if bit:          # bit = 1
        u[1, c] = np.sign(u2) * (avg + T/2)
        u[2, c] = np.sign(u3) * (avg - T/2)
    else:            # bit = 0
        u[1, c] = np.sign(u2) * (avg - T/2)
        u[2, c] = np.sign(u3) * (avg + T/2)
    normalize_column(u, c)
    return u

def extract_U(u: np.ndarray, d: np.ndarray) -> int:
    c = int(np.argmax(np.abs(np.diag(d))))
    return 1 if abs(u[1, c]) > abs(u[2, c]) else 0

def embed_D(d: np.ndarray, bit: int):
    diag_abs = np.abs(np.real_if_close(np.diag(d))).astype(np.float64)
    idx = int(np.argmax(diag_abs))
    vmax = diag_abs[idx]
    base = vmax - (vmax % DELTA)
    new_val = base + (0.75*DELTA if bit else 0.25*DELTA)
    d2 = d.copy()
    phase = np.angle(d[idx, idx])
    d2[idx, idx] = new_val * np.exp(1j * phase)
    return d2

def extract_D(d: np.ndarray) -> int:
    diag_abs = np.abs(np.real_if_close(np.diag(d))).astype(np.float64)
    vmax = diag_abs[np.argmax(diag_abs)]
    return 1 if (vmax % DELTA) >= (0.5 * DELTA) else 0

def embed(host: np.ndarray, wm: np.ndarray, fname: str) -> np.ndarray:
    wm_small = cv2.resize(wm, (WM_SIZE, WM_SIZE))
    bits_layers = []
    for ch in range(3):
        perm = arnold_transform(wm_small[..., ch], ARNOLD_ITER, KEY_ARNOLD)
        bits_layers.append((perm.flatten() > 127).astype(np.uint8))  # 1 024 bit

    watermarked = host.astype(np.float64).copy()
    flag_list = []                              # 0 = U, 1 = D

    for ch in range(3):
        channel = watermarked[..., ch]
        indices = get_block_indices(channel.shape, KEY_BLOCK + ch*97)
        for idx, (by, bx) in enumerate(indices):
            bit = bits_layers[ch][idx % (WM_SIZE*WM_SIZE)]         
            y0, x0 = by*BLOCK_SIZE, bx*BLOCK_SIZE
            block = channel[y0:y0+BLOCK_SIZE, x0:x0+BLOCK_SIZE]
            u, d = schur_decomp(block)

            # cách 1: U
            u1 = embed_U(u.copy(), d, int(bit))
            h1 = np.real_if_close(u1 @ d @ np.linalg.inv(u1))

            # cách 2: D
            d2 = embed_D(d.copy(), int(bit))
            h2 = np.real_if_close(u @ d2 @ np.linalg.inv(u))

            # chọn khối biến dạng nhỏ hơn
            err1 = np.sum((block - h1) ** 2)
            err2 = np.sum((block - h2) ** 2)
            if err1 < err2:
                channel[y0:y0+BLOCK_SIZE, x0:x0+BLOCK_SIZE] = np.clip(h1, 0, 255)
                flag_list.append(0)
            else:
                channel[y0:y0+BLOCK_SIZE, x0:x0+BLOCK_SIZE] = np.clip(h2, 0, 255)
                flag_list.append(1)

        watermarked[..., ch] = channel

    with open(os.path.join(FLAG_FOLDER, f"{Path(fname).stem}_flag.json"), "w") as f:
        json.dump(flag_list, f)

    return watermarked.astype(np.uint8)


def extract(wm_img: np.ndarray, fname: str) -> np.ndarray:
    with open(os.path.join(FLAG_FOLDER, f"{Path(fname).stem}_flag.json")) as f:
        flag_list = json.load(f)

    bits_layers = []
    ptr = 0
    for ch in range(3):
        channel = wm_img[..., ch].astype(np.float64)
        indices = get_block_indices(channel.shape, KEY_BLOCK + ch*97)
        bits = np.zeros(WM_SIZE * WM_SIZE, dtype=np.uint8)

        for idx, (by, bx) in enumerate(indices):
            y0, x0 = by * BLOCK_SIZE, bx * BLOCK_SIZE
            block = channel[y0:y0 + BLOCK_SIZE, x0:x0 + BLOCK_SIZE]
            u, d = schur_decomp(block)
            bit = extract_U(u, d) if flag_list[ptr] == 0 else extract_D(d)
            bits[idx % (WM_SIZE * WM_SIZE)] = bit
            ptr += 1

        bits_layers.append(bits)

    wm_rec = np.zeros((WM_SIZE, WM_SIZE, 3), dtype=np.uint8)
    for ch in range(3):
        arr = bits_layers[ch].reshape(WM_SIZE, WM_SIZE) * 255
        wm_rec[..., ch] = arnold_transform(arr, ARNOLD_ITER, KEY_ARNOLD, inverse=True)

    return wm_rec

def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))

def ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    mu1, mu2 = img1.mean(), img2.mean()
    var1, var2 = img1.var(), img2.var()
    cov = ((img1 - mu1) * (img2 - mu2)).mean()
    return ((2*mu1*mu2 + C1) * (2*cov + C2)) / ((mu1**2 + mu2**2 + C1) * (var1 + var2 + C2))

def nc(w1: np.ndarray, w2: np.ndarray, eps: float = 1e-8) -> float:
    w1, w2 = w1.astype(np.float64), w2.astype(np.float64)
    denom = np.linalg.norm(w1) * np.linalg.norm(w2)
    return 0.0 if denom < eps else float((w1 * w2).sum() / denom)


def calculate_metrics(gray_host, gray_wm, gray_wm_orig, gray_extracted):
    psnr_v = psnr(gray_host, gray_wm)
    ssim_v = ssim(gray_host, gray_wm)
    nc_v   = nc(gray_wm_orig, gray_extracted)
    return psnr_v, ssim_v, nc_v

def main():
    wm_orig = cv2.imread(WATERMARK_PATH)
    if wm_orig is None:
        raise FileNotFoundError(WATERMARK_PATH)

    # Biến để tính trung bình
    total_psnr = 0
    total_ssim = 0
    total_nc = 0
    total_embed_time = 0
    total_extract_time = 0
    successful_images = 0

    for fname in sorted(os.listdir(INPUT_FOLDER)):
        if not fname.lower().endswith(".bmp"):
            continue
        host = cv2.imread(os.path.join(INPUT_FOLDER, fname))
        if host is None:
            print(f"[WARN] Skip {fname}")
            continue

        print(f"\n--- Processing: {fname} ---")

        # Đo thời gian embedding
        embed_start = time.time()
        wm_img = embed(host, wm_orig, fname)
        embed_time = time.time() - embed_start
        
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"embed_{fname}"), wm_img)

        # Đo thời gian extraction
        extract_start = time.time()
        extracted = extract(wm_img, fname)
        extract_time = time.time() - extract_start
        
        cv2.imwrite(os.path.join(EXTRACTED_FOLDER, f"extracted_{fname}"), extracted)

        psnr_v, ssim_v, nc_v = calculate_metrics(
            cv2.cvtColor(host, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_img, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_orig, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
        )
        
        print(f"{fname}: PSNR={psnr_v:.2f} dB, SSIM={ssim_v:.4f}, NC={nc_v:.4f}")
        print(f"Embed time: {embed_time:.4f}s, Extract time: {extract_time:.4f}s")
        
        # Cộng dồn để tính trung bình
        total_psnr += psnr_v
        total_ssim += ssim_v
        total_nc += nc_v
        total_embed_time += embed_time
        total_extract_time += extract_time
        successful_images += 1

    # In kết quả trung bình
    if successful_images > 0:
        print("\n" + "="*60)
        print("=== KẾT QUẢ TRUNG BÌNH SU_SCHUR_2019 ===")
        print(f"Tổng số ảnh đã xử lý thành công: {successful_images}")
        print(f"PSNR trung bình: {total_psnr/successful_images:.2f} dB")
        print(f"SSIM trung bình: {total_ssim/successful_images:.4f}")
        print(f"NC trung bình: {total_nc/successful_images:.4f}")
        print(f"Thời gian nhúng trung bình: {total_embed_time/successful_images:.4f}s")
        print(f"Thời gian trích xuất trung bình: {total_extract_time/successful_images:.4f}s")
        print("="*60)
    else:
        print("\n❌ Không có ảnh nào được xử lý thành công!")

if __name__ == "__main__":
    main()
