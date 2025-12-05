import cv2
import numpy as np
import os
import math
import time
from skimage.metrics import structural_similarity as ssim
from scipy import linalg

BLOCKSIZE = 3
T1 = 35
T2 = 0.94 * T1
T3 = 0.78 * T1
WATERMARK_SIZE = 32
Kb = (42, 999)
Kc = (123, 888)

EMBED_OFFSET = {
    '000': 0.125, '001': 0.250, '010': 0.375, '011': 0.500,
    '100': 0.625, '101': 0.750, '110': 0.875, '111': 0.99
}

EXTRACT_BOUNDARIES = [0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.1]
EXTRACT_LABELS = ['000','001','010','011','100','101','110','111']


def arnold_transform(matrix, iterations=10):
    height, width = matrix.shape
    new_matrix = np.zeros((height, width), dtype=matrix.dtype)

    for _ in range(iterations):
        for x in range(height):
            for y in range(width):
                s = (x + y) % height
                t = (x + 2*y) % width
                new_matrix[s, t] = matrix[x, y]
        matrix = new_matrix.copy()
    return new_matrix

def inverse_arnold_transform(matrix, iterations=10):
    height, width = matrix.shape
    new_matrix = np.zeros((height, width), dtype=matrix.dtype)

    for _ in range(iterations):
        for s in range(height):
            for t in range(width):
                x = (2*s - t) % height
                y = (t - s) % width
                new_matrix[x, y] = matrix[s, t]
        matrix = new_matrix.copy()
    return new_matrix


def prepare_color_watermark(wm_bgr):
    b_ch, g_ch, r_ch = cv2.split(wm_bgr)
    b_scr = arnold_transform(b_ch)
    g_scr = arnold_transform(g_ch)
    r_scr = arnold_transform(r_ch)

    def pixel_to_3parts(val):
        bin_str = f"{val:08b}"
        return (bin_str[:2], bin_str[2:5], bin_str[5:8])

    def channel_to_bitstrings(ch):
        h,w = ch.shape
        cbit1, cbit2, cbit3 = [], [], []
        for i in range(h):
            for j in range(w):
                p1, p2, p3 = pixel_to_3parts(ch[i,j])
                cbit1.append(p1)
                cbit2.append(p2)
                cbit3.append(p3)
        wbit1 = "".join(cbit1) * 3
        return (wbit1, "".join(cbit2), "".join(cbit3))

    return {
        'B': channel_to_bitstrings(b_scr),
        'G': channel_to_bitstrings(g_scr),
        'R': channel_to_bitstrings(r_scr),
    }


def pseudo_random_blocks(height, width, key):
    np.random.seed(sum(key))
    by = height // BLOCKSIZE
    bx = width // BLOCKSIZE
    indices = [(y, x) for y in range(by) for x in range(bx)]
    np.random.shuffle(indices)
    return indices


def embed_channel(host_channel, wbit_string, Tq, key_select):
    out_ch = host_channel.copy().astype(np.float64)
    block_indices = pseudo_random_blocks(out_ch.shape[0], out_ch.shape[1], key_select)
    bit_idx = 0
    while bit_idx + 3 <= len(wbit_string):
        triple = wbit_string[bit_idx:bit_idx+3]
        
        if not block_indices:
            break
        (by, bx) = block_indices.pop(0)
        y0 = by * BLOCKSIZE
        x0 = bx * BLOCKSIZE
        block = out_ch[y0:y0+BLOCKSIZE, x0:x0+BLOCKSIZE]
        try:
            D, U = linalg.schur(block)
            lam = np.diag(D)
            lam_sum = np.sum(lam)
            if lam_sum != 0 and triple in EMBED_OFFSET:
                offset = EMBED_OFFSET[triple]
                modv = lam_sum % Tq
                new_sum = lam_sum - modv + offset * Tq
                delta = new_sum - lam_sum
                lam_new = lam + delta * (lam / lam_sum)
                for i in range(len(lam_new)):
                    D[i, i] = lam_new[i]
                bnew = U @ D @ U.T
                bnew = np.clip(bnew, 0, 255)
                out_ch[y0:y0+BLOCKSIZE, x0:x0+BLOCKSIZE] = bnew
        except:
            pass
        bit_idx += 3
    return out_ch.astype(np.uint8)


def embed(host_filename, wm_filename, outfilename):
    host_img = cv2.imread(host_filename)
    if host_img is None:
        print(f"Cannot read host {host_filename}")
        return None

    h, w, _ = host_img.shape
    H = (h // BLOCKSIZE) * BLOCKSIZE
    W = (w // BLOCKSIZE) * BLOCKSIZE
    host_img = cv2.resize(host_img, (W, H))
    Bc, Gc, Rc = cv2.split(host_img)

    wm = cv2.imread(wm_filename)
    if wm is None:
        print(f"Cannot read watermark {wm_filename}")
        return None
    wm = cv2.resize(wm, (WATERMARK_SIZE, WATERMARK_SIZE))
    bit_dict = prepare_color_watermark(wm)

    B_bits = "".join(bit_dict['B'])
    G_bits = "".join(bit_dict['G'])
    R_bits = "".join(bit_dict['R'])

    Bc_new = embed_channel(Bc, B_bits, T1, Kb)
    Gc_new = embed_channel(Gc, G_bits, T2, Kb)
    Rc_new = embed_channel(Rc, R_bits, T3, Kc)

    out_img = cv2.merge([Bc_new, Gc_new, Rc_new])
    cv2.imwrite(outfilename, out_img)
    return out_img


def extract_channel(watermarked_ch, Tq, key_select, bit_len):
    out_bits = []
    block_indices = pseudo_random_blocks(watermarked_ch.shape[0], watermarked_ch.shape[1], key_select)
    idx = 0
    while idx < bit_len:
        if not block_indices:
            break
        (by, bx) = block_indices.pop(0)
        y0 = by * BLOCKSIZE
        x0 = bx * BLOCKSIZE
        block = watermarked_ch[y0:y0+BLOCKSIZE, x0:x0+BLOCKSIZE].astype(np.float64)
        try:
            D, U = linalg.schur(block)
            lam = np.diag(D)
            lam_sum = np.sum(lam)
            ratio = (lam_sum % Tq) / Tq
            for boundary, label in zip(EXTRACT_BOUNDARIES, EXTRACT_LABELS):
                if ratio < boundary:
                    out_bits.append(label)
                    break
        except:
            pass
        idx += 3
    return "".join(out_bits)[:(bit_len//3)*3]


def extract(wm_filename, outfilename):
    wimg = cv2.imread(wm_filename)
    if wimg is None:
        print(f"Cannot read watermarked {wm_filename}")
        return None

    Bc, Gc, Rc = cv2.split(wimg)
    n2 = WATERMARK_SIZE * WATERMARK_SIZE
    channel_bit_len = 12 * n2

    B_bits = extract_channel(Bc, T1, Kb, channel_bit_len)
    G_bits = extract_channel(Gc, T2, Kb, channel_bit_len)
    R_bits = extract_channel(Rc, T3, Kc, channel_bit_len)

    def split_wbit(bs):
        return bs[:6*n2], bs[6*n2:9*n2], bs[9*n2:12*n2]

    def recon_channel(w1, w2, w3):
        part_len = len(w1) // 3
        w1_p = w1[:part_len]
        p1 = [w1_p[i:i+2] for i in range(0, len(w1_p), 2)]
        p2 = [w2[i:i+3] for i in range(0, len(w2), 3)]
        p3 = [w3[i:i+3] for i in range(0, len(w3), 3)]
        out = np.zeros((WATERMARK_SIZE, WATERMARK_SIZE), dtype=np.uint8)
        for i in range(min(len(p1), len(p2), len(p3), WATERMARK_SIZE * WATERMARK_SIZE)):
            x, y = i // WATERMARK_SIZE, i % WATERMARK_SIZE
            val = int(p1[i] + p2[i] + p3[i], 2)
            out[x, y] = val
        return out

    b_ch = recon_channel(*split_wbit(B_bits))
    g_ch = recon_channel(*split_wbit(G_bits))
    r_ch = recon_channel(*split_wbit(R_bits))

    b_rec = inverse_arnold_transform(b_ch)
    g_rec = inverse_arnold_transform(g_ch)
    r_rec = inverse_arnold_transform(r_ch)

    rec_wm = cv2.merge([b_rec, g_rec, r_rec])
    cv2.imwrite(outfilename, rec_wm)
    return rec_wm


def calculate_metrics(original_bgr, watermarked_bgr, extracted_wm_bgr, original_wm_bgr):
    h, w, _ = original_bgr.shape
    watermarked_bgr = cv2.resize(watermarked_bgr, (w, h))
    mse = np.mean((original_bgr - watermarked_bgr) ** 2)
    psnr_val = 100 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))
    ssim_val = ssim(original_bgr[:, :, 0], watermarked_bgr[:, :, 0], data_range=255)

    extracted_wm_bgr = cv2.resize(extracted_wm_bgr, (WATERMARK_SIZE, WATERMARK_SIZE))
    original_wm_bgr = cv2.resize(original_wm_bgr, (WATERMARK_SIZE, WATERMARK_SIZE))
    w1 = original_wm_bgr.astype(np.float64).flatten()
    w2 = extracted_wm_bgr.astype(np.float64).flatten()
    nc_val = np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2)) if np.linalg.norm(w1) != 0 else 0
    return psnr_val, ssim_val, nc_val


def process_images():
    input_folder = "Image512"
    watermark_path = os.path.join(input_folder, "w_binary.png")

    original_wm = cv2.imread(watermark_path)
    if original_wm is None:
        print(f"Error reading {watermark_path}")
        return

    os.makedirs("output_schur_2019", exist_ok=True)
    os.makedirs("watermark_output_schur_2019", exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.bmp') and not filename.startswith(('watermarked', 'extracted')):
            image_path = os.path.join(input_folder, filename)
            host_image = cv2.imread(image_path)
            if host_image is None:
                print(f"Error reading {filename}")
                continue

            print(f"\nProcessing {filename}...")

            # Đo thời gian embedding
            embed_start = time.time()
            wm_img = embed(image_path, watermark_path,
                           os.path.join("output_schur_2019", f"watermarked_{filename}"))
            embed_time = time.time() - embed_start
            
            if wm_img is None:
                continue

            # Đo thời gian extraction
            extract_start = time.time()
            extracted_wm = extract(
                os.path.join("output_schur_2019", f"watermarked_{filename}"),
                os.path.join("watermark_output_schur_2019", f"extracted_{os.path.splitext(filename)[0]}.png")
            )
            extract_time = time.time() - extract_start
            
            if extracted_wm is None:
                continue

            psnr_val, ssim_val, nc_val = calculate_metrics(host_image, wm_img, extracted_wm, original_wm)
            print(f"Results for {filename}:")
            print(f"  PSNR: {psnr_val:.2f}")
            print(f"  SSIM: {ssim_val:.4f}")
            print(f"  NC:   {nc_val:.4f}")
            print(f"  EmbedTime: {embed_time:.4f}s")
            print(f"  ExtractTime: {extract_time:.4f}s")


if __name__ == "__main__":
    process_images()
