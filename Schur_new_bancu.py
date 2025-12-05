# -*- coding: utf-8 -*-Chạy có tấn công attack_Hess_new/ave/attack_Schur_new
import cv2
import numpy as np
from scipy import linalg
from skimage.metrics import structural_similarity as ssim
import os
import hashlib
# import bchlib  # <--- Loại bỏ import bchlib
import math
import time
import traceback

# --- Các hằng số ---
BLOCKSIZE = 4
WM_SIZE = 32 # Kích thước ảnh watermark (ví dụ: 32x32)
T = 0.035 # Cường độ nhúng cho phương pháp U
q = 15  # Tham số lượng tử hóa cho phương pháp D
ARNOLD_ITER = 10 # Số lần lặp Arnold Transform
# beta = 0.4 # Hệ số phân bổ cường độ trong phương pháp U


REDUNDANCY = 5 # Giữ lại Redundancy

PRIVATE_KEY = "KB123"

# --- Hàm Arnold Transform và Invert (Giữ nguyên) ---
def arnold_transform(image, iterations):
    """Applies the Arnold Cat Map scrambling to a square image."""
    n = image.shape[0]
    if n == 0 or image.ndim != 2 or image.shape[0] != image.shape[1]:
        print(f"Warning: Arnold Transform requires a non-empty square 2D array. Got shape {image.shape}, ndim {image.ndim}. Returning original.")
        return image # Return original if not square or empty
    result = image.copy()
    for _ in range(iterations):
        new = np.zeros_like(result)
        for x in range(n):
            for y in range(n):
                new[(x + y) % n, (x + 2 * y) % n] = result[x, y]
        result = new
    return result

def invert_arnold_transform(image, iterations):
    """Applies the inverse Arnold Cat Map to descramble a square image."""
    n = image.shape[0]
    if n == 0 or image.ndim != 2 or image.shape[0] != image.shape[1]:
        print(f"Warning: Inverse Arnold Transform requires a non-empty square 2D array. Got shape {image.shape}, ndim {image.ndim}. Returning original.")
        return image # Return original if not square or empty
    result = image.copy()
    for _ in range(iterations):
        new = np.zeros_like(result)
        for x in range(n):
            for y in range(n):
                # Inverse transformation matrix: [[2, -1], [-1, 1]]
                new[(2 * x - y) % n, (-x + y) % n] = result[x, y]
        result = new
    return result

# --- Hàm tạo chỉ số khối giả ngẫu nhiên (Giữ nguyên) ---
def generate_block_indices(img_shape, block_size, total_bits_needed, key):
    h, w = img_shape[:2]
    blocks_per_row = w // block_size
    blocks_per_col = h // block_size
    total_blocks = blocks_per_row * blocks_per_col
    if total_bits_needed <= 0:
        print("Warning: total_bits_needed is zero or negative.")
        return []
    if total_blocks < total_bits_needed:
         raise ValueError(f"Not enough blocks ({total_blocks}) in the image to embed {total_bits_needed} bits.")

    indices = []
    used = set()
    i = 0
    md5_key = key.encode('utf-8') # Ensure encoding for hashlib
    max_attempts = total_blocks * 10 # Increased attempts to find unique blocks

    while len(indices) < total_bits_needed and i < max_attempts:
        data_to_hash = md5_key + str(i).encode('utf-8')
        md5_val = hashlib.md5(data_to_hash).hexdigest()
        idx = int(md5_val, 16) % total_blocks
        if idx not in used:
            used.add(idx)
            # Calculate row and col based on block index
            row = (idx // blocks_per_row) * block_size
            col = (idx % blocks_per_row) * block_size
            # Ensure the block fits within image dimensions
            if row + block_size <= h and col + block_size <= w:
                indices.append((row, col))
        i += 1

    if len(indices) < total_bits_needed:
        raise ValueError(f"Could only generate {len(indices)} unique block indices, but needed {total_bits_needed}. Try a larger image or smaller watermark/redundancy.")

    return indices


def embed(host_path, watermark_path, output_path, flag_path, arnold_iter=10):
    # global bch, data_bits_k, calculated_n # Loại bỏ biến toàn cục BCH

    host_img_orig = cv2.imread(host_path)
    if host_img_orig is None: raise ValueError(f"Cannot read host image: {host_path}")
    # Chỉ xử lý kênh Blue (0)
    host_img = host_img_orig[:,:,0].astype(np.float64) # Lấy kênh Blue và chuyển sang float

    wm_gray = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if wm_gray is None: raise ValueError(f"Cannot read watermark: {watermark_path}")
    if wm_gray.shape != (WM_SIZE, WM_SIZE):
        wm_gray = cv2.resize(wm_gray, (WM_SIZE, WM_SIZE), interpolation=cv2.INTER_NEAREST)

    # 1. Arnold Transform
    wm_scrambled = arnold_transform(wm_gray, arnold_iter)
    if wm_scrambled is None or wm_scrambled.size == 0:
        raise ValueError("Arnold transform failed or returned empty.")

    # 2. Flatten và lấy bits gốc
    wm_bits_orig = (wm_scrambled.flatten() > 127).astype(np.uint8)
    original_bit_len = len(wm_bits_orig)
    if original_bit_len == 0: raise ValueError("Watermark has zero bits after processing.")

    # 3. Loại bỏ phần xử lý BCH (padding đến k, encode)
    #    bits_to_embed là wm_bits_orig
    bits_to_embed = wm_bits_orig
    actual_n_bits = len(bits_to_embed) # Số bit watermark gốc

    # 4. Áp dụng Redundancy
    wm_redundant = np.repeat(bits_to_embed, REDUNDANCY)
    total_bits_to_embed = actual_n_bits * REDUNDANCY

    # 5. Tạo chỉ số khối
    try:
        blocks = generate_block_indices(host_img.shape, BLOCKSIZE, total_bits_to_embed, PRIVATE_KEY)
    except ValueError as e:
         h, w = host_img.shape[:2]; total_available = (h//BLOCKSIZE) * (w//BLOCKSIZE)
         raise ValueError(f"Error generating block indices: {e}. Needed: {total_bits_to_embed}, Available: {total_available}") from e
    except Exception as e:
        h, w = host_img.shape[:2]; total_available = (h//BLOCKSIZE) * (w//BLOCKSIZE)
        raise RuntimeError(f"Failed to generate sufficient block indices ({total_bits_to_embed} needed, {total_available} available). Error: {e}") from e

    # --- Phần còn lại của nhúng (Schur decomposition, chọn phương pháp, lưu cờ) ---
    flag_list = []
    embedding_count = 0
    skip_count = 0
    watermarked_channel = host_img.copy() # Làm việc trên bản sao của kênh Blue
    start = time.time()
    for idx in range(total_bits_to_embed):
        if idx >= len(blocks):
            print(f"Warning: Index {idx} out of bounds for generated blocks ({len(blocks)}). Stopping.")
            break
        i, j = blocks[idx]
        bit_to_embed = wm_redundant[idx]

        # Chỉ xử lý kênh Blue (đã được chọn trước đó)
        original_block = watermarked_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE].copy()
        # print("Matrix A:", original_block)
        modified_block = None
        flag_for_block = -1 # -1: chưa xác định, 0: dùng pp U, 1: dùng pp D

        try:
            # Schur decomposition
            D_schur, U_schur = linalg.schur(original_block, output='real')[:2]
            # print("matrix D:", D_schur)
            # print("matrix U:", U_schur)

            # --- Phương pháp U (Schur New) ---
            U1 = U_schur.copy(); D1 = D_schur.copy()
            u21, u31 = U1[1, 0], U1[2, 0]
            
            # Tính a, b và d theo công thức mới
            a = abs(u21)
            b = abs(u31)
            d = a - b


            # Công thức nhúng mới theo hình ảnh

            # if bit_to_embed == 1:
            #     if a - b >= T:
            #         U1[1, 0] = u21
            #         U1[2, 0] = u31
            #     else:  # a - b < T
            #         delta = T - d
            #         U1[1, 0] = u21 + delta
            #         U1[2, 0] = u31
            # else:  # bit_to_embed == 0
            #     if b - a >= T:
            #         U1[1, 0] = u21
            #         U1[2, 0] = u31
            #     else:  # b - a < T (tương đương -(a - b) < T)
            #         delta = T + d
            #         U1[1, 0] = u21
            #         U1[2, 0] = u31 + delta
            #
            # block1 = U1 @ D1 @ U1.T

            # Sửa lại theo công thức này
            if bit_to_embed == 1:
                if a - b >= T:
                    U1[1, 0] = u21
                    U1[2, 0] = u31
                else:  # a - b < T
                    delta = T - d
                    U1[1, 0] = sign(u21)*(a + delta)
                    U1[2, 0] = u31
            else:  # bit_to_embed == 0
                if b - a >= T:
                    U1[1, 0] = u21
                    U1[2, 0] = u31
                else:  # b - a < T (tương đương -(a - b) < T)
                    delta = T + d
                    U1[1, 0] = u21
                    U1[2, 0] = sign(u31)*(b + delta)

            block1 = U1 @ D1 @ U1.T


            # --- Phương pháp D ---
            U2 = U_schur.copy(); D2 = D_schur.copy()
            d00 = D2[0, 0]
            z = d00 % q

            if bit_to_embed == 0:
                if z < (3 * q) / 4:
                    D2[0, 0] = d00 + (q / 4) - z  # Dịch đến q/4
                else:
                    D2[0, 0] = d00 + ((5 * q) / 4) - z # Dịch đến 5q/4 (tương đương q/4)
            else: # bit_to_embed == 1
                if z < (q / 4):
                     # Dịch đến -q/4 (tương đương 3q/4) - cần điều chỉnh logic này
                     # Dịch đến 3q/4:
                     D2[0, 0] = d00 + (3*q / 4) - z
                else:
                    D2[0, 0] = d00 + ((3 * q) / 4) - z # Dịch đến 3q/4

            block2 = U2 @ D2 @ U2.T

            # --- Chọn phương pháp dựa trên lỗi MSE thấp nhất ---
            err1 = np.mean((original_block - block1)**2)
            err2 = np.mean((original_block - block2)**2)

            if err1 <= err2:
                modified_block = np.clip(block1, 0, 255)
                flag_for_block = 0 # Dùng phương pháp U
            else:
                modified_block = np.clip(block2, 0, 255)
                flag_for_block = 1 # Dùng phương pháp D

        except np.linalg.LinAlgError:
            # print(f"Schur decomposition failed for block at ({i},{j}). Skipping.")
            skip_count += 1
            pass # Bỏ qua khối này nếu Schur thất bại
        except Exception as e:
            # print(f"Error processing block at ({i},{j}): {e}")
            skip_count += 1
            pass # Bỏ qua khối này nếu có lỗi khác

        # Nếu nhúng thành công vào khối này
        if flag_for_block != -1 and modified_block is not None:
            flag_list.append(flag_for_block)
            embedding_count += 1
            watermarked_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE] = np.round(modified_block)
        # Ngược lại, nếu skip hoặc lỗi, không thêm flag và không thay đổi khối

    # Kiểm tra số lượng bit thực sự nhúng được
    if embedding_count < total_bits_to_embed:
         print(f"Warning: Only {embedding_count} bits were successfully embedded out of {total_bits_to_embed} required (due to {skip_count} skips/errors). Extraction might fail or be inaccurate.")
    if embedding_count == 0:
         raise RuntimeError("No bits were embedded successfully! Check parameters or input image.")
    end = time.time()
    # --- Lưu ảnh và cờ ---
    # Gán kênh Blue đã chỉnh sửa trở lại ảnh gốc (vẫn giữ các kênh Green, Red gốc)
    watermarked_img_final = host_img_orig.copy() # Tạo bản sao từ ảnh gốc ban đầu
    watermarked_img_final[:,:,0] = np.round(watermarked_channel).astype(np.uint8) # Gán kênh Blue đã xử lý

    # Lưu ảnh watermarked cuối cùng (3 kênh màu)
    cv2.imwrite(output_path, watermarked_img_final)
    # print(f"Watermarked image saved to {output_path}")

    # Lưu danh sách cờ
    # print(f"Flags saved to {flag_path} (Count: {len(flag_list)})")
    np.savetxt(flag_path, np.array(flag_list, dtype=np.uint8), fmt='%d') # Save flags

    return watermarked_img_final # Trả về ảnh 3 kênh

# --- Hàm Trích xuất (Đã sửa đổi để bỏ BCH) ---
def extract(watermarked_path, flag_path, output_path, original_wm_shape=(WM_SIZE, WM_SIZE), arnold_iter=10):
    # global bch, data_bits_k, calculated_n, approx_ecc_bytes # Loại bỏ biến toàn cục BCH

    wm_img = cv2.imread(watermarked_path)
    if wm_img is None: raise ValueError(f"Cannot read watermarked image: {watermarked_path}")
    # Chỉ xử lý kênh Blue (0)
    wm_img_float = wm_img[:,:,0].astype(np.float64) # Lấy kênh Blue và chuyển sang float

    # 1. Đọc cờ
    try:
        flags = np.loadtxt(flag_path, dtype=np.uint8)
        # Xử lý trường hợp file chỉ có 1 số hoặc rỗng
        if flags.ndim == 0:
             flags = [int(flags.item())] if flags.size > 0 else []
        elif flags.size == 0: # Trường hợp file tồn tại nhưng rỗng
             flags = []
        else:
            flags = flags.tolist() # Chuyển thành list Python chuẩn
    except IOError:
        # print(f"Flag file not found or empty: {flag_path}. Cannot extract watermark.")
        flags = [] # Nếu không có file cờ, không thể trích xuất
    except Exception as e:
        # print(f"Error loading flags from {flag_path}: {e}")
        return None # Không thể trích xuất nếu lỗi đọc cờ

    num_embedded_flags = len(flags)
    # print(f"Loaded {num_embedded_flags} flags.")
    if num_embedded_flags == 0:
        # print("No flags found, creating empty watermark.")
        descrambled = np.zeros(original_wm_shape, dtype=np.uint8)
        cv2.imwrite(output_path, descrambled)
        return descrambled

    # Số bit gốc của watermark (trước khi lặp lại)
    original_wm_bit_count = original_wm_shape[0] * original_wm_shape[1]
    # Tổng số bit đã được nhúng (dựa vào số cờ)
    total_bits_read_from_flags = num_embedded_flags

    # Kiểm tra xem số cờ có phải là bội số của REDUNDANCY không
    if total_bits_read_from_flags % REDUNDANCY != 0:
        print(f"Warning: Number of flags ({total_bits_read_from_flags}) is not a multiple of REDUNDANCY ({REDUNDANCY}). Adjusting extraction length.")
        # Điều chỉnh số bit sẽ trích xuất để là bội số gần nhất nhỏ hơn
        total_bits_to_extract = (total_bits_read_from_flags // REDUNDANCY) * REDUNDANCY
        if total_bits_to_extract == 0:
             print("Error: Not enough flags to form even one redundant group. Cannot extract.")
             return None
        flags = flags[:total_bits_to_extract] # Cắt bớt cờ thừa
    else:
        total_bits_to_extract = total_bits_read_from_flags

    # Số bit watermark gốc dự kiến trích xuất được sau khi bỏ phiếu
    expected_original_bits = total_bits_to_extract // REDUNDANCY

    # print(f"Expecting to extract {expected_original_bits} original watermark bits based on {total_bits_to_extract} flags and redundancy {REDUNDANCY}.")

    # 2. Tạo lại chỉ số khối
    # print(f"Generating block indices to read {total_bits_to_extract} blocks...")
    try:
        blocks = generate_block_indices(wm_img_float.shape, BLOCKSIZE, total_bits_to_extract, PRIVATE_KEY)
    except ValueError as e:
         print(f"Error generating block indices during extraction: {e}")
         return None
    except Exception as e:
        print(f"Error generating block indices during extraction: {e}")
        return None

    # Kiểm tra lại số lượng blocks và flags
    if len(blocks) != total_bits_to_extract:
        print(f"Error: Generated {len(blocks)} blocks, but expected {total_bits_to_extract} based on flags. Mismatch.")
        # Có thể thử lấy min(len(blocks), total_bits_to_extract) nhưng có thể gây lỗi giải mã sau này
        # Tốt nhất là báo lỗi
        return None

    # 3. Trích xuất bit từ các khối
    # print(f"Starting extraction from {total_bits_to_extract} blocks...")
    bit_votes = [] # Lưu các bit trích xuất cho một nhóm redundancy
    extracted_wm_bits_after_voting = [] # Lưu các bit watermark gốc sau khi bỏ phiếu
    extract_count = 0
    schur_fail_count = 0

    for idx in range(total_bits_to_extract):
        # Không cần kiểm tra idx >= len(blocks) hoặc idx >= len(flags) vì đã kiểm tra ở trên
        i, j = blocks[idx]
        flag = flags[idx]

        # Chỉ xử lý kênh Blue
        block = wm_img_float[i:i+BLOCKSIZE, j:j+BLOCKSIZE]
        extracted_bit = -1 # Giá trị mặc định: không xác định được

        try:
            D_schur, U_schur = linalg.schur(block, output='real')[:2]

            if flag == 0: # Dùng phương pháp U để nhúng (Schur New)
                a = abs(U_schur[1,0]) # abs(U2,1)
                b = abs(U_schur[2,0]) # abs(U3,1)
                
                # Logic trích xuất tương ứng với công thức nhúng mới
                # Nếu a - b >= T thì bit = 1, nếu b - a >= T thì bit = 0
                if a - b >= T/2:
                    extracted_bit = 1
                elif b - a >= T/2:
                    extracted_bit = 0
                # else: extracted_bit vẫn là -1 (không xác định)

            else: # flag == 1, dùng phương pháp D để nhúng
                d00 = D_schur[0, 0]
                z = d00 % q
                # Khoảng cách đến các tâm lượng tử hóa q/4 và 3q/4
                d0 = abs(z - (q / 4)) # Khoảng cách đến tâm bit 0
                d1 = abs(z - (3 * q / 4)) # Khoảng cách đến tâm bit 1
                 # Xử lý wrap-around cho d0 (khi z gần 0)
                d0 = min(d0, abs(z - (q / 4) + q)) # Khoảng cách vòng
                 # Xử lý wrap-around cho d1 (khi z gần q)
                # d1 = min(d1, abs(z - (3*q/4) - q)) # Không cần thiết nếu d0 đã xử lý wrap-around

                # Ngưỡng để quyết định bit (có thể cần điều chỉnh)
                # Nếu khoảng cách gần bằng nhau -> không chắc chắn
                if abs(d0 - d1) >= q * 0.1: # Ngưỡng nhận dạng, ví dụ 10% của q
                     extracted_bit = 1 if d1 < d0 else 0 # Gần tâm nào hơn
                # else: extracted_bit vẫn là -1 (không xác định)

        except np.linalg.LinAlgError:
            schur_fail_count += 1
            pass # extracted_bit vẫn là -1
        except Exception:
            schur_fail_count += 1
            pass # extracted_bit vẫn là -1

        # Quyết định bit cuối cùng cho khối này (nếu không xác định được, coi là 0 hoặc 1?)
        # Hiện tại đang coi là 0 nếu không xác định được
        final_block_bit = extracted_bit if extracted_bit != -1 else 0

        bit_votes.append(final_block_bit)
        extract_count += 1

        # 4. Bỏ phiếu đa số khi đủ REDUNDANCY bits
        if len(bit_votes) == REDUNDANCY:
            majority_bit = 1 if sum(bit_votes) > REDUNDANCY / 2 else 0
            extracted_wm_bits_after_voting.append(majority_bit)
            bit_votes = [] # Reset cho nhóm tiếp theo

        # if (idx + 1) % 2000 == 0: print(f"   Processed {idx + 1}/{total_bits_to_extract} blocks...")

    # print(f"Extraction loop finished. Processed {extract_count} flags/blocks.")
    # print(f"   Schur failed {schur_fail_count} times.")
    # print(f"   Collected {len(extracted_wm_bits_after_voting)} original watermark bits after redundancy voting.")

    # 5. Loại bỏ phần giải mã BCH
    #   `extracted_wm_bits_after_voting` bây giờ chính là các bit watermark (đã xáo trộn)
    final_wm_bits = extracted_wm_bits_after_voting

    # 6. Kiểm tra số lượng bit và điều chỉnh nếu cần
    #    So sánh với số bit watermark gốc mong đợi
    if len(final_wm_bits) < original_wm_bit_count:
         print(f"Warning: Extracted {len(final_wm_bits)} bits < expected {original_wm_bit_count}. Padding with zeros.")
         final_wm_bits.extend([0] * (original_wm_bit_count - len(final_wm_bits)))
    elif len(final_wm_bits) > original_wm_bit_count:
         print(f"Warning: Extracted {len(final_wm_bits)} bits > expected {original_wm_bit_count}. Truncating.")
         final_wm_bits = final_wm_bits[:original_wm_bit_count]

    # 7. Định hình lại và nghịch đảo Arnold
    if not final_wm_bits: # Nếu không trích xuất được bit nào
        print("Error: No final watermark bits obtained after processing.")
        wm_pixels = np.zeros(original_wm_shape[0] * original_wm_shape[1], dtype=np.uint8)
    else:
        wm_pixels = (np.array(final_wm_bits) * 255).astype(np.uint8)

    # Đảm bảo kích thước đúng trước khi reshape
    expected_size = original_wm_shape[0] * original_wm_shape[1]
    if wm_pixels.size != expected_size:
         print(f"Error: Final pixel array size ({wm_pixels.size}) does not match expected ({expected_size}). Reshaping might fail.")
         # Có thể tạo ảnh đen hoặc cố gắng reshape nếu thực sự muốn
         wm_extracted_reshaped = np.zeros(original_wm_shape, dtype=np.uint8) # Tạo ảnh đen nếu lỗi size
    else:
         wm_extracted_reshaped = wm_pixels.reshape(original_wm_shape)

    # print("Applying Inverse Arnold Transform...")
    descrambled = invert_arnold_transform(wm_extracted_reshaped, arnold_iter)
    # print("Extraction process completed.")

    cv2.imwrite(output_path, descrambled)
    # print(f"Extracted watermark saved to {output_path}")
    return descrambled


# --- Hàm tính toán Metrics (Giữ nguyên) ---
def calculate_metrics(original, watermarked, extracted_watermark, original_watermark_binary):
    psnr_value, ssim_value, nc_value = float('nan'), float('nan'), float('nan')

    # PSNR and SSIM (between original host and watermarked host)
    try:
        if original is None or watermarked is None:
            # print("Metrics Warning: Original or Watermarked image is None.")
            pass
        elif original.shape != watermarked.shape:
            # print(f"Metrics Warning: Shape mismatch between original ({original.shape}) and watermarked ({watermarked.shape}).")
            pass
        else:
            # --- PSNR ---
            # Chỉ tính trên kênh Blue (kênh 0) vì chỉ kênh đó bị thay đổi
            ori_f = original[:,:,0].astype(np.float64)
            wm_f = watermarked[:,:,0].astype(np.float64)
            mse = np.mean((ori_f - wm_f) ** 2)
            if mse == 0:
                psnr_value = float('inf') # Hoàn hảo, không có thay đổi
            else:
                max_pixel = 255.0
                psnr_value = 20 * np.log10(max_pixel / np.sqrt(mse))

            # --- SSIM ---
            # Tính SSIM trên ảnh grayscale hoặc từng kênh rồi lấy trung bình
            # Ở đây, tính trên kênh Blue (kênh 0)
            ori_u8_ch = original[:,:,0].astype(np.uint8)
            wm_u8_ch = watermarked[:,:,0].astype(np.uint8)
            # Đảm bảo win_size hợp lệ (lẻ và nhỏ hơn kích thước ảnh)
            min_dim = min(ori_u8_ch.shape)
            win_size = min(7, min_dim) # Giới hạn win_size tối đa là 7 hoặc kích thước nhỏ nhất
            win_size -= (1 - win_size % 2) # Đảm bảo là số lẻ

            if win_size >= 3: # win_size phải >= 3
                 # Sử dụng channel_axis=None vì đang làm việc với ảnh 2D (1 kênh)
                 ssim_value = ssim(ori_u8_ch, wm_u8_ch, data_range=255,
                                  win_size=win_size, gaussian_weights=True)
            else:
                 # print("Metrics Warning: Cannot calculate SSIM, window size too small.")
                 pass

    except Exception as e:
        print(f"Metrics Error (PSNR/SSIM): {e}")
        traceback.print_exc() # In chi tiết lỗi

    # NC (between original watermark and extracted watermark)
    try:
        if original_watermark_binary is None or extracted_watermark is None:
            # print("Metrics Warning: Original binary WM or Extracted WM is None.")
            pass
        elif original_watermark_binary.shape != extracted_watermark.shape:
            # print(f"Metrics Warning: Shape mismatch between original WM ({original_watermark_binary.shape}) and extracted WM ({extracted_watermark.shape}).")
             # Thử resize extracted_watermark về kích thước gốc nếu cần thiết
             if extracted_watermark.size > 0:
                 extracted_watermark = cv2.resize(extracted_watermark,
                                                 (original_watermark_binary.shape[1], original_watermark_binary.shape[0]),
                                                 interpolation=cv2.INTER_NEAREST)
                 print(f"Metrics Info: Resized extracted WM to {extracted_watermark.shape} for NC calculation.")
             else: pass # Không thể resize nếu rỗng

        # Proceed only if shapes match after potential resize
        if original_watermark_binary is not None and \
           extracted_watermark is not None and \
           original_watermark_binary.shape == extracted_watermark.shape:

             # Chuyển cả hai về dạng binary 0/1 hoặc float 0.0/1.0 để tính toán NC
             ori_wm_flat = (original_watermark_binary.flatten() > 127).astype(np.float64)
             ext_wm_flat = (extracted_watermark.flatten() > 127).astype(np.float64)

             # Kiểm tra xem vector có toàn 0 không
             sum_ori_sq = np.sum(ori_wm_flat**2)
             sum_ext_sq = np.sum(ext_wm_flat**2)

             if sum_ori_sq == 0 or sum_ext_sq == 0:
                 # Nếu một trong hai watermark toàn màu đen (hoặc trắng nếu logic đảo ngược)
                 # NC không xác định hoặc bằng 0 nếu cả hai cùng đen/trắng
                 nc_value = 1.0 if sum_ori_sq == sum_ext_sq else 0.0
             else:
                 # Tính toán NC
                 numerator = np.sum(ori_wm_flat * ext_wm_flat)
                 denominator = np.sqrt(sum_ori_sq * sum_ext_sq)
                 nc_value = numerator / denominator if denominator != 0 else 0.0
        else:
            # print("Metrics Info: NC not calculated due to prior warnings or shape mismatch.")
            pass

    except Exception as e:
        print(f"Metrics Error (NC): {e}")
        traceback.print_exc() # In chi tiết lỗi

    return psnr_value, ssim_value, nc_value


# --- Hàm xử lý hàng loạt ảnh (Giữ nguyên cấu trúc, cập nhật tên phiên bản) ---
def process_images(arnold_iter=10):
    input_folder = "Image512"
    watermark_path = os.path.join(input_folder, "w_binary.png")

    # Đọc và chuẩn bị watermark gốc (đảm bảo đúng kích thước và nhị phân)
    original_watermark_raw = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if original_watermark_raw is None:
        print(f"CRITICAL Error: Cannot read original watermark file: {watermark_path}. Exiting.")
        return
    if original_watermark_raw.shape != (WM_SIZE, WM_SIZE):
        original_watermark_resized = cv2.resize(original_watermark_raw, (WM_SIZE, WM_SIZE), interpolation=cv2.INTER_NEAREST)
    else:
        original_watermark_resized = original_watermark_raw
    # Đảm bảo watermark gốc là ảnh nhị phân (0 và 255) để tính NC chính xác
    _, original_watermark_binary = cv2.threshold(original_watermark_resized, 127, 255, cv2.THRESH_BINARY)


    # Cập nhật tên phiên bản
    version_name = "Schur" # Ví dụ: v5, no_ecc
    output_folder_img = f"output_{version_name}_img"
    output_folder_wm = f"output_{version_name}_wm"
    output_folder_flag = f"output_{version_name}_flag"
    os.makedirs(output_folder_img, exist_ok=True)
    os.makedirs(output_folder_wm, exist_ok=True)
    os.makedirs(output_folder_flag, exist_ok=True)


    results = {}
    valid_extensions = ('.bmp') # Mở rộng định dạng ảnh
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(valid_extensions) and not f.startswith('w_')]


    for filename in image_files:
        image_path = os.path.join(input_folder, filename)
        original_img = cv2.imread(image_path) # Đọc ảnh gốc để tính metric
        if original_img is None:
            print(f"Skip {filename}: read error.")
            continue

        # Chỉ lấy kênh Blue của ảnh gốc để tính PSNR/SSIM nếu muốn so sánh đúng kênh đã sửa
        # original_img_blue_channel = original_img[:,:,0]

        print(f"\n--- Processing: {filename} ---")
        base_filename = os.path.splitext(filename)[0]
        watermarked_path = os.path.join(output_folder_img, f"watermarked_{base_filename}.png") # Luôn lưu png để tránh mất mát
        flag_path = os.path.join(output_folder_flag, f"flag_{base_filename}.txt")
        extracted_wm_path = os.path.join(output_folder_wm, f"extracted_{base_filename}.png")

        watermarked_img, extracted_watermark = None, None
        embed_time, extract_time = 0, 0

        # Embedding
        print(f"Embedding...")
        start_time = time.time()
        try:
            # Hàm embed giờ trả về ảnh 3 kênh đã watermarked
            watermarked_img = embed(image_path, watermark_path, watermarked_path, flag_path, arnold_iter)
        except Exception as e:
            print(f"Embedding failed for {filename}: {e}")
            traceback.print_exc() # In chi tiết lỗi
            # Nếu nhúng lỗi, không cần cố gắng trích xuất
            watermarked_img = None # Đảm bảo watermarked_img là None nếu lỗi
        embed_time = time.time() - start_time

      
        start_time = time.time()
        if watermarked_img is not None and os.path.exists(flag_path):
             print(f"Extracting...")
             try:
                 extracted_watermark = extract(watermarked_path, flag_path, extracted_wm_path, (WM_SIZE, WM_SIZE), arnold_iter)
             except Exception as e:
                 print(f"Extraction failed for {filename}: {e}")
                 traceback.print_exc() # In chi tiết lỗi
                 extracted_watermark = None # Đặt là None nếu trích xuất lỗi
        elif watermarked_img is None:
             print(f"Skipping extraction: Embedding failed for {filename}.")
        else: # watermarked_img is not None nhưng flag file không tồn tại
             print(f"Skipping extraction: Flag file not found at {flag_path} (Embedding might have failed partially or file was deleted).")
        extract_time = time.time() - start_time # Tính thời gian ngay cả khi bỏ qua hoặc lỗi


        # Calculate Metrics
        print("Calculating metrics...")

        psnr_val, ssim_val, nc_val = calculate_metrics(original_img, watermarked_img, extracted_watermark, original_watermark_binary)

        results[filename] = {'PSNR': psnr_val, 'SSIM': ssim_val, 'NC': nc_val, 'EmbedTime': embed_time, 'ExtractTime': extract_time}
        print(f"Metrics for {filename}: PSNR: {psnr_val:.4f}, SSIM: {ssim_val:.4f}, NC: {nc_val:.4f}, Embed: {embed_time:.2f}s, Extract: {extract_time:.2f}s")






if __name__ == "__main__":
    # Loại bỏ kiểm tra import bchlib
    # try: import bchlib
    # except ImportError: print("Error: 'bchlib' required. Install via 'pip install bchlib'"); exit()

    process_images() # Gọi hàm xử lý chính
    print("\nAll processing finished.")