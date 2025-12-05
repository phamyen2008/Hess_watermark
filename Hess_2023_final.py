import cv2
import math
import time
import numpy as np
import os
from skimage.metrics import structural_similarity as ssim
from scipy import linalg

BLOCKSIZE = 4  
T = 65         # Bước lượng tử hoá theo tài liệu
ALPHA = 3.2    # Hệ số điều chỉnh (scaling factor)
WM_SIZE = 32   # Kích thước watermark (32x32)
REDUNDANCY = 5  # Thêm redundancy để tăng độ bền vững

def arnold_transform(matrix, iterations):
    """ Biến đổi Arnold để xáo trộn ảnh watermark """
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

def invert_arnold_transform(matrix, iterations):
    """ Biến đổi Arnold ngược để giải xáo trộn """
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

def embed(filename, watermarkname, outfilename):
    """
    Hàm nhúng watermark vào ảnh.
    - filename: Ảnh gốc đầu vào
    - watermarkname: file ảnh watermark (nhị phân 0-255)
    - outfilename: tên file đầu ra chứa ảnh đã nhúng watermark
    """
    img = cv2.imread(filename)
    if img is None:
        print(f"Error: Could not read image from {filename}")
        return None

    # Đọc watermark ở dạng xám
    watermark = cv2.imread(watermarkname, cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        print(f"Error: Could not read watermark from {watermarkname}")
        return None

    # Sao chép ảnh gốc sang ảnh output
    out_img = img.copy()

    # Chuẩn hoá watermark thành nhị phân 0/1, sau đó xáo trộn Arnold
    # (watermark ban đầu có thể 0-255, nên ta threshold để thành 0/1)
    _, wm_bin = cv2.threshold(watermark, 127, 1, cv2.THRESH_BINARY)
    arnold_watermark = arnold_transform(wm_bin, 10)  # 10 lần lặp
    # Flatten thành mảng 1 chiều
    w = arnold_watermark.flatten()  # 0/1
    
    # Thêm redundancy - lặp lại mỗi bit REDUNDANCY lần
    w_redundant = np.repeat(w, REDUNDANCY)

    # Lưu lại watermark sau khi xáo trộn (nếu muốn quan sát)
    cv2.imwrite("arnold_watermark.png", (arnold_watermark*255).astype(np.uint8))

    # Nhúng vào kênh B (Blue) chỉ
    watermark_bit_index = 0
    total_bits = len(w_redundant)

    # Duyệt qua các block 4x4 cho kênh B
    for y in range(0, img.shape[0], BLOCKSIZE):
        for x in range(0, img.shape[1], BLOCKSIZE):
            if watermark_bit_index >= total_bits:
                break  # Hết bit watermark

            # Trích block 4x4 của kênh B
            block = out_img[y:y+BLOCKSIZE, x:x+BLOCKSIZE, 0].astype(np.float64)

            try:
                # Phân tích Hessenberg: block = Q * H * Q^T
                H, Q = linalg.hessenberg(block, calc_q=True)

                # Lấy bit watermark
                bit_val = w_redundant[watermark_bit_index]

                # mod_value = H(2,2) % T
                mod_value = H[1, 1] % T

                # Nếu bit=0 nhưng mod_value >= 0.5*T => cần giảm H(2,2)
                if bit_val == 0 and mod_value >= 0.5 * T:
                    if H[1, 1] <= T:
                        H[1, 1] = 0.5*T - ALPHA
                    else:
                        H[1, 1] = H[1, 1] + (0.5*T - mod_value) - ALPHA

                # Nếu bit=1 nhưng mod_value < 0.5*T => cần tăng H(2,2)
                elif bit_val == 1 and mod_value < 0.5 * T:
                    if H[1, 1] < T:
                        H[1, 1] = 0.5*T + ALPHA
                    else:
                        H[1, 1] = H[1, 1] + (0.5*T - mod_value) + ALPHA
                # Nếu đã phù hợp, không chỉnh H(1,1) nữa

                # Tái tạo block A' = Q * H' * Q^T
                A_prime = Q.dot(H).dot(Q.T)
                # Ghi trở lại vào out_img ở kênh B
                out_img[y:y+BLOCKSIZE, x:x+BLOCKSIZE, 0] = np.clip(A_prime, 0, 255)

                watermark_bit_index += 1

            except linalg.LinAlgError:
                # Nếu có lỗi do block ma trận suy biến, bỏ qua block
                continue

        if watermark_bit_index >= total_bits:
            break

    # Lưu ảnh đã nhúng
    cv2.imwrite(outfilename, out_img)
    return out_img

def extract(filename, outfilename):
    """
    Hàm trích xuất watermark từ ảnh watermarked.
    - filename: Ảnh watermarked
    - outfilename: tên file xuất ra ảnh watermark khôi phục
    """
    img = cv2.imread(filename)
    if img is None:
        print(f"Error: Could not read image from {filename}")
        return None

    extracted_watermark_bits = []
    start = time.time()
    extracted_wm_index = 0
    total_bits = WM_SIZE * WM_SIZE * REDUNDANCY  # Tổng số bit với redundancy

    # Trích xuất từ kênh đầu tiên (B) để đảm bảo tính nhất quán
    for y in range(0, img.shape[0], BLOCKSIZE):
        for x in range(0, img.shape[1], BLOCKSIZE):
            if extracted_wm_index >= total_bits:
                break

            # Lấy block ở kênh 0 (Blue), cast sang float
            block = img[y:y+BLOCKSIZE, x:x+BLOCKSIZE, 0].astype(np.float64)
            try:
                # Phân tích Hessenberg
                H, Q = linalg.hessenberg(block, calc_q=True)
                mod_value = H[1, 1] % T

                # Dựa vào mod_value, so với ngưỡng 0.5T
                # < 0.5T => bit=0, >= 0.5T => bit=1
                extracted_bit = 0 if mod_value < 0.5*T else 1

                extracted_watermark_bits.append(extracted_bit)
                extracted_wm_index += 1

            except linalg.LinAlgError:
                continue

        if extracted_wm_index >= total_bits:
            break

    end = time.time()
    print(f"Extraction time: {(end - start)*1000:.2f} ms")

    # Nếu thiếu bit (do block bị lỗi), pad thêm 0
    while len(extracted_watermark_bits) < total_bits:
        extracted_watermark_bits.append(0)

    # Xử lý redundancy - nhóm các bit thành từng nhóm REDUNDANCY bit
    final_bits = []
    for i in range(0, len(extracted_watermark_bits), REDUNDANCY):
        group = extracted_watermark_bits[i:i+REDUNDANCY]
        # Lấy bit phổ biến nhất trong nhóm (majority voting)
        majority_bit = 1 if sum(group) > len(group) / 2 else 0
        final_bits.append(majority_bit)

    # Chuyển mảng bit thành ảnh nhị phân
    extracted_array = np.array(final_bits[:WM_SIZE*WM_SIZE], dtype=np.uint8)
    extracted_array_2d = extracted_array.reshape(WM_SIZE, WM_SIZE)

    # Giải xáo trộn Arnold (cùng số lần 10)
    watermark_recovered = invert_arnold_transform(extracted_array_2d, 10)

    # Lưu ảnh watermark khôi phục
    out_img = (watermark_recovered * 255).astype(np.uint8)
    cv2.imwrite(outfilename, out_img)
    return out_img

def calculate_metrics(original, watermarked, extracted_watermark, original_watermark):
    # Chuyển về float64 để tính MSE, v.v
    original = original.astype(np.float64)
    watermarked = watermarked.astype(np.float64)

    # Tính MSE và PSNR trên toàn bộ ảnh 3 kênh
    diff = original - watermarked
    mse = np.mean(diff**2)
    if mse < 1e-12:
        psnr_value = 100  # giả sử vô hạn
    else:
        psnr_value = 20 * math.log10(255.0 / math.sqrt(mse))

    # Tính SSIM trên ảnh grayscale
    original_gray = cv2.cvtColor(original.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    watermarked_gray = cv2.cvtColor(watermarked.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    ssim_value = ssim(original_gray, watermarked_gray, data_range=255.0)

    # Tính NC giữa watermark gốc và watermark trích
    # watermark gốc/khôi phục dạng 0/255
    w1 = (original_watermark / 255.0).flatten()
    w2 = (extracted_watermark / 255.0).flatten()
    num = np.sum(w1 * w2)
    den = math.sqrt(np.sum(w1**2) * np.sum(w2**2))
    nc_value = num/den if den>1e-12 else 0.0

    return psnr_value, ssim_value, nc_value

def process_images():
    input_folder = "Image512"
    watermark_path = "Image512/w_binary.png"

    # Đọc watermark từ file
    watermark = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        print(f"Error: Could not read watermark from {watermark_path}")
        return

    os.makedirs("output_hess", exist_ok=True)
    os.makedirs("watermark_output_hess", exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.bmp') and not filename.startswith(('watermarked', 'extracted')):
            image_path = os.path.join(input_folder, filename)
            host_image = cv2.imread(image_path)
            if host_image is None:
                print(f"Error: Could not read image {filename}")
                continue

            print(f"\nProcessing {filename}...")

            # Nhúng watermark
            watermarked_img = embed(image_path, watermark_path,
                                    os.path.join("output_hess", f"watermarked_{filename}"))
            if watermarked_img is None:
                continue

            # Trích xuất watermark
            extracted_path = os.path.join("watermark_output_hess", f"extracted_{os.path.splitext(filename)[0]}.png")
            extracted_wm = extract(os.path.join("output_hess", f"watermarked_{filename}"), extracted_path)
            if extracted_wm is None:
                continue

            # Tính các chỉ số đánh giá
            psnr_val, ssim_val, nc_val = calculate_metrics(host_image, watermarked_img,
                                                          extracted_wm, watermark)

            print(f"Results for {filename}:")
            print(f"PSNR: {psnr_val:.4f} dB")
            print(f"SSIM: {ssim_val:.4f}")
            print(f"NC:   {nc_val:.4f}")

if __name__ == "__main__":
    process_images()
