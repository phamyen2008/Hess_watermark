import cv2
import numpy as np
from scipy import linalg
from skimage.metrics import structural_similarity as ssim
import os
 
# Cấu hình cơ bản
BLOCKSIZE = 4        # Kích thước khối 4x4 để xử lý ảnh
WM_SIZE = 32         # Kích thước watermark là 32x32
BITS_PER_PIXEL = 8   # Mỗi pixel của watermark được biểu diễn bằng 8 bit (dùng 8 hay 16 đều dc)

# Biến đổi Arnold: xáo trộn ảnh để tăng bảo mật
def arnold_transform(image, iterations):
    n = image.shape[0]
    result = image.copy()
    for _ in range(iterations):
        new = np.zeros_like(result)
        for x in range(n):
            for y in range(n):
                new_x = (x + y) % n
                new_y = (x + 2 * y) % n
                new[new_x, new_y] = result[x, y]
        result = new
    return result

def invert_arnold_transform(image, iterations):
    n = image.shape[0]
    result = image.copy()
    for _ in range(iterations):
        new = np.zeros_like(result)
        for x in range(n):
            for y in range(n):
                new_x = (2 * x - y) % n
                new_y = (-x + y) % n
                new[new_x, new_y] = result[x, y]
        result = new
    return result

# Hàm nhúng watermark vào ảnh gốc
def embed(host_path, watermark_path, output_path, arnold_iter=10, T=0.02):
    host_img = cv2.imread(host_path).astype(np.float64)
    wm_gray = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)

    if wm_gray is None:
        raise ValueError(f"Cannot read watermark from {watermark_path}")

    # Xáo trộn watermark bằng Arnold
    wm_scrambled = arnold_transform(wm_gray, arnold_iter)
    
    # Chuyển ảnh watermark thành mảng bit
    wm_bits = np.unpackbits(wm_scrambled.flatten())

    h, w = host_img.shape[:2]

    for channel in range(3):  # Duyệt qua R, G, B
        color_channel = host_img[:, :, channel]
        wm_idx = 0  # Chỉ số của bit watermark đang nhúng

        # Duyệt qua từng khối 4x4 trong ảnh
        for i in range(0, h, BLOCKSIZE):
            for j in range(0, w, BLOCKSIZE):
                if i + BLOCKSIZE > h or j + BLOCKSIZE > w:
                    continue
                if wm_idx == len(wm_bits):
                    wm_idx = 0

                block = color_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE]
                # print("A",block)

                # Phân rã Schur khối ảnh
                D, U = linalg.schur(block, output='real')
                # print("D:",D)
                # print(("U:",U))
                u21, u31 = U[1, 0], U[2, 0]
                Uavg = (abs(u21) + abs(u31)) / 2
                bit = wm_bits[wm_idx]
                wm_idx += 1

                # Điều chỉnh phần tử U theo bit watermark
                if bit == 1:
                    U[1, 0] = np.sign(u21) * (Uavg + T/2)
                    U[2, 0] = np.sign(u31) * (Uavg - T/2)
                else:
                    U[1, 0] = np.sign(u21) * (Uavg - T/2)
                    U[2, 0] = np.sign(u31) * (Uavg + T/2)

                # Tái tạo khối sau khi sửa U
                watermarked_block = U @ D @ U.T
                # print("A_",watermarked_block)
                color_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE] = watermarked_block

        # Cập nhật ảnh đã nhúng watermark
        host_img[:, :, channel] = np.clip(color_channel, 0, 255)
        
    # Lưu ảnh kết quả
    cv2.imwrite(output_path, host_img.astype(np.uint8))
    return host_img

# Hàm trích xuất watermark từ ảnh đã nhúng
def extract(watermarked_path, output_path, arnold_iter=10):
    wm_img = cv2.imread(watermarked_path).astype(np.float64)
    h, w = wm_img.shape[:2]
    required_bits = WM_SIZE * WM_SIZE * BITS_PER_PIXEL

    channel_bits_list = []

    for channel in range(3):  # Duyệt qua R, G, B
        color_channel = wm_img[:, :, channel]
        current_bits = []

        # Lấy bit từ từng khối ảnh 4x4
        for i in range(0, h, BLOCKSIZE):
            for j in range(0, w, BLOCKSIZE):
                if i + BLOCKSIZE > h or j + BLOCKSIZE > w:
                    continue
                if len(current_bits) >= required_bits:
                    break

                block = color_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE]
                D, U = linalg.schur(block, output='real')
                bit = 1 if abs(U[1, 0]) > abs(U[2, 0]) else 0
                current_bits.append(bit)

            if len(current_bits) >= required_bits:
                break

        # Kiểm tra đủ bit
        if len(current_bits) < required_bits:
            raise ValueError("Không đủ số khối để trích xuất watermark hoàn chỉnh từ kênh {}".format(channel))
        
        channel_bits_list.append(np.array(current_bits[:required_bits]))

    # Kết hợp bit từ 3 kênh bằng voting (trung bình >= 0.5 => 1)
    stacked_bits = np.vstack(channel_bits_list)
    combined_bits = (np.mean(stacked_bits, axis=0) >= 0.5).astype(np.uint8)

    wm_bytes = np.packbits(combined_bits)
    wm_extracted = wm_bytes[:WM_SIZE * WM_SIZE].reshape((WM_SIZE, WM_SIZE))

    # Giải xáo trộn bằng biến đổi ngược Arnold
    descrambled = invert_arnold_transform(wm_extracted, arnold_iter)
    cv2.imwrite(output_path, descrambled)
    return descrambled

def calculate_metrics(original, watermarked, extracted_watermark, original_watermark):

    ori = original.astype(np.float64)
    wm = watermarked.astype(np.float64)
    ext_wm = extracted_watermark.astype(np.float64)
    ori_wm = original_watermark.astype(np.float64)

    # Calculate PSNR
    mse = np.mean((ori - wm) ** 2)
    psnr_value = 10 * np.log10(255**2 / mse) if mse > 0 else 100

    # Calculate SSIM for the entire color image
    ssim_value = ssim(ori.astype(np.uint8), wm.astype(np.uint8), channel_axis=2, data_range=255)

    # Calculate NC
    numerator = np.sum(ori_wm * ext_wm)
    denominator = np.sqrt(np.sum(ori_wm**2) * np.sum(ext_wm**2))
    nc_value = numerator / denominator if denominator != 0 else 0

    return psnr_value, ssim_value, nc_value



# Hàm xử lý hàng loạt ảnh trong thư mục
def process_images(arnold_iter=10):
    input_folder = "Image512"  # Thư mục chứa ảnh gốc
    watermark_path = "Image512/w_binary.png"  # Ảnh watermark gốc

    watermark = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        print(f"Error: Could not read watermark from {watermark_path}")
        return

    os.makedirs("output2", exist_ok=True)
    os.makedirs("watermark_output2", exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.bmp') and not filename.startswith(('watermarked', 'extracted')):
            image_path = os.path.join(input_folder, filename)
            host_image = cv2.imread(image_path)
            if host_image is None:
                print(f"Error: Could not read image {filename}")
                continue

            print(f"\nProcessing {filename}...")

            watermarked_path = os.path.join("output2", f"watermarked_{filename}")
            watermarked_img = embed(image_path, watermark_path, watermarked_path, arnold_iter)
            if watermarked_img is None:
                continue

            extracted_wm_path = os.path.join("watermark_output2", f"extracted_{os.path.splitext(filename)[0]}.png")
            extracted_watermark = extract(watermarked_path, extracted_wm_path, arnold_iter)

            if extracted_watermark is not None:
                # Read images for metrics calculation
                original_img = cv2.imread(image_path)
                watermarked_img = cv2.imread(watermarked_path)
                extracted_wm = cv2.imread(extracted_wm_path, cv2.IMREAD_GRAYSCALE)
                original_wm = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)

                psnr_val, ssim_val, nc_val = calculate_metrics(
                    original_img,
                    watermarked_img,
                    extracted_wm,
                    original_wm
                )

                print(f"Results for {filename}:")
                print(f"PSNR: {psnr_val:.4f} dB")
                print(f"SSIM: {ssim_val:.4f}")
                print(f"NC: {nc_val:.4f}")


if __name__ == "__main__":
    process_images()
